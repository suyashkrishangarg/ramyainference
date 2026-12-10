#include "models/inkling2.hpp"

#include "kernels/kquant.hpp"
#include "kernels/nvfp4.hpp"
#include "kernels/ref_kernels.hpp"

#include "platform/os.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <utility>

namespace winfer {

namespace {

inline double qpc_now_ms(uint64_t qpf) {
    LARGE_INTEGER lc{};
    QueryPerformanceCounter(&lc);
    return (1000.0 * static_cast<double>(lc.QuadPart)) / static_cast<double>(qpf);
}

inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

inline __m256 load_f16_8(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline __m256 load_bf16_8(const uint16_t* p) {
    __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

inline void store_f16_8(uint16_t* p, __m256 v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
}

float dot_f32_avx2(const float* a, const float* b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s = std::fmaf(a[i], b[i], s);
    return s;
}

float dot_f32_f16_avx2(const float* a, const uint16_t* b_f16, size_t n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     load_f16_8(b_f16 + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), load_f16_8(b_f16 + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), load_f16_8(b_f16 + i), acc0);
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s = std::fmaf(a[i], fp16_to_fp32(b_f16[i]), s);
    return s;
}

void vec_add_inplace(float* dst, const float* src, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
}

void vec_fmadd_scalar(float* dst, const float* src, float s, size_t n) {
    const __m256 vs = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vs, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] = std::fmaf(src[i], s, dst[i]);
}

void rmsnorm_unweighted_f32(const float* x, float* y, size_t n, float eps) {
    __m256 s2 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        s2 = _mm256_fmadd_ps(v, v, s2);
    }
    float ss = hsum256(s2);
    for (; i < n; ++i) ss = std::fmaf(x[i], x[i], ss);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const __m256 vi = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vi));
    for (; i < n; ++i) y[i] = x[i] * inv;
}

std::vector<float> unpack_to_f32_rowmajor(const InkTensorRef& tr) {
    const size_t n = static_cast<size_t>(tr.cols * tr.rows);
    std::vector<float> out(n);
    std::vector<uint8_t> raw;
    const uint8_t* src = tr.ptr;
    if (tr.pack_type == P_ROWPANEL8) {
        raw.resize(static_cast<size_t>(tr.packed_bytes));
        unpack_rowpanel8(tr.ptr, raw.data(), tr.cols, tr.rows, tr.type, false);
        src = raw.data();
    }
    if (tr.type == GGMLType::F32) {
        std::memcpy(out.data(), src, n * sizeof(float));
    } else if (tr.type == GGMLType::BF16) {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(b[i]);
    } else if (tr.type == GGMLType::F16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(h[i]);
    }
    return out;
}

uint32_t read_u32_or_arr0(const GGUFFile& gf, const std::string& key, uint32_t def = 0) {
    if (const auto* kv = gf.find_kv(key)) {
        if (kv->type == GGUFValType::ARRAY && !kv->arr.empty()) {
            if (auto v = kv->arr[0].as_u64()) return static_cast<uint32_t>(*v);
        }
        if (auto v = kv->as_u64()) return static_cast<uint32_t>(*v);
    }
    return def;
}

float read_f32_or_def(const GGUFFile& gf, const std::string& key, float def) {
    if (auto v = gf.get_f64(key)) return static_cast<float>(*v);
    return def;
}

} // namespace

Inkling2Model::~Inkling2Model() {
    shutdown();
}

void Inkling2Model::shutdown() {
    gpu_.reset();
    gpu_init_attempted_ = false;
    moe_cache_.shutdown(gov_, io_, moe_cache_arena_);
    if (moe_fd_ >= 0 && moe_fd_ != io_fd_) io_.close_file(moe_fd_);
    moe_fd_ = -1;
    if (io_fd_ >= 0) { io_.close_file(io_fd_); io_fd_ = -1; }
    if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
    if (map_h_) { CloseHandle(static_cast<HANDLE>(map_h_)); map_h_ = nullptr; }
    if (file_h_) { CloseHandle(static_cast<HANDLE>(file_h_)); file_h_ = nullptr; }
    if (loaded_) pool_.shutdown();
    gov_.free_arena(conv_arena_);
    gov_.free_arena(kv_arena_);
    gov_.free_arena(dense_arena_);
    io_.shutdown();
    jit_arena_.shutdown();
    gov_.shutdown();
    loaded_ = false;
}

void Inkling2Model::reset_kv() {
    if (moe_cache_.has_spec_pending()) {
        (void)moe_cache_.finish_spec(io_, UINT32_MAX, nullptr, timing_.moe_spec_hits);
    }
    state_tokens_.clear();
    for (auto& kv : kv_slots_) {
        kv.write_pos = 0;
        kv.valid_len = 0;
    }
    for (float* p : conv_slots_) {
        if (p) std::memset(p, 0, static_cast<size_t>(cfg_.n_shortconv - 1) * sconv_channels_ * sizeof(float));
    }
}

namespace {
struct InkStateHeader {
    char     magic[8];
    uint64_t model_bytes;
    uint32_t vocab, n_embd, n_layer_all, sconv_floats; // sconv_floats: per layer
    uint64_t n_tokens;
};
} // namespace

// File: header, tokens, then per layer: write_pos, valid_len, row size in elements, the valid K rows, the valid V
// rows (ring order kept as stored), then every layer's short-convolution history.
Result<size_t> Inkling2Model::save_state(const std::wstring& path) const {
    if (!loaded_) return fail("model not loaded");
    if (state_tokens_.empty()) return fail("there is no conversation to save yet");
    InkStateHeader h{};
    std::memcpy(h.magic, "RINKST01", 8);
    h.magic[7] = kv_type_ == KvCacheType::Q8_0 ? '8' : kv_type_ == KvCacheType::Q4_0 ? '4' : '1';
    h.model_bytes = model_bytes_;
    h.vocab = static_cast<uint32_t>(cfg_.vocab_size);
    h.n_embd = cfg_.n_embd;
    h.n_layer_all = cfg_.n_layer_all;
    h.sconv_floats = (cfg_.n_shortconv - 1) * sconv_channels_;
    h.n_tokens = state_tokens_.size();
    const std::filesystem::path tmp = std::filesystem::path(path).concat(L".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return fail("cannot write " + tmp.string());
        auto put = [&](const void* p, size_t n) { f.write(static_cast<const char*>(p), static_cast<std::streamsize>(n)); };
        put(&h, sizeof(h));
        put(state_tokens_.data(), state_tokens_.size() * sizeof(int32_t));
        for (const KvSlotState& kv : kv_slots_) {
            const uint64_t dim = kv_pos_bytes_ / sizeof(uint16_t); // row size in 16-bit units
            const uint32_t meta[3] = {kv.write_pos, kv.valid_len, static_cast<uint32_t>(dim)};
            put(meta, sizeof(meta));
            put(kv.kq ? kv.kq : reinterpret_cast<const uint8_t*>(kv.k), kv.valid_len * kv_pos_bytes_);
            put(kv.vq ? kv.vq : reinterpret_cast<const uint8_t*>(kv.v), kv.valid_len * kv_pos_bytes_);
        }
        for (float* c : conv_slots_) put(c, h.sconv_floats * sizeof(float));
        if (!f.flush()) return fail("write failed: " + tmp.string());
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec); // complete files only
    if (ec) return fail("cannot rename " + tmp.string() + ": " + ec.message());
    return state_tokens_.size();
}

Result<size_t> Inkling2Model::load_state(const std::wstring& path) {
    if (!loaded_) return fail("model not loaded");
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) return fail("cannot open " + std::filesystem::path(path).string());
    auto get = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), static_cast<std::streamsize>(n))); };
    InkStateHeader h{};
    if (!get(&h, sizeof(h)) || std::memcmp(h.magic, "RINKST0", 7) != 0) return fail("not a saved Inkling conversation");
    if (h.magic[7] != (kv_type_ == KvCacheType::Q8_0 ? '8' : kv_type_ == KvCacheType::Q4_0 ? '4' : '1'))
        return fail(std::string("this conversation was saved with a different cache type (now: --cache-type ") +
                    kv_cache_type_name(kv_type_) + ")");
    if (h.model_bytes != model_bytes_ || h.vocab != cfg_.vocab_size || h.n_embd != cfg_.n_embd ||
        h.n_layer_all != cfg_.n_layer_all || h.sconv_floats != (cfg_.n_shortconv - 1) * sconv_channels_)
        return fail("this conversation was saved with a different model");
    if (h.n_tokens == 0 || h.n_tokens > run_cfg_.max_context)
        return fail("the saved conversation (" + std::to_string(h.n_tokens) + " tokens) does not fit the context window");
    reset_kv(); // a failed restore leaves an empty conversation, never a half-loaded one
    std::vector<int32_t> toks(h.n_tokens);
    bool ok = get(toks.data(), toks.size() * sizeof(int32_t));
    for (KvSlotState& kv : kv_slots_) {
        if (!ok) break;
        uint32_t meta[3];
        const uint64_t dim = kv_pos_bytes_ / sizeof(uint16_t);
        ok = get(meta, sizeof(meta)) && meta[2] == dim && meta[1] <= kv.cap &&
             meta[1] == (std::min)(kv.cap, static_cast<uint32_t>(h.n_tokens));
        if (!ok) break;
        ok = get(kv.kq ? kv.kq : reinterpret_cast<uint8_t*>(kv.k), meta[1] * kv_pos_bytes_) &&
             get(kv.vq ? kv.vq : reinterpret_cast<uint8_t*>(kv.v), meta[1] * kv_pos_bytes_);
        kv.write_pos = meta[0];
        kv.valid_len = meta[1];
    }
    for (float* c : conv_slots_) {
        if (!ok) break;
        ok = get(c, h.sconv_floats * sizeof(float));
    }
    if (!ok || f.peek() != std::char_traits<char>::eof()) {
        reset_kv();
        return fail("the saved conversation file is damaged or was saved with other settings");
    }
    state_tokens_ = std::move(toks);
    return state_tokens_.size();
}

void Inkling2Model::reset_timing() {
    timing_ = Inkling2Timing{};
}

Result<void> Inkling2Model::load(const std::wstring& model_path, const Inkling2RunConfig& cfg) {
    shutdown();
    run_cfg_ = cfg;

    LARGE_INTEGER fq{};
    QueryPerformanceFrequency(&fq);
    qpf_ = static_cast<uint64_t>(fq.QuadPart ? fq.QuadPart : 10000000ll);
    const double t_load0 = qpc_now_ms(qpf_);

    {
        std::error_code ec;
        model_bytes_ = static_cast<uint64_t>(std::filesystem::file_size(std::filesystem::path(model_path), ec));
    }
    if (auto r = gov_.init(); !r) return r.error();
    if (auto r = jit_arena_.init(); !r) return r.error();
    CpuFeatures cpu = probe_cpu_features();
    if (auto r = jit_.init(jit_arena_, cpu, cfg.max_isa); !r) return r.error();
    if (auto r = pool_.init(cfg.threads, cfg.power_profile, true); !r) return r.error();
    if (auto r = io_.init(64); !r) return r.error();

    const bool is_direct_packed = model_path.size() >= 7 && model_path.substr(model_path.size() - 7) == L".packed";
    std::wstring packed_path = is_direct_packed ? model_path : cfg.packed_override;
    if (packed_path.empty()) {
        std::wstring base = model_path;
        if (base.size() >= 5 && base.substr(base.size() - 5) == L".gguf") {
            base.resize(base.size() - 5);
        }
        packed_path = base + L".packed";
    }

    bool use_packed = false;
    std::wstring open_path = model_path;
    uint64_t gguf_hdr_off = 0;
    if (GetFileAttributesW(packed_path.c_str()) != INVALID_FILE_ATTRIBUTES) {
        if (auto pr = PackedFile::open(packed_path); pr) {
            packed_ = std::move(*pr);
            use_packed = true;
            load_stats_.packed_exists = true;
            open_path = packed_path;
            if (is_direct_packed) gguf_hdr_off = packed_.footer.hdr_copy_off;
        }
    }

    auto gf_r = GGUFFile::open(is_direct_packed ? packed_path : model_path, gguf_hdr_off);
    if (!gf_r) return gf_r.error();
    const GGUFFile& gf = *gf_r;
    load_stats_.file_bytes = gf.file_bytes;

    if (auto tr = tokenizer_.load_from_gguf(gf); !tr) return tr.error();

    cfg_.arch = gf.get_str("general.architecture").value_or("inkling2");
    if (cfg_.arch != "inkling2" && cfg_.arch != "inkling2_loop") {
        return fail("Not an inkling2/inkling2_loop GGUF architecture: " + cfg_.arch);
    }
    const std::string pfx = cfg_.arch + ".";
    cfg_.n_phys = static_cast<uint32_t>(gf.get_u64(pfx + "block_count").value_or(0));
    cfg_.n_embd = static_cast<uint32_t>(gf.get_u64(pfx + "embedding_length").value_or(0));
    cfg_.n_head = read_u32_or_arr0(gf, pfx + "attention.head_count", 0);
    cfg_.n_head_kv = read_u32_or_arr0(gf, pfx + "attention.head_count_kv", cfg_.n_head);
    cfg_.head_dim = static_cast<uint32_t>(gf.get_u64(pfx + "attention.key_length").value_or(128));
    cfg_.n_ff_exp = read_u32_or_arr0(gf, pfx + "expert_feed_forward_length", 0);
    cfg_.n_expert = static_cast<uint32_t>(gf.get_u64(pfx + "expert_count").value_or(0));
    cfg_.n_expert_used = read_u32_or_arr0(gf, pfx + "expert_used_count", 8);
    cfg_.n_relative = static_cast<uint32_t>(gf.get_u64(pfx + "attention.relative_length").value_or(16));
    cfg_.n_relative_extent = static_cast<uint32_t>(gf.get_u64(pfx + "attention.relative_extent").value_or(1024));
    cfg_.n_swa = static_cast<uint32_t>(gf.get_u64(pfx + "attention.sliding_window").value_or(1024));
    cfg_.n_shortconv = static_cast<uint32_t>(gf.get_u64(pfx + "shortconv.l_cache").value_or(4));
    cfg_.attn_res_block = static_cast<uint32_t>(gf.get_u64(pfx + "attn_res.block_size").value_or(6));
    cfg_.log_scale_floor = static_cast<uint32_t>(gf.get_u64(pfx + "attention.log_scale_floor").value_or(8192));
    cfg_.vocab_size = static_cast<uint32_t>(gf.get_u64(pfx + "vocab_size").value_or(tokenizer_.vocab_size()));
    cfg_.vocab_unpadded = static_cast<uint32_t>(gf.get_u64(pfx + "vocab_size_unpadded").value_or(tokenizer_.vocab_size()));
    cfg_.max_pos = static_cast<uint32_t>(gf.get_u64(pfx + "context_length").value_or(1048576));

    cfg_.rms_eps = read_f32_or_def(gf, pfx + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.qk_clip = read_f32_or_def(gf, pfx + "attention.qk_clip", 22.6274166f);
    cfg_.rel_clip = read_f32_or_def(gf, pfx + "attention.relative_clip", 8.0f);
    cfg_.log_scale_alpha = read_f32_or_def(gf, pfx + "attention.log_scale_alpha", 0.1f);
    cfg_.situ_beta = read_f32_or_def(gf, pfx + "activation.situ_beta", 4.0f);
    cfg_.situ_linear_beta = read_f32_or_def(gf, pfx + "activation.situ_linear_beta", 25.0f);
    cfg_.expert_weights_scale = read_f32_or_def(gf, pfx + "expert_weights_scale", 8.0f);
    cfg_.final_logit_softcap = read_f32_or_def(gf, pfx + "final_logit_softcapping", 30.0f);

    cfg_.is_swa.assign(cfg_.n_phys, 0);
    if (const auto* pat = gf.find_kv(pfx + "attention.sliding_window_pattern");
        pat && pat->type == GGUFValType::ARRAY && pat->arr.size() == cfg_.n_phys) {
        for (uint32_t i = 0; i < cfg_.n_phys; ++i) {
            if (auto b = pat->arr[i].as_bool()) cfg_.is_swa[i] = *b ? 1 : 0;
            else if (auto u = pat->arr[i].as_u64()) cfg_.is_swa[i] = (*u != 0) ? 1 : 0;
        }
    }

    cfg_.is_loop = (cfg_.arch == "inkling2_loop");
    if (cfg_.is_loop) {
        cfg_.loop_start = static_cast<uint32_t>(gf.get_u64(pfx + "loop.start").value_or(0));
        cfg_.loop_end = static_cast<uint32_t>(gf.get_u64(pfx + "loop.end").value_or(0));
        cfg_.loop_count = static_cast<uint32_t>(gf.get_u64(pfx + "loop.count").value_or(1));
        cfg_.loop_gate_rank = static_cast<uint32_t>(gf.get_u64(pfx + "loop.gate_rank").value_or(0));
        if (cfg_.loop_end <= cfg_.loop_start || cfg_.loop_end > cfg_.n_phys || cfg_.loop_count < 1) {
            return fail("Invalid inkling2_loop configuration");
        }
        cfg_.n_layer_all = cfg_.n_phys + (cfg_.loop_count - 1) * (cfg_.loop_end - cfg_.loop_start);
    } else {
        cfg_.loop_start = 0;
        cfg_.loop_end = 0;
        cfg_.loop_count = 1;
        cfg_.n_layer_all = cfg_.n_phys;
    }

    // open_path / packed_ resolved above before parsing GGUF header

    HANDLE fh = CreateFileW(open_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return fail("Cannot open model weight file");
    file_h_ = fh;

    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) return fail("CreateFileMappingW failed on model file");
    map_h_ = mh;
    const void* mv = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!mv) return fail("MapViewOfFile failed on model file");
    map_base_ = static_cast<const uint8_t*>(mv);

    if (auto fdr = io_.open_file(open_path, false); fdr) {
        io_fd_ = *fdr;
    }

    auto resolve_opt = [&](const std::string& name) -> InkTensorRef {
        InkTensorRef tr;
        if (use_packed) {
            if (const WpkTensor* wt = packed_.find_tensor(name)) {
                tr.type = static_cast<GGMLType>(wt->src_type);
                tr.pack_type = wt->pack_type;
                tr.packed_off = wt->off;
                tr.packed_bytes = wt->bytes;
                tr.cols = wt->shape[0];
                tr.rows = wt->shape[1];
                if (wt->ndim >= 3 && wt->shape[2] > 0) tr.expert_stride = wt->bytes / wt->shape[2];
                tr.ptr = map_base_ + wt->off;
                return tr;
            }
        }
        if (const GGUFTensorInfo* gt = gf.find_tensor(name)) {
            tr.type = gt->type;
            tr.pack_type = P_IDENTITY;
            tr.packed_off = gt->file_offset;
            tr.packed_bytes = gt->byte_size;
            tr.cols = gt->dims[0];
            tr.rows = gt->dims[1];
            if (gt->ndims >= 3 && gt->dims[2] > 0) tr.expert_stride = gt->byte_size / gt->dims[2];
            tr.ptr = map_base_ + gt->file_offset;
        }
        return tr;
    };
    auto resolve_req = [&](const std::string& name, InkTensorRef& out) -> Result<void> {
        out = resolve_opt(name);
        if (out.packed_bytes == 0) return fail("Missing Inkling2 tensor: " + name);
        return {};
    };

    if (auto r = resolve_req("token_embd.weight", token_embd_); !r) return r.error();
    if (auto r = resolve_req("token_embd_norm.weight", token_embd_norm_); !r) return r.error();
    if (auto r = resolve_req("output.weight", output_); !r) return r.error();
    if (auto r = resolve_req("output_norm.weight", output_norm_); !r) return r.error();
    if (auto r = resolve_req("output_res_query.weight", output_res_query_); !r) return r.error();

    phys_layers_.resize(cfg_.n_phys);
    for (uint32_t i = 0; i < cfg_.n_phys; ++i) {
        auto& L = phys_layers_[i];
        L.is_swa = (cfg_.is_swa[i] != 0);
        const std::string b = "blk." + std::to_string(i) + ".";
        if (auto r = resolve_req(b + "attn_q.weight", L.attn_q); !r) return r.error();
        if (auto r = resolve_req(b + "attn_k.weight", L.attn_k); !r) return r.error();
        if (auto r = resolve_req(b + "attn_v.weight", L.attn_v); !r) return r.error();
        if (auto r = resolve_req(b + "attn_output.weight", L.attn_output); !r) return r.error();
        if (auto r = resolve_req(b + "attn_gate.weight", L.attn_gate); !r) return r.error();
        if (auto r = resolve_req(b + "attn_q_clip.weight", L.attn_q_clip); !r) return r.error();
        if (auto r = resolve_req(b + "attn_sink_proj.weight", L.attn_sink_proj); !r) return r.error();
        if (auto r = resolve_req(b + "attn_rel.weight", L.attn_rel); !r) return r.error();
        if (auto r = resolve_req(b + "attn_rel_bias.weight", L.attn_rel_bias); !r) return r.error();
        if (auto r = resolve_req(b + "attn_rel_clip.weight", L.attn_rel_clip); !r) return r.error();
        if (auto r = resolve_req(b + "attn_k_conv.weight", L.attn_k_conv); !r) return r.error();
        if (auto r = resolve_req(b + "attn_v_conv.weight", L.attn_v_conv); !r) return r.error();
        if (auto r = resolve_req(b + "attn_post_conv.weight", L.attn_post_conv); !r) return r.error();
        if (auto r = resolve_req(b + "ffn_post_conv.weight", L.ffn_post_conv); !r) return r.error();
        if (L.is_swa) {
            if (auto r = resolve_req(b + "attn_norm.weight", L.attn_norm); !r) return r.error();
        } else {
            if (auto r = resolve_req(b + "attn_q_inp_norm.weight", L.attn_q_inp_norm); !r) return r.error();
            if (auto r = resolve_req(b + "attn_k_inp_norm.weight", L.attn_k_inp_norm); !r) return r.error();
            if (auto r = resolve_req(b + "attn_v_inp_norm.weight", L.attn_v_inp_norm); !r) return r.error();
            if (auto r = resolve_req(b + "attn_k_conv_proj.weight", L.attn_k_conv_proj); !r) return r.error();
            if (auto r = resolve_req(b + "attn_v_conv_proj.weight", L.attn_v_conv_proj); !r) return r.error();
        }
        if (i > 0) {
            if (auto r = resolve_req(b + "attn_res_query.weight", L.attn_res_query); !r) return r.error();
        }
        if (auto r = resolve_req(b + "ffn_res_query.weight", L.ffn_res_query); !r) return r.error();
        if (auto r = resolve_req(b + "ffn_norm.weight", L.ffn_norm); !r) return r.error();
        if (auto r = resolve_req(b + "ffn_gate_inp.weight", L.ffn_gate_inp); !r) return r.error();
        L.exp_probs_b = resolve_opt(b + "exp_probs_b.bias");
        if (auto r = resolve_req(b + "ffn_gate_up_exps.weight", L.ffn_gate_up_exps); !r) return r.error();
        if (auto r = resolve_req(b + "ffn_down_exps.weight", L.ffn_down_exps); !r) return r.error();
        L.ffn_gate_up_scale = resolve_opt(b + "ffn_gate_up_exps.scale");
        L.ffn_down_scale = resolve_opt(b + "ffn_down_exps.scale");
    }

    if (cfg_.is_loop) {
        const uint32_t lc = cfg_.loop_end - cfg_.loop_start;
        loop_weights_.resize(lc);
        const char* cnames[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
        for (uint32_t j = 0; j < lc; ++j) {
            const std::string b = "blk." + std::to_string(cfg_.loop_start + j) + ".";
            if (auto r = resolve_req(b + "loop_msg_query.weight", loop_weights_[j].msg_query); !r) return r.error();
            for (int c = 0; c < 4; ++c) {
                if (auto r = resolve_req(b + cnames[c] + "_down.weight", loop_weights_[j].ctrl_down[c]); !r) return r.error();
                if (auto r = resolve_req(b + cnames[c] + "_gain.weight", loop_weights_[j].ctrl_gain[c]); !r) return r.error();
                if (auto r = resolve_req(b + cnames[c] + "_forget.weight", loop_weights_[j].ctrl_forget[c]); !r) return r.error();
            }
        }
    }

    // Collect all dense tensors (everything except token_embd & routed experts) + compute pinned dense footprint
    std::vector<InkTensorRef*> dense_refs;
    auto push_if = [&](InkTensorRef& t) { if (t.packed_bytes > 0) dense_refs.push_back(&t); };
    // Output only needs up to vocab_unpadded rounded up to 8 rows when packed!
    const uint64_t eval_rows = (std::min<uint64_t>)(output_.rows, ((uint64_t(cfg_.vocab_unpadded) + 7ull) / 8ull) * 8ull);
    output_eval_rows_ = eval_rows;
    uint64_t output_pin_bytes = output_.packed_bytes;
    if (output_.pack_type == P_ROWPANEL8 && output_.rows > 0) {
        output_pin_bytes = rowpanel8_packed_bytes(output_.type, output_.cols, eval_rows);
    }
    push_if(token_embd_norm_);
    push_if(output_norm_);
    push_if(output_res_query_);
    for (auto& L : phys_layers_) {
        push_if(L.attn_q); push_if(L.attn_k); push_if(L.attn_v);
        push_if(L.attn_output); push_if(L.attn_gate);
        push_if(L.attn_q_clip); push_if(L.attn_sink_proj);
        push_if(L.attn_rel); push_if(L.attn_rel_bias); push_if(L.attn_rel_clip);
        push_if(L.attn_k_conv); push_if(L.attn_v_conv);
        push_if(L.attn_post_conv); push_if(L.ffn_post_conv);
        push_if(L.attn_norm); push_if(L.attn_q_inp_norm);
        push_if(L.attn_k_inp_norm); push_if(L.attn_v_inp_norm);
        push_if(L.attn_k_conv_proj); push_if(L.attn_v_conv_proj);
        push_if(L.attn_res_query); push_if(L.ffn_res_query);
        push_if(L.ffn_norm); push_if(L.ffn_gate_inp);
        push_if(L.exp_probs_b);
        push_if(L.ffn_gate_up_scale); push_if(L.ffn_down_scale);
    }
    for (auto& lw : loop_weights_) {
        push_if(lw.msg_query);
        for (int c = 0; c < 4; ++c) {
            push_if(lw.ctrl_down[c]); push_if(lw.ctrl_gain[c]); push_if(lw.ctrl_forget[c]);
        }
    }

    uint64_t dense_bytes = output_pin_bytes + 64ull;
    for (InkTensorRef* t : dense_refs) {
        dense_bytes += ((t->packed_bytes + 63ull) & ~63ull);
    }

    // Allocate KV & ShortConv state BEFORE planning MoE cache so governor knows committed RAM
    full_kv_cap_ = (std::max)(uint32_t(64), cfg.max_context);
    swa_kv_cap_ = (std::min)(full_kv_cap_, (std::max)(uint32_t(1), cfg_.n_swa));
    const size_t kv_dim = static_cast<size_t>(cfg_.n_head_kv) * cfg_.head_dim;
    kv_type_ = (cfg_.head_dim % 32 == 0) ? cfg.kv_cache_type : KvCacheType::BF16;
    kv_pos_bytes_ = kv_type_ == KvCacheType::BF16 ? kv_dim * sizeof(uint16_t)
                                                   : cfg_.n_head_kv * kv_row_bytes(kv_type_, cfg_.head_dim);
    size_t kv_total_bytes = 0;
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        const uint32_t p = (il < cfg_.n_phys) ? il : cfg_.loop_start + (il - cfg_.n_phys) % (cfg_.loop_end - cfg_.loop_start);
        const uint32_t cap = cfg_.is_swa[p] ? swa_kv_cap_ : full_kv_cap_;
        kv_total_bytes += static_cast<size_t>(cap) * kv_pos_bytes_ * 2;
    }
    if (auto r = gov_.alloc_hot_arena(kv_total_bytes, false); r) {
        kv_arena_ = *r;
    } else {
        return r.error();
    }
    load_stats_.kv_bytes = kv_arena_.size;
    load_stats_.hot_bytes += kv_arena_.size;

    uint8_t* kv_ptr = static_cast<uint8_t*>(kv_arena_.base);
    kv_slots_.resize(cfg_.n_layer_all);
    const bool kv_q = kv_type_ != KvCacheType::BF16;
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        const uint32_t p = (il < cfg_.n_phys) ? il : cfg_.loop_start + (il - cfg_.n_phys) % (cfg_.loop_end - cfg_.loop_start);
        const uint32_t cap = cfg_.is_swa[p] ? swa_kv_cap_ : full_kv_cap_;
        kv_slots_[il].cap = cap;
        uint8_t* kp = kv_ptr;
        uint8_t* vp = kv_ptr + static_cast<size_t>(cap) * kv_pos_bytes_;
        kv_ptr = vp + static_cast<size_t>(cap) * kv_pos_bytes_;
        if (kv_q) { kv_slots_[il].kq = kp; kv_slots_[il].vq = vp; }
        else { kv_slots_[il].k = reinterpret_cast<uint16_t*>(kp); kv_slots_[il].v = reinterpret_cast<uint16_t*>(vp); }
    }

    sconv_channels_ = 2u * static_cast<uint32_t>(kv_dim) + 2u * cfg_.n_embd;
    const size_t conv_slot_floats = static_cast<size_t>(cfg_.n_shortconv - 1) * sconv_channels_;
    const size_t conv_bytes = static_cast<size_t>(cfg_.n_layer_all) * conv_slot_floats * sizeof(float);
    if (auto r = gov_.alloc_hot_arena(conv_bytes, false); r) conv_arena_ = *r;
    else return r.error();
    conv_slots_.resize(cfg_.n_layer_all);
    float* cp = static_cast<float*>(conv_arena_.base);
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        conv_slots_[il] = cp;
        cp += conv_slot_floats;
    }

    // Check if the ENTIRE MoE expert set fits inside dense budget (only true for small synthetic models!)
    uint64_t total_exps_bytes = 0;
    for (const auto& L : phys_layers_) {
        total_exps_bytes += L.ffn_gate_up_exps.packed_bytes + L.ffn_down_exps.packed_bytes;
    }

    // Read dense tensors via unbuffered IoRing (or memcpy fallback) into hot dense_arena_
    if (auto dr = gov_.alloc_hot_arena(dense_bytes, false); dr) {
        dense_arena_ = *dr;
        uint8_t* dst = static_cast<uint8_t*>(dense_arena_.base);
        uint64_t off = 0;
        const double tio0 = qpc_now_ms(qpf_);
        constexpr uint64_t kScratch = 16ull << 20;
        uint8_t* scratch = (io_fd_ >= 0) ? static_cast<uint8_t*>(VirtualAlloc(nullptr, kScratch, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)) : nullptr;
        auto load_one = [&](InkTensorRef& t, uint64_t bytes) -> Result<void> {
            uint8_t* p = dst + off;
            bool loaded_unbuf = false;
            if (io_fd_ >= 0 && scratch) {
                uint64_t copied = 0;
                loaded_unbuf = true;
                while (copied < bytes) {
                    const uint64_t cur = t.packed_off + copied;
                    const uint64_t aoff = cur & ~4095ull;
                    const uint64_t head = cur - aoff;
                    const uint64_t take = (std::min)(bytes - copied, kScratch - head);
                    const uint32_t ab = static_cast<uint32_t>(((head + take + 4095ull) & ~4095ull));
                    if (!io_.read_aligned(io_fd_, aoff, ab, scratch)) { loaded_unbuf = false; break; }
                    std::memcpy(p + copied, scratch + head, static_cast<size_t>(take));
                    copied += take;
                }
            }
            if (!loaded_unbuf) {
                std::memcpy(p, map_base_ + t.packed_off, static_cast<size_t>(bytes));
            }
            if (t.pack_type == P_IDENTITY &&
                (t.type == GGMLType::Q8_0 || t.type == GGMLType::Q4_0 || is_kquant(t.type) || t.type == GGMLType::NVFP4) &&
                t.cols > 0 && t.rows >= 8 && (t.rows % 8) == 0) {
                std::vector<uint8_t> tmp(static_cast<size_t>(bytes));
                std::memcpy(tmp.data(), p, tmp.size());
                pack_rowpanel8(tmp.data(), p, t.cols, t.rows, t.type);
                t.pack_type = rowpanel8_pack_type(t.type);
            }
            t.ptr = p;
            off += ((bytes + 63ull) & ~63ull);
            return {};
        };
        InkTensorRef out_pin = output_;
        out_pin.rows = eval_rows;
        if (auto r = load_one(out_pin, output_pin_bytes); !r) { if (scratch) VirtualFree(scratch, 0, MEM_RELEASE); return r.error(); }
        output_ = out_pin;
        output_.packed_bytes = output_pin_bytes;
        for (InkTensorRef* t : dense_refs) {
            if (auto r = load_one(*t, t->packed_bytes); !r) { if (scratch) VirtualFree(scratch, 0, MEM_RELEASE); return r.error(); }
        }
        if (scratch) VirtualFree(scratch, 0, MEM_RELEASE);
        load_stats_.io_ms += qpc_now_ms(qpf_) - tio0;
        load_stats_.hot_bytes += dense_arena_.size;
        load_stats_.n_phys_pinned = cfg_.n_phys;
    } else {
        return dr.error();
    }

    // Unpack tiny conv/clip/rel_bias tables cleanly once (transpose conv weights to [L][C] for contiguous SIMD!)
    auto transpose_lc = [&](std::vector<float> cl, size_t C) -> std::vector<float> {
        const size_t L = cfg_.n_shortconv;
        if (cl.size() != L * C) return cl;
        std::vector<float> lc(L * C);
        for (size_t c = 0; c < C; ++c) {
            for (size_t j = 0; j < L; ++j) lc[j * C + c] = cl[c * L + j];
        }
        return lc;
    };
    const size_t kv_dim_lc = static_cast<size_t>(cfg_.n_head_kv) * cfg_.head_dim;
    for (auto& L : phys_layers_) {
        L.u_k_conv = transpose_lc(unpack_to_f32_rowmajor(L.attn_k_conv), kv_dim_lc);
        L.u_v_conv = transpose_lc(unpack_to_f32_rowmajor(L.attn_v_conv), kv_dim_lc);
        L.u_attn_post_conv = transpose_lc(unpack_to_f32_rowmajor(L.attn_post_conv), cfg_.n_embd);
        L.u_ffn_post_conv = transpose_lc(unpack_to_f32_rowmajor(L.ffn_post_conv), cfg_.n_embd);
        L.u_q_clip = unpack_to_f32_rowmajor(L.attn_q_clip);
        L.u_rel_clip = unpack_to_f32_rowmajor(L.attn_rel_clip);
        L.u_rel_bias = unpack_to_f32_rowmajor(L.attn_rel_bias);
    }

    // Expert-cache misses read through the OS file cache (llama.cpp-style mmap benefit): experts evicted from our
    // pinned cache often still sit in Windows standby memory, which uses all free RAM and survives restarts.
    moe_fd_ = io_fd_;
    if (io_fd_ >= 0 && cfg.moe_buffered_io) {
        if (auto bf = io_.open_file(open_path, false, true); bf) moe_fd_ = *bf;
    }

    // Setup MoEExpertCache across physical layers 0..n_phys-1 (weight looped passes 3x so they stay pinned in fast class 0!)
    if (io_fd_ >= 0 && (total_exps_bytes > (256ull << 20) || cfg.moe_cache_mb > 0 || cfg.moe_cache_slots > 0)) {
        std::vector<MoELayerSpec> specs(cfg_.n_phys);
        for (uint32_t i = 0; i < cfg_.n_phys; ++i) {
            specs[i].off[0] = phys_layers_[i].ffn_gate_up_exps.packed_off;
            specs[i].stride[0] = phys_layers_[i].ffn_gate_up_exps.expert_stride;
            specs[i].off[1] = phys_layers_[i].ffn_down_exps.packed_off;
            specs[i].stride[1] = phys_layers_[i].ffn_down_exps.expert_stride;
            specs[i].access_weight = (cfg_.is_loop && i >= cfg_.loop_start && i < cfg_.loop_end) ? cfg_.loop_count : 1u;
        }
        MoECacheConfig mcfg;
        mcfg.n_layers = cfg_.n_phys;
        mcfg.n_experts = cfg_.n_expert;
        mcfg.n_expert_used = cfg_.n_expert_used;
        mcfg.n_pieces = 2;
        mcfg.cache_mb = cfg.moe_cache_mb;
        mcfg.cache_slots = cfg.moe_cache_slots;
        mcfg.reserved_hot_bytes = dense_arena_.size + kv_arena_.size + conv_arena_.size;
        mcfg.dense_bytes = 0;

        uint32_t alloc_slots = 0;
        if (auto r = moe_cache_.init(gov_, mcfg, std::move(specs), moe_cache_arena_, alloc_slots); !r) return r.error();
        if (moe_cache_.enabled()) {
            load_stats_.moe_cache_slots = alloc_slots;
            load_stats_.moe_cache_bytes = moe_cache_arena_.size;
            load_stats_.hot_bytes += moe_cache_arena_.size;
            load_stats_.used_ioring = io_.capabilities().ioring_available;
            load_stats_.active_mem_mode = "MOE_STRATA_CACHE";
        }
    }
    if (!moe_cache_.enabled()) {
        all_exps_pinned_ = false;
        load_stats_.active_mem_mode = "MAPPED_EXPERTS";
    }

    logits_buf_.resize(cfg_.vocab_unpadded);
    last_h_.resize(cfg_.n_embd);
    if (cfg.gpu_mode == vk::GpuMode::Vk || cfg.gpu_mode == vk::GpuMode::Cuda) {
        gpu_init_attempted_ = true;
        (void)vk::init_gpu_backend(gpu_, cfg.gpu_mode, jit_, pool_, &load_stats_.gpu_info);
    } else if (cfg.gpu_mode == vk::GpuMode::Off) {
        gpu_init_attempted_ = true;
        load_stats_.gpu_info = "off";
    } else {
        gpu_init_attempted_ = false;
        load_stats_.gpu_info = "auto (deferred until pp>=32)";
    }
    loaded_ = true;
    reset_kv();
    load_stats_.load_ms = qpc_now_ms(qpf_) - t_load0;
    return {};
}

Result<void> Inkling2Model::lookup_embeddings(const int32_t* tokens, size_t M, float* out) {
    const size_t E = cfg_.n_embd;
    const auto tr = ggml_type_traits(token_embd_.type);
    const size_t n_kb = E / tr.block_elems;
    const size_t row_bytes = n_kb * tr.block_bytes;
    const float* norm_w = reinterpret_cast<const float*>(token_embd_norm_.ptr);

    for (size_t t = 0; t < M; ++t) {
        const uint32_t tid = (tokens[t] >= 0 && static_cast<uint32_t>(tokens[t]) < token_embd_.rows)
            ? static_cast<uint32_t>(tokens[t]) : 0u;
        const uint8_t* rp = token_embd_.ptr + static_cast<uint64_t>(tid) * row_bytes;
        float* dst = out + t * E;
        if (token_embd_.type == GGMLType::Q8_0) dequantize_row_q8_0_ref(reinterpret_cast<const BlockQ8_0*>(rp), dst, E);
        else if (token_embd_.type == GGMLType::F32) std::memcpy(dst, rp, E * sizeof(float));
        else if (token_embd_.type == GGMLType::BF16) {
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(rp);
            for (size_t c = 0; c < E; ++c) dst[c] = bf16_to_fp32(bp[c]);
        } else if (token_embd_.type == GGMLType::F16) {
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(rp);
            for (size_t c = 0; c < E; ++c) dst[c] = fp16_to_fp32(hp[c]);
        } else {
            dequantize_row_kq_ref(rp, dst, E, token_embd_.type);
        }
        rmsnorm_f32_avx2(dst, norm_w, dst, E, cfg_.rms_eps);
    }
    return {};
}

namespace {

template <typename T, typename Load8Fn, typename ScalarFn>
void eval_fp_panel_range(const T* wp, uint16_t pack_type, const float* x, float* out,
                         size_t M, size_t cols, size_t rows, size_t pb, size_t pe,
                         Load8Fn&& load8, ScalarFn&& to_f32) {
    if (pack_type == P_ROWPANEL8) {
        const size_t full = rows / 8;
        const size_t tail = rows % 8;
        for (size_t p = pb; p < pe; ++p) {
            if (p < full) {
                const T* pp = wp + p * cols * 8;
                if (M == 1) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 1 < cols; k += 2) {
                        a0 = _mm256_fmadd_ps(load8(pp + k * 8), _mm256_set1_ps(x[k]), a0);
                        a1 = _mm256_fmadd_ps(load8(pp + (k + 1) * 8), _mm256_set1_ps(x[k + 1]), a1);
                    }
                    for (; k < cols; ++k) a0 = _mm256_fmadd_ps(load8(pp + k * 8), _mm256_set1_ps(x[k]), a0);
                    _mm256_storeu_ps(out + p * 8, _mm256_add_ps(a0, a1));
                } else {
                    for (size_t t = 0; t + 1 < M; t += 2) {
                        const float* x0 = x + t * cols;
                        const float* x1 = x + (t + 1) * cols;
                        __m256 e0 = _mm256_setzero_ps(), o0 = _mm256_setzero_ps();
                        __m256 e1 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                        size_t k = 0;
                        for (; k + 1 < cols; k += 2) {
                            const __m256 w0 = load8(pp + k * 8);
                            const __m256 w1 = load8(pp + (k + 1) * 8);
                            e0 = _mm256_fmadd_ps(w0, _mm256_set1_ps(x0[k]),     e0);
                            e1 = _mm256_fmadd_ps(w0, _mm256_set1_ps(x1[k]),     e1);
                            o0 = _mm256_fmadd_ps(w1, _mm256_set1_ps(x0[k + 1]), o0);
                            o1 = _mm256_fmadd_ps(w1, _mm256_set1_ps(x1[k + 1]), o1);
                        }
                        for (; k < cols; ++k) {
                            const __m256 w0 = load8(pp + k * 8);
                            e0 = _mm256_fmadd_ps(w0, _mm256_set1_ps(x0[k]), e0);
                            e1 = _mm256_fmadd_ps(w0, _mm256_set1_ps(x1[k]), e1);
                        }
                        _mm256_storeu_ps(out + t * rows + p * 8,       _mm256_add_ps(e0, o0));
                        _mm256_storeu_ps(out + (t + 1) * rows + p * 8, _mm256_add_ps(e1, o1));
                    }
                    if (M & 1u) {
                        const float* xt = x + (M - 1) * cols;
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        size_t k = 0;
                        for (; k + 1 < cols; k += 2) {
                            a0 = _mm256_fmadd_ps(load8(pp + k * 8), _mm256_set1_ps(xt[k]), a0);
                            a1 = _mm256_fmadd_ps(load8(pp + (k + 1) * 8), _mm256_set1_ps(xt[k + 1]), a1);
                        }
                        for (; k < cols; ++k) a0 = _mm256_fmadd_ps(load8(pp + k * 8), _mm256_set1_ps(xt[k]), a0);
                        _mm256_storeu_ps(out + (M - 1) * rows + p * 8, _mm256_add_ps(a0, a1));
                    }
                }
            } else if (tail > 0) {
                const T* pp = wp + full * cols * 8;
                for (size_t t = 0; t < M; ++t) {
                    const float* xt = x + t * cols;
                    for (size_t l = 0; l < tail; ++l) {
                        float s = 0.0f;
                        for (size_t k = 0; k < cols; ++k) s = std::fmaf(to_f32(pp[k * tail + l]), xt[k], s);
                        out[t * rows + full * 8 + l] = s;
                    }
                }
            }
        }
    } else {
        const size_t rb = pb * 8;
        const size_t re = (std::min)(rows, pe * 8);
        for (size_t t = 0; t < M; ++t) {
            const float* xt = x + t * cols;
            float* ot = out + t * rows;
            for (size_t r = rb; r < re; ++r) {
                const T* row = wp + r * cols;
                __m256 acc = _mm256_setzero_ps();
                size_t k = 0;
                for (; k + 8 <= cols; k += 8) acc = _mm256_fmadd_ps(load8(row + k), _mm256_loadu_ps(xt + k), acc);
                float s = hsum256(acc);
                for (; k < cols; ++k) s = std::fmaf(to_f32(row[k]), xt[k], s);
                ot[r] = s;
            }
        }
    }
}

inline __m256 load_f32_8(const float* p) { return _mm256_loadu_ps(p); }
inline float id_f32(float v) { return v; }

} // namespace

void Inkling2Model::matmul_fp_weight(const InkTensorRef& w, const float* x, float* out, size_t M) {
    const size_t cols = static_cast<size_t>(w.cols);
    const size_t rows = static_cast<size_t>(w.rows);
    const size_t total_p = (rows + 7) / 8;
    const bool use_pool = (pool_.num_threads() > 1) && (total_p >= 8) && (M * rows * cols >= 196608);

    if (w.type == GGMLType::F32) {
        const float* wp = reinterpret_cast<const float*>(w.ptr);
        auto run = [&](uint64_t pb, uint64_t pe, uint32_t) {
            eval_fp_panel_range(wp, w.pack_type, x, out, M, cols, rows,
                                static_cast<size_t>(pb), static_cast<size_t>(pe), load_f32_8, id_f32);
        };
        if (use_pool) pool_.parallel_for_range(total_p, 1, run);
        else run(0, total_p, 0);
        return;
    }

    if (w.type == GGMLType::BF16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(w.ptr);
        auto run = [&](uint64_t pb, uint64_t pe, uint32_t) {
            eval_fp_panel_range(wp, w.pack_type, x, out, M, cols, rows,
                                static_cast<size_t>(pb), static_cast<size_t>(pe), load_bf16_8, bf16_to_fp32);
        };
        if (use_pool) pool_.parallel_for_range(total_p, 1, run);
        else run(0, total_p, 0);
    }
}

void Inkling2Model::matmul_quant_weight(const InkTensorRef& w, const Q8ActBatch& act, float* out) {
    const size_t cols = static_cast<size_t>(w.cols);
    const size_t rows = static_cast<size_t>(w.rows);
    if (w.type == GGMLType::Q8_0) {
        vk::matmul_q8_0_dispatch((w.pack_type == P_ROWPANEL8) ? gpu_.get() : nullptr,
                                 jit_, pool_, w.ptr, act, out, cols, rows, true);
    } else if (w.type == GGMLType::NVFP4) {
        matmul_nvfp4_packed(pool_, jit_, w.ptr, act, out, cols, rows, w.pack_type == P_ROWPANEL8_NVRL);
    } else if (is_kquant(w.type)) {
        matmul_kq_packed(pool_, jit_, w.ptr, act, out, cols, rows, w.type);
    }
}

void Inkling2Model::convolve_apply(const float* in, const std::vector<float>& w_static, const float* dyn,
                                   size_t M, size_t C, size_t n_heads_dyn, float* hist, float* out) {
    const size_t L = cfg_.n_shortconv; // 4
    const size_t H = L - 1;            // 3
    const float scale = 1.0f / std::sqrt(static_cast<float>((dyn ? 2 : 1) * L + 1));
    const __m256 vscale = _mm256_set1_ps(scale);
    const size_t head_c = dyn ? (C / n_heads_dyn) : 0;

    auto get_tap = [&](size_t t, size_t lag) -> const float* {
        if (t >= lag) return in + (t - lag) * C;
        const size_t h_idx = H - (lag - t);
        return hist + h_idx * C;
    };

    const float* s_static[8]{};
    const float* w_rows[8]{};
    for (size_t j = 0; j < L && j < 8; ++j) w_rows[j] = w_static.data() + j * C;

    for (size_t t = 0; t < M; ++t) {
        const float* x_cur = in + t * C;
        float* y = out + t * C;
        const float* dt_t = dyn ? (dyn + t * L * n_heads_dyn) : nullptr;
        for (size_t j = 0; j < L; ++j) s_static[j] = get_tap(t, H - j);

        if (L == 4 && !dt_t) {
            const float *s0 = s_static[0], *s1 = s_static[1], *s2 = s_static[2], *s3 = s_static[3];
            const float *w0 = w_rows[0],   *w1 = w_rows[1],   *w2 = w_rows[2],   *w3 = w_rows[3];
            size_t c = 0;
            for (; c + 8 <= C; c += 8) {
                __m256 sum = _mm256_mul_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(w0 + c));
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + c), _mm256_loadu_ps(w1 + c), sum);
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + c), _mm256_loadu_ps(w2 + c), sum);
                sum = _mm256_fmadd_ps(_mm256_loadu_ps(s3 + c), _mm256_loadu_ps(w3 + c), sum);
                _mm256_storeu_ps(y + c, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(x_cur + c), sum), vscale));
            }
            for (; c < C; ++c) {
                float sum = s0[c] * w0[c] + s1[c] * w1[c] + s2[c] * w2[c] + s3[c] * w3[c];
                y[c] = (x_cur[c] + sum) * scale;
            }
        } else if (L == 4 && dt_t) {
            const float *s0 = s_static[0], *s1 = s_static[1], *s2 = s_static[2], *s3 = s_static[3];
            const float *w0 = w_rows[0],   *w1 = w_rows[1],   *w2 = w_rows[2],   *w3 = w_rows[3];
            for (size_t h = 0; h < n_heads_dyn; ++h) {
                const float* dt_h = dt_t + h * 4;
                const __m256 d0 = _mm256_set1_ps(dt_h[0]), d1 = _mm256_set1_ps(dt_h[1]);
                const __m256 d2 = _mm256_set1_ps(dt_h[2]), d3 = _mm256_set1_ps(dt_h[3]);
                const size_t c0 = h * head_c;
                const size_t c1 = c0 + head_c;
                size_t c = c0;
                for (; c + 8 <= c1; c += 8) {
                    const __m256 x0 = _mm256_loadu_ps(s0 + c), x1 = _mm256_loadu_ps(s1 + c);
                    const __m256 x2 = _mm256_loadu_ps(s2 + c), x3 = _mm256_loadu_ps(s3 + c);
                    __m256 sum = _mm256_mul_ps(x0, _mm256_loadu_ps(w0 + c));
                    sum = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w1 + c), sum);
                    sum = _mm256_fmadd_ps(x2, _mm256_loadu_ps(w2 + c), sum);
                    sum = _mm256_fmadd_ps(x3, _mm256_loadu_ps(w3 + c), sum);
                    sum = _mm256_fmadd_ps(x3, d0, sum); // lag 0 -> s_static[3]
                    sum = _mm256_fmadd_ps(x2, d1, sum);
                    sum = _mm256_fmadd_ps(x1, d2, sum);
                    sum = _mm256_fmadd_ps(x0, d3, sum);
                    _mm256_storeu_ps(y + c, _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(x_cur + c), sum), vscale));
                }
                for (; c < c1; ++c) {
                    float sum = s0[c] * w0[c] + s1[c] * w1[c] + s2[c] * w2[c] + s3[c] * w3[c];
                    sum += s3[c] * dt_h[0] + s2[c] * dt_h[1] + s1[c] * dt_h[2] + s0[c] * dt_h[3];
                    y[c] = (x_cur[c] + sum) * scale;
                }
            }
        } else {
            for (size_t c = 0; c < C; ++c) {
                float sum = 0.0f;
                for (size_t j = 0; j < L; ++j) sum += get_tap(t, H - j)[c] * w_rows[j][c];
                if (dt_t) {
                    const size_t h = c / head_c;
                    for (size_t lag = 0; lag < L; ++lag) sum += get_tap(t, lag)[c] * dt_t[h * L + lag];
                }
                y[c] = (x_cur[c] + sum) * scale;
            }
        }
    }

    if (M >= H) {
        std::memcpy(hist, in + (M - H) * C, H * C * sizeof(float));
    } else {
        const size_t keep = H - M;
        std::memmove(hist, hist + M * C, keep * C * sizeof(float));
        std::memcpy(hist + keep * C, in, M * C * sizeof(float));
    }
}

void Inkling2Model::mix_blocks(const std::vector<std::vector<float>>& block_norms, const float* cur, size_t M,
                               const float* cur_norm_in, const float* query_w, size_t n_q, float* out) {
    const size_t E = cfg_.n_embd;
    const size_t n_b = block_norms.size();
    const size_t n_s = n_b + 1;
    const float scale = 1.0f / std::sqrt(static_cast<float>(E));

    const float* cur_n = cur_norm_in;
    if (!cur_n) {
        cur_norm_buf_.resize(M * E);
        for (size_t t = 0; t < M; ++t) rmsnorm_unweighted_f32(cur + t * E, cur_norm_buf_.data() + t * E, E, 1e-6f);
        cur_n = cur_norm_buf_.data();
    }

    float scores[32]{};
    for (size_t t = 0; t < M; ++t) {
        const float* s_ptrs[32]{};
        for (size_t b = 0; b < n_b; ++b) s_ptrs[b] = block_norms[b].data() + t * E;
        s_ptrs[n_b] = cur_n + t * E;

        for (size_t q = 0; q < n_q; ++q) {
            const float* qv = query_w + q * E;
            float max_sc = -1e30f;
            for (size_t s = 0; s < n_s; ++s) {
                const float sc = dot_f32_avx2(s_ptrs[s], qv, E) * scale;
                scores[s] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (size_t s = 0; s < n_s; ++s) {
                scores[s] = std::exp(scores[s] - max_sc);
                sum_e += scores[s];
            }
            const float inv = 1.0f / sum_e;
            float* dst = out + (t * n_q + q) * E;
            std::memset(dst, 0, E * sizeof(float));
            for (size_t s = 0; s < n_s; ++s) {
                vec_fmadd_scalar(dst, s_ptrs[s], scores[s] * inv, E);
            }
        }
    }
}

void Inkling2Model::apply_control(float* cur, const float* msg, size_t M, const LoopWeights& lw, int ctrl) {
    const size_t E = cfg_.n_embd;
    const size_t R = cfg_.loop_gate_rank;
    ctrl_gate_buf_.resize(M * 2 * E);
    ctrl_h_buf_.resize(M * R);
    ctrl_gain_buf_.resize(M * E);
    ctrl_forget_buf_.resize(M * E);

    for (size_t t = 0; t < M; ++t) {
        rmsnorm_unweighted_f32(cur + t * E, ctrl_gate_buf_.data() + t * 2 * E,     E, 1e-6f);
        rmsnorm_unweighted_f32(msg + t * E, ctrl_gate_buf_.data() + t * 2 * E + E, E, 1e-6f);
    }
    matmul_fp_weight(lw.ctrl_down[ctrl], ctrl_gate_buf_.data(), ctrl_h_buf_.data(), M);

    const InkTensorRef& wg = lw.ctrl_gain[ctrl];
    const InkTensorRef& wf = lw.ctrl_forget[ctrl];
    if (wg.type == wf.type && wg.pack_type == wf.pack_type &&
        (wg.type == GGMLType::F32 || wg.type == GGMLType::BF16)) {
        const size_t total_p = (E + 7) / 8;
        auto run_gf = [&](uint64_t pb, uint64_t pe, uint32_t) {
            const size_t p0 = static_cast<size_t>(pb), p1 = static_cast<size_t>(pe);
            if (wg.type == GGMLType::F32) {
                eval_fp_panel_range(reinterpret_cast<const float*>(wg.ptr), wg.pack_type,
                                    ctrl_h_buf_.data(), ctrl_gain_buf_.data(), M, R, E, p0, p1, load_f32_8, id_f32);
                eval_fp_panel_range(reinterpret_cast<const float*>(wf.ptr), wf.pack_type,
                                    ctrl_h_buf_.data(), ctrl_forget_buf_.data(), M, R, E, p0, p1, load_f32_8, id_f32);
            } else {
                eval_fp_panel_range(reinterpret_cast<const uint16_t*>(wg.ptr), wg.pack_type,
                                    ctrl_h_buf_.data(), ctrl_gain_buf_.data(), M, R, E, p0, p1, load_bf16_8, bf16_to_fp32);
                eval_fp_panel_range(reinterpret_cast<const uint16_t*>(wf.ptr), wf.pack_type,
                                    ctrl_h_buf_.data(), ctrl_forget_buf_.data(), M, R, E, p0, p1, load_bf16_8, bf16_to_fp32);
            }
            const size_t c0 = p0 * 8;
            const size_t c1 = (std::min)(E, p1 * 8);
            const size_t len = c1 - c0;
            for (size_t t = 0; t < M; ++t) {
                float* gp = ctrl_gain_buf_.data() + t * E + c0;
                float* fp = ctrl_forget_buf_.data() + t * E + c0;
                const float* mp = msg + t * E + c0;
                float* cp = cur + t * E + c0;
                vec_tanh_f32_avx2(gp, len, 1.0f, 1.0f);
                vec_tanh_f32_avx2(fp, len, 1.0f, 1.0f);
                size_t i = 0;
                for (; i + 8 <= len; i += 8) {
                    const __m256 cv = _mm256_loadu_ps(cp + i);
                    const __m256 gv = _mm256_loadu_ps(gp + i);
                    const __m256 fv = _mm256_loadu_ps(fp + i);
                    const __m256 mv = _mm256_loadu_ps(mp + i);
                    const __m256 sub = _mm256_fnmadd_ps(fv, cv, cv);
                    _mm256_storeu_ps(cp + i, _mm256_fmadd_ps(gv, mv, sub));
                }
                for (; i < len; ++i) cp[i] = (cp[i] - fp[i] * cp[i]) + gp[i] * mp[i];
            }
        };
        if (pool_.num_threads() > 1 && total_p >= 4 && M * E * R >= 32768) {
            pool_.parallel_for_range(total_p, 1, run_gf);
        } else {
            run_gf(0, total_p, 0);
        }
    } else {
        matmul_fp_weight(wg, ctrl_h_buf_.data(), ctrl_gain_buf_.data(), M);
        matmul_fp_weight(wf, ctrl_h_buf_.data(), ctrl_forget_buf_.data(), M);
        vec_tanh_f32_avx2(ctrl_gain_buf_.data(), M * E, 1.0f, 1.0f);
        vec_tanh_f32_avx2(ctrl_forget_buf_.data(), M * E, 1.0f, 1.0f);
        for (size_t i = 0; i < M * E; ++i) cur[i] = (cur[i] - ctrl_forget_buf_[i] * cur[i]) + ctrl_gain_buf_[i] * msg[i];
    }
}

void Inkling2Model::clip_heads(float* x, const float* opt_scale, size_t M, size_t n_heads, size_t dim, float thresh) {
    for (size_t t = 0; t < M; ++t) {
        for (size_t h = 0; h < n_heads; ++h) {
            float* v = x + (t * n_heads + h) * dim;
            if (opt_scale) {
                const float* sc = opt_scale + h * dim;
                size_t i = 0;
                for (; i + 8 <= dim; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), _mm256_loadu_ps(sc + i)));
                for (; i < dim; ++i) v[i] *= sc[i];
            }
            const float norm = std::sqrt(dot_f32_avx2(v, v, dim)) + 1e-6f;
            const float factor = (std::min)(1.0f, thresh / norm);
            if (factor < 1.0f) {
                const __m256 vf = _mm256_set1_ps(factor);
                size_t i = 0;
                for (; i + 8 <= dim; i += 8) _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), vf));
                for (; i < dim; ++i) v[i] *= factor;
            }
        }
    }
}

Result<void> Inkling2Model::run_moe_ffn(uint32_t phys_il, size_t M, const float* norm_in) {
    const auto& L = phys_layers_[phys_il];
    const size_t E = cfg_.n_embd;
    const size_t NE = cfg_.n_expert;
    const size_t K = cfg_.n_expert_used;
    const size_t F = cfg_.n_ff_exp;
    const bool prof = run_cfg_.enable_timing;

    moe_logits_.resize(M * NE);
    matmul_fp_weight(L.ffn_gate_inp, norm_in, moe_logits_.data(), M);

    const float* bias = L.exp_probs_b.packed_bytes > 0 ? reinterpret_cast<const float*>(L.exp_probs_b.ptr) : nullptr;
    moe_sel_.resize(M * K);
    moe_w_.resize(M * K);
    std::vector<uint8_t> used(NE, 0);
    std::vector<std::pair<float, int32_t>> pr(NE);
    std::vector<float> sig_probs(NE);

    for (size_t t = 0; t < M; ++t) {
        const float* row = moe_logits_.data() + t * NE;
        for (size_t e = 0; e < NE; ++e) {
            const float sp = 1.0f / (1.0f + std::exp(-row[e]));
            sig_probs[e] = sp;
            pr[e] = {bias ? (sp + bias[e]) : sp, static_cast<int32_t>(e)};
        }
        std::partial_sort(pr.begin(), pr.begin() + static_cast<ptrdiff_t>(K), pr.end(),
                          [](const auto& a, const auto& b) {
                              return a.first > b.first || (a.first == b.first && a.second < b.second);
                          });
        float wsum = 0.0f;
        for (size_t k = 0; k < K; ++k) wsum += sig_probs[static_cast<size_t>(pr[k].second)];
        const float norm_s = cfg_.expert_weights_scale / (wsum + 1e-20f);
        for (size_t k = 0; k < K; ++k) {
            const int32_t ei = pr[k].second;
            moe_sel_[t * K + k] = ei;
            moe_w_[t * K + k] = sig_probs[static_cast<size_t>(ei)] * norm_s;
            used[static_cast<size_t>(ei)] = 1;
        }
    }

    if (moe_cache_.has_spec_pending()) {
        const double tio0 = prof ? qpc_now_ms(qpf_) : 0.0;
        if (auto r = moe_cache_.finish_spec(io_, phys_il, &used, timing_.moe_spec_hits); !r) return r.error();
        if (prof) timing_.moe_io_ms += qpc_now_ms(qpf_) - tio0;
    }

    struct Grp { size_t e, off, m; };
    std::vector<Grp> grps;
    grps.reserve(M * K);
    moe_tok_.clear();
    std::vector<float> wts;
    wts.reserve(M * K);
    for (size_t e = 0; e < NE; ++e) {
        if (!used[e]) continue;
        const size_t off = moe_tok_.size();
        for (size_t t = 0; t < M; ++t) {
            for (size_t k = 0; k < K; ++k) {
                if (static_cast<size_t>(moe_sel_[t * K + k]) == e) {
                    moe_tok_.push_back(static_cast<int32_t>(t));
                    wts.push_back(moe_w_[t * K + k]);
                }
            }
        }
        grps.push_back({e, off, moe_tok_.size() - off});
    }

    const size_t n_grps = grps.size();
    const size_t R = moe_tok_.size();
    moe_gu_.resize(R * 2 * F);
    moe_h_.resize(R * F);
    moe_y_.resize(R * E);

    const bool gu_is_nvfp4 = (L.ffn_gate_up_exps.type == GGMLType::NVFP4);
    const bool gu_is_kq    = is_kquant(L.ffn_gate_up_exps.type);
    const bool dn_is_nvfp4 = (L.ffn_down_exps.type == GGMLType::NVFP4);
    const bool dn_is_kq    = is_kquant(L.ffn_down_exps.type);
    const float* gu_scales = L.ffn_gate_up_scale.packed_bytes > 0 ? reinterpret_cast<const float*>(L.ffn_gate_up_scale.ptr) : nullptr;
    const float* dn_scales = L.ffn_down_scale.packed_bytes > 0 ? reinterpret_cast<const float*>(L.ffn_down_scale.ptr) : nullptr;

    // Prepare input activation batches for gate_up without per-group threadpool barriers
    std::vector<const Q8ActBatch*> grp_in_acts(n_grps, nullptr);
    if (M == 1) {
        prepare_q8_activations(norm_in, 1, E, moe_act_, nullptr);
        if (gu_is_kq) prepare_q8k_activations(norm_in, 1, E, moe_act_, nullptr);
        for (size_t gi = 0; gi < n_grps; ++gi) grp_in_acts[gi] = &moe_act_;
    } else {
        if (moe_in_acts_.size() < n_grps) moe_in_acts_.resize(n_grps);
        moe_x_.resize(R * E);
        for (size_t gi = 0; gi < n_grps; ++gi) grp_in_acts[gi] = &moe_in_acts_[gi];
        auto prep_grp = [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t gi = b; gi < e; ++gi) {
                const Grp& g = grps[gi];
                float* xp = moe_x_.data() + g.off * E;
                for (size_t j = 0; j < g.m; ++j) {
                    std::memcpy(xp + j * E, norm_in + moe_tok_[g.off + j] * E, E * sizeof(float));
                }
                prepare_q8_activations(xp, g.m, E, moe_in_acts_[gi], nullptr);
                if (gu_is_kq) prepare_q8k_activations(xp, g.m, E, moe_in_acts_[gi], nullptr);
            }
        };
        if (pool_.num_threads() > 1 && n_grps >= 4 && R * E >= 32768) pool_.parallel_for_range(n_grps, 1, prep_grp);
        else prep_grp(0, n_grps, 0);
    }
    if (moe_down_acts_.size() < n_grps) moe_down_acts_.resize(n_grps);

    auto compute_subset = [&](const size_t* sub_idx, size_t n_sub, const uint8_t* const* exp_ptrs) {
        if (n_sub == 0) return;
        const double tc0 = prof ? qpc_now_ms(qpf_) : 0.0;
        auto ep = [&](size_t gi, int p) { return exp_ptrs[gi * 3 + p]; };

        // 1. gate_up projection (batched multi-target when NVFP4 or KQ!)
        if (gu_is_nvfp4) {
            const bool gu_nvrl = (L.ffn_gate_up_exps.pack_type == P_ROWPANEL8_NVRL);
            std::vector<Nvfp4Target> tg(n_sub);
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                tg[k] = {ep(gi, 0), grp_in_acts[gi], moe_gu_.data() + g.off * 2 * F, E, 2 * F, gu_nvrl};
            }
            matmul_nvfp4_multi(pool_, jit_, tg.data(), n_sub);
        } else if (gu_is_kq) {
            std::vector<KqTarget> tg(n_sub);
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                tg[k] = {ep(gi, 0), grp_in_acts[gi], moe_gu_.data() + g.off * 2 * F, E, 2 * F, L.ffn_gate_up_exps.type};
            }
            matmul_kq_multi(pool_, jit_, tg.data(), n_sub);
        } else {
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                matmul_q8_0_packed(jit_, pool_, ep(gi, 0), *grp_in_acts[gi], moe_gu_.data() + g.off * 2 * F, E, 2 * F);
            }
        }

        // 2. Apply ffn_gate_up_exps.scale + SiTU + quantize down activations (parallel across groups when large!)
        size_t sub_rows = 0;
        for (size_t k = 0; k < n_sub; ++k) sub_rows += grps[sub_idx[k]].m;
        auto situ_prep = [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t k = b; k < e; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                const float gs = gu_scales ? gu_scales[g.e] : 1.0f;
                for (size_t j = 0; j < g.m; ++j) {
                    float* gu_tok = moe_gu_.data() + (g.off + j) * 2 * F;
                    if (gs != 1.0f) {
                        const __m256 vgs = _mm256_set1_ps(gs);
                        size_t c = 0;
                        for (; c + 8 <= 2 * F; c += 8) _mm256_storeu_ps(gu_tok + c, _mm256_mul_ps(_mm256_loadu_ps(gu_tok + c), vgs));
                        for (; c < 2 * F; ++c) gu_tok[c] *= gs;
                    }
                    vec_situ_f32_avx2(gu_tok, gu_tok + F, moe_h_.data() + (g.off + j) * F, F, cfg_.situ_beta, cfg_.situ_linear_beta);
                }
                if (dn_is_kq) prepare_q8k_activations(moe_h_.data() + g.off * F, g.m, F, moe_down_acts_[gi], nullptr);
                else prepare_q8_activations(moe_h_.data() + g.off * F, g.m, F, moe_down_acts_[gi], nullptr);
            }
        };
        if (pool_.num_threads() > 1 && n_sub >= 4 && (sub_rows * F >= 8192)) pool_.parallel_for_range(n_sub, 1, situ_prep);
        else situ_prep(0, n_sub, 0);

        // 3. down projection
        if (dn_is_nvfp4) {
            const bool dn_nvrl = (L.ffn_down_exps.pack_type == P_ROWPANEL8_NVRL);
            std::vector<Nvfp4Target> tg(n_sub);
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                tg[k] = {ep(gi, 1), &moe_down_acts_[gi], moe_y_.data() + g.off * E, F, E, dn_nvrl};
            }
            matmul_nvfp4_multi(pool_, jit_, tg.data(), n_sub);
        } else if (dn_is_kq) {
            std::vector<KqTarget> tg(n_sub);
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                tg[k] = {ep(gi, 1), &moe_down_acts_[gi], moe_y_.data() + g.off * E, F, E, L.ffn_down_exps.type};
            }
            matmul_kq_multi(pool_, jit_, tg.data(), n_sub);
        } else {
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                matmul_q8_0_packed(jit_, pool_, ep(gi, 1), moe_down_acts_[gi], moe_y_.data() + g.off * E, F, E);
            }
        }
        if (prof) timing_.moe_compute_ms += qpc_now_ms(qpf_) - tc0;
    };

    if (!moe_cache_.enabled()) {
        std::vector<size_t> all_idx(n_grps);
        std::vector<const uint8_t*> ptrs(n_grps * 3, nullptr);
        for (size_t gi = 0; gi < n_grps; ++gi) {
            const size_t e = grps[gi].e;
            ptrs[gi * 3 + 0] = L.ffn_gate_up_exps.ptr + e * L.ffn_gate_up_exps.expert_stride;
            ptrs[gi * 3 + 1] = L.ffn_down_exps.ptr    + e * L.ffn_down_exps.expert_stride;
            all_idx[gi] = gi;
        }
        compute_subset(all_idx.data(), all_idx.size(), ptrs.data());
    } else {
        struct CbCtx { decltype(compute_subset)* cmp; };
        CbCtx cctx{&compute_subset};
        MoERunCallbacks cb{
            [](void* ctx, const size_t* gi, size_t n, const uint8_t* const* ptrs) {
                (*static_cast<CbCtx*>(ctx)->cmp)(gi, n, ptrs);
            },
            nullptr,
            &cctx
        };
        std::vector<uint32_t> grp_experts(n_grps);
        for (size_t gi = 0; gi < n_grps; ++gi) grp_experts[gi] = static_cast<uint32_t>(grps[gi].e);
        if (auto r = moe_cache_.dispatch_layer(io_, moe_fd_, phys_il, M, grp_experts.data(), n_grps, cb,
                                               prof, qpf_, timing_.moe_hits, timing_.moe_misses, timing_.moe_io_ms); !r) {
            return r.error();
        }
    }

    // Aggregate weighted routed expert outputs into residual_ (multiplying optional down_scale[e])
    std::memset(residual_.data(), 0, M * E * sizeof(float));
    for (size_t gi = 0; gi < n_grps; ++gi) {
        const Grp& g = grps[gi];
        const float ds = dn_scales ? dn_scales[g.e] : 1.0f;
        for (size_t j = 0; j < g.m; ++j) {
            const size_t slot = g.off + j;
            vec_fmadd_scalar(residual_.data() + moe_tok_[slot] * E, moe_y_.data() + slot * E, wts[slot] * ds, E);
        }
    }
    return {};
}

void Inkling2Model::moe_spec_prefetch_next(uint32_t next_phys_il) {
    if (!moe_cache_.enabled() || !run_cfg_.moe_spec_prefetch || next_phys_il >= cfg_.n_phys) return;
    if (moe_cache_.has_spec_pending()) return;
    const auto& L = phys_layers_[next_phys_il];
    const size_t E = cfg_.n_embd;
    const size_t NE = cfg_.n_expert;
    const size_t K = cfg_.n_expert_used;
    moe_spec_norm_.resize(E);
    rmsnorm_f32_avx2(cur_.data(), reinterpret_cast<const float*>(L.ffn_norm.ptr),
                     moe_spec_norm_.data(), E, cfg_.rms_eps);
    moe_logits_.resize(NE);
    matmul_fp_weight(L.ffn_gate_inp, moe_spec_norm_.data(), moe_logits_.data(), 1);
    const float* bias = L.exp_probs_b.packed_bytes > 0 ? reinterpret_cast<const float*>(L.exp_probs_b.ptr) : nullptr;
    std::vector<std::pair<float, int32_t>> pr(NE);
    for (size_t e = 0; e < NE; ++e) {
        const float sp = 1.0f / (1.0f + std::exp(-moe_logits_[e]));
        pr[e] = {bias ? (sp + bias[e]) : sp, static_cast<int32_t>(e)};
    }
    const size_t topk = (std::min)(K, NE);
    std::partial_sort(pr.begin(), pr.begin() + static_cast<ptrdiff_t>(topk), pr.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    std::vector<uint32_t> top_e(topk);
    for (size_t k = 0; k < topk; ++k) top_e[k] = static_cast<uint32_t>(pr[k].second);
    moe_cache_.issue_spec(io_, moe_fd_, next_phys_il, top_e.data(), topk, timing_.moe_spec_issued);
}

Result<void> Inkling2Model::run_virtual_layer(uint32_t il, uint32_t ip, uint32_t phys_il, size_t M, uint32_t pos0,
                                              std::vector<std::vector<float>>& block_norms,
                                              const float* messages, const LoopWeights* lw) {
    const auto& L = phys_layers_[phys_il];
    const size_t E = cfg_.n_embd;
    const size_t H = cfg_.n_head;
    const size_t H_kv = cfg_.n_head_kv;
    const size_t D = cfg_.head_dim;
    const size_t gqa = H / H_kv;
    const size_t kv_dim = H_kv * D;
    const size_t n_rel = cfg_.n_relative;
    const bool is_swa = L.is_swa;
    const bool prof = run_cfg_.enable_timing;

    const double ta0 = prof ? qpc_now_ms(qpf_) : 0.0;

    // Save inpSA and cache its normalized vector once (reused both here & if pushed onto blocks!)
    inp_sa_.resize(M * E);
    std::memcpy(inp_sa_.data(), cur_.data(), M * E * sizeof(float));
    cur_norm_buf_.resize(M * E);
    for (size_t t = 0; t < M; ++t) rmsnorm_unweighted_f32(inp_sa_.data() + t * E, cur_norm_buf_.data() + t * E, E, 1e-6f);

    if (phys_il > 0) {
        const size_t n_q = is_swa ? 1 : 3;
        mixed_buf_.resize(M * n_q * E);
        mix_blocks(block_norms, inp_sa_.data(), M, cur_norm_buf_.data(),
                   reinterpret_cast<const float*>(L.attn_res_query.ptr), n_q, mixed_buf_.data());
        for (int j = 0; j < 3; ++j) {
            in_buf_[j].resize(M * E);
            const size_t src_q = is_swa ? 0 : static_cast<size_t>(j);
            for (size_t t = 0; t < M; ++t) {
                std::memcpy(in_buf_[j].data() + t * E, mixed_buf_.data() + (t * n_q + src_q) * E, E * sizeof(float));
            }
        }
    } else {
        for (int j = 0; j < 3; ++j) {
            in_buf_[j].resize(M * E);
            std::memcpy(in_buf_[j].data(), inp_sa_.data(), M * E * sizeof(float));
        }
    }

    if (messages) {
        for (int j = 0; j < 3; ++j) {
            const float* mp = nullptr;
            if (M == 1) {
                mp = messages + static_cast<size_t>(j) * E;
            } else {
                msg_slice_buf_.resize(M * E);
                for (size_t t = 0; t < M; ++t) {
                    std::memcpy(msg_slice_buf_.data() + t * E, messages + (t * 4 + static_cast<size_t>(j)) * E, E * sizeof(float));
                }
                mp = msg_slice_buf_.data();
            }
            apply_control(in_buf_[j].data(), mp, M, *lw, j);
        }
    }
    bool kv_shares_q_norm = false;
    if (is_swa && messages) {
        const float* nw = reinterpret_cast<const float*>(L.attn_norm.ptr);
        for (int j = 0; j < 3; ++j) rmsnorm_batch_f32(pool_, in_buf_[j].data(), nw, in_buf_[j].data(), M, E, cfg_.rms_eps);
    } else if (is_swa) {
        const float* nw = reinterpret_cast<const float*>(L.attn_norm.ptr);
        rmsnorm_batch_f32(pool_, in_buf_[0].data(), nw, in_buf_[0].data(), M, E, cfg_.rms_eps);
        kv_shares_q_norm = true;
    } else {
        rmsnorm_batch_f32(pool_, in_buf_[0].data(), reinterpret_cast<const float*>(L.attn_q_inp_norm.ptr), in_buf_[0].data(), M, E, cfg_.rms_eps);
        rmsnorm_batch_f32(pool_, in_buf_[1].data(), reinterpret_cast<const float*>(L.attn_k_inp_norm.ptr), in_buf_[1].data(), M, E, cfg_.rms_eps);
        rmsnorm_batch_f32(pool_, in_buf_[2].data(), reinterpret_cast<const float*>(L.attn_v_inp_norm.ptr), in_buf_[2].data(), M, E, cfg_.rms_eps);
    }

    const float* in0 = in_buf_[0].data();
    const float* in1 = kv_shares_q_norm ? in0 : in_buf_[1].data();
    const float* in2 = kv_shares_q_norm ? in0 : in_buf_[2].data();

    q_buf_.resize(M * H * D);
    k_buf_.resize(M * kv_dim);
    v_buf_.resize(M * kv_dim);
    r_buf_.resize(M * H * n_rel);
    sinks_buf_.resize(M * H);
    attn_gate_buf_.resize(M * H * D);
    attn_out_buf_.resize(M * H * D);

    ComputePool* q8_pool = (M * E >= 32768) ? &pool_ : nullptr;
    prepare_q8_activations(in0, M, E, q8_act_, q8_pool);
    if (kv_shares_q_norm) {
        const Q8MatmulTarget targets[5] = {
            {L.attn_q.ptr,    q_buf_.data(),         H * D},
            {L.attn_k.ptr,    k_buf_.data(),         kv_dim},
            {L.attn_v.ptr,    v_buf_.data(),         kv_dim},
            {L.attn_rel.ptr,  r_buf_.data(),         H * n_rel},
            {L.attn_gate.ptr, attn_gate_buf_.data(), H * D},
        };
        const bool all_p8 = L.attn_q.pack_type == P_ROWPANEL8 && L.attn_k.pack_type == P_ROWPANEL8 &&
                            L.attn_v.pack_type == P_ROWPANEL8 && L.attn_rel.pack_type == P_ROWPANEL8 &&
                            L.attn_gate.pack_type == P_ROWPANEL8;
        vk::matmul_q8_0_multi_dispatch(all_p8 ? gpu_.get() : nullptr, jit_, pool_, targets, 5, q8_act_, E);
    } else {
        const Q8MatmulTarget q_targets[3] = {
            {L.attn_q.ptr,    q_buf_.data(),         H * D},
            {L.attn_rel.ptr,  r_buf_.data(),         H * n_rel},
            {L.attn_gate.ptr, attn_gate_buf_.data(), H * D},
        };
        const bool all_p8 = L.attn_q.pack_type == P_ROWPANEL8 && L.attn_rel.pack_type == P_ROWPANEL8 &&
                            L.attn_gate.pack_type == P_ROWPANEL8;
        vk::matmul_q8_0_multi_dispatch(all_p8 ? gpu_.get() : nullptr, jit_, pool_, q_targets, 3, q8_act_, E);
        prepare_q8_activations(in1, M, E, q8_act_, q8_pool);
        matmul_quant_weight(L.attn_k, q8_act_, k_buf_.data());
        prepare_q8_activations(in2, M, E, q8_act_, q8_pool);
        matmul_quant_weight(L.attn_v, q8_act_, v_buf_.data());
    }
    matmul_fp_weight(L.attn_sink_proj, in0, sinks_buf_.data(), M);

    float* dyn_k = nullptr;
    float* dyn_v = nullptr;
    if (!is_swa) {
        const size_t dsz = M * cfg_.n_shortconv * H_kv;
        dyn_k_buf_.resize(dsz);
        dyn_v_buf_.resize(dsz);
        matmul_fp_weight(L.attn_k_conv_proj, in1, dyn_k_buf_.data(), M);
        matmul_fp_weight(L.attn_v_conv_proj, in2, dyn_v_buf_.data(), M);
        dyn_k = dyn_k_buf_.data();
        dyn_v = dyn_v_buf_.data();
    }

    float* hist_base = conv_slots_[il];
    const size_t H_hist = cfg_.n_shortconv - 1;
    kv_conv_buf_.resize(M * kv_dim);
    convolve_apply(k_buf_.data(), L.u_k_conv, dyn_k, M, kv_dim, H_kv, hist_base + 0 * H_hist, kv_conv_buf_.data());
    k_buf_.swap(kv_conv_buf_);
    convolve_apply(v_buf_.data(), L.u_v_conv, dyn_v, M, kv_dim, H_kv, hist_base + kv_dim * H_hist, kv_conv_buf_.data());
    v_buf_.swap(kv_conv_buf_);

    clip_heads(q_buf_.data(), L.u_q_clip.data(),   M, H,    D,     cfg_.qk_clip);
    clip_heads(k_buf_.data(), nullptr,             M, H_kv, D,     cfg_.qk_clip);
    clip_heads(r_buf_.data(), L.u_rel_clip.data(), M, H,    n_rel, cfg_.rel_clip);
    for (size_t th = 0; th < M * H_kv; ++th) {
        rmsnorm_unweighted_f32(v_buf_.data() + th * D, v_buf_.data() + th * D, D, cfg_.rms_eps);
    }

    if (!is_swa) {
        for (size_t t = 0; t < M; ++t) {
            const float ratio = static_cast<float>(pos0 + t + 1) / static_cast<float>(cfg_.log_scale_floor);
            const float tau = 1.0f + cfg_.log_scale_alpha * std::log((std::max)(1.0f, ratio));
            if (tau != 1.0f) {
                const __m256 vtau = _mm256_set1_ps(tau);
                float* qp = q_buf_.data() + t * H * D;
                for (size_t i = 0; i < H * D; i += 8) _mm256_storeu_ps(qp + i, _mm256_mul_ps(_mm256_loadu_ps(qp + i), vtau));
                float* rp = r_buf_.data() + t * H * n_rel;
                for (size_t i = 0; i < H * n_rel; i += 8) _mm256_storeu_ps(rp + i, _mm256_mul_ps(_mm256_loadu_ps(rp + i), vtau));
            }
        }
    }

    // Store K, V in ring/linear KV cache (for M > 1, keep untouched pre-existing KV ring until after attention!)
    auto& kv = kv_slots_[il];
    auto write_kv_f16 = [&](const float* ks, const float* vs, uint16_t* kd, uint16_t* vd, size_t n_vec) {
        for (size_t t = 0; t < n_vec; ++t) {
            for (size_t i = 0; i < kv_dim; i += 8) {
                store_f16_8(kd + t * kv_dim + i, _mm256_loadu_ps(ks + t * kv_dim + i));
                store_f16_8(vd + t * kv_dim + i, _mm256_loadu_ps(vs + t * kv_dim + i));
            }
        }
    };
    // Quantized cache: every key / value (also those of the current batch) is read back from its quantized row,
    // so prefill sees exactly what token-by-token decoding sees.
    const bool kvq = kv_type_ != KvCacheType::BF16;
    const size_t qrb = kvq ? kv_row_bytes(kv_type_, D) : 0;
    auto write_kv_q = [&](const float* ks, const float* vs, uint8_t* kd, uint8_t* vd, size_t n_vec) {
        for (size_t t = 0; t < n_vec; ++t)
            for (size_t hk = 0; hk < H_kv; ++hk) {
                kv_store_row(kv_type_, ks + t * kv_dim + hk * D, kd + t * kv_pos_bytes_ + hk * qrb, D);
                kv_store_row(kv_type_, vs + t * kv_dim + hk * D, vd + t * kv_pos_bytes_ + hk * qrb, D);
            }
    };
    if (kvq) {
        if (M == 1) {
            const size_t slot_p = pos0 % kv.cap;
            write_kv_q(k_buf_.data(), v_buf_.data(), kv.kq + slot_p * kv_pos_bytes_, kv.vq + slot_p * kv_pos_bytes_, 1);
            kv.valid_len = (std::min)(kv.cap, pos0 + 1u);
        } else {
            batch_kq_.resize(M * kv_pos_bytes_);
            batch_vq_.resize(M * kv_pos_bytes_);
            write_kv_q(k_buf_.data(), v_buf_.data(), batch_kq_.data(), batch_vq_.data(), M);
        }
    } else if (M == 1) {
        const size_t slot_p = pos0 % kv.cap;
        write_kv_f16(k_buf_.data(), v_buf_.data(), kv.k + slot_p * kv_dim, kv.v + slot_p * kv_dim, 1);
        kv.valid_len = (std::min)(kv.cap, pos0 + 1u);
    } else {
        batch_k16_.resize(M * kv_dim);
        batch_v16_.resize(M * kv_dim);
        write_kv_f16(k_buf_.data(), v_buf_.data(), batch_k16_.data(), batch_v16_.data(), M);
    }

    // Online softmax attention with learned relative-position bias and virtual zero-value sink!
    const float qk_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const size_t rel_rows_full = L.u_rel_bias.size() / n_rel;

    auto fill_bias = [&](const float* rp, float sink, size_t max_dist, float* local_bias) {
        if (n_rel == 16) {
            const __m256 r0 = _mm256_loadu_ps(rp);
            const __m256 r1 = _mm256_loadu_ps(rp + 8);
            const __m256 vsink = _mm256_set1_ps(sink);
            size_t d = 0;
            const float* rb = L.u_rel_bias.data();
            for (; d + 4 <= max_dist; d += 4) {
                const float* p0 = rb + d * 16;
                __m256 a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + 8),  r1, _mm256_mul_ps(_mm256_loadu_ps(p0 + 0),  r0));
                __m256 a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + 24), r1, _mm256_mul_ps(_mm256_loadu_ps(p0 + 16), r0));
                __m256 a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + 40), r1, _mm256_mul_ps(_mm256_loadu_ps(p0 + 32), r0));
                __m256 a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + 56), r1, _mm256_mul_ps(_mm256_loadu_ps(p0 + 48), r0));
                __m256 h01 = _mm256_hadd_ps(a0, a1);
                __m256 h23 = _mm256_hadd_ps(a2, a3);
                __m256 h0123 = _mm256_hadd_ps(h01, h23);
                __m128 sum = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
                _mm_storeu_ps(local_bias + d, _mm_sub_ps(sum, _mm256_castps256_ps128(vsink)));
            }
            for (; d < max_dist; ++d) {
                local_bias[d] = dot_f32_avx2(rb + d * 16, rp, 16) - sink;
            }
        } else {
            for (size_t d = 0; d < max_dist; ++d) {
                local_bias[d] = dot_f32_avx2(L.u_rel_bias.data() + d * n_rel, rp, n_rel) - sink;
            }
        }
    };

    auto run_token_head = [&](size_t t, size_t h) {
        const uint32_t pq = pos0 + static_cast<uint32_t>(t);
        const uint32_t pk_start = (is_swa && pq >= cfg_.n_swa) ? (pq - cfg_.n_swa + 1) : 0u;
        const size_t max_dist = (std::min)(rel_rows_full, static_cast<size_t>(pq - pk_start + 1));
        const float* qp = q_buf_.data() + (t * H + h) * D;
        const float* rp = r_buf_.data() + (t * H + h) * n_rel;
        const float sink = sinks_buf_[t * H + h];
        const size_t h_kv = h / gqa;
        const size_t kv_off = h_kv * D;

        // Precompute rel_bias[d] - sink without heap alloc in hot loop when max_dist <= 1024
        float lb_stk[1024];
        std::vector<float> lb_heap;
        float* local_bias = lb_stk;
        if (max_dist > 1024) { lb_heap.resize(max_dist); local_bias = lb_heap.data(); }
        fill_bias(rp, sink, max_dist, local_bias);
        const float oob_bias = 0.0f - sink;

        float acc_v[256]{}; // D <= 128
        float max_s = 0.0f; // virtual zero sink logit = 0.0f
        float sum_e = 1.0f; // exp(0.0f - 0.0f)

        for (uint32_t pk = pk_start; pk <= pq; ++pk) {
            const uint16_t* kptr = nullptr;
            const uint16_t* vptr = nullptr;
            if (M > 1 && pk >= pos0) {
                const size_t bp = pk - pos0;
                kptr = batch_k16_.data() + bp * kv_dim + kv_off;
                vptr = batch_v16_.data() + bp * kv_dim + kv_off;
            } else {
                const size_t sp = pk % kv.cap;
                kptr = kv.k + sp * kv_dim + kv_off;
                vptr = kv.v + sp * kv_dim + kv_off;
            }
            const uint32_t dist = pq - pk;
            const float b = (dist < max_dist) ? local_bias[dist] : oob_bias;
            const float sc = dot_f32_f16_avx2(qp, kptr, D) * qk_scale + b;

            if (sc > max_s) {
                const float rescale = std::exp(max_s - sc);
                sum_e *= rescale;
                const __m256 vr = _mm256_set1_ps(rescale);
                for (size_t d = 0; d < D; d += 8) {
                    _mm256_storeu_ps(acc_v + d, _mm256_mul_ps(_mm256_loadu_ps(acc_v + d), vr));
                }
                max_s = sc;
            }
            const float w = std::exp(sc - max_s);
            sum_e += w;
            const __m256 vw = _mm256_set1_ps(w);
            for (size_t d = 0; d < D; d += 8) {
                _mm256_storeu_ps(acc_v + d, _mm256_fmadd_ps(load_f16_8(vptr + d), vw, _mm256_loadu_ps(acc_v + d)));
            }
        }

        const float inv = 1.0f / sum_e;
        const float* gp = attn_gate_buf_.data() + (t * H + h) * D;
        float* op = attn_out_buf_.data() + (t * H + h) * D;
        const __m256 vinv = _mm256_set1_ps(inv);
        size_t d = 0;
        for (; d + 8 <= D; d += 8) {
            _mm256_storeu_ps(op + d, _mm256_mul_ps(_mm256_loadu_ps(acc_v + d), vinv));
        }
        for (; d < D; ++d) op[d] = acc_v[d] * inv;
        vec_mul_sigmoid_f32_avx2(op, gp, D);
    };

    // Quantized cache: one (token, KV head) at a time, so each K/V row is dequantized once (in chunks) for all
    // the query heads that share it. Same per-key arithmetic as the F16 path.
    auto run_token_kvhead_q = [&](size_t t, size_t hk) {
        constexpr size_t kC = 64;
        const uint32_t pq = pos0 + static_cast<uint32_t>(t);
        const uint32_t pk_start = (is_swa && pq >= cfg_.n_swa) ? (pq - cfg_.n_swa + 1) : 0u;
        const size_t max_dist = (std::min)(rel_rows_full, static_cast<size_t>(pq - pk_start + 1));
        thread_local std::vector<float> kf, vf, lb, acc, ms, se;
        if (kf.size() < kC * D) { kf.resize(kC * D); vf.resize(kC * D); }
        lb.resize(gqa * max_dist);
        acc.assign(gqa * D, 0.0f);
        ms.assign(gqa, 0.0f); // virtual zero sink logit
        se.assign(gqa, 1.0f);
        std::vector<float> oob(gqa);
        for (size_t g = 0; g < gqa; ++g) {
            const size_t h = hk * gqa + g;
            const float sink = sinks_buf_[t * H + h];
            fill_bias(r_buf_.data() + (t * H + h) * n_rel, sink, max_dist, lb.data() + g * max_dist);
            oob[g] = 0.0f - sink;
        }
        for (uint32_t c0 = pk_start; c0 <= pq; c0 += static_cast<uint32_t>(kC)) {
            const uint32_t c1 = (std::min)(pq + 1u, c0 + static_cast<uint32_t>(kC));
            for (uint32_t pk = c0; pk < c1; ++pk) {
                const uint8_t* kr;
                const uint8_t* vr;
                if (M > 1 && pk >= pos0) {
                    kr = batch_kq_.data() + (pk - pos0) * kv_pos_bytes_ + hk * qrb;
                    vr = batch_vq_.data() + (pk - pos0) * kv_pos_bytes_ + hk * qrb;
                } else {
                    kr = kv.kq + (pk % kv.cap) * kv_pos_bytes_ + hk * qrb;
                    vr = kv.vq + (pk % kv.cap) * kv_pos_bytes_ + hk * qrb;
                }
                kv_load_row(kv_type_, kr, kf.data() + (pk - c0) * D, D);
                kv_load_row(kv_type_, vr, vf.data() + (pk - c0) * D, D);
            }
            for (size_t g = 0; g < gqa; ++g) {
                const size_t h = hk * gqa + g;
                const float* qp = q_buf_.data() + (t * H + h) * D;
                const float* local_bias = lb.data() + g * max_dist;
                float* acc_v = acc.data() + g * D;
                float max_s = ms[g], sum_e = se[g];
                for (uint32_t pk = c0; pk < c1; ++pk) {
                    const uint32_t dist = pq - pk;
                    const float b = (dist < max_dist) ? local_bias[dist] : oob[g];
                    const float sc = dot_f32_avx2(qp, kf.data() + (pk - c0) * D, D) * qk_scale + b;
                    if (sc > max_s) {
                        const float rescale = std::exp(max_s - sc);
                        sum_e *= rescale;
                        const __m256 vr8 = _mm256_set1_ps(rescale);
                        for (size_t d = 0; d < D; d += 8) _mm256_storeu_ps(acc_v + d, _mm256_mul_ps(_mm256_loadu_ps(acc_v + d), vr8));
                        max_s = sc;
                    }
                    const float w = std::exp(sc - max_s);
                    sum_e += w;
                    const __m256 vw = _mm256_set1_ps(w);
                    const float* vrow = vf.data() + (pk - c0) * D;
                    for (size_t d = 0; d < D; d += 8)
                        _mm256_storeu_ps(acc_v + d, _mm256_fmadd_ps(_mm256_loadu_ps(vrow + d), vw, _mm256_loadu_ps(acc_v + d)));
                }
                ms[g] = max_s;
                se[g] = sum_e;
            }
        }
        for (size_t g = 0; g < gqa; ++g) {
            const size_t h = hk * gqa + g;
            const float inv = 1.0f / se[g];
            const float* gp = attn_gate_buf_.data() + (t * H + h) * D;
            float* op = attn_out_buf_.data() + (t * H + h) * D;
            for (size_t d = 0; d < D; ++d) op[d] = acc[g * D + d] * inv;
            vec_mul_sigmoid_f32_avx2(op, gp, D);
        }
    };

    if (kvq) {
        const size_t total = M * H_kv;
        pool_.parallel_for_range(total, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t x = b; x < e; ++x) run_token_kvhead_q(static_cast<size_t>(x / H_kv), static_cast<size_t>(x % H_kv));
        });
    } else {
        const size_t total_th = M * H;
        pool_.parallel_for_range(total_th, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t th = b; th < e; ++th) run_token_head(static_cast<size_t>(th / H), static_cast<size_t>(th % H));
        });
    }
    if (M > 1) {
        const size_t keep_start = (M > kv.cap) ? (M - kv.cap) : 0;
        for (size_t t = keep_start; t < M; ++t) {
            const size_t sp = (pos0 + t) % kv.cap;
            if (kvq) {
                std::memcpy(kv.kq + sp * kv_pos_bytes_, batch_kq_.data() + t * kv_pos_bytes_, kv_pos_bytes_);
                std::memcpy(kv.vq + sp * kv_pos_bytes_, batch_vq_.data() + t * kv_pos_bytes_, kv_pos_bytes_);
                continue;
            }
            std::memcpy(kv.k + sp * kv_dim, batch_k16_.data() + t * kv_dim, kv_dim * sizeof(uint16_t));
            std::memcpy(kv.v + sp * kv_dim, batch_v16_.data() + t * kv_dim, kv_dim * sizeof(uint16_t));
        }
        kv.valid_len = (std::min)(kv.cap, pos0 + static_cast<uint32_t>(M));
    }

    prepare_q8_activations(attn_out_buf_.data(), M, H * D, q8_act_, (M * H * D >= 32768) ? &pool_ : nullptr);
    o_proj_buf_.resize(M * E);
    matmul_quant_weight(L.attn_output, q8_act_, o_proj_buf_.data());
    convolve_apply(o_proj_buf_.data(), L.u_attn_post_conv, nullptr, M, E, 0, hist_base + 2 * kv_dim * H_hist, cur_.data());

    if (ip % cfg_.attn_res_block == 0) {
        block_norms.emplace_back(cur_norm_buf_.begin(), cur_norm_buf_.begin() + static_cast<ptrdiff_t>(M * E));
    } else {
        vec_add_inplace(cur_.data(), inp_sa_.data(), M * E);
    }

    if (prof) timing_.attn_ms += qpc_now_ms(qpf_) - ta0;
    const double tf0 = prof ? qpc_now_ms(qpf_) : 0.0;

    ffn_inp_buf_.resize(M * E);
    std::memcpy(ffn_inp_buf_.data(), cur_.data(), M * E * sizeof(float));
    ffn_in_buf_.resize(M * E);
    mix_blocks(block_norms, ffn_inp_buf_.data(), M, nullptr, reinterpret_cast<const float*>(L.ffn_res_query.ptr), 1, ffn_in_buf_.data());
    if (messages) {
        const float* mp = nullptr;
        if (M == 1) {
            mp = messages + 3 * E;
        } else {
            msg_slice_buf_.resize(M * E);
            for (size_t t = 0; t < M; ++t) {
                std::memcpy(msg_slice_buf_.data() + t * E, messages + (t * 4 + 3) * E, E * sizeof(float));
            }
            mp = msg_slice_buf_.data();
        }
        apply_control(ffn_in_buf_.data(), mp, M, *lw, 3);
    }
    rmsnorm_batch_f32(pool_, ffn_in_buf_.data(), reinterpret_cast<const float*>(L.ffn_norm.ptr), ffn_in_buf_.data(), M, E, cfg_.rms_eps);

    if (auto r = run_moe_ffn(phys_il, M, ffn_in_buf_.data()); !r) return r.error();

    convolve_apply(residual_.data(), L.u_ffn_post_conv, nullptr, M, E, 0,
                   hist_base + (2 * kv_dim + E) * H_hist, cur_.data());
    vec_add_inplace(cur_.data(), ffn_inp_buf_.data(), M * E);

    if (prof) timing_.ffn_ms += qpc_now_ms(qpf_) - tf0;
    return {};
}

void Inkling2Model::maybe_shrink_moe_cache() {
    if (!moe_cache_.enabled() || !moe_cache_.elastic()) return;
    LARGE_INTEGER now{}, fq{};
    QueryPerformanceCounter(&now);
    QueryPerformanceFrequency(&fq);
    const uint64_t t = static_cast<uint64_t>(now.QuadPart);
    if (moe_shrink_last_qpc_ != 0 && t - moe_shrink_last_qpc_ < static_cast<uint64_t>(fq.QuadPart) / 4) return; // 250 ms
    moe_shrink_last_qpc_ = t;
    const auto s = gov_.sample();
    const uint64_t floor_b = (std::max)(uint64_t(512) << 20, s.total_phys / 32);
    if (s.avail_phys >= floor_b) return;
    const uint64_t want = floor_b + (256ull << 20) - s.avail_phys;
    const uint64_t got = moe_cache_.shrink(want);
    if (got > 0) {
        moe_released_bytes_ += got;
        std::fprintf(stderr, "[moe cache] low memory: released %.0f MiB to Windows (cache now %.0f MiB)\n",
                     got / 1048576.0, moe_cache_.live_bytes() / 1048576.0);
    }
}

Result<void> Inkling2Model::eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0, bool compute_logits) {
    if (!loaded_) return fail("Model not loaded");
    maybe_shrink_moe_cache();
    if (n_tokens == 0) return {};
    if (!gpu_init_attempted_ && n_tokens >= 32) {
        gpu_init_attempted_ = true;
        (void)vk::init_gpu_backend(gpu_, run_cfg_.gpu_mode, jit_, pool_, &load_stats_.gpu_info);
    }

    const bool prof = run_cfg_.enable_timing;
    const size_t E = cfg_.n_embd;
    cur_.resize(n_tokens * E);
    residual_.resize(n_tokens * E);

    if (moe_cache_.has_spec_pending()) {
        if (auto sr = moe_cache_.finish_spec(io_, UINT32_MAX, nullptr, timing_.moe_spec_hits); !sr) return sr.error();
    }

    const double te0 = prof ? qpc_now_ms(qpf_) : 0.0;
    if (auto r = lookup_embeddings(tokens, n_tokens, cur_.data()); !r) return r.error();
    if (prof) timing_.embd_ms += qpc_now_ms(qpf_) - te0;

    std::vector<std::vector<float>> block_norms;
    auto step = [&](uint32_t il, uint32_t ip, uint32_t phys_il, const float* msg, const LoopWeights* lw, int32_t next_phys) -> Result<void> {
        if (auto r = run_virtual_layer(il, ip, phys_il, n_tokens, pos0, block_norms, msg, lw); !r) return r.error();
        if (n_tokens == 1 && next_phys >= 0) moe_spec_prefetch_next(static_cast<uint32_t>(next_phys));
        return {};
    };

    if (!cfg_.is_loop) {
        for (uint32_t il = 0; il < cfg_.n_phys; ++il) {
            const int32_t next_p = (il + 1 < cfg_.n_phys) ? static_cast<int32_t>(il + 1) : -1;
            if (auto r = step(il, il, il, nullptr, nullptr, next_p); !r) return r.error();
        }
    } else {
        const uint32_t start = cfg_.loop_start;
        const uint32_t end = cfg_.loop_end;
        for (uint32_t il = 0; il < start; ++il) {
            if (auto r = step(il, il, il, nullptr, nullptr, static_cast<int32_t>(il + 1)); !r) return r.error();
        }
        std::vector<float> prelude = cur_;
        std::vector<std::vector<float>> prelude_blocks = block_norms;
        std::vector<std::vector<float>> bank_norms;
        std::vector<float> bank_out;
        std::vector<float> msgs(n_tokens * 4 * E);

        for (uint32_t pass = 0; pass < cfg_.loop_count; ++pass) {
            if (pass > 0) {
                const size_t skip = prelude_blocks.size() + 1;
                bank_norms.assign(block_norms.begin() + static_cast<ptrdiff_t>(skip), block_norms.end());
                bank_out = cur_;
                cur_ = prelude;
                block_norms = prelude_blocks;
            }
            for (uint32_t ip = start; ip < end; ++ip) {
                const uint32_t il = (pass == 0) ? ip : (cfg_.n_phys + (pass - 1) * (end - start) + (ip - start));
                int32_t next_p = -1;
                if (ip + 1 < end) next_p = static_cast<int32_t>(ip + 1);
                else if (pass + 1 < cfg_.loop_count) next_p = static_cast<int32_t>(start);
                else if (end < cfg_.n_phys) next_p = static_cast<int32_t>(end);

                if (pass == 0) {
                    if (auto r = step(il, ip, ip, nullptr, nullptr, next_p); !r) return r.error();
                } else {
                    const LoopWeights& lw = loop_weights_[ip - start];
                    mix_blocks(bank_norms, bank_out.data(), n_tokens, nullptr,
                               reinterpret_cast<const float*>(lw.msg_query.ptr), 4, msgs.data());
                    if (auto r = step(il, ip, ip, msgs.data(), &lw, next_p); !r) return r.error();
                }
            }
        }
        for (uint32_t il = end; il < cfg_.n_phys; ++il) {
            const int32_t next_p = (il + 1 < cfg_.n_phys) ? static_cast<int32_t>(il + 1) : -1;
            if (auto r = step(il, il, il, nullptr, nullptr, next_p); !r) return r.error();
        }
    }

    if (compute_logits) {
        const double tlm0 = prof ? qpc_now_ms(qpf_) : 0.0;
        // Extract final token across block_norms & cur_ for output_res_query mix
        std::vector<std::vector<float>> last_bn(block_norms.size());
        for (size_t b = 0; b < block_norms.size(); ++b) {
            last_bn[b].assign(block_norms[b].data() + (n_tokens - 1) * E, block_norms[b].data() + n_tokens * E);
        }
        mix_blocks(last_bn, cur_.data() + (n_tokens - 1) * E, 1, nullptr,
                   reinterpret_cast<const float*>(output_res_query_.ptr), 1, last_h_.data());
        rmsnorm_f32_avx2(last_h_.data(), reinterpret_cast<const float*>(output_norm_.ptr), last_h_.data(), E, cfg_.rms_eps);

        prepare_q8_activations(last_h_.data(), 1, E, q8_act_, &pool_);
        std::vector<float> raw_logits(static_cast<size_t>(output_eval_rows_));
        matmul_quant_weight(output_, q8_act_, raw_logits.data());
        std::memcpy(logits_buf_.data(), raw_logits.data(), cfg_.vocab_unpadded * sizeof(float));
        if (cfg_.final_logit_softcap != 0.0f) {
            const float cap = cfg_.final_logit_softcap;
            vec_tanh_f32_avx2(logits_buf_.data(), cfg_.vocab_unpadded, 1.0f / cap, cap);
        }
        if (prof) timing_.lm_head_ms += qpc_now_ms(qpf_) - tlm0;
    }
    return {};
}

uint32_t Inkling2Model::sample_greedy() const {
    return static_cast<uint32_t>(std::max_element(logits_buf_.begin(), logits_buf_.end()) - logits_buf_.begin());
}

Result<Inkling2GenStats> Inkling2Model::generate(
    const std::vector<int32_t>& prompt_tokens,
    size_t max_new_tokens,
    const SamplerParams& sampling,
    const std::function<void(int32_t)>& on_token) {
    if (!loaded_) return fail("Model not loaded");
    if (prompt_tokens.empty()) return fail("Prompt cannot be empty");
    in_generate_ = true;
    stop_requested_ = false;
    SamplerParams sp = sampling;
    prepare_dry_breakers(sp, logits_buf_.size(), [&](int32_t t) { return tokenizer_.decode_token(t); });
    if (sp.grammar) {
        sp.token_bytes = &tokenizer_.token_bytes();
        sp.special_tokens = &tokenizer_.special_mask();
        if (sp.eog_tokens.empty()) sp.eog_tokens = {tokenizer_.eos_id()};
    }
    Sampler sampler(sp);
    sampler.set_history(prompt_tokens.data(), prompt_tokens.size());
    active_sampler_ = sp.plain_greedy() ? nullptr : &sampler;
    struct Guard { bool& f; Sampler*& s; ~Guard() { f = false; s = nullptr; } } guard{in_generate_, active_sampler_};

    Inkling2GenStats stats{};
    size_t common = 0;
    while (common + 1 < prompt_tokens.size() && common < state_tokens_.size() &&
           state_tokens_[common] == prompt_tokens[common]) {
        ++common;
    }
    if (common != state_tokens_.size()) {
        reset_kv();
        common = 0;
    }
    const size_t rem = prompt_tokens.size() - common;
    const double tpp0 = qpc_now_ms(qpf_);
    if (auto r = eval_tokens(prompt_tokens.data() + common, rem, static_cast<uint32_t>(common), true); !r) {
        reset_kv();
        return r.error();
    }
    stats.prefill_ms = qpc_now_ms(qpf_) - tpp0;
    stats.prompt_tokens = prompt_tokens.size();
    stats.reused_prompt_tokens = common;
    stats.prefill_tps = stats.prefill_ms > 0.0 ? (1000.0 * rem / stats.prefill_ms) : 0.0;
    state_tokens_ = prompt_tokens;

    uint32_t cur_pos = static_cast<uint32_t>(prompt_tokens.size());
    const double tdc0 = qpc_now_ms(qpf_);
    for (size_t step = 0; step < max_new_tokens; ++step) {
        const uint32_t next_tok_u = active_sampler_
            ? active_sampler_->sample(logits_buf_.data(), logits_buf_.size(), cur_pos)
            : sample_greedy();
        const int32_t next_tok = static_cast<int32_t>(next_tok_u);
        if (next_tok == tokenizer_.eos_id()) break;
        ++stats.generated_tokens;
        if (on_token) on_token(next_tok);
        if (stop_requested_ || step + 1 == max_new_tokens) break;
        if (active_sampler_) active_sampler_->note(cur_pos, next_tok);
        if (auto r = eval_tokens(&next_tok, 1, cur_pos++, true); !r) {
            reset_kv();
            return r.error();
        }
        // Only tokens whose effects are in the KV cache / conv state: a reply cut off by max tokens or
        // request_stop() leaves its last token unevaluated, and the next prompt must recompute it.
        state_tokens_.push_back(next_tok);
    }
    stats.decode_ms = qpc_now_ms(qpf_) - tdc0;
    if (stats.generated_tokens > 0 && stats.decode_ms > 0.0) {
        stats.decode_tps = 1000.0 * static_cast<double>(stats.generated_tokens) / stats.decode_ms;
    }
    return stats;
}

} // namespace winfer
