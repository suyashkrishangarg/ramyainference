#include "models/qwen3.hpp"
#include "kernels/ref_kernels.hpp"
#include "core/gguf.hpp"
#include "speculative/suffix_decoder.hpp"
#include "gpu_cuda/cuda_decoder.hpp"

#include "platform/os.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace winfer {

namespace {

double qpc_now_ms(uint64_t freq) {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<double>(li.QuadPart) * 1000.0 / static_cast<double>(freq);
}

uint64_t qpc_freq() {
    LARGE_INTEGER f{};
    QueryPerformanceFrequency(&f);
    return static_cast<uint64_t>(f.QuadPart ? f.QuadPart : 1);
}

inline void store_bf16_row_avx2(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
    const __m256i v_round = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one   = _mm256_set1_epi32(1);
    const __m256i v_nan_m = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf   = _mm256_set1_epi32(0x7F800000);
    const __m256i v_qnan  = _mm256_set1_epi32(0x0040);

    for (; i + 8 <= n; i += 8) {
        __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m256i absx = _mm256_and_si256(x, v_nan_m);
        __m256i is_nan = _mm256_cmpgt_epi32(absx, v_inf);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(x, 16), v_one);
        __m256i rounded = _mm256_add_epi32(_mm256_add_epi32(x, v_round), lsb);
        __m256i normal_bf16 = _mm256_srli_epi32(rounded, 16);
        __m256i nan_bf16 = _mm256_or_si256(_mm256_srli_epi32(x, 16), v_qnan);
        __m256i res32 = _mm256_blendv_epi8(normal_bf16, nan_bf16, is_nan);
        // Pack low 16 bits of each 32-bit lane: extract lo/hi 128 and packusdw
        __m128i lo = _mm256_castsi256_si128(res32);
        __m128i hi = _mm256_extracti128_si256(res32, 1);
        __m128i p16 = _mm_packus_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), p16);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_bf16(src[i]);
    }
}

inline void add_inplace_avx2(float* dst, const float* src, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(vd, vs));
    }
    for (; i < n; ++i) {
        dst[i] += src[i];
    }
}

inline void add_inplace_dispatch(ComputePool& pool, float* dst, const float* src, size_t n, size_t n_tokens) {
    if (n_tokens < 16 || n < 16384) {
        add_inplace_avx2(dst, src, n);
        return;
    }
    pool.parallel_for_dynamic(n, 4096, [&](uint64_t b, uint64_t e, uint32_t) {
        add_inplace_avx2(dst + b, src + b, static_cast<size_t>(e - b));
    }, true);
}

} // namespace

Qwen3Model::Qwen3Model() = default;

Qwen3Model::~Qwen3Model() {
    shutdown();
}

void Qwen3Model::shutdown() {
    cuda_dec_.reset(); // before gpu_: the decoder's VRAM belongs to the backend's context
    cuda_dec_tried_ = false;
    host_kv_valid_ = dev_kv_valid_ = 0;
    cuda_logits_stale_ = false;
    cuda_argmax_valid_ = false;
    gpu_.reset();
    gpu_init_attempted_ = false;
    if (!loaded_) return;
    pool_.shutdown();
    gov_.free_arena(kv_arena_);
    gov_.free_arena(weights_arena_);
    io_.shutdown();
    jit_arena_.shutdown();
    gov_.shutdown();
    layers_.clear();
    extra_norms_.clear();
    loaded_ = false;
}

Result<void> Qwen3Model::load(const std::wstring& model_path, const Qwen3RunConfig& cfg) {
    shutdown();
    run_cfg_ = cfg;
    load_stats_ = Qwen3LoadStats{};
    timing_ = Qwen3Timing{};

    LARGE_INTEGER freq_li{};
    QueryPerformanceFrequency(&freq_li);
    const uint64_t qpf = static_cast<uint64_t>(freq_li.QuadPart);
    const double t_load0 = qpc_now_ms(qpf);

    cpu_ = probe_cpu_features();
    if (auto r = gov_.init(); !r) return r.error();
    if (auto r = io_.init(256, true); !r) return r.error();
    if (auto r = jit_arena_.init(4 * 1024 * 1024); !r) return r.error();
    if (auto r = jit_.init(jit_arena_, cpu_, cfg.max_isa); !r) return r.error();
    if (auto r = pool_.init(cfg.threads, cfg.power_profile, cfg.pin_pcores); !r) return r.error();
    load_stats_.used_ioring = io_.capabilities().ioring_available;

    // Resolve .packed path (auto-create sidecar if passed .gguf without sibling .packed)
    std::wstring packed_path = model_path;
    if (!packed_path.ends_with(L".packed")) {
        std::filesystem::path gp(model_path);
        std::filesystem::path pp = gp;
        pp.replace_extension(L".packed");
        std::error_code ec;
        if (!std::filesystem::exists(pp, ec)) {
            auto pr = pack_gguf_sidecar(gp.wstring(), pp.wstring());
            if (!pr) return pr.error();
        }
        packed_path = pp.wstring();
    }

    auto pf_r = PackedFile::open(packed_path);
    if (!pf_r) return pf_r.error();
    const PackedFile& pf = *pf_r;
    load_stats_.used_packed = true;

    auto gf_r = GGUFFile::open(packed_path, pf.footer.hdr_copy_off);
    if (!gf_r) return gf_r.error();
    const GGUFFile& gf = *gf_r;

    const std::string arch = gf.get_str("general.architecture").value_or("qwen3");
    if (arch != "qwen3") {
        return fail("Expected general.architecture=qwen3, got '" + arch + "'");
    }

    if (auto r = tokenizer_.load_from_gguf(gf); !r) return r.error();

    cfg_.vocab_size    = static_cast<uint32_t>(tokenizer_.vocab_size());
    cfg_.n_layer       = static_cast<uint32_t>(gf.get_u64("qwen3.block_count").value_or(28));
    cfg_.n_embd        = static_cast<uint32_t>(gf.get_u64("qwen3.embedding_length").value_or(1024));
    cfg_.n_ff          = static_cast<uint32_t>(gf.get_u64("qwen3.feed_forward_length").value_or(3072));
    cfg_.n_head        = static_cast<uint32_t>(gf.get_u64("qwen3.attention.head_count").value_or(16));
    cfg_.n_head_kv     = static_cast<uint32_t>(gf.get_u64("qwen3.attention.head_count_kv").value_or(8));
    cfg_.head_dim      = static_cast<uint32_t>(gf.get_u64("qwen3.attention.key_length").value_or(cfg_.n_embd / cfg_.n_head));
    cfg_.max_seq_model = static_cast<uint32_t>(gf.get_u64("qwen3.context_length").value_or(40960));
    cfg_.rope_freq_base = static_cast<float>(gf.get_f64("qwen3.rope.freq_base").value_or(1000000.0));
    cfg_.rms_eps       = static_cast<float>(gf.get_f64("qwen3.attention.layer_norm_rms_epsilon").value_or(1e-6));

    const WpkTensor* t_embd = pf.find_tensor("token_embd.weight");
    const WpkTensor* t_out  = pf.find_tensor("output.weight");
    const WpkTensor* t_onorm = pf.find_tensor("output_norm.weight");
    if (!t_embd || !t_onorm) {
        return fail("Missing token_embd.weight or output_norm.weight in .packed");
    }
    cfg_.tied_embeddings = (t_out == nullptr);
    if (t_embd->ndim >= 2) {
        cfg_.vocab_size = static_cast<uint32_t>(t_embd->shape[1]);
    }

    // Determine contiguous tensor payload span in .packed file (4 KiB aligned!)
    uint64_t data_start = UINT64_MAX;
    uint64_t data_end = 0;
    for (const auto& g : pf.groups) {
        if (g.off < data_start) data_start = g.off;
        if (g.off + g.bytes > data_end) data_end = g.off + g.bytes;
    }
    if (data_start == UINT64_MAX || data_end <= data_start) {
        return fail("Invalid group table in .packed file");
    }
    const uint64_t aligned_start = data_start & ~uint64_t(4095);
    const uint64_t aligned_end   = (data_end + uint64_t(4095)) & ~uint64_t(4095);
    const size_t   arena_bytes   = static_cast<size_t>(aligned_end - aligned_start);

    // Check KV cache + weights commit budget
    const uint32_t max_ctx = (std::min)(cfg.max_context, cfg_.max_seq_model);
    run_cfg_.max_context = max_ctx;
    kv_layer_elems_ = static_cast<size_t>(cfg_.n_head_kv) * max_ctx * cfg_.head_dim;
    const size_t kv_bytes = ((2ull * cfg_.n_layer * kv_layer_elems_ * sizeof(uint16_t)) + size_t(4095)) & ~size_t(4095);

    auto snap = gov_.sample();
    if (!gov_.check_commit_safe(snap, arena_bytes + kv_bytes)) {
        return fail("Commit budget exceeded for Qwen3 model + KV cache");
    }

    auto wa_r = gov_.alloc_hot_arena(arena_bytes, true);
    if (!wa_r) return wa_r.error();
    weights_arena_ = *wa_r;
    load_stats_.arena_bytes = arena_bytes;

    auto ka_r = gov_.alloc_hot_arena(kv_bytes, false);
    if (!ka_r) return ka_r.error();
    kv_arena_ = *ka_r;
    k_cache_ = static_cast<uint16_t*>(kv_arena_.base);
    v_cache_ = k_cache_ + static_cast<size_t>(cfg_.n_layer) * kv_layer_elems_;

    // Read contiguous weights payload directly into hot_arena via IoRing (4 MiB P0 chunks)
    const double t_io0 = qpc_now_ms(qpf);
    auto fd_r = io_.open_file(packed_path, false);
    if (!fd_r) return fd_r.error();
    int fd = *fd_r;

    const auto fsz_r = io_.file_size(fd);
    if (!fsz_r) { io_.close_file(fd); return fsz_r.error(); }

    std::vector<IoReadRequest> reqs;
    constexpr uint64_t kChunk = 4ull * 1024 * 1024;
    for (uint64_t off = aligned_start; off < aligned_end; off += kChunk) {
        const uint64_t rem = aligned_end - off;
        uint32_t sz = static_cast<uint32_t>((std::min)(rem, kChunk));
        uint8_t* dst = static_cast<uint8_t*>(weights_arena_.base) + (off - aligned_start);
        // If file ends mid-page (footer isn't at aligned_end, wait: footer follows group_off),
        // aligned_end <= footer start, or at worst clamp against file size rounded up by sector.
        reqs.push_back(IoReadRequest{dst, off, sz, IoPriority::P0_Demand, off});
    }
    auto rr = io_.read_batch(fd, reqs, 4);
    io_.close_file(fd);
    if (!rr) return rr.error();
    load_stats_.io_ms = qpc_now_ms(qpf) - t_io0;
    load_stats_.bytes_read = arena_bytes;

    auto tensor_ptr = [&](const WpkTensor* wt) -> const uint8_t* {
        if (!wt) return nullptr;
        return static_cast<const uint8_t*>(weights_arena_.base) + (wt->off - aligned_start);
    };

    // Parallel-pack tied token_embd.weight -> P_ROWPANEL8 in place (using temporary buffer freed right after)
    // so LM head runs AVX-VNNI P_ROWPANEL8 without duplicating 165 MB of resident weights!
    const double t_rep0 = qpc_now_ms(qpf);
    uint8_t* embd_mut = static_cast<uint8_t*>(weights_arena_.base) + (t_embd->off - aligned_start);
    if (cfg_.tied_embeddings && t_embd->pack_type == P_IDENTITY &&
        static_cast<GGMLType>(t_embd->src_type) == GGMLType::Q8_0) {
        const uint64_t cols = t_embd->shape[0];
        const uint64_t rows = t_embd->shape[1];
        const size_t n_kb = static_cast<size_t>(cols / 32);
        const size_t row_bytes = n_kb * 34;
        const size_t full_panels = static_cast<size_t>(rows / 8);
        const size_t tail_rows = static_cast<size_t>(rows % 8);
        const size_t panel_bytes = n_kb * 8 * 34;

        std::vector<uint8_t> tmp_packed(static_cast<size_t>(t_embd->bytes));
        pool_.parallel_for_range(full_panels, 1, [&](uint64_t pb, uint64_t pe, uint32_t) {
            for (uint64_t p = pb; p < pe; ++p) {
                pack_rowpanel8(embd_mut + p * 8 * row_bytes, tmp_packed.data() + p * panel_bytes,
                               cols, 8, GGMLType::Q8_0);
            }
        });
        if (tail_rows > 0) {
            pack_rowpanel8(embd_mut + full_panels * 8 * row_bytes,
                           tmp_packed.data() + full_panels * panel_bytes,
                           cols, tail_rows, GGMLType::Q8_0);
        }
        std::memcpy(embd_mut, tmp_packed.data(), tmp_packed.size());
        token_embd_ptr_ = embd_mut;
        token_embd_packed_ = true;
        lm_head_ptr_ = embd_mut;
    } else {
        token_embd_ptr_ = embd_mut;
        token_embd_packed_ = (t_embd->pack_type == P_ROWPANEL8);
        lm_head_ptr_ = t_out ? tensor_ptr(t_out) : embd_mut;
        if (t_out && t_out->pack_type != P_ROWPANEL8) {
            return fail("output.weight must be P_ROWPANEL8");
        }
    }
    load_stats_.repack_ms = qpc_now_ms(qpf) - t_rep0;

    auto resolve_norm = [&](const WpkTensor* wt) -> Result<const float*> {
        if (!wt) return fail("Missing norm tensor");
        if (static_cast<GGMLType>(wt->src_type) == GGMLType::F32) {
            return reinterpret_cast<const float*>(tensor_ptr(wt));
        }
        return fail("Unsupported non-F32 norm tensor in Slice 2");
    };

    auto onr = resolve_norm(t_onorm);
    if (!onr) return onr.error();
    output_norm_ = *onr;

    layers_.resize(cfg_.n_layer);
    for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        auto get_packed = [&](const char* suf) -> Result<const uint8_t*> {
            const WpkTensor* wt = pf.find_tensor(pfx + suf);
            if (!wt) return fail("Missing tensor: " + pfx + suf);
            if (wt->pack_type != P_ROWPANEL8 || static_cast<GGMLType>(wt->src_type) != GGMLType::Q8_0) {
                return fail("Expected Q8_0 P_ROWPANEL8 tensor: " + pfx + suf);
            }
            return tensor_ptr(wt);
        };
        auto get_norm = [&](const char* suf) -> Result<const float*> {
            return resolve_norm(pf.find_tensor(pfx + suf));
        };

        LayerWeights& lw = layers_[l];
        auto r1 = get_norm("attn_norm.weight");   if (!r1) return r1.error(); lw.attn_norm = *r1;
        auto r2 = get_packed("attn_q.weight");    if (!r2) return r2.error(); lw.attn_q = *r2;
        auto r3 = get_packed("attn_k.weight");    if (!r3) return r3.error(); lw.attn_k = *r3;
        auto r4 = get_packed("attn_v.weight");    if (!r4) return r4.error(); lw.attn_v = *r4;
        auto r5 = get_norm("attn_q_norm.weight"); if (!r5) return r5.error(); lw.attn_q_norm = *r5;
        auto r6 = get_norm("attn_k_norm.weight"); if (!r6) return r6.error(); lw.attn_k_norm = *r6;
        auto r7 = get_packed("attn_output.weight"); if (!r7) return r7.error(); lw.attn_output = *r7;
        auto r8 = get_norm("ffn_norm.weight");    if (!r8) return r8.error(); lw.ffn_norm = *r8;
        auto r9 = get_packed("ffn_gate.weight");  if (!r9) return r9.error(); lw.ffn_gate = *r9;
        auto r10 = get_packed("ffn_up.weight");   if (!r10) return r10.error(); lw.ffn_up = *r10;
        auto r11 = get_packed("ffn_down.weight"); if (!r11) return r11.error(); lw.ffn_down = *r11;
    }

    // Precompute RoPE inverse frequencies (rotary_dim = head_dim = 128 -> half = 64)
    const size_t half_hd = cfg_.head_dim / 2;
    rope_inv_freq_.resize(half_hd);
    rope_cos_.resize(half_hd);
    rope_sin_.resize(half_hd);
    for (size_t i = 0; i < half_hd; ++i) {
        rope_inv_freq_[i] = static_cast<float>(std::pow(
            static_cast<double>(cfg_.rope_freq_base),
            -2.0 * static_cast<double>(i) / static_cast<double>(cfg_.head_dim)));
    }

    logits_buf_.resize(cfg_.vocab_size);
    ensure_scratch(64);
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
    if (cfg.gpu_mode == vk::GpuMode::Cuda || cfg.gpu_mode == vk::GpuMode::Auto) (void)cuda_decode_ready();
    load_stats_.load_ms = qpc_now_ms(qpf) - t_load0;
    return {};
}

void Qwen3Model::ensure_scratch(size_t n_tokens) {
    if (n_tokens <= scratch_cap_tokens_) return;
    scratch_cap_tokens_ = n_tokens;
    const size_t q_dim  = static_cast<size_t>(cfg_.n_head) * cfg_.head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg_.n_head_kv) * cfg_.head_dim;
    hidden_buf_.resize(n_tokens * cfg_.n_embd);
    norm_buf_.resize(n_tokens * cfg_.n_embd);
    q_buf_.resize(n_tokens * q_dim);
    k_buf_.resize(n_tokens * kv_dim);
    v_buf_.resize(n_tokens * kv_dim);
    attn_out_buf_.resize(n_tokens * q_dim);
    proj_buf_.resize(n_tokens * cfg_.n_embd);
    ffn_mid_buf_.resize(n_tokens * cfg_.n_ff);
    ffn_scratch_buf_.resize(2 * n_tokens * cfg_.n_ff);
}

bool Qwen3Model::cuda_decode_ready() {
    if (cuda_dec_) return cuda_dec_->ready();
    if (cuda_dec_tried_) return false;
    cuda_dec_tried_ = true;
    const vk::GpuMode mode = run_cfg_.gpu_mode;
    // Use whole-model VRAM decode in both --gpu cuda and --gpu auto when weights fit.
    if (mode != vk::GpuMode::Cuda && mode != vk::GpuMode::Auto) return false;
    if (const char* e = std::getenv("RI_CUDA_DECODE"); e && e[0] == '0') return false;
    if (!gpu_init_attempted_) {
        gpu_init_attempted_ = true;
        (void)vk::init_gpu_backend(gpu_, mode, jit_, pool_, &load_stats_.gpu_info);
    }
    if (!gpu_ || !gpu_->cuda()) return false;

    cuda::DenseDecoderDesc d;
    d.n_layer = cfg_.n_layer;
    d.n_embd = cfg_.n_embd;
    d.n_ff = cfg_.n_ff;
    d.n_head = cfg_.n_head;
    d.n_kv = cfg_.n_head_kv;
    d.head_dim = cfg_.head_dim;
    d.vocab = cfg_.vocab_size;
    d.max_ctx = run_cfg_.max_context;
    d.max_prefill_batch = (std::max<uint32_t>)(cuda::CudaDenseDecoder::kMaxBatch, (std::min<uint32_t>)(run_cfg_.max_context, 256u));
    d.rms_eps = cfg_.rms_eps;
    d.rope_inv_freq = rope_inv_freq_.data();
    d.output_norm = output_norm_;
    d.lm_head = lm_head_ptr_;
    d.layers.resize(cfg_.n_layer);
    for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& lw = layers_[l];
        auto& dl = d.layers[l];
        dl.attn_norm = lw.attn_norm;
        dl.q_norm = lw.attn_q_norm;
        dl.k_norm = lw.attn_k_norm;
        dl.ffn_norm = lw.ffn_norm;
        dl.q = lw.attn_q;
        dl.k = lw.attn_k;
        dl.v = lw.attn_v;
        dl.o = lw.attn_output;
        dl.gate = lw.ffn_gate;
        dl.up = lw.ffn_up;
        dl.down = lw.ffn_down;
    }
    auto dec = std::make_unique<cuda::CudaDenseDecoder>();
    if (auto r = dec->init(*gpu_->cuda(), d); !r) {
        load_stats_.gpu_info += " | cuda decode off (" + r.error().message + ")";
        return false;
    }
    load_stats_.gpu_info += " | cuda decode: whole model in VRAM (" + std::to_string(dec->allocated_bytes() >> 20) + " MiB)";
    cuda_dec_ = std::move(dec);
    return true;
}

void Qwen3Model::reset_kv() {
    // O(1) logical KV reset: attention strictly reads [0..seq_len-1] written before attendance.
    host_kv_valid_ = 0;
    dev_kv_valid_ = 0;
    cuda_logits_stale_ = false;
    cuda_argmax_valid_ = false;
}

void Qwen3Model::embed_token(int32_t token_id, float* dst) const {
    const uint32_t id = static_cast<uint32_t>(token_id);
    const size_t n_kb = cfg_.n_embd / 32;
    if (token_embd_packed_) {
        const size_t full_panels = cfg_.vocab_size / 8;
        const size_t p = id / 8;
        const size_t lane = id % 8;
        const size_t lanes = (p < full_panels) ? 8 : (cfg_.vocab_size % 8);
        dequantize_row_q8_0_panel_lane(token_embd_ptr_ + p * n_kb * 8 * 34, lanes, lane, n_kb, dst);
    } else {
        const BlockQ8_0* src = reinterpret_cast<const BlockQ8_0*>(token_embd_ptr_) + static_cast<size_t>(id) * n_kb;
        dequantize_row_q8_0_ref(src, dst, cfg_.n_embd);
    }
}

void Qwen3Model::apply_rope_cached(float* qk, size_t n_heads, uint32_t /*pos*/) const {
    const size_t hd = cfg_.head_dim;
    const size_t half = hd / 2;
    for (size_t h = 0; h < n_heads; ++h) {
        float* vec = qk + h * hd;
        size_t i = 0;
        for (; i + 8 <= half; i += 8) {
            __m256 x0 = _mm256_loadu_ps(vec + i);
            __m256 x1 = _mm256_loadu_ps(vec + i + half);
            __m256 c  = _mm256_loadu_ps(rope_cos_.data() + i);
            __m256 s  = _mm256_loadu_ps(rope_sin_.data() + i);
            __m256 y0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
            __m256 y1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
            _mm256_storeu_ps(vec + i, y0);
            _mm256_storeu_ps(vec + i + half, y1);
        }
        for (; i < half; ++i) {
            const float x0 = vec[i];
            const float x1 = vec[i + half];
            const float c = rope_cos_[i];
            const float s = rope_sin_[i];
            vec[i]        = x0 * c - x1 * s;
            vec[i + half] = x0 * s + x1 * c;
        }
    }
}

Result<void> Qwen3Model::eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0, bool compute_logits) {
    return eval_tokens_impl(tokens, n_tokens, pos0, compute_logits, false);
}

Result<void> Qwen3Model::eval_verify_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                            std::vector<int32_t>& out_argmax) {
    if (n_tokens == 0) { out_argmax.clear(); return {}; }
    if (n_tokens > 8) return fail("eval_verify_tokens requires n_tokens <= 8 for strict invariance");
    if (cuda_decode_ready()) {
        for (size_t t = 0; t < n_tokens; ++t) {
            if (tokens[t] < 0 || static_cast<uint32_t>(tokens[t]) >= cfg_.vocab_size) {
                return fail("Token ID out of vocabulary range");
            }
        }
        if (pos0 + n_tokens > run_cfg_.max_context) {
            return fail("Sequence position exceeds allocated max_context");
        }
        ensure_scratch(n_tokens);
        cuda_argmax_valid_ = false;
        cuda_logits_stale_ = false;
        const double tc0 = run_cfg_.enable_timing ? qpc_now_ms(qpc_freq()) : 0.0;
        if (dev_kv_valid_ < pos0) {
            if (auto r = cuda_dec_->upload_kv(k_cache_, v_cache_, dev_kv_valid_, pos0); !r) return r;
        }
        for (size_t t = 0; t < n_tokens; ++t) embed_token(tokens[t], hidden_buf_.data() + t * cfg_.n_embd);
        uint32_t u32_argmax[8]{};
        if (auto r = cuda_dec_->step_batch(hidden_buf_.data(), static_cast<uint32_t>(n_tokens), pos0, nullptr,
                                           n_tokens > 1, u32_argmax); !r) {
            return r;
        }
        dev_kv_valid_ = pos0 + static_cast<uint32_t>(n_tokens);
        host_kv_valid_ = (std::min)(host_kv_valid_, pos0);
        if (run_cfg_.enable_timing) {
            timing_.ffn_ms += qpc_now_ms(qpc_freq()) - tc0;
            timing_.total_tokens += n_tokens;
        }
        out_argmax.resize(n_tokens);
        for (size_t t = 0; t < n_tokens; ++t) out_argmax[t] = static_cast<int32_t>(u32_argmax[t]);
        return {};
    }
    auto r = eval_tokens_impl(tokens, n_tokens, pos0, true, true);
    if (!r) return r.error();
    out_argmax.resize(n_tokens);
    if (n_tokens == 1) {
        out_argmax[0] = static_cast<int32_t>(sample_argmax_f32(logits_buf_.data(), cfg_.vocab_size));
        return {};
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        out_argmax[t] = static_cast<int32_t>(
            sample_argmax_f32(verify_logits_buf_.data() + t * cfg_.vocab_size, cfg_.vocab_size));
    }
    return {};
}

Result<Qwen3GenStats> Qwen3Model::generate_greedy(const std::vector<int32_t>& prompt_ids,
                                                  size_t max_new_tokens,
                                                  bool speculate,
                                                  const std::function<void(int32_t)>& on_token) {
    if (!loaded_) return fail("Model not loaded");
    if (prompt_ids.empty()) return fail("Empty prompt tokens");

    LARGE_INTEGER fq{};
    QueryPerformanceFrequency(&fq);
    const uint64_t qpf = static_cast<uint64_t>(fq.QuadPart ? fq.QuadPart : 10000000ull);

    reset_kv();
    Qwen3GenStats stats;
    stats.prompt_tokens = prompt_ids.size();

    const double t_pp0 = qpc_now_ms(qpf);
    if (auto r = eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true); !r) {
        return r.error();
    }
    stats.pp_ms = qpc_now_ms(qpf) - t_pp0;

    if (max_new_tokens == 0) return stats;

    const int32_t eos_id = tokenizer_.eos_id();
    const int32_t im_end = tokenizer_.im_end_id();
    int32_t first_tok = static_cast<int32_t>(sample_greedy());
    if (first_tok == eos_id || first_tok == im_end) return stats;

    stats.tokens.reserve(max_new_tokens);
    auto emit = [&](int32_t tid) {
        stats.tokens.push_back(tid);
        ++stats.generated_tokens;
        if (on_token) on_token(tid);
    };

    emit(first_tok);
    if (stats.generated_tokens >= max_new_tokens) return stats;

    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    SuffixDecoder suffix;
    if (speculate) {
        suffix.append_batch(prompt_ids.data(), prompt_ids.size());
        suffix.append(first_tok);
    }

    int32_t cur_tok = first_tok;
    std::vector<int32_t> batch;
    std::vector<int32_t> argmaxes;
    const double t_tg0 = qpc_now_ms(qpf);

    while (stats.generated_tokens < max_new_tokens && pos < run_cfg_.max_context) {
        const size_t remain  = max_new_tokens - stats.generated_tokens;
        const size_t kv_room = run_cfg_.max_context - pos;

        std::vector<int32_t> draft;
        if (speculate && remain > 1 && kv_room > 1) {
            const size_t max_d = (std::min)(size_t(7), (std::min)(remain - 1, kv_room - 1));
            draft = suffix.propose(max_d, 2);
        }

        if (draft.empty()) {
            if (auto r = eval_tokens(&cur_tok, 1, pos, true); !r) return r.error();
            ++pos;
            int32_t nxt = static_cast<int32_t>(sample_greedy());
            if (nxt == eos_id || nxt == im_end) break;
            emit(nxt);
            if (speculate) suffix.append(nxt);
            cur_tok = nxt;
        } else {
            const size_t k = draft.size();
            batch.clear();
            batch.push_back(cur_tok);
            batch.insert(batch.end(), draft.begin(), draft.end());

            if (auto r = eval_verify_tokens(batch.data(), batch.size(), pos, argmaxes); !r) return r.error();
            stats.spec_drafted += k;

            bool stop_now = false;
            bool matched_all = true;
            for (size_t i = 0; i < k; ++i) {
                const int32_t pred = argmaxes[i];
                if (pred == eos_id || pred == im_end) {
                    pos += static_cast<uint32_t>(i + 1);
                    stop_now = true;
                    break;
                }
                emit(pred);
                if (speculate) suffix.append(pred);
                if (stats.generated_tokens >= max_new_tokens) {
                    pos += static_cast<uint32_t>(i + 1);
                    stop_now = true;
                    break;
                }
                if (pred == draft[i]) {
                    ++stats.spec_accepted;
                } else {
                    pos += static_cast<uint32_t>(i + 1);
                    cur_tok = pred;
                    matched_all = false;
                    break;
                }
            }
            if (stop_now) break;

            if (matched_all) {
                pos += static_cast<uint32_t>(k + 1);
                const int32_t bonus = argmaxes[k];
                if (bonus == eos_id || bonus == im_end) break;
                emit(bonus);
                if (speculate) suffix.append(bonus);
                cur_tok = bonus;
            }
        }
    }

    stats.tg_ms = qpc_now_ms(qpf) - t_tg0;
    return stats;
}

Result<void> Qwen3Model::eval_tokens_impl(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                          bool compute_logits, bool all_token_logits) {
    if (!loaded_) return fail("Model not loaded");
    if (n_tokens == 0) return {};
    if (pos0 + n_tokens > run_cfg_.max_context) {
        return fail("Sequence position exceeds allocated max_context (" +
                    std::to_string(pos0 + n_tokens) + " > " + std::to_string(run_cfg_.max_context) + ")");
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        if (tokens[t] < 0 || static_cast<uint32_t>(tokens[t]) >= cfg_.vocab_size) {
            return fail("Token ID out of vocabulary range");
        }
    }

    ensure_scratch(n_tokens);
    cuda_argmax_valid_ = false;
    cuda_logits_stale_ = false;

    // Whole-model GPU prefill (n_tokens > kMaxBatch, !all_token_logits) via CudaDenseDecoder::prefill_prefix.
    if (n_tokens >= 32 && !all_token_logits && cuda_decode_ready() &&
        cuda_dec_->max_prefill_batch() > cuda::CudaDenseDecoder::kMaxBatch) {
        const double tc0 = run_cfg_.enable_timing ? qpc_now_ms(qpc_freq()) : 0.0;
        if (dev_kv_valid_ < pos0) {
            if (auto r = cuda_dec_->upload_kv(k_cache_, v_cache_, dev_kv_valid_, pos0); !r) return r;
        }
        const size_t h = cfg_.n_embd;
        const size_t chunk_max = cuda_dec_->max_prefill_batch();
        size_t off = 0;
        while (off < n_tokens) {
            const size_t chunk = (std::min)(chunk_max, n_tokens - off);
            const uint32_t pcur = pos0 + static_cast<uint32_t>(off);
            const bool is_last = (off + chunk == n_tokens);
            for (size_t t = 0; t < chunk; ++t) {
                embed_token(tokens[off + t], hidden_buf_.data() + t * h);
            }
            if (chunk <= cuda::CudaDenseDecoder::kMaxBatch) {
                uint32_t* out_am = (is_last && compute_logits) ? &cuda_argmax_ : nullptr;
                if (auto r = cuda_dec_->step_batch(hidden_buf_.data(), static_cast<uint32_t>(chunk), pcur, nullptr, false, out_am); !r) {
                    return r;
                }
                if (out_am) {
                    cuda_argmax_valid_ = true;
                    cuda_logits_stale_ = true;
                }
            } else {
                if (auto r = cuda_dec_->prefill_prefix(hidden_buf_.data(), static_cast<uint32_t>(chunk), pcur, hidden_buf_.data()); !r) {
                    return r;
                }
                if (is_last && compute_logits) {
                    const float* last_h = hidden_buf_.data() + (chunk - 1) * h;
                    if (auto r = cuda_dec_->step_head(last_h, 1u, nullptr, false, &cuda_argmax_); !r) return r;
                    cuda_argmax_valid_ = true;
                    cuda_logits_stale_ = true;
                }
            }
            off += chunk;
        }
        dev_kv_valid_ = pos0 + static_cast<uint32_t>(n_tokens);
        host_kv_valid_ = (std::min)(host_kv_valid_, pos0);
        if (run_cfg_.enable_timing) {
            timing_.ffn_ms += qpc_now_ms(qpc_freq()) - tc0;
            timing_.total_tokens += n_tokens;
        }
        return {};
    }

    // Whole-model GPU decode & verify/short-batch (< 32 tokens, chunked into <= kMaxBatch = 8).
    if (n_tokens < 32 && cuda_decode_ready()) {
        const double tc0 = run_cfg_.enable_timing ? qpc_now_ms(qpc_freq()) : 0.0;
        if (dev_kv_valid_ < pos0) {
            if (auto r = cuda_dec_->upload_kv(k_cache_, v_cache_, dev_kv_valid_, pos0); !r) return r;
        }
        const bool want_all = all_token_logits && n_tokens > 1;
        if (compute_logits && want_all) {
            verify_logits_buf_.resize(n_tokens * cfg_.vocab_size);
        }
        size_t off = 0;
        while (off < n_tokens) {
            const size_t chunk = (std::min<size_t>)(cuda::CudaDenseDecoder::kMaxBatch, n_tokens - off);
            for (size_t t = 0; t < chunk; ++t) {
                embed_token(tokens[off + t], hidden_buf_.data() + t * cfg_.n_embd);
            }
            const bool need_logits = compute_logits && (want_all || off + chunk == n_tokens);
            float* out_logits = nullptr;
            uint32_t* out_argmax = nullptr;
            if (need_logits) {
                if (want_all) out_logits = verify_logits_buf_.data() + off * cfg_.vocab_size;
                else out_argmax = &cuda_argmax_;
            }
            if (auto r = cuda_dec_->step_batch(hidden_buf_.data(), static_cast<uint32_t>(chunk),
                                               pos0 + static_cast<uint32_t>(off), out_logits, want_all, out_argmax); !r) {
                return r;
            }
            if (out_argmax) {
                cuda_argmax_valid_ = true;
                cuda_logits_stale_ = true;
            }
            off += chunk;
        }
        dev_kv_valid_ = pos0 + static_cast<uint32_t>(n_tokens);
        host_kv_valid_ = (std::min)(host_kv_valid_, pos0);
        if (run_cfg_.enable_timing) {
            timing_.ffn_ms += qpc_now_ms(qpc_freq()) - tc0; // whole step (GPU)
            timing_.total_tokens += n_tokens;
        }
        return {};
    }
    if (cuda_dec_ && host_kv_valid_ < pos0 && dev_kv_valid_ > host_kv_valid_) {
        const uint32_t p1 = (std::min)(pos0, dev_kv_valid_);
        if (auto r = cuda_dec_->download_kv(k_cache_, v_cache_, host_kv_valid_, p1); !r) return r;
    }
    host_kv_valid_ = pos0 + static_cast<uint32_t>(n_tokens);
    dev_kv_valid_ = (std::min)(dev_kv_valid_, pos0);

    if (!gpu_init_attempted_ && n_tokens >= 32) {
        gpu_init_attempted_ = true;
        (void)vk::init_gpu_backend(gpu_, run_cfg_.gpu_mode, jit_, pool_, &load_stats_.gpu_info);
    }

    const bool do_time = run_cfg_.enable_timing;
    uint64_t qpf = 1;
    if (do_time) {
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        qpf = static_cast<uint64_t>(f.QuadPart);
    }
    auto stamp = [&]() -> double { return do_time ? qpc_now_ms(qpf) : 0.0; };

    const size_t h = cfg_.n_embd;
    const size_t ff = cfg_.n_ff;
    const size_t hd = cfg_.head_dim;
    const size_t q_dim = static_cast<size_t>(cfg_.n_head) * hd;
    const size_t kv_dim = static_cast<size_t>(cfg_.n_head_kv) * hd;
    const size_t n_kb_h = h / 32;
    const size_t panel_bytes_h = n_kb_h * 8 * 34;
    const size_t q_panels = q_dim / 8;
    const size_t k_panels = kv_dim / 8;
    const size_t v_panels = kv_dim / 8;
    const size_t total_qkv_panels = q_panels + k_panels + v_panels;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t half_hd = hd / 2;

    // 1. Embeddings
    double t0 = stamp();
    for (size_t t = 0; t < n_tokens; ++t) {
        embed_token(tokens[t], hidden_buf_.data() + t * h);
    }
    if (do_time) timing_.embd_ms += stamp() - t0;

    // Precompute sin/cos tables for n_tokens positions (only once across all 28 layers!)
    std::vector<float> batch_cos, batch_sin;
    if (n_tokens > 1) {
        batch_cos.resize(n_tokens * half_hd);
        batch_sin.resize(n_tokens * half_hd);
        for (size_t t = 0; t < n_tokens; ++t) {
            const float posf = static_cast<float>(pos0 + t);
            for (size_t i = 0; i < half_hd; ++i) {
                const float angle = posf * rope_inv_freq_[i];
                batch_cos[t * half_hd + i] = std::cos(angle);
                batch_sin[t * half_hd + i] = std::sin(angle);
            }
        }
    } else {
        const float posf = static_cast<float>(pos0);
        for (size_t i = 0; i < half_hd; ++i) {
            const float angle = posf * rope_inv_freq_[i];
            rope_cos_[i] = std::cos(angle);
            rope_sin_[i] = std::sin(angle);
        }
    }

    // 2. Decoder layers
    rmsnorm_quantize_q8_f32_avx2(pool_, hidden_buf_.data(), layers_[0].attn_norm, act_h_, n_tokens, h, cfg_.rms_eps);

    for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
        const LayerWeights& lw = layers_[l];

        // QKV projections (act_h_ already prepared cleanly!)
        t0 = stamp();

        if (n_tokens == 1 && jit_.gemv_panel8_multi) {
            const int8_t*  xq = act_h_.qs.data();
            const float*   xd = act_h_.dx.data();
            const int32_t* xs = act_h_.xsum128.data();
            const Q8MatmulTarget qkv_targets[3]{
                {lw.attn_q, q_buf_.data(), q_dim},
                {lw.attn_k, k_buf_.data(), kv_dim},
                {lw.attn_v, v_buf_.data(), kv_dim},
            };
            vk::matmul_q8_0_multi_dispatch(gpu_.get(), jit_, pool_, qkv_targets, 3, act_h_, h);
            (void)xq; (void)xd; (void)xs;
        } else if (n_tokens == 1 && jit_.gemv_panel8) {
            const int8_t*  xq = act_h_.qs.data();
            const float*   xd = act_h_.dx.data();
            const int32_t* xs = act_h_.xsum128.data();
            pool_.parallel_for_range(total_qkv_panels, 1, [&](uint64_t pb, uint64_t pe, uint32_t) {
                for (uint64_t p = pb; p < pe; ++p) {
                    if (p < q_panels) {
                        jit_.gemv_panel8(lw.attn_q + p * panel_bytes_h, xq, xd, xs, q_buf_.data() + p * 8, n_kb_h);
                    } else if (p < q_panels + k_panels) {
                        const uint64_t kp = p - q_panels;
                        jit_.gemv_panel8(lw.attn_k + kp * panel_bytes_h, xq, xd, xs, k_buf_.data() + kp * 8, n_kb_h);
                    } else {
                        const uint64_t vp = p - q_panels - k_panels;
                        jit_.gemv_panel8(lw.attn_v + vp * panel_bytes_h, xq, xd, xs, v_buf_.data() + vp * 8, n_kb_h);
                    }
                }
            });
        } else {
            const Q8MatmulTarget qkv_targets[3]{
                {lw.attn_q, q_buf_.data(), q_dim},
                {lw.attn_k, k_buf_.data(), kv_dim},
                {lw.attn_v, v_buf_.data(), kv_dim},
            };
            vk::matmul_q8_0_multi_dispatch(gpu_.get(), jit_, pool_, qkv_targets, 3, act_h_, h);
        }
        if (do_time) timing_.qkv_ms += stamp() - t0;

        // Per-head Q/K RMSNorm + NeoX RoPE + BF16 KV cache append
        t0 = stamp();
        uint16_t* layer_k = k_cache_ + static_cast<size_t>(l) * kv_layer_elems_;
        uint16_t* layer_v = v_cache_ + static_cast<size_t>(l) * kv_layer_elems_;

        auto process_tok_qk = [&](size_t t) {
            float* qt = q_buf_.data() + t * q_dim;
            float* kt = k_buf_.data() + t * kv_dim;
            const float* vt = v_buf_.data() + t * kv_dim;

            for (uint32_t qh = 0; qh < cfg_.n_head; ++qh) {
                rmsnorm_f32_avx2(qt + qh * hd, lw.attn_q_norm, qt + qh * hd, hd, cfg_.rms_eps);
            }
            for (uint32_t kvh = 0; kvh < cfg_.n_head_kv; ++kvh) {
                rmsnorm_f32_avx2(kt + kvh * hd, lw.attn_k_norm, kt + kvh * hd, hd, cfg_.rms_eps);
            }

            const float* cos_p = (n_tokens > 1) ? (batch_cos.data() + t * half_hd) : rope_cos_.data();
            const float* sin_p = (n_tokens > 1) ? (batch_sin.data() + t * half_hd) : rope_sin_.data();

            auto rope_heads = [&](float* p, uint32_t n_heads) {
                for (uint32_t h_idx = 0; h_idx < n_heads; ++h_idx) {
                    float* vec = p + h_idx * hd;
                    for (size_t i = 0; i + 8 <= half_hd; i += 8) {
                        __m256 x0 = _mm256_loadu_ps(vec + i);
                        __m256 x1 = _mm256_loadu_ps(vec + i + half_hd);
                        __m256 c  = _mm256_loadu_ps(cos_p + i);
                        __m256 s  = _mm256_loadu_ps(sin_p + i);
                        _mm256_storeu_ps(vec + i,           _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
                        _mm256_storeu_ps(vec + i + half_hd, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
                    }
                }
            };
            rope_heads(qt, cfg_.n_head);
            rope_heads(kt, cfg_.n_head_kv);

            const size_t kv_pos = pos0 + t;
            for (uint32_t kvh = 0; kvh < cfg_.n_head_kv; ++kvh) {
                const size_t dst_off = (static_cast<size_t>(kvh) * run_cfg_.max_context + kv_pos) * hd;
                store_bf16_row_avx2(kt + kvh * hd, layer_k + dst_off, hd);
                store_bf16_row_avx2(vt + kvh * hd, layer_v + dst_off, hd);
            }
        };

        if (n_tokens <= 2) {
            for (size_t t = 0; t < n_tokens; ++t) process_tok_qk(t);
        } else {
            pool_.parallel_for_range(n_tokens, 1, [&](uint64_t b, uint64_t e, uint32_t) {
                for (uint64_t t = b; t < e; ++t) process_tok_qk(static_cast<size_t>(t));
            });
        }
        if (do_time) timing_.qk_norm_rope_kv_ms += stamp() - t0;

        // Causal GQA Attention (+ direct in-register Q8 output for M==1 when (hd % 32 == 0))
        const bool fused_attn_q8 = (n_tokens == 1 && (hd % 32) == 0);
        t0 = stamp();
        if (n_tokens == 1) {
            if (fused_attn_q8) act_q_.resize(1, q_dim);
            attn_decode_chunked_avx2(pool_, q_buf_.data(), layer_k, layer_v, attn_out_buf_.data(),
                                     cfg_.n_head, cfg_.n_head_kv, hd, run_cfg_.max_context,
                                     pos0 + 1, attn_scale, fused_attn_q8 ? &act_q_ : nullptr);
        } else if (n_tokens <= 8) {
            // Verify range: run chunked decode kernel so n=1..8 verify is bit-identical to n=1 decode!
            for (size_t t = 0; t < n_tokens; ++t) {
                attn_decode_chunked_avx2(pool_, q_buf_.data() + t * q_dim, layer_k, layer_v,
                                         attn_out_buf_.data() + t * q_dim,
                                         cfg_.n_head, cfg_.n_head_kv, hd, run_cfg_.max_context,
                                         pos0 + t + 1, attn_scale);
            }
        } else {
            attn_prefill_avx2(pool_, q_buf_.data(), layer_k, layer_v, attn_out_buf_.data(),
                              n_tokens, pos0, cfg_.n_head, cfg_.n_head_kv, hd,
                              run_cfg_.max_context, attn_scale);
        }
        if (do_time) timing_.attn_ms += stamp() - t0;

        // Attention output projection + residual + fused FFN RMSNorm->Q8!
        t0 = stamp();
        if (!fused_attn_q8) {
            prepare_q8_activations(attn_out_buf_.data(), n_tokens, q_dim, act_q_, &pool_);
        }
        vk::matmul_q8_0_dispatch(gpu_.get(), jit_, pool_, lw.attn_output, act_q_, proj_buf_.data(), q_dim, h);
        add_rmsnorm_quantize_q8_f32_avx2(pool_, hidden_buf_.data(), proj_buf_.data(), lw.ffn_norm, act_h_,
                                         n_tokens, h, cfg_.rms_eps);
        if (do_time) timing_.o_proj_ms += stamp() - t0;

        // SwiGLU + Down + residual (fusing into next layer's attn_norm or final output_norm when applicable)
        t0 = stamp();
        if (n_tokens == 1 && (ff % 32) == 0 && jit_.gemv_panel8) {
            ffn_swiglu_q8_0_packed_to_q8(jit_, pool_, lw.ffn_gate, lw.ffn_up, act_h_, act_ff_, h, ff);
        } else {
            vk::ffn_swiglu_q8_0_dispatch(gpu_.get(), jit_, pool_, lw.ffn_gate, lw.ffn_up, act_h_, ffn_mid_buf_.data(),
                                         h, ff, ffn_scratch_buf_.data());
            prepare_q8_activations(ffn_mid_buf_.data(), n_tokens, ff, act_ff_, &pool_);
        }
        vk::matmul_q8_0_dispatch(gpu_.get(), jit_, pool_, lw.ffn_down, act_ff_, proj_buf_.data(), ff, h);
        if (l + 1 < cfg_.n_layer) {
            add_rmsnorm_quantize_q8_f32_avx2(pool_, hidden_buf_.data(), proj_buf_.data(), layers_[l + 1].attn_norm,
                                             act_h_, n_tokens, h, cfg_.rms_eps);
        } else if (compute_logits && (n_tokens == 1 || all_token_logits)) {
            add_rmsnorm_quantize_q8_f32_avx2(pool_, hidden_buf_.data(), proj_buf_.data(), output_norm_,
                                             act_h_, n_tokens, h, cfg_.rms_eps);
        } else {
            add_inplace_dispatch(pool_, hidden_buf_.data(), proj_buf_.data(), n_tokens * h, n_tokens);
        }
        if (do_time) timing_.ffn_ms += stamp() - t0;
    }

    // 3. Final RMSNorm + LM Head for requested token(s)
    if (compute_logits) {
        t0 = stamp();
        if (all_token_logits && n_tokens > 1) {
            verify_logits_buf_.resize(n_tokens * cfg_.vocab_size);
            vk::matmul_q8_0_dispatch(gpu_.get(), jit_, pool_, lm_head_ptr_, act_h_, verify_logits_buf_.data(), h, cfg_.vocab_size);
        } else {
            if (n_tokens > 1) {
                const float* last_h = hidden_buf_.data() + (n_tokens - 1) * h;
                rmsnorm_quantize_q8_f32_avx2(pool_, last_h, output_norm_, act_h_, 1, h, cfg_.rms_eps);
            }
            vk::matmul_q8_0_dispatch(gpu_.get(), jit_, pool_, lm_head_ptr_, act_h_, logits_buf_.data(), h, cfg_.vocab_size);
        }
        if (do_time) timing_.lm_head_ms += stamp() - t0;
    }

    if (do_time) timing_.total_tokens += n_tokens;
    return {};
}

const float* Qwen3Model::logits() const {
    if (cuda_logits_stale_ && cuda_dec_) {
        (void)cuda_dec_->download_logits(const_cast<float*>(logits_buf_.data()), 0);
        cuda_logits_stale_ = false;
    }
    return logits_buf_.data();
}

uint32_t Qwen3Model::sample_greedy() const {
    if (cuda_argmax_valid_) return cuda_argmax_;
    return sample_argmax_f32(logits_buf_.data(), cfg_.vocab_size);
}

} // namespace winfer
