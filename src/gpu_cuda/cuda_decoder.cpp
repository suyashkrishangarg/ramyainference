#include "gpu_cuda/cuda_decoder.hpp"
#include "core/packed_format.hpp"
#include "kernels/kquant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace winfer::cuda {

namespace {

size_t mat_bytes(uint32_t rows, uint32_t cols, GGMLType t) {
    if (t == GGMLType::Q8_0) return size_t(rows) * (cols / 32u) * 34ull;
    if (t == GGMLType::F16) return static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::F16, cols, rows));
    if (is_kquant(t)) return (size_t(rows) / 8u) * (cols / 256u) * kq_panel_sb_bytes(t);
    return 0;
}

bool valid_mat_type(uint32_t rows, uint32_t cols, GGMLType t) {
    if (t == GGMLType::Q8_0) return (cols % 32u) == 0 && rows > 0 && cols > 0;
    if (t == GGMLType::F16) return rows > 0 && cols > 0;
    if (is_kquant(t)) return rows > 0 && cols > 0 && (rows % 8u) == 0 && (cols % 256u) == 0;
    return false;
}

bool can_fuse_qkv(const DenseDecoderDesc::Layer& hl) {
    return hl.q_type == hl.k_type && hl.k_type == hl.v_type &&
           (hl.q_type == GGMLType::Q8_0 || is_kquant(hl.q_type));
}

bool can_fuse_gu(const DenseDecoderDesc::Layer& hl) {
    return hl.gate_type == hl.up_type && (hl.gate_type == GGMLType::Q8_0 || is_kquant(hl.gate_type));
}

uint64_t layer_weight_bytes(const DenseDecoderDesc& d, uint32_t l) {
    const auto& L = d.layers[l];
    const uint32_t E = d.n_embd, F = d.n_ff, hd = d.head_dim;
    const uint32_t q_dim = d.n_head * hd, kv_dim = d.n_kv * hd;
    return mat_bytes(q_dim, E, L.q_type) + mat_bytes(kv_dim, E, L.k_type) + mat_bytes(kv_dim, E, L.v_type) +
           mat_bytes(E, q_dim, L.o_type) + mat_bytes(F, E, L.gate_type) + mat_bytes(F, E, L.up_type) +
           mat_bytes(E, F, L.down_type) + (2ull * E + 2ull * hd) * 4ull;
}

bool has_any_kquant(const DenseDecoderDesc& d, uint32_t n_layers) {
    if (is_kquant(d.lm_head_type)) return true;
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& L = d.layers[l];
        if (is_kquant(L.q_type) || is_kquant(L.k_type) || is_kquant(L.v_type) || is_kquant(L.o_type) ||
            is_kquant(L.gate_type) || is_kquant(L.up_type) || is_kquant(L.down_type)) {
            return true;
        }
    }
    return false;
}

bool has_unfused_qkv(const DenseDecoderDesc& d, uint32_t n_layers) {
    for (uint32_t l = 0; l < n_layers; ++l) {
        if (!can_fuse_qkv(d.layers[l])) return true;
    }
    return false;
}

uint64_t fixed_non_layer_bytes(const DenseDecoderDesc& d, uint32_t max_batch, bool any_kq) {
    const uint64_t E = d.n_embd, F = d.n_ff, hd = d.head_dim;
    const uint64_t q_dim = uint64_t(d.n_head) * hd, kv_dim = uint64_t(d.n_kv) * hd;
    const uint64_t qkv_dim = q_dim + 2ull * kv_dim;
    const uint64_t split_floats = uint64_t(CudaDenseDecoder::kAttnSplits) * d.n_head * (hd + 2ull);
    const uint64_t extra_qkv = (has_unfused_qkv(d, d.n_layer) && 2ull * F < qkv_dim) ? (qkv_dim * max_batch * 4ull) : 0ull;
    const uint64_t batch_acts =
        (3ull * E + qkv_dim + q_dim + 2ull * F + F) * max_batch * 4ull + extra_qkv;
    const uint64_t small_acts =
        (split_floats + d.vocab + CudaDenseDecoder::kArgmaxBlocks * 2ull + 1ull) * CudaDenseDecoder::kMaxBatch * 4ull +
        (hd + 64ull) * 4ull;
    const uint64_t q8k_acts = any_kq ? (uint64_t(max_batch) * std::max(E, F) +
                                        uint64_t(max_batch) * (std::max(E, F) / 256ull) * 4ull)
                                     : 0ull;
    return mat_bytes(d.vocab, d.n_embd, d.lm_head_type) + E * 4ull + batch_acts + small_acts + q8k_acts + 8192ull;
}

} // namespace

CudaDenseDecoder::~CudaDenseDecoder() {
    shutdown();
}

Result<void> CudaDenseDecoder::check(CUresult r, const char* what) const {
    if (r == CUDA_SUCCESS) return {};
    return fail(std::string("cuda decode: ") + what + " failed: " + error_string(*api_, r));
}

Result<void> CudaDenseDecoder::supports(const DenseDecoderDesc& d) {
    if (d.n_layer == 0 || d.layers.size() != d.n_layer) return fail("cuda decode: bad layer count");
    if (d.head_dim != 64 && d.head_dim != 128 && d.head_dim != 256) return fail("cuda decode: head_dim must be 64/128/256");
    if (d.n_kv == 0 || d.n_head % d.n_kv != 0) return fail("cuda decode: n_head must be a multiple of n_kv");
    if (d.n_embd % 32 || d.n_ff % 32 || (d.n_head * d.head_dim) % 32) return fail("cuda decode: dims must be multiples of 32");
    if (!d.rope_inv_freq || !d.output_norm || !d.lm_head) return fail("cuda decode: missing tensors");
    if (d.max_ctx == 0) return fail("cuda decode: max_ctx is 0");
    const uint32_t E = d.n_embd, F = d.n_ff, q_dim = d.n_head * d.head_dim, kv_dim = d.n_kv * d.head_dim;
    if (!valid_mat_type(d.vocab, E, d.lm_head_type)) return fail("cuda decode: unsupported lm_head format/shape");
    for (uint32_t l = 0; l < d.n_layer; ++l) {
        const auto& L = d.layers[l];
        if (!valid_mat_type(q_dim, E, L.q_type) || !valid_mat_type(kv_dim, E, L.k_type) ||
            !valid_mat_type(kv_dim, E, L.v_type) || !valid_mat_type(E, q_dim, L.o_type) ||
            !valid_mat_type(F, E, L.gate_type) || !valid_mat_type(F, E, L.up_type) ||
            !valid_mat_type(E, F, L.down_type)) {
            return fail("cuda decode: unsupported layer weight format/shape");
        }
    }
    return {};
}

uint64_t CudaDenseDecoder::vram_bytes(const DenseDecoderDesc& d) {
    if (d.layers.size() != d.n_layer) return 0;
    const uint32_t mb = std::max<uint32_t>(kMaxBatch, d.max_prefill_batch);
    const uint64_t kv_dim = uint64_t(d.n_kv) * d.head_dim;
    const uint64_t kv_per_layer = 2ull * kv_dim * d.max_ctx * 2ull;
    uint64_t sum = fixed_non_layer_bytes(d, mb, has_any_kquant(d, d.n_layer));
    for (uint32_t l = 0; l < d.n_layer; ++l) sum += layer_weight_bytes(d, l) + kv_per_layer;
    return sum;
}

uint32_t CudaDenseDecoder::plan_prefix(CudaBackend& be, const DenseDecoderDesc& d) {
    if (!be.is_ready() || !supports(d)) return 0;
    if (auto r = be.make_current(); !r) return 0;
    size_t free_b = 0, total_b = 0;
    if (be.api()->cuMemGetInfo(&free_b, &total_b) != CUDA_SUCCESS) return 0;
    const uint64_t reserve = d.allow_prefix ? (256ull << 20) : (256ull << 20);
    uint64_t usable = (free_b > reserve) ? (free_b - reserve) : 0ull;
    if (d.vram_budget_cap > 0 && d.vram_budget_cap < usable) usable = d.vram_budget_cap;

    const uint32_t mb = std::max<uint32_t>(kMaxBatch, d.max_prefill_batch);
    const uint64_t fixed = fixed_non_layer_bytes(d, mb, has_any_kquant(d, d.n_layer));
    if (fixed > usable) return 0;
    uint64_t rem = usable - fixed;
    const uint64_t kv_per_layer = 2ull * uint64_t(d.n_kv) * d.head_dim * d.max_ctx * 2ull;
    uint32_t ng = 0;
    for (uint32_t l = 0; l < d.n_layer; ++l) {
        const uint64_t need = layer_weight_bytes(d, l) + kv_per_layer;
        if (need > rem) break;
        rem -= need;
        ++ng;
    }
    return ng;
}

Result<CUdeviceptr> CudaDenseDecoder::alloc(size_t bytes) {
    CUdeviceptr p = 0;
    if (auto r = check(api_->cuMemAlloc(&p, bytes), "cuMemAlloc"); !r) return r.error();
    allocs_.push_back(p);
    alloc_bytes_ += bytes;
    return p;
}

Result<CUdeviceptr> CudaDenseDecoder::upload(const void* host, size_t bytes) {
    auto p = alloc(bytes);
    if (!p) return p;
    if (auto r = check(api_->cuMemcpyHtoDAsync(*p, host, bytes, be_->stream()), "upload"); !r) return r.error();
    return p;
}

Result<void> CudaDenseDecoder::init(CudaBackend& be, const DenseDecoderDesc& d) {
    shutdown();
    if (auto r = supports(d); !r) return r;
    if (!be.is_ready()) return fail("cuda decode: backend not ready");
    be_ = &be;
    api_ = be.api();
    d_ = d;
    max_batch_ = std::max<uint32_t>(kMaxBatch, d.max_prefill_batch);
    if (auto r = be.make_current(); !r) return r;

    be.recompute_cache_budget();
    n_gpu_ = plan_prefix(be, d);
    if (!d.allow_prefix && n_gpu_ < d.n_layer) {
        size_t free_b = 0, total_b = 0;
        api_->cuMemGetInfo(&free_b, &total_b);
        return fail("cuda decode: model needs " + std::to_string(vram_bytes(d) >> 20) + " MiB of VRAM, " +
                    std::to_string(free_b >> 20) + " MiB free");
    }
    if (n_gpu_ == 0) return fail("cuda decode: not enough VRAM for even 1 prefix layer + head");
    any_kq_ = has_any_kquant(d, n_gpu_);

    auto ok = [&]() -> Result<void> {
        for (const char* nm : {"q8p8_gemv", "q8p8_gemv_coop1", "q8p8_gemv_coop4", "q8p8_gemm",
                               "q4k_gemv", "q5k_gemv", "q6k_gemv",
                               "q4k_gemv_coop1", "q5k_gemv_coop1", "q6k_gemv_coop1",
                               "q4k_gemv_coop8", "q5k_gemv_coop8", "q6k_gemv_coop8", "kq_gemv_qkv_coop1",
                               "q4k_gemm", "q5k_gemm", "q6k_gemm",
                               "quantize_q8k_f32", "f16_gemv_coop1", "f16_gemm",
                               "rmsnorm_f32", "add_rmsnorm_f32", "rmsnorm_q8k_f32", "add_rmsnorm_q8k_f32",
                               "add_f32", "qk_norm_rope_kv", "pack_qkv_rows",
                               "attn_combine", "swiglu_f32", "swiglu_q8k_f32", "swiglu_split_f32", "argmax_stage1", "argmax_stage2"}) {
            auto f = be.function(nm);
            if (!f) return f.error();
            CUfunction fn = *f;
            if (!std::strcmp(nm, "q8p8_gemv")) f_gemv_ = fn;
            else if (!std::strcmp(nm, "q8p8_gemv_coop1")) f_gemv_coop1_ = fn;
            else if (!std::strcmp(nm, "q8p8_gemv_coop4")) f_gemv_coop4_ = fn;
            else if (!std::strcmp(nm, "q8p8_gemm")) f_gemm_ = fn;
            else if (!std::strcmp(nm, "q4k_gemv")) f_kq_[0] = fn;
            else if (!std::strcmp(nm, "q5k_gemv")) f_kq_[1] = fn;
            else if (!std::strcmp(nm, "q6k_gemv")) f_kq_[2] = fn;
            else if (!std::strcmp(nm, "q4k_gemv_coop1")) f_kq_coop1_[0] = fn;
            else if (!std::strcmp(nm, "q5k_gemv_coop1")) f_kq_coop1_[1] = fn;
            else if (!std::strcmp(nm, "q6k_gemv_coop1")) f_kq_coop1_[2] = fn;
            else if (!std::strcmp(nm, "q4k_gemv_coop8")) f_kq_coop8_[0] = fn;
            else if (!std::strcmp(nm, "q5k_gemv_coop8")) f_kq_coop8_[1] = fn;
            else if (!std::strcmp(nm, "q6k_gemv_coop8")) f_kq_coop8_[2] = fn;
            else if (!std::strcmp(nm, "kq_gemv_qkv_coop1")) f_kq_qkv_coop1_ = fn;
            else if (!std::strcmp(nm, "q4k_gemm")) f_kq_gemm_[0] = fn;
            else if (!std::strcmp(nm, "q5k_gemm")) f_kq_gemm_[1] = fn;
            else if (!std::strcmp(nm, "q6k_gemm")) f_kq_gemm_[2] = fn;
            else if (!std::strcmp(nm, "quantize_q8k_f32")) f_q8k_quant_ = fn;
            else if (!std::strcmp(nm, "f16_gemv_coop1")) f_f16_gemv_ = fn;
            else if (!std::strcmp(nm, "f16_gemm")) f_f16_gemm_ = fn;
            else if (!std::strcmp(nm, "rmsnorm_f32")) f_rms_ = fn;
            else if (!std::strcmp(nm, "add_rmsnorm_f32")) f_add_rms_ = fn;
            else if (!std::strcmp(nm, "rmsnorm_q8k_f32")) f_rms_q8k_ = fn;
            else if (!std::strcmp(nm, "add_rmsnorm_q8k_f32")) f_add_rms_q8k_ = fn;
            else if (!std::strcmp(nm, "add_f32")) f_add_ = fn;
            else if (!std::strcmp(nm, "qk_norm_rope_kv")) f_qk_ = fn;
            else if (!std::strcmp(nm, "pack_qkv_rows")) f_pack_qkv_ = fn;
            else if (!std::strcmp(nm, "attn_combine")) f_attn_comb_ = fn;
            else if (!std::strcmp(nm, "swiglu_f32")) f_swiglu_ = fn;
            else if (!std::strcmp(nm, "swiglu_q8k_f32")) f_swiglu_q8k_ = fn;
            else if (!std::strcmp(nm, "swiglu_split_f32")) f_swiglu_split_ = fn;
            else if (!std::strcmp(nm, "argmax_stage1")) f_argmax1_ = fn;
            else f_argmax2_ = fn;
        }
        if (be.info().cc_major >= 8) {
            const char* tc_names[3] = {"q4k_gemm_tc", "q5k_gemm_tc", "q6k_gemm_tc"};
            for (int i = 0; i < 3; ++i) {
                auto ftc = be.function(tc_names[i]);
                if (!ftc) return ftc.error();
                f_kq_gemm_tc_[i] = *ftc;
            }
            if (auto fq = be.function("q8p8_gemm_tc")) f_gemm_tc_ = *fq;
        }
        const char* attn_name = d.head_dim == 64 ? "attn_decode_hd64" : d.head_dim == 128 ? "attn_decode_hd128" : "attn_decode_hd256";
        auto fa = be.function(attn_name);
        if (!fa) return fa.error();
        f_attn_ = *fa;
        const char* ap_name = d.head_dim == 64 ? "attn_prefill_hd64" : d.head_dim == 128 ? "attn_prefill_hd128" : "attn_prefill_hd256";
        auto fap = be.function(ap_name);
        if (!fap) return fap.error();
        f_attn_prefill_ = *fap;
        const uint32_t gqa = d.n_head / d.n_kv;
        has_gqa_split_ = (gqa == 2u || gqa == 4u);
        if (has_gqa_split_) {
            const char* sname = (gqa == 2u)
                ? (d.head_dim == 64 ? "attn_gqa2_split_hd64" : d.head_dim == 128 ? "attn_gqa2_split_hd128" : "attn_gqa2_split_hd256")
                : (d.head_dim == 64 ? "attn_gqa4_split_hd64" : d.head_dim == 128 ? "attn_gqa4_split_hd128" : "attn_gqa4_split_hd256");
            auto fs = be.function(sname);
            if (!fs) return fs.error();
            f_attn_split_ = *fs;
        }

        const uint32_t E = d.n_embd, F = d.n_ff, hd = d.head_dim;
        const uint32_t q_dim = d.n_head * hd, kv_dim = d.n_kv * hd;
        CUstream st = be.stream();
        layers_.resize(n_gpu_);
        bool all_q8_ext = (n_gpu_ == d.n_layer) && (max_batch_ == kMaxBatch);
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            const auto& hl = d.layers[l];
            DevLayer& dl = layers_[l];
            auto a = upload(hl.attn_norm, E * 4); if (!a) return a.error(); dl.attn_norm = *a;
            a = upload(hl.ffn_norm, E * 4); if (!a) return a.error(); dl.ffn_norm = *a;
            a = upload(hl.q_norm, hd * 4); if (!a) return a.error(); dl.q_norm = *a;
            a = upload(hl.k_norm, hd * 4); if (!a) return a.error(); dl.k_norm = *a;

            dl.qkv_fused = can_fuse_qkv(hl);
            if (dl.qkv_fused) {
                const size_t qb = mat_bytes(q_dim, E, hl.q_type), kb = mat_bytes(kv_dim, E, hl.k_type);
                a = alloc(qb + 2 * kb); if (!a) return a.error();
                dl.qkv = {*a, hl.q_type};
                if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv.ptr, hl.q, qb, st), "upload q"); !r) return r;
                if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv.ptr + qb, hl.k, kb, st), "upload k"); !r) return r;
                if (auto r = check(api_->cuMemcpyHtoDAsync(dl.qkv.ptr + qb + kb, hl.v, kb, st), "upload v"); !r) return r;
                if (hl.q_type != GGMLType::Q8_0) all_q8_ext = false;
            } else {
                all_q8_ext = false;
                a = upload(hl.q, mat_bytes(q_dim, E, hl.q_type)); if (!a) return a.error(); dl.q = {*a, hl.q_type};
                a = upload(hl.k, mat_bytes(kv_dim, E, hl.k_type)); if (!a) return a.error(); dl.k = {*a, hl.k_type};
                a = upload(hl.v, mat_bytes(kv_dim, E, hl.v_type)); if (!a) return a.error(); dl.v = {*a, hl.v_type};
            }

            a = upload(hl.o, mat_bytes(E, q_dim, hl.o_type)); if (!a) return a.error(); dl.o = {*a, hl.o_type};
            if (hl.o_type != GGMLType::Q8_0) all_q8_ext = false;

            dl.gu_fused = can_fuse_gu(hl);
            if (dl.gu_fused) {
                const size_t gb = mat_bytes(F, E, hl.gate_type);
                a = alloc(2 * gb); if (!a) return a.error();
                dl.gate_up = {*a, hl.gate_type};
                if (auto r = check(api_->cuMemcpyHtoDAsync(dl.gate_up.ptr, hl.gate, gb, st), "upload gate"); !r) return r;
                if (auto r = check(api_->cuMemcpyHtoDAsync(dl.gate_up.ptr + gb, hl.up, gb, st), "upload up"); !r) return r;
                if (hl.gate_type != GGMLType::Q8_0) all_q8_ext = false;
            } else {
                all_q8_ext = false;
                a = upload(hl.gate, mat_bytes(F, E, hl.gate_type)); if (!a) return a.error(); dl.gate = {*a, hl.gate_type};
                a = upload(hl.up, mat_bytes(F, E, hl.up_type)); if (!a) return a.error(); dl.up = {*a, hl.up_type};
            }

            a = upload(hl.down, mat_bytes(E, F, hl.down_type)); if (!a) return a.error(); dl.down = {*a, hl.down_type};
            if (hl.down_type != GGMLType::Q8_0) all_q8_ext = false;
            if (auto r = check(api_->cuStreamSynchronize(st), "sync layer upload"); !r) return r;
        }
        auto a = upload(d.output_norm, E * 4); if (!a) return a.error(); out_norm_ = *a;
        a = upload(d.lm_head, mat_bytes(d.vocab, E, d.lm_head_type)); if (!a) return a.error();
        lm_head_ = {*a, d.lm_head_type};
        if (d.lm_head_type != GGMLType::Q8_0) all_q8_ext = false;
        a = upload(d.rope_inv_freq, hd / 2 * 4); if (!a) return a.error(); inv_freq_ = *a;

        kv_layer_elems_ = size_t(d.n_kv) * d.max_ctx * hd;
        const size_t kv_bytes = kv_layer_elems_ * n_gpu_ * 2;
        a = alloc(kv_bytes); if (!a) return a.error(); k_cache_ = *a;
        a = alloc(kv_bytes); if (!a) return a.error(); v_cache_ = *a;
        if (auto r = check(api_->cuMemsetD8Async(k_cache_, 0, kv_bytes, st), "memset k"); !r) return r;
        if (auto r = check(api_->cuMemsetD8Async(v_cache_, 0, kv_bytes, st), "memset v"); !r) return r;

        const std::pair<CUdeviceptr*, size_t> bufs[] = {
            {&hidden_, size_t(max_batch_) * E}, {&xn_, size_t(max_batch_) * E},
            {&qkv_, size_t(max_batch_) * (size_t(q_dim) + 2 * kv_dim)},
            {&attn_, size_t(max_batch_) * q_dim},
            {&attn_split_, size_t(kMaxBatch) * kAttnSplits * d.n_head * (hd + 2)},
            {&proj_, size_t(max_batch_) * E},
            {&gu_, size_t(max_batch_) * 2 * size_t(F)},
            {&mid_, size_t(max_batch_) * F},
            {&logits_, size_t(kMaxBatch) * d.vocab},
            {&argmax_val_, size_t(kMaxBatch) * kArgmaxBlocks},
            {&argmax_idx_, size_t(kMaxBatch) * kArgmaxBlocks},
            {&argmax_out_, size_t(kMaxBatch)},
            {&pos_, 4}};
        for (const auto& [dst, n] : bufs) {
            a = alloc(n * 4); if (!a) return a.error(); *dst = *a;
        }
        const uint32_t qkv_dim = q_dim + 2u * kv_dim;
        if (has_unfused_qkv(d, n_gpu_) && 2u * F < qkv_dim) {
            a = alloc(size_t(max_batch_) * qkv_dim * 4); if (!a) return a.error(); qkv_tmp_ = *a;
        } else {
            qkv_tmp_ = gu_;
        }
        if (any_kq_) {
            const size_t max_k = std::max(E, F);
            a = alloc(size_t(max_batch_) * max_k); if (!a) return a.error(); q8k_x_ = *a;
            a = alloc(size_t(max_batch_) * (max_k / 256u) * 4); if (!a) return a.error(); q8k_d_ = *a;
        }
        if (auto r = check(api_->cuMemAllocHost(&host_, 64 + size_t(kMaxBatch) * (size_t(E) + d.vocab) * 4), "cuMemAllocHost"); !r) return r;
        host_pos_ = static_cast<uint32_t*>(host_);
        host_argmax_ = host_pos_ + 1;
        host_x_ = reinterpret_cast<float*>(static_cast<char*>(host_) + 64);
        host_logits_ = host_x_ + size_t(kMaxBatch) * E;
        if (auto r = check(api_->cuStreamSynchronize(st), "sync"); !r) return r;

        if (all_q8_ext) {
            const size_t qb = mat_bytes(q_dim, E, GGMLType::Q8_0), kb = mat_bytes(kv_dim, E, GGMLType::Q8_0);
            const size_t gb = mat_bytes(F, E, GGMLType::Q8_0);
            for (uint32_t l = 0; l < n_gpu_; ++l) {
                const auto& hl = d.layers[l];
                const DevLayer& dl = layers_[l];
                be.register_external_weight(hl.q, dl.qkv.ptr, qb);
                be.register_external_weight(hl.k, dl.qkv.ptr + qb, kb);
                be.register_external_weight(hl.v, dl.qkv.ptr + qb + kb, kb);
                be.register_external_weight(hl.o, dl.o.ptr, mat_bytes(E, q_dim, GGMLType::Q8_0));
                be.register_external_weight(hl.gate, dl.gate_up.ptr, gb);
                be.register_external_weight(hl.up, dl.gate_up.ptr + gb, gb);
                be.register_external_weight(hl.down, dl.down.ptr, mat_bytes(E, F, GGMLType::Q8_0));
            }
            be.register_external_weight(d.lm_head, lm_head_.ptr, mat_bytes(d.vocab, E, GGMLType::Q8_0));
        }
        return {};
    }();
    if (!ok) {
        shutdown();
        return ok;
    }
    be.recompute_cache_budget();
    const char* penv = std::getenv("RI_CUDA_PROFILE");
    prof_enabled_ = (penv && penv[0] == '1');
    prof_steps_ = 0;
    prof_ = ProfAccum{};
    if (prof_enabled_) {
        const size_t need_ev = 4 + size_t(n_gpu_) * 9 + 4;
        prof_evs_.resize(need_ev, nullptr);
        for (auto& e : prof_evs_) {
            if (auto r = check(api_->cuEventCreate(&e, 0), "prof event"); !r) {
                shutdown();
                return r;
            }
        }
    }
    ready_ = true;
    return {};
}

void CudaDenseDecoder::destroy_graphs() {
    for (uint32_t i = 0; i < kGraphSlots; ++i) {
        if (exec_[i] && api_->cuGraphExecDestroy) api_->cuGraphExecDestroy(exec_[i]);
        if (graph_[i] && api_->cuGraphDestroy) api_->cuGraphDestroy(graph_[i]);
        exec_[i] = nullptr;
        graph_[i] = nullptr;
        graph_tried_[i] = false;
    }
    graph_ok_ = false;
}

void CudaDenseDecoder::print_profile() const {
    if (!prof_enabled_ || prof_steps_ == 0) return;
    const double n = static_cast<double>(prof_steps_);
    const double kern_sum = (prof_.rms_ms + prof_.qkv_ms + prof_.qk_rope_ms + prof_.attn_ms +
                             prof_.o_ms + prof_.gu_ms + prof_.swiglu_ms + prof_.down_ms + prof_.lm_ms) / n;
    const double xfer_sum = (prof_.h2d_ms + prof_.d2h_ms) / n;
    const double wall = prof_.wall_ms / n;
    std::fprintf(stderr,
        "[cuda_dec prof, %u steps] wall=%.3f ms (%.1f t/s) | kernels=%.3f ms | xfer=%.3f ms (h2d=%.3f d2h=%.3f) | gap=%.3f ms\n"
        "  qkv=%.3f | qk_rope=%.3f | attn=%.3f | o=%.3f | gu=%.3f | swiglu=%.3f | down=%.3f | rms=%.3f | lm=%.3f ms\n",
        prof_steps_, wall, 1000.0 / wall, kern_sum, xfer_sum, prof_.h2d_ms / n, prof_.d2h_ms / n,
        wall - kern_sum - xfer_sum,
        prof_.qkv_ms / n, prof_.qk_rope_ms / n, prof_.attn_ms / n, prof_.o_ms / n,
        prof_.gu_ms / n, prof_.swiglu_ms / n, prof_.down_ms / n, prof_.rms_ms / n, prof_.lm_ms / n);
}

void CudaDenseDecoder::shutdown() {
    if (!api_) return;
    (void)be_->make_current();
    print_profile();
    destroy_graphs();
    for (CUevent e : prof_evs_) if (e) api_->cuEventDestroy(e);
    prof_evs_.clear();
    prof_enabled_ = false;
    prof_steps_ = 0;
    if (be_ && ready_) be_->drop_external_weights();
    for (CUdeviceptr p : allocs_) api_->cuMemFree(p);
    allocs_.clear();
    alloc_bytes_ = 0;
    if (host_) api_->cuMemFreeHost(host_);
    host_ = nullptr;
    host_pos_ = nullptr;
    host_argmax_ = nullptr;
    host_x_ = host_logits_ = nullptr;
    layers_.clear();
    n_gpu_ = 0;
    dispatches_ = 0;
    ready_ = false;
}

Result<void> CudaDenseDecoder::launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                                      unsigned grid_z) {
    ++dispatches_;
    return check(api_->cuLaunchKernel(f, grid_x, grid_y, grid_z, block, 1, 1, 0, be_->stream(), args, nullptr), "launch");
}

Result<void> CudaDenseDecoder::gemv_q8(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k) {
    if (m > kMaxBatch && (f_gemm_tc_ || f_gemm_)) {
        void* args[] = {&x, &w, &y, &m, &n, &k};
        return launch(f_gemm_tc_ ? f_gemm_tc_ : f_gemm_, (n + 63u) / 64u, (m + 63u) / 64u, 256, args);
    }
    const unsigned panels = (n + 7u) / 8u;
    if (panels <= 2048u && k >= 128u && f_gemv_coop1_ && f_gemv_coop4_) {
        if (m == 1u) {
            void* args[] = {&x, &w, &y, &n, &k};
            return launch(f_gemv_coop1_, panels, 1, 128, args);
        }
        for (uint32_t m0 = 0; m0 < m; m0 += 4) {
            uint32_t mc = (m - m0 < 4u) ? (m - m0) : 4u;
            CUdeviceptr xm = x + size_t(m0) * k * 4;
            CUdeviceptr ym = y + size_t(m0) * n * 4;
            void* args[] = {&xm, &w, &ym, &mc, &n, &k};
            if (auto r = launch(f_gemv_coop4_, panels, 1, 128, args); !r) return r;
        }
        return {};
    }
    const unsigned blocks = (panels + 3u) / 4u;
    for (uint32_t m0 = 0; m0 < m; m0 += 4) {
        uint32_t mc = (m - m0 < 4u) ? (m - m0) : 4u;
        CUdeviceptr xm = x + size_t(m0) * k * 4;
        CUdeviceptr ym = y + size_t(m0) * n * 4;
        void* args[] = {&xm, &w, &ym, &mc, &n, &k};
        if (auto r = launch(f_gemv_, blocks, 1, 128, args); !r) return r;
    }
    return {};
}

Result<void> CudaDenseDecoder::gemv_mat(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                                        bool q8k_ready) {
    if (w.type == GGMLType::Q8_0) return gemv_q8(x, w.ptr, y, m, n, k);
    const unsigned panels = (n + 7u) / 8u;
    CUdeviceptr wp = w.ptr;
    if (w.type == GGMLType::F16) {
        if (m == 1u) {
            void* args[] = {&x, &wp, &y, &n, &k};
            return launch(f_f16_gemv_, panels, 1, 128, args);
        }
        void* args[] = {&x, &wp, &y, &m, &n, &k};
        return launch(f_f16_gemm_, panels, m, 128, args);
    }
    // K-quant (Q4_K / Q5_K / Q6_K)
    if (!q8k_ready) {
        void* qargs[] = {&x, &q8k_x_, &q8k_d_, &k};
        if (auto r = launch(f_q8k_quant_, k / 256u, m, 32, qargs); !r) return r;
    }
    const int qi = (w.type == GGMLType::Q4_K) ? 0 : (w.type == GGMLType::Q5_K) ? 1 : 2;
    if (m == 1u) {
        if (panels <= 512u && k >= 2048u && f_kq_coop8_[qi]) {
            void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &n, &k};
            return launch(f_kq_coop8_[qi], panels, 1, 256, args);
        }
        if (panels <= 4096u) {
            void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &n, &k};
            return launch(f_kq_coop1_[qi], panels, 1, 128, args);
        }
        void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &m, &n, &k};
        return launch(f_kq_[qi], (panels + 3u) / 4u, 1, 128, args);
    }
    void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &m, &n, &k};
    if (f_kq_gemm_tc_[qi] && m >= 9u) {
        return launch(f_kq_gemm_tc_[qi], (panels + 7u) / 8u, (m + 63u) / 64u, 256, args);
    }
    return launch(f_kq_gemm_[qi], (panels + 3u) / 4u, (m + 7u) / 8u, 128, args);
}

Result<void> CudaDenseDecoder::enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx, uint32_t phase) {
    CUstream st = be_->stream();
    uint32_t E = d_.n_embd, F = d_.n_ff, hd = d_.head_dim, n_head = d_.n_head, n_kv = d_.n_kv, max_ctx = d_.max_ctx;
    const uint32_t q_dim = n_head * hd, kv_dim = n_kv * hd;
    float eps = d_.rms_eps;
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u)
                                                     : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);

    const uint32_t gi = ((long_ctx ? kMaxBatch : 0u) + (m - 1u)) * 5u + logits_mode;
    size_t ei = 0;
    auto rec = [&]() {
        if (prof_enabled_ && ((phase == 0u && m == 1u && !exec_[gi]) || (phase == 1u && m > kMaxBatch)) && ei < prof_evs_.size())
            api_->cuEventRecord(prof_evs_[ei++], st);
    };

    const bool can_rms_q8k = (m == 1u) && ((E & 255u) == 0u);
    auto layer_qkv_need_q8k = [&](uint32_t l) {
        const DevLayer& L = layers_[l];
        return L.qkv_fused ? is_kquant(L.qkv.type)
                           : (is_kquant(L.q.type) || is_kquant(L.k.type) || is_kquant(L.v.type));
    };
    auto layer_qkv_need_f32 = [&](uint32_t l) {
        const DevLayer& L = layers_[l];
        return L.qkv_fused ? !is_kquant(L.qkv.type)
                           : (!is_kquant(L.q.type) || !is_kquant(L.k.type) || !is_kquant(L.v.type));
    };
    auto layer_gu_need_q8k = [&](uint32_t l) {
        const DevLayer& L = layers_[l];
        return L.gu_fused ? is_kquant(L.gate_up.type) : (is_kquant(L.gate.type) || is_kquant(L.up.type));
    };
    auto layer_gu_need_f32 = [&](uint32_t l) {
        const DevLayer& L = layers_[l];
        return L.gu_fused ? !is_kquant(L.gate_up.type) : (!is_kquant(L.gate.type) || !is_kquant(L.up.type));
    };
    bool x_q8k_ready = false;

    if (phase == 0u || phase == 1u) {
        rec();
        if (m <= kMaxBatch) {
            if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, host_pos_, 4, st), "upload pos"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, size_t(m) * E * 4, st), "upload x"); !r) return r;
        }
        rec();
        {
            CUdeviceptr w = layers_[0].attn_norm;
            if (can_rms_q8k && layer_qkv_need_q8k(0u)) {
                CUdeviceptr yp = layer_qkv_need_f32(0u) ? xn_ : CUdeviceptr(0);
                void* args[] = {&hidden_, &w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_rms_q8k_, 1, 1, 256, args); !r) return r;
                x_q8k_ready = true;
            } else {
                void* args[] = {&hidden_, &w, &xn_, &E, &eps};
                if (auto r = launch(f_rms_, 1, m, norm_threads, args); !r) return r;
            }
            rec();
        }
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            DevLayer& L = layers_[l];
            if (L.qkv_fused) {
                if (auto r = gemv_mat(xn_, L.qkv, qkv_, m, q_dim + 2 * kv_dim, E, x_q8k_ready); !r) return r;
            } else {
                bool kq_done = x_q8k_ready;
                const bool kq_needed = layer_qkv_need_q8k(l);
                if (kq_needed && !kq_done) {
                    uint32_t ek = E;
                    void* qa[] = {&xn_, &q8k_x_, &q8k_d_, &ek};
                    if (auto r = launch(f_q8k_quant_, ek / 256u, m, 32, qa); !r) return r;
                    kq_done = true;
                }
                if (m == 1u && kq_done && is_kquant(L.q.type) && is_kquant(L.k.type) && is_kquant(L.v.type) && f_kq_qkv_coop1_) {
                    auto kqt = [](GGMLType t) -> uint32_t { return t == GGMLType::Q4_K ? 4u : t == GGMLType::Q5_K ? 5u : 6u; };
                    uint32_t tq = kqt(L.q.type), tk = kqt(L.k.type), tv = kqt(L.v.type), qa_q = q_dim, qa_k = kv_dim, ek = E;
                    void* qkva[] = {&q8k_x_, &q8k_d_, &L.q.ptr, &L.k.ptr, &L.v.ptr, &qkv_, &qa_q, &qa_k, &ek, &tq, &tk, &tv};
                    if (auto r = launch(f_kq_qkv_coop1_, (q_dim + 2u * kv_dim) / 8u, 1, 128, qkva); !r) return r;
                } else {
                    CUdeviceptr qdst = (m == 1u) ? qkv_ : qkv_tmp_;
                    if (auto r = gemv_mat(xn_, L.q, qdst, m, q_dim, E, kq_done); !r) return r;
                    if (auto r = gemv_mat(xn_, L.k, qdst + size_t(m) * q_dim * 4, m, kv_dim, E, kq_done); !r) return r;
                    if (auto r = gemv_mat(xn_, L.v, qdst + size_t(m) * (q_dim + kv_dim) * 4, m, kv_dim, E, kq_done); !r) return r;
                }
                if (m > 1u) {
                    uint32_t ma = m, qa = q_dim, kva = kv_dim;
                    void* pa[] = {&qkv_tmp_, &qkv_, &ma, &qa, &kva};
                    if (auto r = launch(f_pack_qkv_, (q_dim + 2 * kv_dim + 255u) / 256u, m, 256, pa); !r) return r;
                }
            }
            rec();
            {
                CUdeviceptr qn = L.q_norm, kn = L.k_norm;
                CUdeviceptr kc = k_cache_ + size_t(l) * kv_layer_elems_ * 2, vc = v_cache_ + size_t(l) * kv_layer_elems_ * 2;
                void* args[] = {&qkv_, &qn, &kn, &inv_freq_, &pos_, &kc, &vc, &n_head, &n_kv, &hd, &max_ctx, &eps};
                if (auto r = launch(f_qk_, n_head + 2 * n_kv, m, hd / 2, args); !r) return r;
                rec();
                if (long_ctx && m <= kMaxBatch) {
                    uint32_t ns = kAttnSplits;
                    void* aargs[] = {&qkv_, &kc, &vc, &attn_, &attn_split_, &pos_, &n_head, &n_kv, &max_ctx, &scale, &ns};
                    if (auto r = launch(f_attn_split_, n_kv, m, 256, aargs, ns); !r) return r;
                    void* cargs[] = {&attn_split_, &attn_, &pos_, &n_head, &hd, &ns};
                    if (auto r = launch(f_attn_comb_, n_head, m, hd, cargs); !r) return r;
                } else if (m > kMaxBatch && f_attn_prefill_ && (n_head / n_kv) <= 16u && (16u % (n_head / n_kv)) == 0u) {
                    const uint32_t bq = 32u / (n_head / n_kv);
                    uint32_t ma = m;
                    void* aargs[] = {&qkv_, &kc, &vc, &attn_, &pos_, &ma, &n_head, &n_kv, &max_ctx, &scale};
                    if (auto r = launch(f_attn_prefill_, n_kv, (m + bq - 1u) / bq, 512, aargs); !r) return r;
                } else {
                    void* aargs[] = {&qkv_, &kc, &vc, &attn_, &pos_, &n_head, &n_kv, &max_ctx, &scale};
                    if (auto r = launch(f_attn_, n_head, m, 512, aargs); !r) return r;
                }
                rec();
            }
            if (auto r = gemv_mat(attn_, L.o, proj_, m, E, q_dim); !r) return r;
            rec();
            bool gu_q8k_ready = false;
            {
                CUdeviceptr w = L.ffn_norm;
                if (can_rms_q8k && layer_gu_need_q8k(l)) {
                    CUdeviceptr yp = layer_gu_need_f32(l) ? xn_ : CUdeviceptr(0);
                    void* args[] = {&hidden_, &proj_, &w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                    if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
                    gu_q8k_ready = true;
                } else {
                    void* args[] = {&hidden_, &proj_, &w, &xn_, &E, &eps};
                    if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
                }
                rec();
            }
            if (L.gu_fused) {
                if (auto r = gemv_mat(xn_, L.gate_up, gu_, m, 2 * F, E, gu_q8k_ready); !r) return r;
            } else {
                bool kq_done = gu_q8k_ready;
                if (layer_gu_need_q8k(l) && !kq_done) {
                    uint32_t ek = E;
                    void* qa[] = {&xn_, &q8k_x_, &q8k_d_, &ek};
                    if (auto r = launch(f_q8k_quant_, ek / 256u, m, 32, qa); !r) return r;
                    kq_done = true;
                }
                if (auto r = gemv_mat(xn_, L.gate, gu_, m, F, E, kq_done); !r) return r;
                if (auto r = gemv_mat(xn_, L.up, gu_ + size_t(m) * F * 4, m, F, E, kq_done); !r) return r;
            }
            rec();
            bool down_q8k_ready = false;
            if (m == 1u && ((F & 255u) == 0u) && is_kquant(L.down.type)) {
                void* args[] = {&gu_, &q8k_x_, &q8k_d_, &F};
                if (auto r = launch(f_swiglu_q8k_, F / 256u, 1, 256, args); !r) return r;
                down_q8k_ready = true;
            } else if (L.gu_fused || m == 1u) {
                void* args[] = {&gu_, &mid_, &F};
                if (auto r = launch(f_swiglu_, (F + 255) / 256, m, 256, args); !r) return r;
            } else {
                CUdeviceptr up_ptr = gu_ + size_t(m) * F * 4;
                void* args[] = {&gu_, &up_ptr, &mid_, &F};
                if (auto r = launch(f_swiglu_split_, (F + 255) / 256, m, 256, args); !r) return r;
            }
            rec();
            if (auto r = gemv_mat(mid_, L.down, proj_, m, E, F, down_q8k_ready); !r) return r;
            rec();
            x_q8k_ready = false;
            if (l + 1 < n_gpu_) {
                CUdeviceptr w = layers_[l + 1].attn_norm;
                if (can_rms_q8k && layer_qkv_need_q8k(l + 1)) {
                    CUdeviceptr yp = layer_qkv_need_f32(l + 1) ? xn_ : CUdeviceptr(0);
                    void* args[] = {&hidden_, &proj_, &w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                    if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
                    x_q8k_ready = true;
                } else {
                    void* args[] = {&hidden_, &proj_, &w, &xn_, &E, &eps};
                    if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
                }
            } else if (phase == 0u) {
                CUdeviceptr onw = out_norm_;
                if (can_rms_q8k && is_kquant(lm_head_.type) && logits_mode != 0u) {
                    CUdeviceptr yp = CUdeviceptr(0);
                    void* args[] = {&hidden_, &proj_, &onw, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                    if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
                    x_q8k_ready = true;
                } else {
                    void* args[] = {&hidden_, &proj_, &onw, &xn_, &E, &eps};
                    if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
                }
            } else {
                uint32_t n_arg = E;
                void* args[] = {&hidden_, &proj_, &n_arg};
                if (auto r = launch(f_add_, 1, m, 256, args); !r) return r;
            }
            rec();
        }
        if (phase == 1u) {
            if (m <= kMaxBatch) {
                if (auto r = check(api_->cuMemcpyDtoHAsync(host_x_, hidden_, size_t(m) * E * 4, st), "download prefix hidden"); !r) return r;
            }
            return {};
        }
    }

    if (logits_mode != 0u) {
        const bool want_all = (logits_mode == 2u || logits_mode == 4u) && m > 1u;
        const bool argmax_only = (logits_mode == 3u || logits_mode == 4u);
        uint32_t lm_m = want_all ? m : 1u;
        CUdeviceptr lm_x = xn_;
        bool lm_q8k_ready = (phase == 0u) && x_q8k_ready;
        if (phase == 2u) {
            if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, size_t(lm_m) * E * 4, st), "upload head x"); !r) return r;
            CUdeviceptr onw = out_norm_;
            if (lm_m == 1u && ((E & 255u) == 0u) && is_kquant(lm_head_.type)) {
                CUdeviceptr yp = CUdeviceptr(0);
                void* rargs[] = {&hidden_, &onw, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_rms_q8k_, 1, 1, 256, rargs); !r) return r;
                lm_q8k_ready = true;
            } else {
                void* rargs[] = {&hidden_, &onw, &xn_, &E, &eps};
                if (auto r = launch(f_rms_, 1, lm_m, norm_threads, rargs); !r) return r;
            }
        } else {
            lm_x = want_all ? xn_ : (xn_ + size_t(m - 1u) * E * 4);
            if (want_all) lm_q8k_ready = false;
        }
        if (auto r = gemv_mat(lm_x, lm_head_, logits_, lm_m, d_.vocab, E, lm_q8k_ready); !r) return r;
        if (argmax_only) {
            uint32_t v = d_.vocab, nb = kArgmaxBlocks;
            void* a1[] = {&logits_, &argmax_val_, &argmax_idx_, &v, &nb};
            if (auto r = launch(f_argmax1_, nb, lm_m, 256, a1); !r) return r;
            void* a2[] = {&argmax_val_, &argmax_idx_, &argmax_out_, &nb};
            if (auto r = launch(f_argmax2_, 1, lm_m, 256, a2); !r) return r;
            rec();
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_argmax_, argmax_out_, size_t(lm_m) * 4, st), "download argmax"); !r) return r;
            rec();
        } else {
            rec();
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_, size_t(lm_m) * d_.vocab * 4, st), "download logits"); !r) return r;
            rec();
        }
    }
    return {};
}

Result<void> CudaDenseDecoder::step(const float* x, uint32_t pos, float* logits) {
    return step_batch(x, 1, pos, logits, false, nullptr);
}

Result<void> CudaDenseDecoder::step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                                          bool all_token_logits, uint32_t* out_argmax) {
    if (n_tokens == 0) return {};
    if (!ready_) return fail("cuda decode: not initialized");
    if (n_gpu_ < d_.n_layer) return fail("cuda decode: step_batch requires all layers in VRAM");
    if (n_tokens > kMaxBatch) return fail("cuda decode: batch size exceeds kMaxBatch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda decode: position beyond max_ctx");
    if (auto r = be_->make_current(); !r) return r;
    std::memcpy(host_x_, x, size_t(n_tokens) * d_.n_embd * 4);
    *host_pos_ = pos0;
    const bool want_all = all_token_logits && n_tokens > 1u;
    const uint32_t mode = logits ? (want_all ? 2u : 1u) : (out_argmax ? (want_all ? 4u : 3u) : 0u);
    const bool long_ctx = has_gqa_split_ && (pos0 + n_tokens >= kLongCtxThresh);
    const uint32_t gi = ((long_ctx ? kMaxBatch : 0u) + (n_tokens - 1u)) * 5u + mode;
    CUstream st = be_->stream();

    const char* env = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_allowed = !prof_enabled_ && !(env && env[0] == '0') && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
                                api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch;
    if (graphs_allowed && !graph_tried_[gi]) {
        graph_tried_[gi] = true;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, mode, long_ctx, 0u);
            CUgraph g = nullptr;
            const CUresult ec = api_->cuStreamEndCapture(st, &g);
            if (er && ec == CUDA_SUCCESS && g) {
                CUgraphExec ex = nullptr;
                if (api_->cuGraphInstantiateWithFlags(&ex, g, 0) == CUDA_SUCCESS && ex) {
                    graph_[gi] = g;
                    exec_[gi] = ex;
                    graph_ok_ = true;
                } else {
                    api_->cuGraphDestroy(g);
                }
            } else if (g) {
                api_->cuGraphDestroy(g);
            }
        }
    }
    const auto t0_wall = prof_enabled_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, mode, long_ctx, 0u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "sync step"); !r) return r;
    if (prof_enabled_ && n_tokens == 1u && !exec_[gi]) {
        const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_wall).count();
        prof_.wall_ms += wms;
        auto dt = [&](size_t a, size_t b) {
            float ms = 0.0f;
            api_->cuEventElapsedTime(&ms, prof_evs_[a], prof_evs_[b]);
            return double(ms);
        };
        size_t ei = 0;
        prof_.h2d_ms += dt(ei, ei + 1); ei += 1;
        prof_.rms_ms += dt(ei, ei + 1); ei += 1;
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            prof_.qkv_ms += dt(ei, ei + 1); ei += 1;
            prof_.qk_rope_ms += dt(ei, ei + 1); ei += 1;
            prof_.attn_ms += dt(ei, ei + 1); ei += 1;
            prof_.o_ms += dt(ei, ei + 1); ei += 1;
            prof_.rms_ms += dt(ei, ei + 1); ei += 1;
            prof_.gu_ms += dt(ei, ei + 1); ei += 1;
            prof_.swiglu_ms += dt(ei, ei + 1); ei += 1;
            prof_.down_ms += dt(ei, ei + 1); ei += 1;
            prof_.rms_ms += dt(ei, ei + 1); ei += 1;
        }
        if (mode != 0u) {
            prof_.lm_ms += dt(ei, ei + 1); ei += 1;
            prof_.d2h_ms += dt(ei, ei + 1); ei += 1;
        }
        ++prof_steps_;
    }
    if (logits) {
        const size_t out_rows = want_all ? n_tokens : 1u;
        std::memcpy(logits, host_logits_, out_rows * d_.vocab * 4);
    } else if (out_argmax) {
        const size_t out_rows = want_all ? n_tokens : 1u;
        std::memcpy(out_argmax, host_argmax_, out_rows * sizeof(uint32_t));
    }
    return {};
}

Result<void> CudaDenseDecoder::step_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden) {
    if (n_tokens == 0) return {};
    if (!ready_) return fail("cuda decode: not initialized");
    if (n_tokens > kMaxBatch) return fail("cuda decode: step_prefix batch exceeds kMaxBatch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda decode: position beyond max_ctx");
    if (auto r = be_->make_current(); !r) return r;
    std::memcpy(host_x_, x, size_t(n_tokens) * d_.n_embd * 4);
    *host_pos_ = pos0;
    const bool long_ctx = has_gqa_split_ && (pos0 + n_tokens >= kLongCtxThresh);
    const uint32_t gi = kMaxBatch * 10u + (long_ctx ? kMaxBatch : 0u) + (n_tokens - 1u);
    CUstream st = be_->stream();
    const char* env = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_allowed = !(env && env[0] == '0') && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
                                api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch;
    if (graphs_allowed && !graph_tried_[gi]) {
        graph_tried_[gi] = true;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, 0u, long_ctx, 1u);
            CUgraph g = nullptr;
            const CUresult ec = api_->cuStreamEndCapture(st, &g);
            if (er && ec == CUDA_SUCCESS && g) {
                CUgraphExec ex = nullptr;
                if (api_->cuGraphInstantiateWithFlags(&ex, g, 0) == CUDA_SUCCESS && ex) {
                    graph_[gi] = g;
                    exec_[gi] = ex;
                    graph_ok_ = true;
                } else {
                    api_->cuGraphDestroy(g);
                }
            } else if (g) {
                api_->cuGraphDestroy(g);
            }
        }
    }
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch prefix"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, 0u, long_ctx, 1u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "sync prefix"); !r) return r;
    std::memcpy(out_hidden, host_x_, size_t(n_tokens) * d_.n_embd * 4);
    return {};
}

Result<void> CudaDenseDecoder::step_head(const float* hidden, uint32_t n_tokens, float* logits,
                                         bool all_token_logits, uint32_t* out_argmax) {
    if (n_tokens == 0) return {};
    if (!ready_) return fail("cuda decode: not initialized");
    if (n_tokens > kMaxBatch) return fail("cuda decode: step_head batch exceeds kMaxBatch");
    if (auto r = be_->make_current(); !r) return r;
    const bool want_all = all_token_logits && n_tokens > 1u;
    const uint32_t mode = logits ? (want_all ? 2u : 1u) : (out_argmax ? (want_all ? 4u : 3u) : 1u);
    const uint32_t lm_m = want_all ? n_tokens : 1u;
    const float* src = want_all ? hidden : (hidden + size_t(n_tokens - 1u) * d_.n_embd);
    std::memcpy(host_x_, src, size_t(lm_m) * d_.n_embd * 4);
    const uint32_t gi = kMaxBatch * 12u + (lm_m - 1u) * 4u + (mode - 1u);
    CUstream st = be_->stream();
    const char* env = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_allowed = !(env && env[0] == '0') && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
                                api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch;
    if (graphs_allowed && !graph_tried_[gi]) {
        graph_tried_[gi] = true;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, mode, false, 2u);
            CUgraph g = nullptr;
            const CUresult ec = api_->cuStreamEndCapture(st, &g);
            if (er && ec == CUDA_SUCCESS && g) {
                CUgraphExec ex = nullptr;
                if (api_->cuGraphInstantiateWithFlags(&ex, g, 0) == CUDA_SUCCESS && ex) {
                    graph_[gi] = g;
                    exec_[gi] = ex;
                    graph_ok_ = true;
                } else {
                    api_->cuGraphDestroy(g);
                }
            } else if (g) {
                api_->cuGraphDestroy(g);
            }
        }
    }
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch head"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, mode, false, 2u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "sync head"); !r) return r;
    if (logits) {
        std::memcpy(logits, host_logits_, size_t(lm_m) * d_.vocab * 4);
    } else if (out_argmax) {
        std::memcpy(out_argmax, host_argmax_, size_t(lm_m) * sizeof(uint32_t));
    }
    return {};
}

Result<void> CudaDenseDecoder::prefill_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden) {
    if (n_tokens == 0) return {};
    if (!ready_) return fail("cuda decode: not initialized");
    if (n_tokens > max_batch_) return fail("cuda decode: prefill batch exceeds max_prefill_batch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda decode: position beyond max_ctx");
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    *host_pos_ = pos0;
    if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, host_pos_, 4, st), "upload prefill pos"); !r) return r;
    if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, x, size_t(n_tokens) * d_.n_embd * 4, st), "upload prefill x"); !r) return r;
    if (auto r = enqueue_step(n_tokens, 0u, false, 1u); !r) return r;
    if (auto r = check(api_->cuMemcpyDtoHAsync(out_hidden, hidden_, size_t(n_tokens) * d_.n_embd * 4, st), "download prefill hidden"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(st), "sync prefill"); !r) return r;
    if (prof_enabled_ && n_tokens > kMaxBatch) {
        auto dt = [&](size_t a, size_t b) { float ms = 0.0f; api_->cuEventElapsedTime(&ms, prof_evs_[a], prof_evs_[b]); return double(ms); };
        size_t ei = 1;
        double rms = dt(ei, ei + 1); ei += 1;
        double qkv = 0, qkr = 0, att = 0, o = 0, gu = 0, sw = 0, dn = 0;
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            qkv += dt(ei, ei + 1); ++ei; qkr += dt(ei, ei + 1); ++ei; att += dt(ei, ei + 1); ++ei;
            o   += dt(ei, ei + 1); ++ei; rms += dt(ei, ei + 1); ++ei; gu  += dt(ei, ei + 1); ++ei;
            sw  += dt(ei, ei + 1); ++ei; dn  += dt(ei, ei + 1); ++ei; rms += dt(ei, ei + 1); ++ei;
        }
        const double tot = qkv + qkr + att + o + gu + sw + dn + rms;
        std::fprintf(stderr, "[cuda_dec prefill M=%u pos=%u] total=%.2f ms | qkv=%.2f qk_rope=%.2f attn=%.2f o=%.2f gu=%.2f sw=%.2f down=%.2f rms=%.2f ms\n",
                     n_tokens, pos0, tot, qkv, qkr, att, o, gu, sw, dn, rms);
    }
    return {};
}

Result<void> CudaDenseDecoder::download_logits(float* dst, uint32_t row) const {
    if (!ready_) return fail("cuda decode: not initialized");
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t bytes = size_t(d_.vocab) * 4;
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_ + size_t(row) * bytes, bytes, st), "lazy download logits"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(st), "sync lazy logits"); !r) return r;
    std::memcpy(dst, host_logits_, bytes);
    return {};
}

Result<void> CudaDenseDecoder::upload_kv(const uint16_t* k_host, const uint16_t* v_host, uint32_t p0, uint32_t p1) {
    if (!ready_ || p1 <= p0) return {};
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t hd = d_.head_dim, bytes = size_t(p1 - p0) * hd * 2;
    for (uint32_t l = 0; l < n_gpu_; ++l) {
        for (uint32_t h = 0; h < d_.n_kv; ++h) {
            const size_t off = (size_t(l) * kv_layer_elems_ + (size_t(h) * d_.max_ctx + p0) * hd);
            if (auto r = check(api_->cuMemcpyHtoDAsync(k_cache_ + off * 2, k_host + off, bytes, st), "upload k"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(v_cache_ + off * 2, v_host + off, bytes, st), "upload v"); !r) return r;
        }
    }
    return check(api_->cuStreamSynchronize(st), "sync kv upload");
}

Result<void> CudaDenseDecoder::download_kv(uint16_t* k_host, uint16_t* v_host, uint32_t p0, uint32_t p1) {
    if (!ready_ || p1 <= p0) return {};
    if (auto r = be_->make_current(); !r) return r;
    CUstream st = be_->stream();
    const size_t hd = d_.head_dim, bytes = size_t(p1 - p0) * hd * 2;
    for (uint32_t l = 0; l < n_gpu_; ++l) {
        for (uint32_t h = 0; h < d_.n_kv; ++h) {
            const size_t off = (size_t(l) * kv_layer_elems_ + (size_t(h) * d_.max_ctx + p0) * hd);
            if (auto r = check(api_->cuMemcpyDtoHAsync(k_host + off, k_cache_ + off * 2, bytes, st), "download k"); !r) return r;
            if (auto r = check(api_->cuMemcpyDtoHAsync(v_host + off, v_cache_ + off * 2, bytes, st), "download v"); !r) return r;
        }
    }
    return check(api_->cuStreamSynchronize(st), "sync kv download");
}

} // namespace winfer::cuda
