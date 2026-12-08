#include "gpu_cuda/qwen35_decoder.hpp"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "core/packed_format.hpp"
#include "kernels/kquant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace winfer::cuda {

namespace {

void release_mapped_host_pages(const void* host, size_t bytes) {
#ifdef _WIN32
    if (!host || bytes == 0) return;
    MEMORY_BASIC_INFORMATION info{};
    if (VirtualQuery(host, &info, sizeof(info)) && info.Type == MEM_MAPPED && info.Protect == PAGE_READONLY) {
        (void)VirtualUnlock(const_cast<void*>(host), bytes);
    }
#else
    (void)host; (void)bytes;
#endif
}

bool is_pq2(GGMLType t) {
    return t == GGMLType::PQ2_0 || t == GGMLType::PTQ1_0;
}

size_t mat_bytes(uint32_t rows, uint32_t cols, GGMLType t) {
    if (t == GGMLType::Q8_0) return size_t(rows) * (cols / 32u) * 34ull;
    if (is_pq2(t)) return size_t(rows) * (cols / 128u) * 34ull;
    if (t == GGMLType::F16) return static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::F16, cols, rows));
    if (t == GGMLType::F32) return size_t(rows) * cols * 4ull;
    if (is_kquant(t)) return (size_t(rows) / 8u) * (cols / 256u) * kq_panel_sb_bytes(t);
    return 0;
}

bool valid_mat_type(uint32_t rows, uint32_t cols, GGMLType t) {
    if (t == GGMLType::Q8_0) return (cols % 32u) == 0 && rows > 0 && cols > 0;
    if (is_pq2(t)) return (cols % 128u) == 0 && rows > 0 && cols > 0;
    if (t == GGMLType::F16) return rows > 0 && cols > 0;
    if (is_kquant(t)) return rows > 0 && cols > 0 && (rows % 8u) == 0 && (cols % 256u) == 0;
    return false;
}

bool can_fuse_q8_pair(uint32_t rows_a, GGMLType ta, uint32_t rows_b, GGMLType tb) {
    return ta == tb && (ta == GGMLType::Q8_0 || is_kquant(ta) || is_pq2(ta) || ta == GGMLType::F32) &&
           ((rows_a % 8u) == 0u) && ((rows_b % 8u) == 0u);
}

bool can_fuse_qkv(const Qwen35DecoderDesc& d, const Qwen35DecoderDesc::Layer& hl) {
    const uint32_t q_rows = (hl.gated_q ? 2u : 1u) * d.n_head * d.head_dim;
    const uint32_t kv_rows = d.n_kv * d.head_dim;
    return hl.q_type == hl.k_type && hl.k_type == hl.v_type &&
           (hl.q_type == GGMLType::Q8_0 || is_kquant(hl.q_type) || is_pq2(hl.q_type)) &&
           ((q_rows % 8u) == 0u) && ((kv_rows % 8u) == 0u);
}

bool can_fuse_qkv_z(const Qwen35DecoderDesc& d, const Qwen35DecoderDesc::Layer& hl) {
    return hl.qkv_type == hl.z_type && is_pq2(hl.qkv_type) &&
           ((d.ssm_conv_channels % 8u) == 0u) && ((d.ssm_d_inner % 8u) == 0u);
}

bool can_fuse_gdn_all(const Qwen35DecoderDesc& d, const Qwen35DecoderDesc::Layer& hl) {
    return hl.qkv_type == GGMLType::Q8_0 && hl.z_type == GGMLType::Q8_0 &&
           hl.alpha_type == GGMLType::Q8_0 && hl.beta_type == GGMLType::Q8_0 &&
           ((d.ssm_conv_channels % 8u) == 0u) && ((d.ssm_d_inner % 8u) == 0u) &&
           ((d.ssm_dt_rank % 8u) == 0u);
}

bool can_fuse_gu(uint32_t F, const Qwen35DecoderDesc::Layer& hl) {
    return can_fuse_q8_pair(F, hl.gate_type, F, hl.up_type);
}

uint32_t kq_kind(GGMLType t) {
    return (t == GGMLType::Q4_K) ? 4u : (t == GGMLType::Q5_K) ? 5u : 6u;
}

float f16_to_f32_host(uint16_t h) {
    const uint32_t s = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t out = 0;
    if (e == 0u) {
        if (m == 0u) out = s;
        else {
            uint32_t ee = 127u - 14u, mm = m;
            while ((mm & 0x0400u) == 0u) { mm <<= 1; --ee; }
            out = s | (ee << 23) | ((mm & 0x03FFu) << 13);
        }
    } else if (e == 31u) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

float bf16_to_f32_host(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint64_t layer_weight_and_state_bytes(const Qwen35DecoderDesc& d, uint32_t l) {
    const auto& L = d.layers[l];
    const uint32_t E = d.n_embd, hd = d.head_dim;
    const uint32_t F_sh = d.moe ? d.n_ff_shexp : d.n_ff;
    const uint32_t q_dim = d.n_head * hd, kv_dim = d.n_kv * hd;
    uint64_t w = 2ull * E * 4ull;
    if (!d.moe || L.has_shexp) {
        w += mat_bytes(F_sh, E, L.gate_type) + mat_bytes(F_sh, E, L.up_type) +
             mat_bytes(E, F_sh, L.down_type);
        if (L.shexp_gate_inp) w += uint64_t(E) * 4ull;
    }
    if (L.is_recr) {
        const uint32_t C = d.ssm_conv_channels, Di = d.ssm_d_inner, Hv = d.ssm_dt_rank, S = d.ssm_d_state;
        w += mat_bytes(C, E, L.qkv_type) + mat_bytes(Di, E, L.z_type) +
             mat_bytes(Hv, E, L.alpha_type) + mat_bytes(Hv, E, L.beta_type) +
             mat_bytes(E, Di, L.ssm_out_type);
        w += (2ull * Hv + 4ull * C + S) * 4ull;
        const uint64_t state = (uint64_t(d.ssm_conv_kernel - 1u) * C + uint64_t(Hv) * S * S) * 4ull;
        return w + state;
    } else {
        const uint32_t q_rows = L.gated_q ? 2u * q_dim : q_dim;
        w += mat_bytes(q_rows, E, L.q_type) + mat_bytes(kv_dim, E, L.k_type) +
             mat_bytes(kv_dim, E, L.v_type) + mat_bytes(E, q_dim, L.o_type) + 2ull * hd * 4ull;
        const uint64_t kv = 2ull * kv_dim * d.max_ctx * 2ull;
        return w + kv;
    }
}

bool has_any_kquant(const Qwen35DecoderDesc& d, uint32_t n_layers) {
    if (is_kquant(d.lm_head_type)) return true;
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& L = d.layers[l];
        if ((!d.moe || L.has_shexp) && (is_kquant(L.gate_type) || is_kquant(L.up_type) || is_kquant(L.down_type))) return true;
        if (L.is_recr) {
            if (is_kquant(L.qkv_type) || is_kquant(L.z_type) || is_kquant(L.alpha_type) ||
                is_kquant(L.beta_type) || is_kquant(L.ssm_out_type)) return true;
        } else {
            if (is_kquant(L.q_type) || is_kquant(L.k_type) || is_kquant(L.v_type) || is_kquant(L.o_type)) return true;
        }
    }
    return false;
}

bool has_any_pq2(const Qwen35DecoderDesc& d, uint32_t n_layers) {
    if (is_pq2(d.lm_head_type)) return true;
    for (uint32_t l = 0; l < n_layers; ++l) {
        const auto& L = d.layers[l];
        if ((!d.moe || L.has_shexp) && (is_pq2(L.gate_type) || is_pq2(L.up_type) || is_pq2(L.down_type))) return true;
        if (L.is_recr) {
            if (is_pq2(L.qkv_type) || is_pq2(L.z_type) || is_pq2(L.alpha_type) ||
                is_pq2(L.beta_type) || is_pq2(L.ssm_out_type)) return true;
        } else {
            if (is_pq2(L.q_type) || is_pq2(L.k_type) || is_pq2(L.v_type) || is_pq2(L.o_type)) return true;
        }
    }
    return false;
}

bool has_unfused_full_attn(const Qwen35DecoderDesc& d, uint32_t n_layers) {
    for (uint32_t l = 0; l < n_layers; ++l) {
        if (!d.layers[l].is_recr && !can_fuse_qkv(d, d.layers[l])) return true;
    }
    return false;
}

struct ScratchLayout {
    size_t a_elems = 0;
    size_t b_elems = 0;
    size_t c_elems = 0;
    size_t d_elems = 0;
    size_t q8k_max_k = 0;
};

ScratchLayout compute_scratch_layout(const Qwen35DecoderDesc& d) {
    const size_t E = d.n_embd, F = d.moe ? (std::max)(d.n_ff_shexp, d.n_ff_exp) : d.n_ff, hd = d.head_dim;
    const size_t q_dim = size_t(d.n_head) * hd, kv_dim = size_t(d.n_kv) * hd;
    const size_t C = d.ssm_conv_channels, Di = d.ssm_d_inner, Hv = d.ssm_dt_rank;
    const size_t qkv_full_max = 2u * q_dim + 2u * kv_dim;
    ScratchLayout s;
    s.a_elems = (std::max)({size_t(2u) * F, C + Di + 2u * Hv, qkv_full_max});
    s.b_elems = (std::max)({C, q_dim + 2u * kv_dim, F});
    s.c_elems = (std::max)(Di, q_dim);
    const bool need_qkv_pack = has_unfused_full_attn(d, d.n_layer);
    s.d_elems = (std::max)({q_dim, 2u * Hv, need_qkv_pack ? qkv_full_max : 0});
    s.q8k_max_k = (std::max)({E, F, Di, q_dim});
    return s;
}

uint64_t fixed_non_layer_bytes(const Qwen35DecoderDesc& d, uint32_t max_batch, bool any_kq, bool any_pq2) {
    const ScratchLayout s = compute_scratch_layout(d);
    const uint64_t E = d.n_embd, F = d.moe ? d.n_ff_shexp : d.n_ff, hd = d.head_dim;
    const uint64_t Di = d.ssm_d_inner, q_dim = uint64_t(d.n_head) * hd;
    const uint64_t split_floats = uint64_t(CudaQwen35Decoder::kAttnSplits) * d.n_head * (hd + 2ull);
    const uint64_t batch_acts = (3ull * E + s.a_elems + s.b_elems + s.c_elems + s.d_elems) * max_batch * 4ull;
    const uint64_t small_acts = (split_floats + d.vocab + CudaQwen35Decoder::kArgmaxBlocks * 2ull + 1ull) *
                                CudaQwen35Decoder::kMaxBatch * 4ull + (d.rotary_dim / 2ull + 64ull) * 4ull;
    const uint64_t q8_d_elems = any_pq2 ? (s.q8k_max_k / 32ull) : (s.q8k_max_k / 256ull);
    const uint64_t q8k_acts = (any_kq || any_pq2)
        ? (uint64_t(max_batch) * s.q8k_max_k + uint64_t(max_batch) * q8_d_elems * 4ull)
        : 0ull;
    const uint64_t sign_b = (d.signs_embd ? E * 4ull : 0ull) + (d.signs_ff ? F * 4ull : 0ull) +
                            (d.signs_di ? Di * 4ull : 0ull) + (d.signs_qdim ? q_dim * 4ull : 0ull);
    return mat_bytes(d.vocab, d.n_embd, d.lm_head_type) + E * 4ull + batch_acts + small_acts + q8k_acts + sign_b + 8192ull;
}

} // namespace

CudaQwen35Decoder::~CudaQwen35Decoder() {
    shutdown();
}

Result<void> CudaQwen35Decoder::check(CUresult r, const char* what) const {
    if (r == CUDA_SUCCESS) return {};
    return fail(std::string("cuda q35: ") + what + " failed: " + error_string(*api_, r));
}

Result<void> CudaQwen35Decoder::supports(const Qwen35DecoderDesc& d) {
    if (d.n_layer == 0 || d.layers.size() != d.n_layer) return fail("cuda q35: bad layer count");
    if (d.head_dim != 64 && d.head_dim != 128 && d.head_dim != 256) return fail("cuda q35: head_dim must be 64/128/256");
    if (d.n_kv == 0 || d.n_head % d.n_kv != 0) return fail("cuda q35: n_head must be a multiple of n_kv");
    if ((d.rotary_dim & 1u) != 0u || d.rotary_dim > d.head_dim) return fail("cuda q35: invalid rotary_dim");
    if (d.n_embd % 32 || (!d.moe && (d.n_ff % 32)) || (d.n_head * d.head_dim) % 32) return fail("cuda q35: dims must be multiples of 32");
    if (!d.rope_inv_freq || !d.output_norm || !d.lm_head || d.max_ctx == 0) return fail("cuda q35: missing tensors/max_ctx");
    bool any_recr = false, any_shexp = false;
    for (const auto& L : d.layers) {
        if (L.is_recr) any_recr = true;
        if (L.has_shexp) any_shexp = true;
    }
    if (d.moe && any_shexp && (d.n_ff_shexp == 0 || (d.n_ff_shexp % 32u) != 0u)) {
        return fail("cuda q35: invalid MoE shared expert dim");
    }
    if (any_recr) {
        if (d.ssm_conv_kernel != 4 || d.ssm_d_state != 128 || d.ssm_n_group == 0 || d.ssm_dt_rank == 0) {
            return fail("cuda q35: requires conv_kernel=4 and d_state=128");
        }
        if (d.ssm_d_inner != d.ssm_dt_rank * 128u || (d.ssm_conv_channels % 8u) != 0u ||
            2u * d.ssm_n_group * 128u > d.ssm_conv_channels) {
            return fail("cuda q35: invalid GDN dimensions");
        }
    }
    const uint32_t E = d.n_embd, F = d.moe ? d.n_ff_shexp : d.n_ff, q_dim = d.n_head * d.head_dim, kv_dim = d.n_kv * d.head_dim;
    const uint32_t C = d.ssm_conv_channels, Di = d.ssm_d_inner, Hv = d.ssm_dt_rank;
    if (d.has_hadamard) {
        if (d.hdmd_block_size != 1024u || (E % 1024u) != 0u || (!d.moe && (F % 1024u) != 0u) ||
            (any_recr && (Di % 1024u) != 0u) || (q_dim % 1024u) != 0u) {
            return fail("cuda q35: hadamard requires block_size=1024 and dims divisible by 1024");
        }
    }
    if (!valid_mat_type(d.vocab, E, d.lm_head_type)) return fail("cuda q35: unsupported lm_head format/shape");
    for (uint32_t l = 0; l < d.n_layer; ++l) {
        const auto& L = d.layers[l];
        if (!L.attn_norm || !L.ffn_norm) return fail("cuda q35: missing norm");
        if (!d.moe || L.has_shexp) {
            if (!valid_mat_type(F, E, L.gate_type) || !valid_mat_type(F, E, L.up_type) ||
                !valid_mat_type(E, F, L.down_type)) {
                return fail("cuda q35: unsupported FFN weight format/shape");
            }
            if (L.shexp_gate_inp && L.shexp_gate_inp_type != GGMLType::F32 &&
                L.shexp_gate_inp_type != GGMLType::BF16 && L.shexp_gate_inp_type != GGMLType::F16) {
                return fail("cuda q35: unsupported shexp_gate_inp type");
            }
        }
        if (L.is_recr) {
            if (!L.conv1d_panel8 || !L.ssm_a || !L.ssm_dt_bias || !L.ssm_conv1d || !L.ssm_norm) {
                return fail("cuda q35: missing or unpanelled GDN weights");
            }
            const bool a_ok = valid_mat_type(Hv, E, L.alpha_type) || (L.alpha_type == GGMLType::F32 && Hv > 0 && E > 0);
            const bool b_ok = valid_mat_type(Hv, E, L.beta_type) || (L.beta_type == GGMLType::F32 && Hv > 0 && E > 0);
            if (!valid_mat_type(C, E, L.qkv_type) || !valid_mat_type(Di, E, L.z_type) ||
                !a_ok || !b_ok || !valid_mat_type(E, Di, L.ssm_out_type)) {
                return fail("cuda q35: unsupported GDN matrix format/shape");
            }
            if (L.ssm_out_gdn_v_perm && (Hv % d.ssm_n_group) != 0u) {
                return fail("cuda q35: invalid GDN V perm dimensions");
            }
        } else {
            if (!L.q_norm || !L.k_norm) return fail("cuda q35: missing Q/K norm");
            const uint32_t q_rows = L.gated_q ? 2u * q_dim : q_dim;
            if (!valid_mat_type(q_rows, E, L.q_type) || !valid_mat_type(kv_dim, E, L.k_type) ||
                !valid_mat_type(kv_dim, E, L.v_type) || !valid_mat_type(E, q_dim, L.o_type)) {
                return fail("cuda q35: unsupported FullAttn weight format/shape");
            }
        }
    }
    return {};
}

uint64_t CudaQwen35Decoder::vram_bytes(const Qwen35DecoderDesc& d) {
    if (d.layers.size() != d.n_layer) return 0;
    const uint32_t mb = std::max<uint32_t>(kMaxBatch, d.max_prefill_batch);
    uint64_t sum = fixed_non_layer_bytes(d, mb, has_any_kquant(d, d.n_layer), has_any_pq2(d, d.n_layer));
    for (uint32_t l = 0; l < d.n_layer; ++l) sum += layer_weight_and_state_bytes(d, l);
    return sum;
}

uint32_t CudaQwen35Decoder::plan_prefix(CudaBackend& be, const Qwen35DecoderDesc& d) {
    if (!be.is_ready() || !supports(d)) return 0;
    if (auto r = be.make_current(); !r) return 0;
    size_t free_b = 0, total_b = 0;
    if (be.api()->cuMemGetInfo(&free_b, &total_b) != CUDA_SUCCESS) return 0;
    const uint64_t reserve = 256ull << 20;
    uint64_t usable = (free_b > reserve) ? (free_b - reserve) : 0ull;
    if (d.vram_budget_cap > 0 && d.vram_budget_cap < usable) usable = d.vram_budget_cap;

    const uint32_t mb = std::max<uint32_t>(kMaxBatch, d.max_prefill_batch);
    const uint64_t fixed = fixed_non_layer_bytes(d, mb, has_any_kquant(d, d.n_layer), has_any_pq2(d, d.n_layer));
    if (fixed > usable) return 0;
    uint64_t rem = usable - fixed;
    uint32_t ng = 0;
    for (uint32_t l = 0; l < d.n_layer; ++l) {
        const uint64_t need = layer_weight_and_state_bytes(d, l);
        if (need > rem) break;
        rem -= need;
        ++ng;
    }
    return ng;
}

Result<CUdeviceptr> CudaQwen35Decoder::alloc(size_t bytes) {
    CUdeviceptr p = 0;
    if (auto r = check(api_->cuMemAlloc(&p, bytes), "cuMemAlloc"); !r) return r.error();
    allocs_.push_back(p);
    alloc_bytes_ += bytes;
    return p;
}

Result<CUdeviceptr> CudaQwen35Decoder::upload(const void* host, size_t bytes) {
    auto p = alloc(bytes);
    if (!p) return p;
    if (auto r = check(api_->cuMemcpyHtoDAsync(*p, host, bytes, be_->stream()), "upload"); !r) return r.error();
    return p;
}

Result<void> CudaQwen35Decoder::init(CudaBackend& be, const Qwen35DecoderDesc& d) {
    shutdown();
    if (auto r = supports(d); !r) return r;
    if (!be.is_ready()) return fail("cuda q35: backend not ready");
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
        return fail("cuda q35: model needs " + std::to_string(vram_bytes(d) >> 20) + " MiB of VRAM, " +
                    std::to_string(free_b >> 20) + " MiB free");
    }
    if (n_gpu_ == 0) return fail("cuda q35: not enough VRAM for prefix + head");
    any_kq_ = has_any_kquant(d, n_gpu_);
    any_pq2_ = has_any_pq2(d, n_gpu_);

    auto ok = [&]() -> Result<void> {
        for (const char* nm : {"q8p8_gemv", "q8p8_gemv_coop1", "q8p8_gemv_coop4", "q8p8_gemm",
                               "q4k_gemv", "q5k_gemv", "q6k_gemv",
                               "q4k_gemv_coop1", "q5k_gemv_coop1", "q6k_gemv_coop1",
                               "q4k_gemv_coop8", "q5k_gemv_coop8", "q6k_gemv_coop8", "kq_gemv_qkv_coop1",
                               "q4k_gemm", "q5k_gemm", "q6k_gemm",
                               "quantize_q8k_f32", "f16_gemv_coop1", "f16_gemm",
                               "quantize_q8_0_f32", "fwht1024_q8_0", "pq2_gemv_coop1_m1", "pq2_gemv_coop1_mb", "f32_p8_gemv",
                               "rmsnorm_f32", "add_rmsnorm_f32", "rmsnorm_q8k_f32", "add_rmsnorm_q8k_f32",
                               "add_f32", "pack_qkv_rows",
                               "attn_combine", "swiglu_f32", "swiglu_q8k_f32", "swiglu_split_f32",
                               "argmax_stage1", "argmax_stage2",
                               "ssm_conv_silu_l2norm_f32", "gdn_head_step_f32",
                               "gdn_gated_rmsnorm_f32", "gdn_gated_rmsnorm_q8k",
                               "qk_norm_rope_kv_partial", "mul_sigmoid_gate_f32", "mul_sigmoid_gate_q8k",
                               "moe_shexp_gate_add_f32", "moe_gather_f32", "moe_accum_slots_f32",
                               "kq_moe_gu_m1", "kq_moe_dn_m1"}) {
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
            else if (!std::strcmp(nm, "kq_moe_gu_m1")) f_kq_moe_gu_m1_ = fn;
            else if (!std::strcmp(nm, "kq_moe_dn_m1")) f_kq_moe_dn_m1_ = fn;
            else if (!std::strcmp(nm, "q4k_gemm")) f_kq_gemm_[0] = fn;
            else if (!std::strcmp(nm, "q5k_gemm")) f_kq_gemm_[1] = fn;
            else if (!std::strcmp(nm, "q6k_gemm")) f_kq_gemm_[2] = fn;
            else if (!std::strcmp(nm, "quantize_q8k_f32")) f_q8k_quant_ = fn;
            else if (!std::strcmp(nm, "f16_gemv_coop1")) f_f16_gemv_ = fn;
            else if (!std::strcmp(nm, "f16_gemm")) f_f16_gemm_ = fn;
            else if (!std::strcmp(nm, "quantize_q8_0_f32")) f_q8_0_quant_ = fn;
            else if (!std::strcmp(nm, "fwht1024_q8_0")) f_fwht1024_ = fn;
            else if (!std::strcmp(nm, "pq2_gemv_coop1_m1")) f_pq2_m1_ = fn;
            else if (!std::strcmp(nm, "pq2_gemv_coop1_mb")) f_pq2_mb_ = fn;
            else if (!std::strcmp(nm, "f32_p8_gemv")) f_f32_p8_gemv_ = fn;
            else if (!std::strcmp(nm, "rmsnorm_f32")) f_rms_ = fn;
            else if (!std::strcmp(nm, "add_rmsnorm_f32")) f_add_rms_ = fn;
            else if (!std::strcmp(nm, "rmsnorm_q8k_f32")) f_rms_q8k_ = fn;
            else if (!std::strcmp(nm, "add_rmsnorm_q8k_f32")) f_add_rms_q8k_ = fn;
            else if (!std::strcmp(nm, "add_f32")) f_add_ = fn;
            else if (!std::strcmp(nm, "pack_qkv_rows")) f_pack_qkv_ = fn;
            else if (!std::strcmp(nm, "attn_combine")) f_attn_comb_ = fn;
            else if (!std::strcmp(nm, "swiglu_f32")) f_swiglu_ = fn;
            else if (!std::strcmp(nm, "swiglu_q8k_f32")) f_swiglu_q8k_ = fn;
            else if (!std::strcmp(nm, "swiglu_split_f32")) f_swiglu_split_ = fn;
            else if (!std::strcmp(nm, "argmax_stage1")) f_argmax1_ = fn;
            else if (!std::strcmp(nm, "argmax_stage2")) f_argmax2_ = fn;
            else if (!std::strcmp(nm, "ssm_conv_silu_l2norm_f32")) f_conv_silu_ = fn;
            else if (!std::strcmp(nm, "gdn_head_step_f32")) f_gdn_step_ = fn;
            else if (!std::strcmp(nm, "gdn_gated_rmsnorm_f32")) f_gdn_norm_ = fn;
            else if (!std::strcmp(nm, "gdn_gated_rmsnorm_q8k")) f_gdn_norm_q8k_ = fn;
            else if (!std::strcmp(nm, "qk_norm_rope_kv_partial")) f_qk_partial_ = fn;
            else if (!std::strcmp(nm, "mul_sigmoid_gate_f32")) f_mul_sig_ = fn;
            else if (!std::strcmp(nm, "mul_sigmoid_gate_q8k")) f_mul_sig_q8k_ = fn;
            else if (!std::strcmp(nm, "moe_shexp_gate_add_f32")) f_moe_shexp_add_ = fn;
            else if (!std::strcmp(nm, "moe_gather_f32")) f_moe_gather_ = fn;
            else if (!std::strcmp(nm, "moe_accum_slots_f32")) f_moe_accum_ = fn;
        }
        if (be.info().cc_major >= 8) {
            const char* tc_names[3] = {"q4k_gemm_tc", "q5k_gemm_tc", "q6k_gemm_tc"};
            for (int i = 0; i < 3; ++i) {
                auto f = be.function(tc_names[i]);
                if (f) f_kq_gemm_tc_[i] = *f;
            }
            if (auto fq = be.function("q8p8_gemm_tc")) f_gemm_tc_ = *fq;
            if (auto fp = be.function("pq2_gemm_tc")) f_pq2_gemm_tc_ = *fp;
        }
        char an[48], ap[48];
        std::snprintf(an, sizeof(an), "attn_decode_hd%u", d.head_dim);
        std::snprintf(ap, sizeof(ap), "attn_prefill_hd%u", d.head_dim);
        auto fa = be.function(an);
        if (!fa) return fa.error();
        f_attn_ = *fa;
        if (auto fp = be.function(ap)) f_attn_prefill_ = *fp;
        const uint32_t gqa = d.n_head / d.n_kv;
        if (gqa == 2u || gqa == 4u) {
            char sn[48];
            std::snprintf(sn, sizeof(sn), "attn_gqa%u_split_hd%u", gqa, d.head_dim);
            if (auto fs = be.function(sn)) {
                f_attn_split_ = *fs;
                has_gqa_split_ = true;
            }
        }

        const uint32_t E = d.n_embd, F = d.moe ? d.n_ff_shexp : d.n_ff, hd = d.head_dim;
        const uint32_t q_dim = d.n_head * hd, kv_dim = d.n_kv * hd;
        const uint32_t C = d.ssm_conv_channels, Di = d.ssm_d_inner, Hv = d.ssm_dt_rank, S = d.ssm_d_state;
        const ScratchLayout sl = compute_scratch_layout(d);

        auto p = upload(d.output_norm, E * 4ull); if (!p) return p.error(); out_norm_ = *p;
        if (d.rotary_dim > 0) {
            p = upload(d.rope_inv_freq, (d.rotary_dim / 2ull) * 4ull); if (!p) return p.error(); inv_freq_ = *p;
        }
        p = upload(d.lm_head, mat_bytes(d.vocab, E, d.lm_head_type)); if (!p) return p.error();
        lm_head_ = {*p, d.lm_head_type};
        if (d.signs_embd) { p = upload(d.signs_embd, E * 4ull); if (!p) return p.error(); signs_embd_ = *p; }
        if (d.signs_ff) { p = upload(d.signs_ff, F * 4ull); if (!p) return p.error(); signs_ff_ = *p; }
        if (d.signs_di) { p = upload(d.signs_di, Di * 4ull); if (!p) return p.error(); signs_di_ = *p; }
        if (d.signs_qdim) { p = upload(d.signs_qdim, q_dim * 4ull); if (!p) return p.error(); signs_qdim_ = *p; }

        const size_t mb = max_batch_;
        p = alloc(mb * E * 4ull); if (!p) return p.error(); hidden_ = *p;
        p = alloc(mb * E * 4ull); if (!p) return p.error(); xn_ = *p;
        p = alloc(mb * E * 4ull); if (!p) return p.error(); proj_ = *p;
        p = alloc(mb * sl.a_elems * 4ull); if (!p) return p.error(); buf_a_ = *p;
        p = alloc(mb * sl.b_elems * 4ull); if (!p) return p.error(); buf_b_ = *p;
        p = alloc(mb * sl.c_elems * 4ull); if (!p) return p.error(); buf_c_ = *p;
        p = alloc(mb * sl.d_elems * 4ull); if (!p) return p.error(); buf_d_ = *p;
        const size_t split_floats = size_t(kAttnSplits) * d.n_head * (hd + 2ull);
        p = alloc(size_t(kMaxBatch) * split_floats * 4ull); if (!p) return p.error(); attn_split_ = *p;
        p = alloc(size_t(kMaxBatch) * d.vocab * 4ull); if (!p) return p.error(); logits_ = *p;
        p = alloc(4); if (!p) return p.error(); pos_ = *p;
        p = alloc(size_t(kMaxBatch) * kArgmaxBlocks * 4ull); if (!p) return p.error(); argmax_val_ = *p;
        p = alloc(size_t(kMaxBatch) * kArgmaxBlocks * 4ull); if (!p) return p.error(); argmax_idx_ = *p;
        p = alloc(size_t(kMaxBatch) * 4ull); if (!p) return p.error(); argmax_out_ = *p;
        if (any_kq_ || any_pq2_) {
            p = alloc(mb * sl.q8k_max_k); if (!p) return p.error(); q8k_x_ = *p;
            const size_t qd_elems = any_pq2_ ? (sl.q8k_max_k / 32ull) : (sl.q8k_max_k / 256ull);
            p = alloc(mb * qd_elems * 4ull); if (!p) return p.error(); q8k_d_ = *p;
        }

        layer_kv_idx_.assign(n_gpu_, -1);
        layer_recr_idx_.assign(n_gpu_, -1);
        n_gpu_kv_ = 0;
        n_gpu_recr_ = 0;
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            if (d.layers[l].is_recr) layer_recr_idx_[l] = static_cast<int32_t>(n_gpu_recr_++);
            else                     layer_kv_idx_[l]   = static_cast<int32_t>(n_gpu_kv_++);
        }

        kv_layer_elems_ = size_t(kv_dim) * d.max_ctx;
        if (n_gpu_kv_ > 0) {
            const size_t kv_bytes = size_t(n_gpu_kv_) * kv_layer_elems_ * 2ull;
            p = alloc(kv_bytes); if (!p) return p.error(); k_cache_ = *p;
            p = alloc(kv_bytes); if (!p) return p.error(); v_cache_ = *p;
        }

        recr_conv_layer_elems_ = size_t(d.ssm_conv_kernel - 1u) * C;
        recr_s_layer_elems_ = size_t(Hv) * S * S;
        if (n_gpu_recr_ > 0) {
            p = alloc(size_t(n_gpu_recr_) * recr_conv_layer_elems_ * 4ull); if (!p) return p.error(); recr_conv_ = *p;
            p = alloc(size_t(n_gpu_recr_) * recr_s_layer_elems_ * 4ull); if (!p) return p.error(); recr_s_ = *p;
        }

        auto upload_pair = [&](const void* a, size_t ba, const void* b, size_t bb) -> Result<CUdeviceptr> {
            auto pa = alloc(ba + bb);
            if (!pa) return pa;
            if (auto r = check(api_->cuMemcpyHtoDAsync(*pa, a, ba, be.stream()), "upload pair a"); !r) return r.error();
            if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + ba, b, bb, be.stream()), "upload pair b"); !r) return r.error();
            return pa;
        };

        layers_.resize(n_gpu_);
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            const auto& sl_d = d.layers[l];
            DevLayer& dl = layers_[l];
            dl.is_recr = sl_d.is_recr;
            dl.gated_q = sl_d.gated_q;
            dl.alpha_panel8 = sl_d.alpha_panel8;
            dl.beta_panel8 = sl_d.beta_panel8;
            dl.qkv_hadamard = sl_d.qkv_hadamard;
            dl.ssm_out_hadamard = sl_d.ssm_out_hadamard;
            dl.ssm_out_gdn_v_perm = sl_d.ssm_out_gdn_v_perm;
            dl.q_hadamard = sl_d.q_hadamard;
            dl.o_hadamard = sl_d.o_hadamard;
            dl.gate_hadamard = sl_d.gate_hadamard;
            dl.down_hadamard = sl_d.down_hadamard;

            p = upload(sl_d.attn_norm, E * 4ull); if (!p) return p.error(); dl.attn_norm = *p;
            p = upload(sl_d.ffn_norm, E * 4ull); if (!p) return p.error(); dl.ffn_norm = *p;

            if (sl_d.is_recr) {
                const size_t qkv_b = mat_bytes(C, E, sl_d.qkv_type);
                const size_t z_b = mat_bytes(Di, E, sl_d.z_type);
                const size_t a_b = mat_bytes(Hv, E, sl_d.alpha_type);
                const size_t b_b = mat_bytes(Hv, E, sl_d.beta_type);
                if (can_fuse_gdn_all(d, sl_d)) {
                    dl.gdn_all_fused = true;
                    auto pa = alloc(qkv_b + z_b + a_b + b_b); if (!pa) return pa.error();
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa, sl_d.attn_qkv, qkv_b, be.stream()), "up gdn qkv"); !r) return r;
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + qkv_b, sl_d.attn_gate, z_b, be.stream()), "up gdn z"); !r) return r;
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + qkv_b + z_b, sl_d.ssm_alpha, a_b, be.stream()), "up gdn a"); !r) return r;
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + qkv_b + z_b + a_b, sl_d.ssm_beta, b_b, be.stream()), "up gdn b"); !r) return r;
                    dl.gdn_proj_all = {*pa, sl_d.qkv_type};
                } else {
                    if (can_fuse_qkv_z(d, sl_d)) {
                        dl.qkv_z_fused = true;
                        p = upload_pair(sl_d.attn_qkv, qkv_b, sl_d.attn_gate, z_b); if (!p) return p.error();
                        dl.qkv_z = {*p, sl_d.qkv_type};
                    } else {
                        p = upload(sl_d.attn_qkv, qkv_b); if (!p) return p.error(); dl.qkv = {*p, sl_d.qkv_type};
                        p = upload(sl_d.attn_gate, z_b); if (!p) return p.error(); dl.z = {*p, sl_d.z_type};
                    }
                    if (can_fuse_q8_pair(Hv, sl_d.alpha_type, Hv, sl_d.beta_type) && sl_d.alpha_panel8 == sl_d.beta_panel8) {
                        dl.ab_fused = true;
                        p = upload_pair(sl_d.ssm_alpha, a_b, sl_d.ssm_beta, b_b); if (!p) return p.error();
                        dl.ab = {*p, sl_d.alpha_type};
                    } else {
                        p = upload(sl_d.ssm_alpha, a_b); if (!p) return p.error(); dl.alpha = {*p, sl_d.alpha_type};
                        p = upload(sl_d.ssm_beta, b_b); if (!p) return p.error(); dl.beta = {*p, sl_d.beta_type};
                    }
                }
                p = upload(sl_d.ssm_out, mat_bytes(E, Di, sl_d.ssm_out_type)); if (!p) return p.error(); dl.ssm_out = {*p, sl_d.ssm_out_type};
                p = upload(sl_d.ssm_a, Hv * 4ull); if (!p) return p.error(); dl.ssm_a = *p;
                p = upload(sl_d.ssm_dt_bias, Hv * 4ull); if (!p) return p.error(); dl.ssm_dt = *p;
                p = upload(sl_d.ssm_conv1d, size_t(d.ssm_conv_kernel) * C * 4ull); if (!p) return p.error(); dl.ssm_conv = *p;
                p = upload(sl_d.ssm_norm, S * 4ull); if (!p) return p.error(); dl.ssm_norm = *p;
            } else {
                p = upload(sl_d.q_norm, hd * 4ull); if (!p) return p.error(); dl.q_norm = *p;
                p = upload(sl_d.k_norm, hd * 4ull); if (!p) return p.error(); dl.k_norm = *p;
                const uint32_t q_rows = sl_d.gated_q ? 2u * q_dim : q_dim;
                const size_t qb = mat_bytes(q_rows, E, sl_d.q_type);
                const size_t kb = mat_bytes(kv_dim, E, sl_d.k_type);
                const size_t vb = mat_bytes(kv_dim, E, sl_d.v_type);
                if (can_fuse_qkv(d, sl_d)) {
                    dl.qkv_fused = true;
                    auto pa = alloc(qb + kb + vb); if (!pa) return pa.error();
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa, sl_d.q, qb, be.stream()), "up attn q"); !r) return r;
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + qb, sl_d.k, kb, be.stream()), "up attn k"); !r) return r;
                    if (auto r = check(api_->cuMemcpyHtoDAsync(*pa + qb + kb, sl_d.v, vb, be.stream()), "up attn v"); !r) return r;
                    dl.qkv_attn = {*pa, sl_d.q_type};
                } else {
                    p = upload(sl_d.q, qb); if (!p) return p.error(); dl.q = {*p, sl_d.q_type};
                    p = upload(sl_d.k, kb); if (!p) return p.error(); dl.k = {*p, sl_d.k_type};
                    p = upload(sl_d.v, vb); if (!p) return p.error(); dl.v = {*p, sl_d.v_type};
                }
                p = upload(sl_d.o, mat_bytes(E, q_dim, sl_d.o_type)); if (!p) return p.error(); dl.o = {*p, sl_d.o_type};
            }

            dl.has_shexp = sl_d.has_shexp;
            if (!d.moe || sl_d.has_shexp) {
                if (sl_d.has_shexp && sl_d.shexp_gate_inp) {
                    if (sl_d.shexp_gate_inp_type == GGMLType::F32) {
                        p = upload(sl_d.shexp_gate_inp, E * 4ull); if (!p) return p.error(); dl.shexp_gate_inp = *p;
                    } else {
                        std::vector<float> tmp(E);
                        const uint16_t* raw = static_cast<const uint16_t*>(sl_d.shexp_gate_inp);
                        if (sl_d.shexp_gate_inp_type == GGMLType::BF16) {
                            for (uint32_t i = 0; i < E; ++i) tmp[i] = bf16_to_f32_host(raw[i]);
                        } else {
                            for (uint32_t i = 0; i < E; ++i) tmp[i] = f16_to_f32_host(raw[i]);
                        }
                        p = upload(tmp.data(), E * 4ull); if (!p) return p.error(); dl.shexp_gate_inp = *p;
                        if (auto sr = check(api_->cuStreamSynchronize(be.stream()), "shexp gate sync"); !sr) return sr;
                    }
                }
                if (can_fuse_gu(F, sl_d)) {
                    dl.gu_fused = true;
                    const size_t gb = mat_bytes(F, E, sl_d.gate_type), ub = mat_bytes(F, E, sl_d.up_type);
                    p = upload_pair(sl_d.gate, gb, sl_d.up, ub); if (!p) return p.error();
                    dl.gate_up = {*p, sl_d.gate_type};
                } else {
                    p = upload(sl_d.gate, mat_bytes(F, E, sl_d.gate_type)); if (!p) return p.error(); dl.gate = {*p, sl_d.gate_type};
                    p = upload(sl_d.up, mat_bytes(F, E, sl_d.up_type)); if (!p) return p.error(); dl.up = {*p, sl_d.up_type};
                }
                p = upload(sl_d.down, mat_bytes(E, F, sl_d.down_type)); if (!p) return p.error(); dl.down = {*p, sl_d.down_type};
            }
        }
        if (auto r = check(api_->cuEventCreate(&ev_norm_, 0), "create ev_norm"); !r) return r;

        const uint32_t max_k_u = d.moe ? std::max(1u, d.n_expert_used) : 0u;
        const uint32_t moe_r_max = d.moe ? (std::min<uint32_t>(mb, 256u) * max_k_u) : 0u;
        moe_m1_off_slots_ = ((size_t(max_k_u) * 4ull) + 7ull) & ~7ull;
        moe_m1_off_bases_ = moe_m1_off_slots_ + (((size_t(max_k_u) * 4ull) + 7ull) & ~7ull);
        const size_t moe_m1_meta_b = moe_m1_off_bases_ + size_t(max_k_u) * 8ull;
        const size_t host_bytes = 64 + size_t(kMaxBatch) * 4ull + size_t(max_batch_) * E * 4ull +
                                  size_t(kMaxBatch) * d.vocab * 4ull +
                                  (d.moe ? (size_t(moe_r_max) * 8ull + size_t(mb) * max_k_u * 4ull + moe_m1_meta_b + 8ull) : 0ull);
        if (auto r = check(api_->cuMemAllocHost(&host_, host_bytes), "cuMemAllocHost"); !r) return r;
        auto* hb = static_cast<uint8_t*>(host_);
        host_pos_ = reinterpret_cast<uint32_t*>(hb);
        host_argmax_ = reinterpret_cast<uint32_t*>(hb + 64);
        host_x_ = reinterpret_cast<float*>(hb + 64 + size_t(kMaxBatch) * 4ull);
        host_logits_ = host_x_ + size_t(max_batch_) * E;
        if (d.moe) {
            uint8_t* mh = reinterpret_cast<uint8_t*>(host_logits_ + size_t(kMaxBatch) * d.vocab);
            host_moe_idx_ = reinterpret_cast<int32_t*>(mh);
            host_moe_wts_ = reinterpret_cast<float*>(host_moe_idx_ + moe_r_max);
            host_moe_slots_ = reinterpret_cast<int32_t*>(host_moe_wts_ + moe_r_max);
            uintptr_t mp = (reinterpret_cast<uintptr_t>(host_moe_slots_ + size_t(mb) * max_k_u) + 7ull) & ~uintptr_t(7ull);
            host_moe_m1_meta_ = reinterpret_cast<uint8_t*>(mp);
        }

        if (d.moe && n_gpu_ == d.n_layer && d.n_expert > 0 && d.n_ff_exp > 0) {
            auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255); };
            moe_layers_.resize(n_gpu_);
            size_t max_slot_b = 0;
            bool all_exp_ok = true;
            const uint32_t Fe = d.n_ff_exp;
            for (uint32_t l = 0; l < n_gpu_; ++l) {
                const auto& sl_d = d.layers[l];
                DevMoeLayer& ml = moe_layers_[l];
                ml.gate_type = sl_d.exp_gate_type;
                ml.up_type = sl_d.exp_up_type;
                ml.down_type = sl_d.exp_down_type;
                if (!valid_mat_type(Fe, E, ml.gate_type) || !valid_mat_type(Fe, E, ml.up_type) ||
                    !valid_mat_type(E, Fe, ml.down_type)) {
                    all_exp_ok = false;
                    break;
                }
                ml.gate_b = mat_bytes(Fe, E, ml.gate_type);
                ml.up_b = mat_bytes(Fe, E, ml.up_type);
                ml.down_b = mat_bytes(E, Fe, ml.down_type);
                ml.gu_fused = can_fuse_q8_pair(Fe, ml.gate_type, Fe, ml.up_type);
                ml.off_up = ml.gu_fused ? ml.gate_b : align256(ml.gate_b);
                ml.off_down = align256(ml.off_up + ml.up_b);
                max_slot_b = (std::max)(max_slot_b, align256(ml.off_down + ml.down_b));
            }
            if (all_exp_ok && max_slot_b > 0) {
                moe_max_r_ = moe_r_max;
                moe_slot_bytes_ = max_slot_b;
                const size_t qk_w = (std::max)(size_t(E), size_t(Fe));
                if (auto r = alloc(size_t(moe_max_r_) * E * 4ull)) moe_in_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * 2ull * Fe * 4ull)) moe_gu_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * Fe * 4ull)) moe_h_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * E * 4ull)) moe_y_ = *r; else return r.error();
                if (auto r = alloc(size_t(mb) * E * 4ull)) moe_acc_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * qk_w)) moe_q8k_x_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * (qk_w / 256ull) * 4ull)) moe_q8k_d_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * 4ull)) moe_tok_idx_ = *r; else return r.error();
                if (auto r = alloc(size_t(moe_max_r_) * 4ull)) moe_wts_ = *r; else return r.error();
                if (auto r = alloc(size_t(mb) * max_k_u * 4ull)) moe_tok_slots_ = *r; else return r.error();
                if (auto r = alloc(moe_m1_meta_b)) moe_m1_meta_d_ = *r; else return r.error();

                size_t free_b = 0, total_b = 0;
                if (api_->cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS) {
                    const uint64_t reserve = std::max<uint64_t>(640ull << 20, total_b / 9ull);
                    uint64_t budget = (free_b > reserve) ? (free_b - reserve) : 0ull;
                    if (d.vram_budget_cap > 0) {
                        budget = (d.vram_budget_cap > alloc_bytes_)
                            ? (std::min)(budget, d.vram_budget_cap - alloc_bytes_) : 0ull;
                    }
                    if (const char* mb_env = std::getenv("RI_CUDA_MOE_CACHE_MB")) {
                        char* end = nullptr;
                        unsigned long v = std::strtoul(mb_env, &end, 10);
                        if (end != mb_env && v > 0) {
                            const uint64_t max_safe = (free_b > (256ull << 20)) ? (free_b - (256ull << 20)) : 0ull;
                            budget = (std::min)(max_safe, uint64_t(v) << 20);
                        }
                    }
                    const size_t total_exps = size_t(n_gpu_) * d.n_expert;
                    size_t n_slots = (std::min)(total_exps, static_cast<size_t>(budget / moe_slot_bytes_));
                    while (n_slots >= max_k_u) {
                        CUdeviceptr p_arena = 0;
                        if (api_->cuMemAlloc(&p_arena, uint64_t(n_slots) * moe_slot_bytes_) == CUDA_SUCCESS) {
                            allocs_.push_back(p_arena);
                            moe_vram_bytes_ = uint64_t(n_slots) * moe_slot_bytes_;
                            alloc_bytes_ += moe_vram_bytes_;
                            moe_exp_arena_ = p_arena;
                            moe_slots_.resize(n_slots);
                            for (size_t i = 0; i < n_slots; ++i) {
                                moe_slots_[i].base = p_arena + uint64_t(i) * moe_slot_bytes_;
                            }
                            moe_cap_prot_ = (std::max)(size_t(1), (n_slots * 3u) / 4u);
                            moe_cap_prob_ = n_slots - moe_cap_prot_;
                            if (moe_cap_prob_ == 0 && n_slots > 1) { moe_cap_prob_ = 1; moe_cap_prot_ = n_slots - 1; }
                            moe_exp_to_slot_.assign(total_exps, -1);
                            moe_exp_freq_.assign(total_exps, 0);
                            if (auto sr = check(api_->cuMemAllocHost(reinterpret_cast<void**>(&host_moe_stage_), 2ull * moe_slot_bytes_), "alloc moe stage"); !sr) return sr.error();
                            for (int si = 0; si < 2; ++si) {
                                if (auto er = check(api_->cuEventCreate(&ev_moe_stage_[si], 2u), "create moe stage ev"); !er) return er.error();
                                moe_stage_armed_[si] = false;
                            }
                            moe_stage_cur_ = 0;
                            break;
                        }
                        n_slots = (n_slots * 7u) / 8u;
                    }
                }
            }
        }
        if (auto r = check(api_->cuStreamSynchronize(be.stream()), "init sync"); !r) return r;
        release_mapped_host_pages(d.lm_head, mat_bytes(d.vocab, E, d.lm_head_type));
        for (uint32_t l = 0; l < n_gpu_; ++l) {
            const auto& sl_d = d.layers[l];
            if (!d.moe || sl_d.has_shexp) {
                release_mapped_host_pages(sl_d.gate, mat_bytes(F, E, sl_d.gate_type));
                release_mapped_host_pages(sl_d.up, mat_bytes(F, E, sl_d.up_type));
                release_mapped_host_pages(sl_d.down, mat_bytes(E, F, sl_d.down_type));
            }
            if (sl_d.is_recr) {
                release_mapped_host_pages(sl_d.attn_qkv, mat_bytes(C, E, sl_d.qkv_type));
                release_mapped_host_pages(sl_d.attn_gate, mat_bytes(Di, E, sl_d.z_type));
                release_mapped_host_pages(sl_d.ssm_alpha, mat_bytes(Hv, E, sl_d.alpha_type));
                release_mapped_host_pages(sl_d.ssm_beta, mat_bytes(Hv, E, sl_d.beta_type));
                release_mapped_host_pages(sl_d.ssm_out, mat_bytes(E, Di, sl_d.ssm_out_type));
            } else {
                const uint32_t q_rows = sl_d.gated_q ? 2u * q_dim : q_dim;
                release_mapped_host_pages(sl_d.q, mat_bytes(q_rows, E, sl_d.q_type));
                release_mapped_host_pages(sl_d.k, mat_bytes(kv_dim, E, sl_d.k_type));
                release_mapped_host_pages(sl_d.v, mat_bytes(kv_dim, E, sl_d.v_type));
                release_mapped_host_pages(sl_d.o, mat_bytes(E, q_dim, sl_d.o_type));
            }
        }
        return {};
    }();
    if (!ok) {
        shutdown();
        return ok;
    }
    const char* penv = std::getenv("RI_CUDA_PROFILE");
    prof_enabled_ = (penv && penv[0] == '1');
    prof_dec_ = {};
    prof_pre_ = {};
    ready_ = true;
    if (auto r = reset_state(); !r) {
        shutdown();
        return r;
    }
    return {};
}

Result<void> CudaQwen35Decoder::reset_state() {
    if (!ready_) return {};
    if (auto r = be_->make_current(); !r) return r;
    if (recr_conv_ && n_gpu_recr_ > 0) {
        if (auto r = check(api_->cuMemsetD8Async(recr_conv_, 0, size_t(n_gpu_recr_) * recr_conv_layer_elems_ * 4ull, be_->stream()), "zero conv"); !r) return r;
    }
    if (recr_s_ && n_gpu_recr_ > 0) {
        if (auto r = check(api_->cuMemsetD8Async(recr_s_, 0, size_t(n_gpu_recr_) * recr_s_layer_elems_ * 4ull, be_->stream()), "zero s"); !r) return r;
    }
    return check(api_->cuStreamSynchronize(be_->stream()), "reset_state sync");
}

void CudaQwen35Decoder::destroy_graphs() {
    if (!api_) return;
    for (uint32_t i = 0; i < kGraphSlots; ++i) {
        if (exec_[i] && api_->cuGraphExecDestroy) api_->cuGraphExecDestroy(exec_[i]);
        if (graph_[i] && api_->cuGraphDestroy) api_->cuGraphDestroy(graph_[i]);
        exec_[i] = nullptr;
        graph_[i] = nullptr;
        graph_tried_[i] = false;
    }
    graph_ok_ = false;
}

void CudaQwen35Decoder::flush_prof(ProfAccum& acc) {
    if (!prof_enabled_ || prof_marks_.size() < 2) { prof_marks_.clear(); return; }
    ++acc.steps;
    for (size_t i = 0; i + 1 < prof_marks_.size(); ++i) {
        float ms = 0.0f;
        api_->cuEventElapsedTime(&ms, prof_marks_[i].second, prof_marks_[i + 1].second);
        switch (prof_marks_[i + 1].first) {
            case 1: acc.qkv += ms; break;
            case 2: acc.conv += ms; break;
            case 3: acc.gdn += ms; break;
            case 4: acc.gnorm += ms; break;
            case 5: acc.ssm_out += ms; break;
            case 6: acc.qk_rope += ms; break;
            case 7: acc.attn += ms; break;
            case 8: acc.mul_sig += ms; break;
            case 9: acc.attn_o += ms; break;
            case 10: acc.rms += ms; break;
            case 11: acc.gu += ms; break;
            case 12: acc.swiglu += ms; break;
            case 13: acc.down += ms; break;
            case 14: acc.lm += ms; break;
            default: break;
        }
    }
    prof_marks_.clear();
}

void CudaQwen35Decoder::print_profile() const {
    if (!prof_enabled_) return;
    auto pr = [](const char* tag, const ProfAccum& a) {
        if (a.steps == 0) return;
        const double n = double(a.steps);
        const double tot = (a.qkv + a.conv + a.gdn + a.gnorm + a.ssm_out + a.qk_rope + a.attn +
                            a.mul_sig + a.attn_o + a.rms + a.gu + a.swiglu + a.down + a.lm) / n;
        std::fprintf(stderr,
            "[q35 prof %s, %u steps] kernels=%.3f ms | qkv=%.2f conv=%.2f gdn=%.2f gnorm=%.2f ssm_o=%.2f | qkr=%.2f attn=%.2f sig=%.2f o=%.2f | rms=%.2f gu=%.2f swi=%.2f dn=%.2f | lm=%.2f\n",
            tag, a.steps, tot, a.qkv/n, a.conv/n, a.gdn/n, a.gnorm/n, a.ssm_out/n,
            a.qk_rope/n, a.attn/n, a.mul_sig/n, a.attn_o/n, a.rms/n, a.gu/n, a.swiglu/n, a.down/n, a.lm/n);
    };
    pr("decode", prof_dec_);
    pr("prefill", prof_pre_);
}

void CudaQwen35Decoder::shutdown() {
    if (!api_) return;
    (void)be_->make_current();
    print_profile();
    if (ev_norm_) { api_->cuEventDestroy(ev_norm_); ev_norm_ = nullptr; }
    for (int i = 0; i < 2; ++i) {
        if (ev_moe_stage_[i]) { api_->cuEventDestroy(ev_moe_stage_[i]); ev_moe_stage_[i] = nullptr; }
        moe_stage_armed_[i] = false;
    }
    moe_stage_cur_ = 0;
    if (host_moe_stage_) { api_->cuMemFreeHost(host_moe_stage_); host_moe_stage_ = nullptr; }
    for (CUevent e : prof_pool_) if (e) api_->cuEventDestroy(e);
    prof_pool_.clear();
    prof_marks_.clear();
    prof_enabled_ = false;
    destroy_graphs();
    if (be_ && ready_) be_->drop_external_weights();
    for (CUdeviceptr p : allocs_) api_->cuMemFree(p);
    allocs_.clear();
    alloc_bytes_ = 0;
    if (host_) api_->cuMemFreeHost(host_);
    host_ = nullptr;
    host_pos_ = nullptr;
    host_argmax_ = nullptr;
    host_x_ = host_logits_ = nullptr;
    host_moe_idx_ = host_moe_slots_ = nullptr;
    host_moe_wts_ = nullptr;
    host_moe_m1_meta_ = nullptr;
    moe_layers_.clear();
    moe_slots_.clear();
    moe_exp_to_slot_.clear();
    moe_exp_freq_.clear();
    moe_vram_bytes_ = moe_slot_bytes_ = moe_m1_off_slots_ = moe_m1_off_bases_ = 0;
    moe_exp_arena_ = 0;
    moe_free_cursor_ = moe_cap_prob_ = moe_cap_prot_ = moe_size_prob_ = moe_size_prot_ = 0;
    moe_prob_head_ = moe_prob_tail_ = moe_prot_head_ = moe_prot_tail_ = -1;
    moe_access_cnt_ = 0;
    moe_max_r_ = 0;
    moe_in_ = moe_gu_ = moe_h_ = moe_y_ = moe_acc_ = 0;
    moe_q8k_x_ = moe_q8k_d_ = moe_tok_idx_ = moe_wts_ = moe_tok_slots_ = moe_m1_meta_d_ = 0;
    layers_.clear();
    layer_kv_idx_.clear();
    layer_recr_idx_.clear();
    k_cache_ = v_cache_ = recr_conv_ = recr_s_ = 0;
    signs_embd_ = signs_ff_ = signs_di_ = signs_qdim_ = 0;
    n_gpu_ = n_gpu_kv_ = n_gpu_recr_ = 0;
    any_kq_ = any_pq2_ = false;
    dispatches_ = 0;
    ready_ = false;
}

Result<void> CudaQwen35Decoder::launch(CUfunction f, unsigned grid_x, unsigned grid_y, unsigned block, void** args,
                                       unsigned grid_z, unsigned shared_bytes) {
    ++dispatches_;
    return check(api_->cuLaunchKernel(f, grid_x, grid_y, grid_z, block, 1, 1, shared_bytes, be_->stream(), args, nullptr),
                 "launch");
}

Result<void> CudaQwen35Decoder::gemv_q8(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k) {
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

Result<void> CudaQwen35Decoder::prepare_pq2_act(CUdeviceptr x, uint32_t m, uint32_t k, bool hadamard, CUdeviceptr signs,
                                             uint32_t perm_hd, uint32_t perm_nk, uint32_t perm_rep) {
    if (hadamard) {
        CUdeviceptr opt_f32 = 0;
        void* args[] = {&x, &signs, &opt_f32, &q8k_x_, &q8k_d_, &k, &perm_hd, &perm_nk, &perm_rep};
        return launch(f_fwht1024_, k >> 10, m, 512, args);
    }
    void* args[] = {&x, &q8k_x_, &q8k_d_, &k};
    return launch(f_q8_0_quant_, k >> 5, m, 32, args);
}

Result<void> CudaQwen35Decoder::gemv_mat(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                                         bool act_ready, bool panel8) {
    return gemv_mat_act(x, w, y, m, n, k, q8k_x_, q8k_d_, act_ready, panel8);
}

Result<void> CudaQwen35Decoder::gemv_mat_act(CUdeviceptr x, const DevMat& w, CUdeviceptr y, uint32_t m, uint32_t n, uint32_t k,
                                             CUdeviceptr qx, CUdeviceptr qd, bool act_ready, bool panel8) {
    if (w.type == GGMLType::Q8_0) return gemv_q8(x, w.ptr, y, m, n, k);
    const unsigned panels = (n + 7u) / 8u;
    CUdeviceptr wp = w.ptr;
    if (w.type == GGMLType::F32) {
        uint32_t p8 = panel8 ? 1u : 0u;
        void* args[] = {&x, &wp, &y, &m, &n, &k, &p8};
        return launch(f_f32_p8_gemv_, panels, (m + 7u) / 8u, 128, args);
    }
    if (w.type == GGMLType::F16) {
        if (m == 1u) {
            void* args[] = {&x, &wp, &y, &n, &k};
            return launch(f_f16_gemv_, panels, 1, 128, args);
        }
        void* args[] = {&x, &wp, &y, &m, &n, &k};
        return launch(f_f16_gemm_, panels, m, 128, args);
    }
    if (is_pq2(w.type)) {
        if (!act_ready) {
            if (auto r = prepare_pq2_act(x, m, k, false, 0); !r) return r;
        }
        if (m == 1u) {
            void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &n, &k};
            return launch(f_pq2_m1_, panels, 1, 128, args);
        }
        if (m > kMaxBatch && f_pq2_gemm_tc_) {
            void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &m, &n, &k};
            return launch(f_pq2_gemm_tc_, (panels + 7u) / 8u, (m + 63u) / 64u, 256, args);
        }
        void* args[] = {&q8k_x_, &q8k_d_, &wp, &y, &m, &n, &k};
        return launch(f_pq2_mb_, panels, (m + 3u) / 4u, 128, args);
    }
    if (!act_ready) {
        void* qargs[] = {&x, &qx, &qd, &k};
        if (auto r = launch(f_q8k_quant_, k / 256u, m, 32, qargs); !r) return r;
    }
    const int qi = (w.type == GGMLType::Q4_K) ? 0 : (w.type == GGMLType::Q5_K) ? 1 : 2;
    if (m == 1u) {
        if (panels <= 512u && k >= 2048u && f_kq_coop8_[qi]) {
            void* args[] = {&qx, &qd, &wp, &y, &n, &k};
            return launch(f_kq_coop8_[qi], panels, 1, 256, args);
        }
        if (panels <= 4096u) {
            void* args[] = {&qx, &qd, &wp, &y, &n, &k};
            return launch(f_kq_coop1_[qi], panels, 1, 128, args);
        }
        void* args[] = {&qx, &qd, &wp, &y, &m, &n, &k};
        return launch(f_kq_[qi], (panels + 3u) / 4u, 1, 128, args);
    }
    void* args[] = {&qx, &qd, &wp, &y, &m, &n, &k};
    if (f_kq_gemm_tc_[qi] && m >= 9u) {
        return launch(f_kq_gemm_tc_[qi], (panels + 7u) / 8u, (m + 63u) / 64u, 256, args);
    }
    return launch(f_kq_gemm_[qi], (panels + 3u) / 4u, (m + 7u) / 8u, 128, args);
}

void CudaQwen35Decoder::mark_prof(bool prof_now, size_t& pool_idx, int cat) {
    if (!prof_now) return;
    if (pool_idx >= prof_pool_.size()) {
        CUevent ev = nullptr;
        if (api_->cuEventCreate(&ev, 0) != CUDA_SUCCESS) return;
        prof_pool_.push_back(ev);
    }
    CUevent ev = prof_pool_[pool_idx++];
    api_->cuEventRecord(ev, be_->stream());
    prof_marks_.push_back({cat, ev});
}

void CudaQwen35Decoder::layer_in_needs(uint32_t l, bool& need_q8k, bool& need_f32) const {
    const DevLayer& L = layers_[l];
    need_q8k = false;
    need_f32 = false;
    if (L.is_recr) {
        if (L.gdn_all_fused) {
            need_q8k = is_kquant(L.gdn_proj_all.type);
            need_f32 = !need_q8k;
        } else {
            need_q8k = is_kquant(L.qkv.type) || is_kquant(L.z.type);
            need_f32 = L.qkv_z_fused ? true : (!is_kquant(L.qkv.type) || !is_kquant(L.z.type));
            if (L.ab_fused) {
                need_q8k |= is_kquant(L.ab.type);
                need_f32 |= !is_kquant(L.ab.type);
            } else {
                need_q8k |= is_kquant(L.alpha.type) || is_kquant(L.beta.type);
                need_f32 |= !is_kquant(L.alpha.type) || !is_kquant(L.beta.type);
            }
        }
    } else {
        if (L.qkv_fused) {
            need_q8k = is_kquant(L.qkv_attn.type);
            need_f32 = !need_q8k;
        } else {
            need_q8k = is_kquant(L.q.type) || is_kquant(L.k.type) || is_kquant(L.v.type);
            need_f32 = !is_kquant(L.q.type) || !is_kquant(L.k.type) || !is_kquant(L.v.type);
        }
    }
}

bool CudaQwen35Decoder::layer_gu_need_q8k(uint32_t l) const {
    const DevLayer& L = layers_[l];
    if (d_.moe && !L.has_shexp) return false;
    return L.gu_fused ? is_kquant(L.gate_up.type) : (is_kquant(L.gate.type) || is_kquant(L.up.type));
}

bool CudaQwen35Decoder::layer_gu_need_f32(uint32_t l) const {
    const DevLayer& L = layers_[l];
    if (d_.moe && !L.has_shexp) return true;
    return L.gu_fused ? !is_kquant(L.gate_up.type) : (!is_kquant(L.gate.type) || !is_kquant(L.up.type));
}

Result<void> CudaQwen35Decoder::enqueue_layer_attn(uint32_t l, uint32_t m, bool long_ctx, bool x_q8k_ready,
                                                   bool x_pq2_ready, bool prof_now, size_t* pool_idx) {
    uint32_t E = d_.n_embd, hd = d_.head_dim, n_head = d_.n_head, n_kv = d_.n_kv, max_ctx = d_.max_ctx;
    uint32_t rotary_dim = d_.rotary_dim;
    uint32_t C = d_.ssm_conv_channels, Di = d_.ssm_d_inner, Hk = d_.ssm_n_group, Hv = d_.ssm_dt_rank, S = d_.ssm_d_state;
    uint32_t q_dim = n_head * hd, kv_dim = n_kv * hd;
    float eps = d_.rms_eps;
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    auto mark = [&](int cat) { if (pool_idx) mark_prof(prof_now, *pool_idx, cat); };
    DevLayer& L = layers_[l];
            if (L.is_recr) {
                CUdeviceptr qkv_in = 0, z_in = 0, alpha_in = 0, beta_in = 0;
                uint32_t qkv_stride = C, z_stride = Di, ab_stride = 2u * Hv;
                if (L.gdn_all_fused) {
                    const uint32_t tot = C + Di + 2u * Hv;
                    if (auto r = gemv_mat(xn_, L.gdn_proj_all, buf_a_, m, tot, E, x_q8k_ready); !r) return r;
                    qkv_in = buf_a_;
                    z_in = buf_a_ + size_t(C) * 4;
                    alpha_in = z_in + size_t(Di) * 4;
                    beta_in = alpha_in + size_t(Hv) * 4;
                    qkv_stride = z_stride = ab_stride = tot;
                } else {
                    if (L.qkv_z_fused) {
                        if (!x_pq2_ready) {
                            if (auto r = prepare_pq2_act(xn_, m, E, L.qkv_hadamard, signs_embd_); !r) return r;
                            x_pq2_ready = true;
                        }
                        if (auto r = gemv_mat(xn_, L.qkv_z, buf_a_, m, C + Di, E, true); !r) return r;
                        qkv_in = buf_a_;
                        z_in = buf_a_ + size_t(C) * 4;
                        qkv_stride = z_stride = C + Di;
                    } else if (m == 1u && is_kquant(L.qkv.type) && is_kquant(L.z.type)) {
                        if (!x_q8k_ready) {
                            void* qargs[] = {&xn_, &q8k_x_, &q8k_d_, &E};
                            if (auto r = launch(f_q8k_quant_, E / 256u, 1, 32, qargs); !r) return r;
                            x_q8k_ready = true;
                        }
                        uint32_t tq = kq_kind(L.qkv.type), tz = kq_kind(L.z.type), tv = 0u;
                        CUdeviceptr wq = L.qkv.ptr, wz = L.z.ptr;
                        void* args[] = {&q8k_x_, &q8k_d_, &wq, &wz, &wz, &buf_a_, &C, &Di, &E, &tq, &tz, &tv};
                        if (auto r = launch(f_kq_qkv_coop1_, (C + Di) / 8u, 1, 128, args); !r) return r;
                        qkv_in = buf_a_;
                        z_in = buf_a_ + size_t(C) * 4;
                        qkv_stride = C + Di;
                        z_stride = C + Di;
                    } else {
                        if (is_pq2(L.qkv.type) && !x_pq2_ready) {
                            if (auto r = prepare_pq2_act(xn_, m, E, L.qkv_hadamard, signs_embd_); !r) return r;
                            x_pq2_ready = true;
                        }
                        const bool qkv_rdy = is_pq2(L.qkv.type) ? x_pq2_ready : x_q8k_ready;
                        if (auto r = gemv_mat(xn_, L.qkv, buf_a_, m, C, E, qkv_rdy); !r) return r;
                        if (is_kquant(L.qkv.type)) x_q8k_ready = true;
                        CUdeviceptr zp = buf_a_ + size_t(m) * C * 4;
                        if (is_pq2(L.z.type) && !x_pq2_ready) {
                            if (auto r = prepare_pq2_act(xn_, m, E, L.qkv_hadamard, signs_embd_); !r) return r;
                            x_pq2_ready = true;
                        }
                        const bool z_rdy = is_pq2(L.z.type) ? x_pq2_ready : x_q8k_ready;
                        if (auto r = gemv_mat(xn_, L.z, zp, m, Di, E, z_rdy); !r) return r;
                        if (is_kquant(L.z.type)) x_q8k_ready = true;
                        qkv_in = buf_a_;
                        z_in = zp;
                        qkv_stride = C;
                        z_stride = Di;
                    }
                    if (L.ab_fused) {
                        if (auto r = gemv_mat(xn_, L.ab, buf_d_, m, 2u * Hv, E, x_q8k_ready, L.alpha_panel8); !r) return r;
                        alpha_in = buf_d_;
                        beta_in = buf_d_ + size_t(Hv) * 4;
                        ab_stride = 2u * Hv;
                    } else {
                        if (auto r = gemv_mat(xn_, L.alpha, buf_d_, m, Hv, E, x_q8k_ready, L.alpha_panel8); !r) return r;
                        CUdeviceptr bp = buf_d_ + size_t(m) * Hv * 4;
                        if (auto r = gemv_mat(xn_, L.beta, bp, m, Hv, E, x_q8k_ready, L.beta_panel8); !r) return r;
                        alpha_in = buf_d_;
                        beta_in = bp;
                        ab_stride = Hv;
                    }
                }
                mark(1);

                const int32_t lr = layer_recr_idx_[l];
                CUdeviceptr conv_state = recr_conv_ + size_t(lr) * recr_conv_layer_elems_ * 4;
                CUdeviceptr s_state = recr_s_ + size_t(lr) * recr_s_layer_elems_ * 4;
                const unsigned conv_blocks = 2u * Hk + (C - 2u * Hk * S + 127u) / 128u;
                {
                    CUdeviceptr wc = L.ssm_conv;
                    void* cargs[] = {&qkv_in, &wc, &conv_state, &buf_b_, &m, &C, &Hk, &S, &qkv_stride, &eps};
                    if (auto r = launch(f_conv_silu_, conv_blocks, 1, 128, cargs); !r) return r;
                }
                mark(2);
                {
                    CUdeviceptr sdt = L.ssm_dt, sa = L.ssm_a;
                    void* gargs[] = {&buf_b_, &alpha_in, &beta_in, &sdt, &sa, &s_state, &s_state, &buf_c_,
                                     &m, &C, &Di, &Hk, &Hv, &ab_stride};
                    const unsigned gdn_smem = (m > 1u) ? 17536u : 0u;
                    if (auto r = launch(f_gdn_step_, Hv, 8, 256, gargs, 1, gdn_smem); !r) return r;
                }
                mark(3);
                bool ssm_act_ready = false;
                CUdeviceptr snw = L.ssm_norm;
                if (is_kquant(L.ssm_out.type) && (Di & 255u) == 0u && (Hv & 1u) == 0u) {
                    CUdeviceptr opt_y = 0;
                    void* nargs[] = {&buf_c_, &z_in, &snw, &opt_y, &q8k_x_, &q8k_d_, &Di, &z_stride, &eps};
                    if (auto r = launch(f_gdn_norm_q8k_, Hv / 2u, m, 256, nargs); !r) return r;
                    ssm_act_ready = true;
                } else {
                    void* nargs[] = {&buf_c_, &z_in, &snw, &Di, &z_stride, &eps};
                    if (auto r = launch(f_gdn_norm_, Hv, m, 128, nargs); !r) return r;
                    if (is_pq2(L.ssm_out.type)) {
                        const uint32_t phd = L.ssm_out_gdn_v_perm ? S : 0u;
                        const uint32_t pnk = L.ssm_out_gdn_v_perm ? Hk : 0u;
                        const uint32_t prep = L.ssm_out_gdn_v_perm ? (Hv / Hk) : 0u;
                        if (auto r = prepare_pq2_act(buf_c_, m, Di, L.ssm_out_hadamard, signs_di_, phd, pnk, prep); !r) return r;
                        ssm_act_ready = true;
                    }
                }
                mark(4);
                if (auto r = gemv_mat(buf_c_, L.ssm_out, proj_, m, E, Di, ssm_act_ready); !r) return r;
                mark(5);
            } else {
                uint32_t q_rows = L.gated_q ? 2u * q_dim : q_dim;
                uint32_t qkv_tot = q_rows + 2u * kv_dim;
                uint32_t q_rot_stride = q_dim + 2u * kv_dim;
                CUdeviceptr qkv_src = buf_a_;
                if (L.qkv_fused) {
                    bool qkv_ready = x_q8k_ready;
                    if (is_pq2(L.qkv_attn.type)) {
                        if (!x_pq2_ready) {
                            if (auto r = prepare_pq2_act(xn_, m, E, L.q_hadamard, signs_embd_); !r) return r;
                            x_pq2_ready = true;
                        }
                        qkv_ready = x_pq2_ready;
                    }
                    if (auto r = gemv_mat(xn_, L.qkv_attn, buf_a_, m, qkv_tot, E, qkv_ready); !r) return r;
                } else if (m == 1u && is_kquant(L.q.type) && is_kquant(L.k.type) && is_kquant(L.v.type)) {
                    if (!x_q8k_ready) {
                        void* qargs[] = {&xn_, &q8k_x_, &q8k_d_, &E};
                        if (auto r = launch(f_q8k_quant_, E / 256u, 1, 32, qargs); !r) return r;
                        x_q8k_ready = true;
                    }
                    uint32_t tq = kq_kind(L.q.type), tk = kq_kind(L.k.type), tv = kq_kind(L.v.type);
                    CUdeviceptr wq = L.q.ptr, wk = L.k.ptr, wv = L.v.ptr;
                    void* args[] = {&q8k_x_, &q8k_d_, &wq, &wk, &wv, &buf_a_, &q_rows, &kv_dim, &E, &tq, &tk, &tv};
                    if (auto r = launch(f_kq_qkv_coop1_, qkv_tot / 8u, 1, 128, args); !r) return r;
                } else {
                    bool kq_done = x_q8k_ready;
                    if (!kq_done && (is_kquant(L.q.type) || is_kquant(L.k.type) || is_kquant(L.v.type))) {
                        void* qargs[] = {&xn_, &q8k_x_, &q8k_d_, &E};
                        if (auto r = launch(f_q8k_quant_, E / 256u, m, 32, qargs); !r) return r;
                        kq_done = true;
                    }
                    if ((is_pq2(L.q.type) || is_pq2(L.k.type) || is_pq2(L.v.type)) && !x_pq2_ready) {
                        if (auto r = prepare_pq2_act(xn_, m, E, L.q_hadamard, signs_embd_); !r) return r;
                        x_pq2_ready = true;
                    }
                    CUdeviceptr k_ptr = buf_a_ + size_t(m) * q_rows * 4;
                    CUdeviceptr v_ptr = k_ptr + size_t(m) * kv_dim * 4;
                    if (auto r = gemv_mat(xn_, L.q, buf_a_, m, q_rows, E, is_pq2(L.q.type) ? x_pq2_ready : kq_done); !r) return r;
                    if (auto r = gemv_mat(xn_, L.k, k_ptr, m, kv_dim, E, is_pq2(L.k.type) ? x_pq2_ready : kq_done); !r) return r;
                    if (auto r = gemv_mat(xn_, L.v, v_ptr, m, kv_dim, E, is_pq2(L.v.type) ? x_pq2_ready : kq_done); !r) return r;
                    if (m > 1u) {
                        uint32_t m_arg = m, qv = q_rows, kvv = kv_dim;
                        void* pargs[] = {&buf_a_, &buf_d_, &m_arg, &qv, &kvv};
                        if (auto r = launch(f_pack_qkv_, (qkv_tot + 255u) / 256u, m, 256, pargs); !r) return r;
                        qkv_src = buf_d_;
                    }
                }
                mark(1);

                const int32_t kvi = layer_kv_idx_[l];
                CUdeviceptr kc = k_cache_ + size_t(kvi) * kv_layer_elems_ * 2;
                CUdeviceptr vc = v_cache_ + size_t(kvi) * kv_layer_elems_ * 2;
                CUdeviceptr qn = L.q_norm, kn = L.k_norm;
                CUdeviceptr gate_out = L.gated_q ? buf_d_ : CUdeviceptr(0);
                if (L.gated_q && qkv_src == buf_d_) gate_out = buf_a_;
                uint32_t gated_u = L.gated_q ? 1u : 0u;
                void* qargs[] = {&qkv_src, &buf_b_, &gate_out, &qn, &kn, &inv_freq_, &pos_, &kc, &vc,
                                 &n_head, &n_kv, &hd, &rotary_dim, &max_ctx, &qkv_tot, &q_rot_stride, &gated_u, &eps};
                if (auto r = launch(f_qk_partial_, n_head + 2u * n_kv, m, hd / 2u, qargs); !r) return r;
                mark(6);

                const unsigned gqa = n_head / n_kv;
                if (m > kMaxBatch && f_attn_prefill_ && gqa <= 16u && (16u % gqa) == 0u) {
                    const unsigned bq = 32u / gqa;
                    void* aargs[] = {&buf_b_, &kc, &vc, &buf_c_, &pos_, &m, &n_head, &n_kv, &max_ctx, &scale};
                    if (auto r = launch(f_attn_prefill_, n_kv, (m + bq - 1u) / bq, 512, aargs); !r) return r;
                } else if (long_ctx && has_gqa_split_) {
                    uint32_t ns = kAttnSplits;
                    void* aargs[] = {&buf_b_, &kc, &vc, &buf_c_, &attn_split_, &pos_, &n_head, &n_kv, &max_ctx, &scale, &ns};
                    if (auto r = launch(f_attn_split_, n_kv, m, 256, aargs, ns); !r) return r;
                    void* cargs[] = {&attn_split_, &buf_c_, &pos_, &n_head, &hd, &ns};
                    if (auto r = launch(f_attn_comb_, n_head, m, hd, cargs); !r) return r;
                } else {
                    void* aargs[] = {&buf_b_, &kc, &vc, &buf_c_, &pos_, &n_head, &n_kv, &max_ctx, &scale};
                    if (auto r = launch(f_attn_, n_head, m, 512, aargs); !r) return r;
                }
                mark(7);

                bool o_act_ready = false;
                if (L.gated_q) {
                    if (is_kquant(L.o.type) && (q_dim & 255u) == 0u) {
                        CUdeviceptr opt_y = 0;
                        void* gargs[] = {&buf_c_, &gate_out, &opt_y, &q8k_x_, &q8k_d_, &q_dim};
                        if (auto r = launch(f_mul_sig_q8k_, q_dim >> 8, m, 32, gargs); !r) return r;
                        o_act_ready = true;
                    } else {
                        uint32_t tot_o = m * q_dim;
                        void* gargs[] = {&buf_c_, &gate_out, &tot_o};
                        if (auto r = launch(f_mul_sig_, (tot_o + 255u) / 256u, 1, 256, gargs); !r) return r;
                    }
                }
                if (!o_act_ready && is_pq2(L.o.type)) {
                    if (auto r = prepare_pq2_act(buf_c_, m, q_dim, L.o_hadamard, signs_qdim_); !r) return r;
                    o_act_ready = true;
                }
                mark(8);
                if (auto r = gemv_mat(buf_c_, L.o, proj_, m, E, q_dim, o_act_ready); !r) return r;
                mark(9);
            }
    return {};
}

Result<void> CudaQwen35Decoder::enqueue_ffn_proj(uint32_t l, uint32_t m, uint32_t F, bool gu_q8k_ready,
                                                 CUdeviceptr out_y, bool prof_now, size_t* pool_idx) {
    uint32_t E = d_.n_embd;
    auto mark = [&](int cat) { if (pool_idx) mark_prof(prof_now, *pool_idx, cat); };
    DevLayer& L = layers_[l];
            if (L.gu_fused) {
                bool gu_ready = gu_q8k_ready;
                if (is_pq2(L.gate_up.type)) {
                    if (auto r = prepare_pq2_act(xn_, m, E, L.gate_hadamard, signs_embd_); !r) return r;
                    gu_ready = true;
                }
                if (auto r = gemv_mat(xn_, L.gate_up, buf_a_, m, 2u * F, E, gu_ready); !r) return r;
            } else {
                bool kq_done = gu_q8k_ready;
                if (!kq_done && layer_gu_need_q8k(l)) {
                    void* qargs[] = {&xn_, &q8k_x_, &q8k_d_, &E};
                    if (auto r = launch(f_q8k_quant_, E / 256u, m, 32, qargs); !r) return r;
                    kq_done = true;
                }
                bool pq2_done = false;
                if (is_pq2(L.gate.type) || is_pq2(L.up.type)) {
                    if (auto r = prepare_pq2_act(xn_, m, E, L.gate_hadamard, signs_embd_); !r) return r;
                    pq2_done = true;
                }
                if (auto r = gemv_mat(xn_, L.gate, buf_a_, m, F, E, is_pq2(L.gate.type) ? pq2_done : kq_done); !r) return r;
                CUdeviceptr up_ptr = buf_a_ + size_t(m) * F * 4;
                if (auto r = gemv_mat(xn_, L.up, up_ptr, m, F, E, is_pq2(L.up.type) ? pq2_done : kq_done); !r) return r;
            }
            mark(11);
            bool down_act_ready = false;
            if (m == 1u && L.gu_fused && is_kquant(L.down.type) && (F & 255u) == 0u) {
                void* args[] = {&buf_a_, &q8k_x_, &q8k_d_, &F};
                if (auto r = launch(f_swiglu_q8k_, F >> 8, 1, 256, args); !r) return r;
                down_act_ready = true;
            } else if (L.gu_fused || m == 1u) {
                void* args[] = {&buf_a_, &buf_b_, &F};
                if (auto r = launch(f_swiglu_, (F + 255u) / 256u, m, 256, args); !r) return r;
            } else {
                CUdeviceptr up_ptr = buf_a_ + size_t(m) * F * 4;
                void* args[] = {&buf_a_, &up_ptr, &buf_b_, &F};
                if (auto r = launch(f_swiglu_split_, (F + 255u) / 256u, m, 256, args); !r) return r;
            }
            if (!down_act_ready && is_pq2(L.down.type)) {
                if (auto r = prepare_pq2_act(buf_b_, m, F, L.down_hadamard, signs_ff_); !r) return r;
                down_act_ready = true;
            }
            mark(12);
            if (auto r = gemv_mat(buf_b_, L.down, out_y, m, E, F, down_act_ready); !r) return r;
            mark(13);
    return {};
}

Result<void> CudaQwen35Decoder::enqueue_step(uint32_t m, uint32_t logits_mode, bool long_ctx, uint32_t phase) {
    CUstream st = be_->stream();
    uint32_t E = d_.n_embd, F = d_.n_ff;
    float eps = d_.rms_eps;
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u)
                                                     : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);

    const bool prof_now = prof_enabled_ && (m == 1u || (phase == 1u && m > kMaxBatch));
    size_t pool_idx = 0;
    auto mark = [&](int cat) { mark_prof(prof_now, pool_idx, cat); };
    if (prof_now) prof_marks_.clear();

    const bool can_rms_q8k = (m == 1u) && ((E & 255u) == 0u);
    bool x_q8k_ready = false;
    bool x_pq2_ready = false;
    if (phase == 0u || phase == 1u) {
        mark(0);
        if (m <= kMaxBatch) {
            if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, host_pos_, 4, st), "upload pos"); !r) return r;
            if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, size_t(m) * E * 4, st), "upload x"); !r) return r;
        }
        {
            CUdeviceptr w = layers_[0].attn_norm;
            bool nq = false, nf = false;
            layer_in_needs(0u, nq, nf);
            if (can_rms_q8k && nq) {
                CUdeviceptr yp = nf ? xn_ : CUdeviceptr(0);
                void* args[] = {&hidden_, &w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_rms_q8k_, 1, 1, 256, args); !r) return r;
                x_q8k_ready = true;
            } else {
                void* args[] = {&hidden_, &w, &xn_, &E, &eps};
                if (auto r = launch(f_rms_, 1, m, norm_threads, args); !r) return r;
            }
        }
        mark(10);

        for (uint32_t l = 0; l < n_gpu_; ++l) {
            DevLayer& L = layers_[l];
            if (auto r = enqueue_layer_attn(l, m, long_ctx, x_q8k_ready, x_pq2_ready, prof_now, &pool_idx); !r) return r;
            bool gu_q8k_ready = false;
            {
                CUdeviceptr fw = L.ffn_norm;
                if (can_rms_q8k && layer_gu_need_q8k(l)) {
                    CUdeviceptr yp = layer_gu_need_f32(l) ? xn_ : CUdeviceptr(0);
                    void* args[] = {&hidden_, &proj_, &fw, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                    if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
                    gu_q8k_ready = true;
                } else {
                    void* args[] = {&hidden_, &proj_, &fw, &xn_, &E, &eps};
                    if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
                }
            }
            mark(10);
            if (auto r = enqueue_ffn_proj(l, m, F, gu_q8k_ready, proj_, prof_now, &pool_idx); !r) return r;

            x_q8k_ready = false;
            x_pq2_ready = false;
            if (l + 1u < n_gpu_) {
                CUdeviceptr w = layers_[l + 1u].attn_norm;
                bool nq = false, nf = false;
                layer_in_needs(l + 1u, nq, nf);
                if (can_rms_q8k && nq) {
                    CUdeviceptr yp = nf ? xn_ : CUdeviceptr(0);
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
            mark(10);
        }
        if (phase == 1u) {
            if (m <= kMaxBatch) {
                if (auto r = check(api_->cuMemcpyDtoHAsync(host_x_, hidden_, size_t(m) * E * 4, st), "dl prefix x"); !r) return r;
            }
            return {};
        }
    }

    if (logits_mode != 0u) {
        const bool want_all = (logits_mode == 2u || logits_mode == 4u) && m > 1u;
        const bool argmax_only = (logits_mode == 3u || logits_mode == 4u);
        uint32_t lm_m = want_all ? m : 1u;
        CUdeviceptr lm_x = xn_;
        bool lm_act_ready = (phase == 0u) && x_q8k_ready;
        if (phase == 2u) {
            if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, size_t(lm_m) * E * 4, st), "ul head x"); !r) return r;
            CUdeviceptr onw = out_norm_;
            if (lm_m == 1u && ((E & 255u) == 0u) && is_kquant(lm_head_.type)) {
                CUdeviceptr yp = CUdeviceptr(0);
                void* rargs[] = {&hidden_, &onw, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_rms_q8k_, 1, 1, 256, rargs); !r) return r;
                lm_act_ready = true;
            } else {
                void* rargs[] = {&hidden_, &onw, &xn_, &E, &eps};
                if (auto r = launch(f_rms_, 1, lm_m, norm_threads, rargs); !r) return r;
            }
        } else {
            lm_x = want_all ? xn_ : (xn_ + size_t(m - 1u) * E * 4);
            if (want_all) lm_act_ready = false;
        }
        if (is_pq2(lm_head_.type)) {
            if (auto r = prepare_pq2_act(lm_x, lm_m, E, d_.lm_head_hadamard, signs_embd_); !r) return r;
            lm_act_ready = true;
        }
        if (auto r = gemv_mat(lm_x, lm_head_, logits_, lm_m, d_.vocab, E, lm_act_ready); !r) return r;
        if (argmax_only) {
            uint32_t v = d_.vocab, nb = kArgmaxBlocks;
            void* a1[] = {&logits_, &argmax_val_, &argmax_idx_, &v, &nb};
            if (auto r = launch(f_argmax1_, nb, lm_m, 256, a1); !r) return r;
            void* a2[] = {&argmax_val_, &argmax_idx_, &argmax_out_, &nb};
            if (auto r = launch(f_argmax2_, 1, lm_m, 256, a2); !r) return r;
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_argmax_, argmax_out_, size_t(lm_m) * 4, st), "dl argmax"); !r) return r;
        } else {
            if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_, size_t(lm_m) * d_.vocab * 4, st), "dl logits"); !r) return r;
        }
        if (prof_now) mark(14);
    }
    return {};
}

Result<void> CudaQwen35Decoder::step_batch(const float* x, uint32_t n_tokens, uint32_t pos0, float* logits,
                                           bool all_token_logits, uint32_t* out_argmax) {
    if (!is_whole_model()) return fail("cuda q35: step_batch requires whole model in VRAM");
    if (n_tokens == 0 || n_tokens > kMaxBatch) return fail("cuda q35: n_tokens out of [1, 8]");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda q35: pos out of max_ctx");
    if (auto r = be_->make_current(); !r) return r;

    const bool long_ctx = has_gqa_split_ && ((pos0 + n_tokens) >= kLongCtxThresh);
    const uint32_t lm = (!logits && !out_argmax) ? 0u
                        : (out_argmax ? (all_token_logits ? 4u : 3u) : (all_token_logits ? 2u : 1u));
    const uint32_t gi = ((long_ctx ? kMaxBatch : 0u) + (n_tokens - 1u)) * 5u + lm;
    const size_t x_bytes = size_t(n_tokens) * d_.n_embd * 4ull;
    const uint32_t lm_m = (all_token_logits && n_tokens > 1u) ? n_tokens : 1u;

    *host_pos_ = pos0;
    std::memcpy(host_x_, x, x_bytes);
    CUstream st = be_->stream();

    const char* genv = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_ok = !prof_enabled_ && !(genv && genv[0] == '0');
    if (graphs_ok && !exec_[gi] && !graph_tried_[gi] && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
        api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch) {
        graph_tried_[gi] = true;
        CUgraph g = nullptr;
        CUgraphExec ge = nullptr;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, lm, long_ctx, 0u);
            if (api_->cuStreamEndCapture(st, &g) == CUDA_SUCCESS && g && er) {
                if (api_->cuGraphInstantiateWithFlags(&ge, g, 0) == CUDA_SUCCESS && ge) {
                    graph_[gi] = g;
                    exec_[gi] = ge;
                    graph_ok_ = true;
                } else {
                    if (api_->cuGraphDestroy) api_->cuGraphDestroy(g);
                }
            } else {
                if (g && api_->cuGraphDestroy) api_->cuGraphDestroy(g);
            }
        }
    }
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, lm, long_ctx, 0u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "step sync"); !r) return r;
    if (prof_enabled_ && n_tokens == 1u) flush_prof(prof_dec_);
    if (out_argmax) {
        for (uint32_t i = 0; i < lm_m; ++i) out_argmax[i] = host_argmax_[i];
    } else if (logits) {
        std::memcpy(logits, host_logits_, size_t(lm_m) * d_.vocab * 4ull);
    }
    return {};
}

Result<void> CudaQwen35Decoder::step_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden) {
    if (!ready_) return fail("cuda q35: not initialized");
    if (n_tokens == 0 || n_tokens > kMaxBatch) return fail("cuda q35: n_tokens out of [1, 8]");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda q35: pos out of max_ctx");
    if (auto r = be_->make_current(); !r) return r;

    const bool long_ctx = has_gqa_split_ && ((pos0 + n_tokens) >= kLongCtxThresh);
    const uint32_t gi = 80u + (long_ctx ? kMaxBatch : 0u) + (n_tokens - 1u);
    const size_t x_bytes = size_t(n_tokens) * d_.n_embd * 4ull;
    *host_pos_ = pos0;
    std::memcpy(host_x_, x, x_bytes);
    CUstream st = be_->stream();

    const char* genv = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_ok = !prof_enabled_ && !(genv && genv[0] == '0');
    if (graphs_ok && !exec_[gi] && !graph_tried_[gi] && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
        api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch) {
        graph_tried_[gi] = true;
        CUgraph g = nullptr;
        CUgraphExec ge = nullptr;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, 0u, long_ctx, 1u);
            if (api_->cuStreamEndCapture(st, &g) == CUDA_SUCCESS && g && er) {
                if (api_->cuGraphInstantiateWithFlags(&ge, g, 0) == CUDA_SUCCESS && ge) {
                    graph_[gi] = g;
                    exec_[gi] = ge;
                    graph_ok_ = true;
                } else {
                    if (api_->cuGraphDestroy) api_->cuGraphDestroy(g);
                }
            } else {
                if (g && api_->cuGraphDestroy) api_->cuGraphDestroy(g);
            }
        }
    }
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch prefix"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, 0u, long_ctx, 1u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "step_prefix sync"); !r) return r;
    if (prof_enabled_ && n_tokens == 1u) flush_prof(prof_dec_);
    std::memcpy(out_hidden, host_x_, x_bytes);
    return {};
}

Result<void> CudaQwen35Decoder::prefill_prefix(const float* x, uint32_t n_tokens, uint32_t pos0, float* out_hidden) {
    if (!ready_) return fail("cuda q35: not initialized");
    if (n_tokens == 0 || n_tokens > max_batch_) return fail("cuda q35: prefill batch exceeds max_prefill_batch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda q35: pos out of max_ctx");
    if (n_tokens <= kMaxBatch && out_hidden) return step_prefix(x, n_tokens, pos0, out_hidden);
    if (auto r = be_->make_current(); !r) return r;

    const size_t x_bytes = size_t(n_tokens) * d_.n_embd * 4ull;
    CUstream st = be_->stream();
    if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, &pos0, 4, st), "upload prefill pos"); !r) return r;
    std::memcpy(host_x_, x, x_bytes);
    if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, x_bytes, st), "upload prefill x"); !r) return r;

    if (auto r = enqueue_step(n_tokens, 0u, false, 1u); !r) return r;
    if (out_hidden) {
        if (auto r = check(api_->cuMemcpyDtoHAsync(host_x_, hidden_, x_bytes, st), "dl prefill x"); !r) return r;
        if (auto r = check(api_->cuStreamSynchronize(st), "prefill sync"); !r) return r;
        flush_prof(prof_pre_);
        std::memcpy(out_hidden, host_x_, x_bytes);
        return {};
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "prefill sync"); !r) return r;
    flush_prof(prof_pre_);
    return {};
}

Result<void> CudaQwen35Decoder::step_head(const float* hidden, uint32_t n_tokens, float* logits,
                                          bool all_token_logits, uint32_t* out_argmax) {
    if (!ready_) return fail("cuda q35: not initialized");
    if (n_tokens == 0 || n_tokens > kMaxBatch) return fail("cuda q35: n_tokens out of [1, 8]");
    if (!logits && !out_argmax) return {};
    if (auto r = be_->make_current(); !r) return r;

    const uint32_t lm = out_argmax ? (all_token_logits ? 4u : 3u) : (all_token_logits ? 2u : 1u);
    const uint32_t lm_m = (all_token_logits && n_tokens > 1u) ? n_tokens : 1u;
    const uint32_t gi = 96u + (lm - 1u) * kMaxBatch + (n_tokens - 1u);
    const float* x_src = (lm_m == 1u && n_tokens > 1u) ? (hidden + size_t(n_tokens - 1u) * d_.n_embd) : hidden;
    std::memcpy(host_x_, x_src, size_t(lm_m) * d_.n_embd * 4ull);
    CUstream st = be_->stream();

    const char* genv = std::getenv("RI_CUDA_GRAPH");
    const bool graphs_ok = !prof_enabled_ && !(genv && genv[0] == '0');
    if (graphs_ok && !exec_[gi] && !graph_tried_[gi] && api_->cuStreamBeginCapture && api_->cuStreamEndCapture &&
        api_->cuGraphInstantiateWithFlags && api_->cuGraphLaunch) {
        graph_tried_[gi] = true;
        CUgraph g = nullptr;
        CUgraphExec ge = nullptr;
        if (api_->cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
            auto er = enqueue_step(n_tokens, lm, false, 2u);
            if (api_->cuStreamEndCapture(st, &g) == CUDA_SUCCESS && g && er) {
                if (api_->cuGraphInstantiateWithFlags(&ge, g, 0) == CUDA_SUCCESS && ge) {
                    graph_[gi] = g;
                    exec_[gi] = ge;
                    graph_ok_ = true;
                } else {
                    if (api_->cuGraphDestroy) api_->cuGraphDestroy(g);
                }
            } else {
                if (g && api_->cuGraphDestroy) api_->cuGraphDestroy(g);
            }
        }
    }
    if (exec_[gi]) {
        if (auto r = check(api_->cuGraphLaunch(exec_[gi], st), "cuGraphLaunch head"); !r) return r;
    } else {
        if (auto r = enqueue_step(n_tokens, lm, false, 2u); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "step_head sync"); !r) return r;
    if (prof_enabled_ && n_tokens == 1u) flush_prof(prof_dec_);
    if (out_argmax) {
        for (uint32_t i = 0; i < lm_m; ++i) out_argmax[i] = host_argmax_[i];
    } else if (logits) {
        std::memcpy(logits, host_logits_, size_t(lm_m) * d_.vocab * 4ull);
    }
    return {};
}

Result<void> CudaQwen35Decoder::download_logits(float* dst, uint32_t row) const {
    if (!ready_) return fail("cuda q35: not initialized");
    if (row >= kMaxBatch) return fail("cuda q35: logit row out of range");
    if (auto r = be_->make_current(); !r) return r;
    const size_t row_bytes = size_t(d_.vocab) * 4ull;
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_ + size_t(row) * row_bytes, row_bytes, be_->stream()),
                       "download logits"); !r) return r;
    if (auto r = check(api_->cuStreamSynchronize(be_->stream()), "download logits sync"); !r) return r;
    std::memcpy(dst, host_logits_, row_bytes);
    return {};
}

Result<void> CudaQwen35Decoder::download_gdn_state(GdnSnapshot& out) const {
    if (!ready_) return fail("cuda q35: not initialized");
    if (auto r = be_->make_current(); !r) return r;
    const size_t ce = size_t(n_gpu_recr_) * recr_conv_layer_elems_;
    const size_t se = size_t(n_gpu_recr_) * recr_s_layer_elems_;
    out.conv.resize(ce);
    out.s.resize(se);
    if (ce > 0 && recr_conv_) {
        if (auto r = check(api_->cuMemcpyDtoHAsync(out.conv.data(), recr_conv_, ce * 4ull, be_->stream()), "dl conv"); !r) return r;
    }
    if (se > 0 && recr_s_) {
        if (auto r = check(api_->cuMemcpyDtoHAsync(out.s.data(), recr_s_, se * 4ull, be_->stream()), "dl s"); !r) return r;
    }
    return check(api_->cuStreamSynchronize(be_->stream()), "dl gdn state sync");
}

Result<void> CudaQwen35Decoder::upload_gdn_state(const GdnSnapshot& snap) {
    if (!ready_) return fail("cuda q35: not initialized");
    if (auto r = be_->make_current(); !r) return r;
    const size_t ce = size_t(n_gpu_recr_) * recr_conv_layer_elems_;
    const size_t se = size_t(n_gpu_recr_) * recr_s_layer_elems_;
    if (snap.conv.size() != ce || snap.s.size() != se) return fail("cuda q35: snapshot size mismatch");
    if (ce > 0 && recr_conv_) {
        if (auto r = check(api_->cuMemcpyHtoDAsync(recr_conv_, snap.conv.data(), ce * 4ull, be_->stream()), "ul conv"); !r) return r;
    }
    if (se > 0 && recr_s_) {
        if (auto r = check(api_->cuMemcpyHtoDAsync(recr_s_, snap.s.data(), se * 4ull, be_->stream()), "ul s"); !r) return r;
    }
    return check(api_->cuStreamSynchronize(be_->stream()), "ul gdn state sync");
}

Result<void> CudaQwen35Decoder::moe_begin_eval(const float* x, uint32_t n_tokens, uint32_t pos0) {
    if (!is_moe()) return fail("cuda q35: moe_begin_eval requires MoE model");
    if (n_tokens == 0 || n_tokens > max_batch_) return fail("cuda q35: MoE batch exceeds max_prefill_batch");
    if (pos0 + n_tokens > d_.max_ctx) return fail("cuda q35: pos out of max_ctx");
    if (auto r = be_->make_current(); !r) return r;

    CUstream st = be_->stream();
    uint32_t E = d_.n_embd;
    float eps = d_.rms_eps;
    const size_t x_bytes = size_t(n_tokens) * E * 4ull;
    *host_pos_ = pos0;
    std::memcpy(host_x_, x, x_bytes);
    if (auto r = check(api_->cuMemcpyHtoDAsync(pos_, host_pos_, 4, st), "moe ul pos"); !r) return r;
    if (auto r = check(api_->cuMemcpyHtoDAsync(hidden_, host_x_, x_bytes, st), "moe ul x"); !r) return r;

    moe_q8k_ready_ = false;
    moe_pq2_ready_ = false;
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u)
                                                     : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);
    CUdeviceptr w = layers_[0].attn_norm;
    bool nq = false, nf = false;
    layer_in_needs(0u, nq, nf);
    if (n_tokens == 1u && ((E & 255u) == 0u) && nq) {
        CUdeviceptr yp = nf ? xn_ : CUdeviceptr(0);
        void* args[] = {&hidden_, &w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
        if (auto r = launch(f_rms_q8k_, 1, 1, 256, args); !r) return r;
        moe_q8k_ready_ = true;
    } else {
        void* args[] = {&hidden_, &w, &xn_, &E, &eps};
        if (auto r = launch(f_rms_, 1, n_tokens, norm_threads, args); !r) return r;
    }
    return {};
}

Result<void> CudaQwen35Decoder::moe_attn_step(uint32_t l, uint32_t m, uint32_t pos0, float* out_norm_host) {
    if (!is_moe() || l >= n_gpu_) return fail("cuda q35: invalid moe_attn_step");
    if (auto r = be_->make_current(); !r) return r;

    CUstream st = be_->stream();
    const bool long_ctx = (m <= kMaxBatch) && has_gqa_split_ && ((pos0 + m) >= kLongCtxThresh);
    if (auto r = enqueue_layer_attn(l, m, long_ctx, moe_q8k_ready_, moe_pq2_ready_); !r) return r;

    uint32_t E = d_.n_embd;
    float eps = d_.rms_eps;
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u)
                                                     : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);
    const DevLayer& L = layers_[l];
    CUdeviceptr fw = L.ffn_norm;
    bool gu_q8k_ready = false;
    if (L.has_shexp && m == 1u && ((E & 255u) == 0u) && layer_gu_need_q8k(l)) {
        // CPU MoE routing & experts always require float xn_ even when GPU shexp uses Q8_K.
        CUdeviceptr yp = xn_;
        void* args[] = {&hidden_, &proj_, &fw, &yp, &q8k_x_, &q8k_d_, &E, &eps};
        if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
        gu_q8k_ready = true;
    } else {
        void* args[] = {&hidden_, &proj_, &fw, &xn_, &E, &eps};
        if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
    }

    const size_t x_bytes = size_t(m) * E * 4ull;
    if (auto r = check(api_->cuMemcpyDtoHAsync(host_x_, xn_, x_bytes, st), "moe dl norm"); !r) return r;
    if (L.has_shexp) {
        if (auto r = check(api_->cuEventRecord(ev_norm_, st), "moe ev_norm"); !r) return r;
        if (auto r = enqueue_ffn_proj(l, m, d_.n_ff_shexp, gu_q8k_ready, proj_); !r) return r;
        CUdeviceptr sw = L.shexp_gate_inp;
        void* sargs[] = {&xn_, &sw, &proj_, &hidden_, &E};
        if (auto r = launch(f_moe_shexp_add_, 1, m, 256, sargs); !r) return r;
        if (auto r = check(api_->cuEventSynchronize(ev_norm_), "moe ev_norm sync"); !r) return r;
    } else {
        if (auto r = check(api_->cuStreamSynchronize(st), "moe attn sync"); !r) return r;
        moe_stage_armed_[0] = moe_stage_armed_[1] = false;
    }
    std::memcpy(out_norm_host, host_x_, x_bytes);
    return {};
}

void CudaQwen35Decoder::moe_unlink_slot(int32_t idx) {
    DevMoeSlot& s = moe_slots_[static_cast<size_t>(idx)];
    if (s.tier == 0) return;
    int32_t& hd = (s.tier == 1) ? moe_prob_head_ : moe_prot_head_;
    int32_t& tl = (s.tier == 1) ? moe_prob_tail_ : moe_prot_tail_;
    size_t& sz = (s.tier == 1) ? moe_size_prob_ : moe_size_prot_;
    if (s.prev >= 0) moe_slots_[static_cast<size_t>(s.prev)].next = s.next;
    else hd = s.next;
    if (s.next >= 0) moe_slots_[static_cast<size_t>(s.next)].prev = s.prev;
    else tl = s.prev;
    s.prev = s.next = -1;
    s.tier = 0;
    if (sz > 0) --sz;
}

void CudaQwen35Decoder::moe_push_front(int32_t idx, uint8_t tier) {
    DevMoeSlot& s = moe_slots_[static_cast<size_t>(idx)];
    int32_t& hd = (tier == 1) ? moe_prob_head_ : moe_prot_head_;
    int32_t& tl = (tier == 1) ? moe_prob_tail_ : moe_prot_tail_;
    size_t& sz = (tier == 1) ? moe_size_prob_ : moe_size_prot_;
    s.prev = -1;
    s.next = hd;
    if (hd >= 0) moe_slots_[static_cast<size_t>(hd)].prev = idx;
    else tl = idx;
    hd = idx;
    s.tier = tier;
    ++sz;
}

void CudaQwen35Decoder::moe_trim_prot() {
    while (moe_size_prot_ > moe_cap_prot_ && moe_prot_tail_ >= 0) {
        const int32_t vict = moe_prot_tail_;
        moe_unlink_slot(vict);
        moe_slots_[static_cast<size_t>(vict)].freq >>= 1;
        moe_push_front(vict, 1);
    }
}

void CudaQwen35Decoder::moe_touch_slot(int32_t idx) {
    DevMoeSlot& s = moe_slots_[static_cast<size_t>(idx)];
    if (s.tier == 1) {
        moe_unlink_slot(idx);
        if (s.freq < 255) ++s.freq;
        moe_push_front(idx, 2);
        moe_trim_prot();
    } else if (s.tier == 2) {
        if (s.freq < 255) ++s.freq;
        if (moe_prot_head_ != idx) {
            moe_unlink_slot(idx);
            moe_push_front(idx, 2);
        }
    }
}

bool CudaQwen35Decoder::moe_expert_resident(uint32_t l, uint32_t e) const {
    if (moe_slots_.empty() || l >= n_gpu_ || e >= d_.n_expert) return false;
    return moe_exp_to_slot_[size_t(l) * d_.n_expert + e] >= 0;
}

bool CudaQwen35Decoder::moe_expert_should_promote(uint32_t l, uint32_t e) {
    if (moe_slots_.empty() || l >= n_gpu_ || e >= d_.n_expert) return false;
    const size_t eid = size_t(l) * d_.n_expert + e;
    if (moe_exp_to_slot_[eid] >= 0) return false;
    if (++moe_access_cnt_ >= 2048u) {
        moe_access_cnt_ = 0;
        for (uint8_t& f : moe_exp_freq_) f >>= 1;
        for (auto& sl : moe_slots_) sl.freq >>= 1;
    }
    uint8_t& f = moe_exp_freq_[eid];
    f = (f <= 253) ? static_cast<uint8_t>(f + 2) : 255;
    if (moe_free_cursor_ < moe_slots_.size()) return true;
    const int32_t vict = (moe_prob_tail_ >= 0) ? moe_prob_tail_ : moe_prot_tail_;
    if (vict < 0) return false;
    return f >= 8 && f > static_cast<uint8_t>(std::min<unsigned>(255u, unsigned(moe_slots_[static_cast<size_t>(vict)].freq) + 2u));
}

Result<void> CudaQwen35Decoder::moe_promote_expert(uint32_t l, uint32_t e,
                                                   const uint8_t* gate, const uint8_t* up, const uint8_t* down) {
    if (moe_slots_.empty() || l >= n_gpu_ || e >= d_.n_expert) return {};
    const size_t eid = size_t(l) * d_.n_expert + e;
    if (moe_exp_to_slot_[eid] >= 0) return {};
    if (auto r = be_->make_current(); !r) return r;

    int32_t slot = -1;
    if (moe_free_cursor_ < moe_slots_.size()) {
        slot = static_cast<int32_t>(moe_free_cursor_++);
    } else {
        slot = (moe_prob_tail_ >= 0) ? moe_prob_tail_ : moe_prot_tail_;
        if (slot < 0) return {};
        moe_unlink_slot(slot);
        const uint32_t old_eid = moe_slots_[static_cast<size_t>(slot)].eid;
        if (old_eid != UINT32_MAX && moe_exp_to_slot_[old_eid] == slot) {
            moe_exp_to_slot_[old_eid] = -1;
        }
    }

    const DevMoeLayer& ml = moe_layers_[l];
    DevMoeSlot& sl = moe_slots_[static_cast<size_t>(slot)];
    sl.eid = static_cast<uint32_t>(eid);
    sl.freq = moe_exp_freq_[eid];
    moe_exp_to_slot_[eid] = slot;
    const uint8_t admit_tier = (moe_exp_freq_[eid] >= 8 && moe_cap_prot_ > 0) ? 2 : 1;
    moe_push_front(slot, admit_tier);
    if (admit_tier == 2) moe_trim_prot();

    CUstream st = be_->stream();
    if (host_moe_stage_) {
        const uint32_t si = moe_stage_cur_ & 1u;
        moe_stage_cur_ ^= 1u;
        if (moe_stage_armed_[si]) {
            if (auto r = check(api_->cuEventSynchronize(ev_moe_stage_[si]), "moe stage sync"); !r) return r;
            moe_stage_armed_[si] = false;
        }
        uint8_t* dst = host_moe_stage_ + size_t(si) * moe_slot_bytes_;
        std::memcpy(dst, gate, ml.gate_b);
        std::memcpy(dst + ml.off_up, up, ml.up_b);
        std::memcpy(dst + ml.off_down, down, ml.down_b);
        const size_t total_b = ml.off_down + ml.down_b;
        if (auto r = check(api_->cuMemcpyHtoDAsync(sl.base, dst, total_b, st), "moe ul staged"); !r) return r;
        if (auto r = check(api_->cuEventRecord(ev_moe_stage_[si], st), "moe stage rec"); !r) return r;
        moe_stage_armed_[si] = true;
    } else {
        if (auto r = check(api_->cuMemcpyHtoDAsync(sl.base, gate, ml.gate_b, st), "moe ul gate"); !r) return r;
        if (auto r = check(api_->cuMemcpyHtoDAsync(sl.base + ml.off_up, up, ml.up_b, st), "moe ul up"); !r) return r;
        if (auto r = check(api_->cuMemcpyHtoDAsync(sl.base + ml.off_down, down, ml.down_b, st), "moe ul down"); !r) return r;
    }
    return {};
}

Result<void> CudaQwen35Decoder::moe_launch_gpu_experts(uint32_t l, uint32_t m, const MoeGpuGroup* grps, size_t n_grps,
                                                       uint32_t r_gpu, const int32_t* tok_idx, const float* wts,
                                                       const int32_t* tok_slots, uint32_t K) {
    if (!is_moe() || l >= n_gpu_) return fail("cuda q35: invalid moe_launch_gpu_experts");
    if (n_grps == 0 || r_gpu == 0) return {};
    if (r_gpu > moe_max_r_) return fail("cuda q35: r_gpu exceeds moe_max_r");
    if (auto r = be_->make_current(); !r) return r;

    CUstream st = be_->stream();
    const DevMoeLayer& ml = moe_layers_[l];
    uint32_t E = d_.n_embd, Fe = d_.n_ff_exp;

    const bool kq_m1_batch = (m == 1u) && (n_grps == r_gpu) && (r_gpu <= K) && ((E & 255u) == 0u) &&
                             ((Fe & 255u) == 0u) && is_kquant(ml.gate_type) && is_kquant(ml.up_type) &&
                             is_kquant(ml.down_type) && (ml.off_down <= UINT32_MAX) && host_moe_m1_meta_ &&
                             moe_m1_meta_d_ && f_kq_moe_gu_m1_ && f_kq_moe_dn_m1_;
    uint64_t* m1_bases = kq_m1_batch ? reinterpret_cast<uint64_t*>(host_moe_m1_meta_ + moe_m1_off_bases_) : nullptr;
    for (size_t i = 0; i < n_grps; ++i) {
        const size_t eid = size_t(l) * d_.n_expert + grps[i].exp_idx;
        const int32_t sidx = moe_exp_to_slot_[eid];
        if (sidx < 0) return fail("cuda q35: gpu expert not resident");
        moe_touch_slot(sidx);
        if (moe_exp_freq_[eid] < 255) ++moe_exp_freq_[eid];
        if (m1_bases) m1_bases[i] = static_cast<uint64_t>(moe_slots_[static_cast<size_t>(sidx)].base);
    }

    if (kq_m1_batch) {
        std::memcpy(host_moe_m1_meta_, wts, size_t(r_gpu) * 4ull);
        std::memcpy(host_moe_m1_meta_ + moe_m1_off_slots_, tok_slots, size_t(K) * 4ull);
        const size_t copy_b = moe_m1_off_bases_ + size_t(r_gpu) * 8ull;
        if (auto r = check(api_->cuMemcpyHtoDAsync(moe_m1_meta_d_, host_moe_m1_meta_, copy_b, st), "moe ul m1 meta"); !r) return r;
        CUdeviceptr d_wts = moe_m1_meta_d_;
        CUdeviceptr d_slots = moe_m1_meta_d_ + moe_m1_off_slots_;
        CUdeviceptr d_bases = moe_m1_meta_d_ + moe_m1_off_bases_;
        void* qargs[] = {&xn_, &moe_q8k_x_, &moe_q8k_d_, &E};
        if (auto r = launch(f_q8k_quant_, E / 256u, 1, 32, qargs); !r) return r;
        auto kq_code = [](GGMLType t) -> uint32_t {
            return (t == GGMLType::Q4_K) ? 4u : (t == GGMLType::Q5_K) ? 5u : 6u;
        };
        uint32_t off_up_u = static_cast<uint32_t>(ml.off_up);
        uint32_t off_dn_u = static_cast<uint32_t>(ml.off_down);
        uint32_t tg = kq_code(ml.gate_type), tu = kq_code(ml.up_type), td = kq_code(ml.down_type);
        uint32_t gf = ml.gu_fused ? 1u : 0u;
        const unsigned gu_gx = ml.gu_fused ? ((2u * Fe + 7u) / 8u) : (2u * ((Fe + 7u) / 8u));
        void* gu_args[] = {&moe_q8k_x_, &moe_q8k_d_, &d_bases, &moe_gu_, &Fe, &E, &off_up_u, &tg, &tu, &gf};
        if (auto r = launch(f_kq_moe_gu_m1_, gu_gx, r_gpu, 128, gu_args); !r) return r;
        void* sw_args[] = {&moe_gu_, &moe_q8k_x_, &moe_q8k_d_, &Fe};
        if (auto r = launch(f_swiglu_q8k_, Fe / 256u, r_gpu, 256, sw_args); !r) return r;
        void* dn_args[] = {&moe_q8k_x_, &moe_q8k_d_, &d_bases, &moe_y_, &E, &Fe, &off_dn_u, &td};
        if (auto r = launch(f_kq_moe_dn_m1_, (E + 7u) / 8u, r_gpu, 128, dn_args); !r) return r;
        void* aargs[] = {&moe_y_, &d_wts, &d_slots, &moe_acc_, &E, &K};
        return launch(f_moe_accum_, (E + 255u) / 256u, 1, 256, aargs);
    }

    std::memcpy(host_moe_wts_, wts, size_t(r_gpu) * 4ull);
    if (auto r = check(api_->cuMemcpyHtoDAsync(moe_wts_, host_moe_wts_, size_t(r_gpu) * 4ull, st), "moe ul wts"); !r) return r;
    std::memcpy(host_moe_slots_, tok_slots, size_t(m) * K * 4ull);
    if (auto r = check(api_->cuMemcpyHtoDAsync(moe_tok_slots_, host_moe_slots_, size_t(m) * K * 4ull, st), "moe ul slots"); !r) return r;

    if (m > 1u) {
        std::memcpy(host_moe_idx_, tok_idx, size_t(r_gpu) * 4ull);
        if (auto r = check(api_->cuMemcpyHtoDAsync(moe_tok_idx_, host_moe_idx_, size_t(r_gpu) * 4ull, st), "moe ul tidx"); !r) return r;
        void* gargs[] = {&xn_, &moe_tok_idx_, &moe_in_, &E};
        if (auto r = launch(f_moe_gather_, (E + 255u) / 256u, r_gpu, 256, gargs); !r) return r;
    }

    const bool gu_need_kq = is_kquant(ml.gate_type) || is_kquant(ml.up_type);
    if (gu_need_kq) {
        CUdeviceptr q_in = (m == 1u) ? xn_ : moe_in_;
        uint32_t q_rows = (m == 1u) ? 1u : r_gpu;
        void* qargs[] = {&q_in, &moe_q8k_x_, &moe_q8k_d_, &E};
        if (auto r = launch(f_q8k_quant_, E / 256u, q_rows, 32, qargs); !r) return r;
    }

    const size_t e_qd_stride = E / 256u;
    for (size_t i = 0; i < n_grps; ++i) {
        const MoeGpuGroup& g = grps[i];
        const int32_t sidx = moe_exp_to_slot_[size_t(l) * d_.n_expert + g.exp_idx];
        const CUdeviceptr ebase = moe_slots_[static_cast<size_t>(sidx)].base;
        CUdeviceptr gx = (m == 1u) ? xn_ : (moe_in_ + size_t(g.off) * E * 4ull);
        CUdeviceptr gqx = (m == 1u) ? moe_q8k_x_ : (moe_q8k_x_ + size_t(g.off) * E);
        CUdeviceptr gqd = (m == 1u) ? moe_q8k_d_ : (moe_q8k_d_ + size_t(g.off) * e_qd_stride * 4ull);
        if (ml.gu_fused) {
            DevMat wgu{ebase, ml.gate_type};
            CUdeviceptr gy = moe_gu_ + size_t(g.off) * (2u * Fe) * 4ull;
            if (auto r = gemv_mat_act(gx, wgu, gy, g.m, 2u * Fe, E, gqx, gqd, gu_need_kq); !r) return r;
        } else {
            DevMat wg{ebase, ml.gate_type};
            DevMat wu{ebase + ml.off_up, ml.up_type};
            CUdeviceptr gp = moe_h_ + size_t(g.off) * Fe * 4ull;
            CUdeviceptr up_p = moe_y_ + size_t(g.off) * Fe * 4ull;
            if (auto r = gemv_mat_act(gx, wg, gp, g.m, Fe, E, gqx, gqd, is_kquant(ml.gate_type)); !r) return r;
            if (auto r = gemv_mat_act(gx, wu, up_p, g.m, Fe, E, gqx, gqd, is_kquant(ml.up_type)); !r) return r;
            void* sargs[] = {&gp, &up_p, &gp, &Fe};
            if (auto r = launch(f_swiglu_split_, (Fe + 255u) / 256u, g.m, 256, sargs); !r) return r;
        }
    }
    if (ml.gu_fused) {
        void* sargs[] = {&moe_gu_, &moe_h_, &Fe};
        if (auto r = launch(f_swiglu_, (Fe + 255u) / 256u, r_gpu, 256, sargs); !r) return r;
    }

    const bool dn_need_kq = is_kquant(ml.down_type);
    if (dn_need_kq) {
        void* qargs[] = {&moe_h_, &moe_q8k_x_, &moe_q8k_d_, &Fe};
        if (auto r = launch(f_q8k_quant_, Fe / 256u, r_gpu, 32, qargs); !r) return r;
    }
    const size_t f_qd_stride = Fe / 256u;
    for (size_t i = 0; i < n_grps; ++i) {
        const MoeGpuGroup& g = grps[i];
        const int32_t sidx = moe_exp_to_slot_[size_t(l) * d_.n_expert + g.exp_idx];
        const CUdeviceptr ebase = moe_slots_[static_cast<size_t>(sidx)].base;
        DevMat wd{ebase + ml.off_down, ml.down_type};
        CUdeviceptr dh = moe_h_ + size_t(g.off) * Fe * 4ull;
        CUdeviceptr dqx = moe_q8k_x_ + size_t(g.off) * Fe;
        CUdeviceptr dqd = moe_q8k_d_ + size_t(g.off) * f_qd_stride * 4ull;
        CUdeviceptr dy = moe_y_ + size_t(g.off) * E * 4ull;
        if (auto r = gemv_mat_act(dh, wd, dy, g.m, E, Fe, dqx, dqd, dn_need_kq); !r) return r;
    }

    void* aargs[] = {&moe_y_, &moe_wts_, &moe_tok_slots_, &moe_acc_, &E, &K};
    return launch(f_moe_accum_, (E + 255u) / 256u, m, 256, aargs);
}

Result<void> CudaQwen35Decoder::moe_ffn_commit(uint32_t l, uint32_t m, const float* cpu_residual,
                                               bool has_gpu_acc, bool compute_logits) {
    if (!is_moe() || l >= n_gpu_) return fail("cuda q35: invalid moe_ffn_commit");
    if (auto r = be_->make_current(); !r) return r;

    CUstream st = be_->stream();
    uint32_t E = d_.n_embd;
    float eps = d_.rms_eps;
    const unsigned norm_threads = ((E & 3u) == 0u) ? ((E >= 1024u) ? 256u : (((E >> 2) + 31u) / 32u) * 32u)
                                                     : (E >= 1024u ? 1024u : ((E + 31u) / 32u) * 32u);
    CUdeviceptr res_ptr = 0;
    if (cpu_residual) {
        const size_t x_bytes = size_t(m) * E * 4ull;
        std::memcpy(host_x_, cpu_residual, x_bytes);
        if (auto r = check(api_->cuMemcpyHtoDAsync(proj_, host_x_, x_bytes, st), "moe ul res"); !r) return r;
        if (has_gpu_acc) {
            void* aargs[] = {&proj_, &moe_acc_, &E};
            if (auto r = launch(f_add_, 1, m, 256, aargs); !r) return r;
        }
        res_ptr = proj_;
    } else if (has_gpu_acc) {
        res_ptr = moe_acc_;
    }

    moe_q8k_ready_ = false;
    moe_pq2_ready_ = false;
    CUdeviceptr next_w = 0;
    bool nq = false, nf = false;
    if (l + 1u < n_gpu_) {
        next_w = layers_[l + 1u].attn_norm;
        layer_in_needs(l + 1u, nq, nf);
    } else if (compute_logits) {
        next_w = out_norm_;
        nq = is_kquant(lm_head_.type);
        nf = !nq;
    }

    if (next_w) {
        if (m == 1u && ((E & 255u) == 0u) && nq) {
            CUdeviceptr yp = nf ? xn_ : CUdeviceptr(0);
            if (res_ptr) {
                void* args[] = {&hidden_, &res_ptr, &next_w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_add_rms_q8k_, 1, 1, 256, args); !r) return r;
            } else {
                void* args[] = {&hidden_, &next_w, &yp, &q8k_x_, &q8k_d_, &E, &eps};
                if (auto r = launch(f_rms_q8k_, 1, 1, 256, args); !r) return r;
            }
            moe_q8k_ready_ = true;
        } else {
            if (res_ptr) {
                void* args[] = {&hidden_, &res_ptr, &next_w, &xn_, &E, &eps};
                if (auto r = launch(f_add_rms_, 1, m, norm_threads, args); !r) return r;
            } else {
                void* args[] = {&hidden_, &next_w, &xn_, &E, &eps};
                if (auto r = launch(f_rms_, 1, m, norm_threads, args); !r) return r;
            }
        }
    } else if (res_ptr) {
        void* args[] = {&hidden_, &res_ptr, &E};
        if (auto r = launch(f_add_, 1, m, 256, args); !r) return r;
    }
    return {};
}

Result<void> CudaQwen35Decoder::moe_finish_head(uint32_t m, float* logits, bool all_token_logits, uint32_t* out_argmax) {
    if (!is_moe()) return fail("cuda q35: moe_finish_head requires MoE model");
    if (!logits && !out_argmax) return {};
    if (auto r = be_->make_current(); !r) return r;

    CUstream st = be_->stream();
    uint32_t E = d_.n_embd;
    const bool want_all = all_token_logits && m > 1u;
    const uint32_t lm_m = want_all ? m : 1u;
    CUdeviceptr lm_x = want_all ? xn_ : (xn_ + size_t(m - 1u) * E * 4ull);
    bool lm_act_ready = (m == 1u) && moe_q8k_ready_;
    if (is_pq2(lm_head_.type)) {
        if (auto r = prepare_pq2_act(lm_x, lm_m, E, d_.lm_head_hadamard, signs_embd_); !r) return r;
        lm_act_ready = true;
    }
    if (auto r = gemv_mat(lm_x, lm_head_, logits_, lm_m, d_.vocab, E, lm_act_ready); !r) return r;
    if (out_argmax) {
        uint32_t v = d_.vocab, nb = kArgmaxBlocks;
        void* a1[] = {&logits_, &argmax_val_, &argmax_idx_, &v, &nb};
        if (auto r = launch(f_argmax1_, nb, lm_m, 256, a1); !r) return r;
        void* a2[] = {&argmax_val_, &argmax_idx_, &argmax_out_, &nb};
        if (auto r = launch(f_argmax2_, 1, lm_m, 256, a2); !r) return r;
        if (auto r = check(api_->cuMemcpyDtoHAsync(host_argmax_, argmax_out_, size_t(lm_m) * 4ull, st), "moe dl argmax"); !r) return r;
    } else {
        if (auto r = check(api_->cuMemcpyDtoHAsync(host_logits_, logits_, size_t(lm_m) * d_.vocab * 4ull, st), "moe dl logits"); !r) return r;
    }
    if (auto r = check(api_->cuStreamSynchronize(st), "moe head sync"); !r) return r;
    if (out_argmax) {
        for (uint32_t i = 0; i < lm_m; ++i) out_argmax[i] = host_argmax_[i];
    } else if (logits) {
        std::memcpy(logits, host_logits_, size_t(lm_m) * d_.vocab * 4ull);
    }
    return {};
}

} // namespace winfer::cuda
