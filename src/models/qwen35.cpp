#include "models/qwen35.hpp"
#include "core/safetensors.hpp"
#include "gpu_cuda/cuda_backend.hpp"
#include "gpu_cuda/cuda_decoder.hpp"
#include "gpu_cuda/qwen35_decoder.hpp"
#include "core/sampling.hpp"
#include "kernels/ref_kernels.hpp"
#include "kernels/kquant.hpp"
#include "kernels/bf16.hpp"
#include "kernels/iq4.hpp"
#include "core/gguf.hpp"
#include "speculative/suffix_decoder.hpp"

#include "platform/os.hpp"
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_set>

namespace winfer {

namespace {
std::string posix_name_of(const std::wstring& p) {
    std::string out;
    for (wchar_t c : std::filesystem::path(p).filename().wstring()) out.push_back(c < 128 ? static_cast<char>(c) : '?');
    return out;
}
} // namespace

namespace {

double qpc_now_ms(uint64_t freq) {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<double>(li.QuadPart) * 1000.0 / static_cast<double>(freq);
}

uint64_t align_up_u64(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PVOID, ULONG);
struct WinMemoryRangeEntryLocal {
    PVOID  VirtualAddress;
    SIZE_T NumberOfBytes;
};

void prefetch_va_range(const void* ptr, size_t bytes) {
#ifdef _WIN32
    static auto fn = reinterpret_cast<PrefetchVirtualMemoryFn>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
    if (!fn || !ptr || bytes == 0) return;
    WinMemoryRangeEntryLocal entry{const_cast<void*>(ptr), bytes};
    fn(GetCurrentProcess(), 1, &entry, 0);
#else
    if (!ptr || bytes == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(4095);
    madvise(reinterpret_cast<void*>(a), bytes + (reinterpret_cast<uintptr_t>(ptr) - a), MADV_WILLNEED);
#endif
}

inline float hsum256_local(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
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
        __m128i lo = _mm256_castsi256_si128(res32);
        __m128i hi = _mm256_extracti128_si256(res32, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
    for (; i < n; ++i) dst[i] = fp32_to_bf16(src[i]);
}

inline void vec_fmadd_scalar_avx2(float* dst, const float* src, float w, size_t n) {
    const __m256 vw = _mm256_set1_ps(w);
    size_t c = 0;
    for (; c + 8 <= n; c += 8) {
        const __m256 vd = _mm256_loadu_ps(dst + c);
        const __m256 vs = _mm256_loadu_ps(src + c);
        _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(vs, vw, vd));
    }
    for (; c < n; ++c) dst[c] = std::fmaf(src[c], w, dst[c]);
}

template <typename Fn>
void for_each_dense_moe_tensor(Qwen35LayerWeights& lw, Fn&& fn) {
    for (Qwen35TensorRef* r : {
            &lw.attn_norm, &lw.post_attention_norm, &lw.ffn_gate, &lw.ffn_up, &lw.ffn_down,
            &lw.attn_qkv, &lw.attn_gate, &lw.ssm_a, &lw.ssm_dt_bias, &lw.ssm_alpha, &lw.ssm_beta,
            &lw.ssm_conv1d, &lw.ssm_norm, &lw.ssm_out,
            &lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_output, &lw.attn_q_norm, &lw.attn_k_norm,
            &lw.nextn_enorm, &lw.nextn_hnorm, &lw.nextn_eh_proj, &lw.nextn_shared_head_norm, &lw.nextn_shared_head,
            &lw.nextn_hc_head_norm, &lw.nextn_hc_head_down, &lw.nextn_hc_head_up,
            &lw.ffn_gate_inp, &lw.ffn_gate_inp_shexp, &lw.ffn_gate_shexp, &lw.ffn_up_shexp, &lw.ffn_down_shexp,
            &lw.hc_attn_norm, &lw.hc_attn_down_inject, &lw.hc_attn_up, &lw.hc_ffn_norm, &lw.hc_ffn_down_inject, &lw.hc_ffn_up,
            &lw.ple_key, &lw.ple_value, &lw.ple_conv1d, &lw.ple_norm_key, &lw.ple_norm_query, &lw.ple_norm_conv,
            &lw.idx_q, &lw.idx_k, &lw.idx_q_norm, &lw.idx_k_norm}) {
        if (r->bytes > 0) fn(*r);
    }
}

inline void add_inplace_avx2(ComputePool* pool, float* dst, const float* src, size_t n) {
    auto do_range = [&](size_t b, size_t e) {
        size_t i = b;
        for (; i + 8 <= e; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
        }
        for (; i < e; ++i) dst[i] += src[i];
    };
    if (pool && pool->num_threads() > 1 && n >= 65536) {
        pool->parallel_for_range(n, 64, [&](uint64_t b, uint64_t e, uint32_t) {
            do_range(static_cast<size_t>(b), static_cast<size_t>(e));
        });
    } else {
        do_range(0, n);
    }
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : std::log1pf(std::exp(x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

inline void mul_sigmoid_gate_avx2(ComputePool* pool, float* dst, const float* gate, size_t n) {
    if (pool && pool->num_threads() > 1 && n >= 32768) {
        pool->parallel_for_range(n, 64, [&](uint64_t b, uint64_t e, uint32_t) {
            vec_mul_sigmoid_f32_avx2(dst + b, gate + b, static_cast<size_t>(e - b));
        });
    } else {
        vec_mul_sigmoid_f32_avx2(dst, gate, n);
    }
}

inline void l2_norm_scale_avx2(float* vec, size_t n, float eps, float extra_scale) {
    __m256 vss = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(vec + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float ss = hsum256_local(vss);
    for (; i < n; ++i) ss += vec[i] * vec[i];
    const float denom = (std::max)(std::sqrt(ss), eps);
    const float inv = extra_scale / denom;
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(vec + i, _mm256_mul_ps(_mm256_loadu_ps(vec + i), vinv));
    }
    for (; i < n; ++i) vec[i] *= inv;
}

void matmul_f32_weight(ComputePool& pool, const Qwen35TensorRef& w, const float* x, float* out, size_t M) {
    const size_t cols = static_cast<size_t>(w.cols);
    const size_t rows = static_cast<size_t>(w.rows);
    const float* wp_base = reinterpret_cast<const float*>(w.ptr);

    auto run_tokens = [&](size_t tb, size_t te) {
        if (w.pack_type == P_ROWPANEL8) {
            const size_t full_panels = rows / 8;
            const size_t tail_rows = rows % 8;
            for (size_t t = tb; t < te; ++t) {
                const float* xt = x + t * cols;
                float* ot = out + t * rows;
                for (size_t p = 0; p < full_panels; ++p) {
                    const float* wp = wp_base + p * cols * 8;
                    __m256 acc0 = _mm256_setzero_ps();
                    __m256 acc1 = _mm256_setzero_ps();
                    size_t k = 0;
                    for (; k + 1 < cols; k += 2) {
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp + (k + 0) * 8), _mm256_set1_ps(xt[k + 0]), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(wp + (k + 1) * 8), _mm256_set1_ps(xt[k + 1]), acc1);
                    }
                    for (; k < cols; ++k) {
                        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(wp + k * 8), _mm256_set1_ps(xt[k]), acc0);
                    }
                    _mm256_storeu_ps(ot + p * 8, _mm256_add_ps(acc0, acc1));
                }
                if (tail_rows > 0) {
                    const float* wp = wp_base + full_panels * cols * 8;
                    for (size_t lane = 0; lane < tail_rows; ++lane) {
                        float sum = 0.0f;
                        for (size_t k = 0; k < cols; ++k) sum = std::fmaf(wp[k * tail_rows + lane], xt[k], sum);
                        ot[full_panels * 8 + lane] = sum;
                    }
                }
            }
            return;
        }

        for (size_t t = tb; t < te; ++t) {
            const float* xt = x + t * cols;
            float* ot = out + t * rows;
            for (size_t r = 0; r < rows; ++r) {
                const float* wr = wp_base + r * cols;
                __m256 vsum = _mm256_setzero_ps();
                size_t k = 0;
                for (; k + 8 <= cols; k += 8) {
                    vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(xt + k), vsum);
                }
                float s = hsum256_local(vsum);
                for (; k < cols; ++k) s = std::fmaf(wr[k], xt[k], s);
                ot[r] = s;
            }
        }
    };

    if (M >= 4 && pool.num_threads() > 1) {
        pool.parallel_for_range(M, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            run_tokens(static_cast<size_t>(b), static_cast<size_t>(e));
        });
    } else {
        run_tokens(0, M);
    }
}

void ssm_conv_silu_step(const Qwen35TensorRef& w_conv, float* conv_state,
                        const float* x_curr, float* out, size_t C, size_t kernel) {
    // conv_state holds (kernel - 1) = 3 contiguous frames of length C: s0 (oldest), s1, s2 (newest).
    float* s0 = conv_state + 0 * C;
    float* s1 = conv_state + 1 * C;
    float* s2 = conv_state + 2 * C;
    const float* wc = reinterpret_cast<const float*>(w_conv.ptr);

    if (kernel == 4 && w_conv.pack_type == P_ROWPANEL8 && (C % 8 == 0)) {
        const size_t panels = C / 8;
        for (size_t p = 0; p < panels; ++p) {
            const size_t c = p * 8;
            const float* wp = wc + p * 32; // [4 taps][8 channels]
            __m256 sum = _mm256_mul_ps(_mm256_loadu_ps(s0 + c), _mm256_loadu_ps(wp + 0));
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(s1 + c), _mm256_loadu_ps(wp + 8), sum);
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(s2 + c), _mm256_loadu_ps(wp + 16), sum);
            sum = _mm256_fmadd_ps(_mm256_loadu_ps(x_curr + c), _mm256_loadu_ps(wp + 24), sum);
            _mm256_storeu_ps(out + c, sum);
        }
        vec_silu_f32_avx2(out, out, C);
    } else if (kernel == 4) {
        for (size_t c = 0; c < C; ++c) {
            const float* wrow = wc + c * 4;
            out[c] = s0[c] * wrow[0] + s1[c] * wrow[1] + s2[c] * wrow[2] + x_curr[c] * wrow[3];
        }
        vec_silu_f32_avx2(out, out, C);
    } else {
        for (size_t c = 0; c < C; ++c) {
            const float* wrow = wc + c * kernel;
            float sum = 0.0f;
            for (size_t k = 0; k + 1 < kernel; ++k) sum += conv_state[k * C + c] * wrow[k];
            sum += x_curr[c] * wrow[kernel - 1];
            out[c] = sum;
        }
        vec_silu_f32_avx2(out, out, C);
    }

    if (kernel >= 2) {
        const size_t shift_frames = kernel - 2;
        if (shift_frames > 0) std::memmove(s0, s1, shift_frames * C * sizeof(float));
        std::memcpy(conv_state + shift_frames * C, x_curr, C * sizeof(float));
    }
}

void ssm_conv_silu_l2norm_batch(ComputePool& pool, const Qwen35TensorRef& w_conv, float* conv_state,
                                const float* x_all, float* cout_all, size_t M, size_t C,
                                size_t Hk, size_t S, float rms_eps, float q_scale) {
    float* s0 = conv_state + 0 * C;
    float* s1 = conv_state + 1 * C;
    float* s2 = conv_state + 2 * C;
    const float* wc = reinterpret_cast<const float*>(w_conv.ptr);
    const size_t n_qk = 2 * Hk;
    const size_t v_c0 = n_qk * S;
    const size_t v_chunks = (C - v_c0 + 63) / 64;
    const size_t total_items = n_qk + v_chunks;

    auto conv_slice = [&](size_t c_begin, size_t c_end) {
        for (size_t c = c_begin; c < c_end; c += 8) {
            const float* wp = wc + (c / 8) * 32;
            const __m256 w0 = _mm256_loadu_ps(wp + 0);
            const __m256 w1 = _mm256_loadu_ps(wp + 8);
            const __m256 w2 = _mm256_loadu_ps(wp + 16);
            const __m256 w3 = _mm256_loadu_ps(wp + 24);
            __m256 r0 = _mm256_loadu_ps(s0 + c);
            __m256 r1 = _mm256_loadu_ps(s1 + c);
            __m256 r2 = _mm256_loadu_ps(s2 + c);
            for (size_t t = 0; t < M; ++t) {
                const __m256 x = _mm256_loadu_ps(x_all + t * C + c);
                __m256 sum = _mm256_mul_ps(r0, w0);
                sum = _mm256_fmadd_ps(r1, w1, sum);
                sum = _mm256_fmadd_ps(r2, w2, sum);
                sum = _mm256_fmadd_ps(x,  w3, sum);
                _mm256_storeu_ps(cout_all + t * C + c, sum);
                r0 = r1;
                r1 = r2;
                r2 = x;
            }
            _mm256_storeu_ps(s0 + c, r0);
            _mm256_storeu_ps(s1 + c, r1);
            _mm256_storeu_ps(s2 + c, r2);
        }
    };

    pool.parallel_for_dynamic(total_items, 2, [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t idx = b; idx < e; ++idx) {
            if (idx < n_qk) {
                const size_t c0 = static_cast<size_t>(idx) * S;
                conv_slice(c0, c0 + S);
                const float scale = (idx < Hk) ? q_scale : 1.0f;
                for (size_t t = 0; t < M; ++t) {
                    float* dst = cout_all + t * C + c0;
                    vec_silu_f32_avx2(dst, dst, S);
                    l2_norm_scale_avx2(dst, S, rms_eps, scale);
                }
            } else {
                const size_t c0 = v_c0 + static_cast<size_t>(idx - n_qk) * 64;
                const size_t c1 = (std::min)(C, c0 + 64);
                conv_slice(c0, c1);
                for (size_t t = 0; t < M; ++t) {
                    float* dst = cout_all + t * C + c0;
                    vec_silu_f32_avx2(dst, dst, c1 - c0);
                }
            }
        }
    }, true, 1, 16);
}

inline void gdn_head_step_avx2(const float* Sh_in, float* Sh_out,
                               const float* k_vec, const float* q_vec, const float* v_vec,
                               float decay, float beta, size_t S, float* out_vec) {
    alignas(32) float s_dec[256];
    const __m256 vdec = _mm256_set1_ps(decay);
    for (size_t r = 0; r < S; ++r) {
        const float* rin = Sh_in + r * S;
        float* rout = Sh_out + r * S;

        __m256 vsk = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 8 <= S; c += 8) {
            __m256 sd = _mm256_mul_ps(_mm256_loadu_ps(rin + c), vdec);
            _mm256_store_ps(s_dec + c, sd);
            vsk = _mm256_fmadd_ps(sd, _mm256_loadu_ps(k_vec + c), vsk);
        }
        float sk = hsum256_local(vsk);
        for (; c < S; ++c) {
            const float sd = rin[c] * decay;
            s_dec[c] = sd;
            sk = std::fmaf(sd, k_vec[c], sk);
        }

        const float dr = beta * (v_vec[r] - sk);
        const __m256 vdr = _mm256_set1_ps(dr);
        __m256 voq = _mm256_setzero_ps();
        c = 0;
        for (; c + 8 <= S; c += 8) {
            __m256 sn = _mm256_fmadd_ps(vdr, _mm256_loadu_ps(k_vec + c), _mm256_load_ps(s_dec + c));
            _mm256_storeu_ps(rout + c, sn);
            voq = _mm256_fmadd_ps(sn, _mm256_loadu_ps(q_vec + c), voq);
        }
        float oq = hsum256_local(voq);
        for (; c < S; ++c) {
            const float sn = std::fmaf(dr, k_vec[c], s_dec[c]);
            rout[c] = sn;
            oq = std::fmaf(sn, q_vec[c], oq);
        }
        out_vec[r] = oq;
    }
}

void prepare_act_maybe_hadamard(ComputePool& pool, const float* x, Q8ActBatch& act,
                                size_t n_tokens, size_t k, bool hadamard,
                                uint32_t block_size, const float* signs,
                                size_t perm_hd = 0, size_t perm_nk = 0, size_t perm_rep = 0) {
    if (hadamard) {
        hadamard_prepare_q8_avx2(pool, x, act, n_tokens, k, block_size, signs, perm_hd, perm_nk, perm_rep);
        act.f32 = nullptr;
    } else {
        prepare_q8_activations(x, n_tokens, k, act, &pool);
        act.f32 = x;
    }
}

// Q8_0 activations for the RowPanel8 kernels, plus Q8_K when K-quant weights consume this batch.
// mode: 0 = Q8_0 only, 1 = Q8_0 + Q8_K, 2 = Q8_K only (every consumer of the batch is a K-quant),
// 3 = f32 only (every consumer is BF16). BF16 weights read act.f32, which every mode sets.
void prepare_act_kq(int mode, ComputePool& pool, const float* x, Q8ActBatch& act,
                    size_t n_tokens, size_t k, bool hadamard,
                    uint32_t block_size, const float* signs,
                    size_t perm_hd = 0, size_t perm_nk = 0, size_t perm_rep = 0) {
    act.f32 = hadamard ? nullptr : x;
    if (mode == 3 && !hadamard) {
        act.n_tokens = n_tokens;
        act.k = k;
        act.n_kb = k / 32;
        return;
    }
    if (mode == 3) mode = 0;
    const bool kq_ok = (mode != 0) && (k % 256) == 0;
    if (!kq_ok || mode == 1) {
        prepare_act_maybe_hadamard(pool, x, act, n_tokens, k, hadamard, block_size, signs, perm_hd, perm_nk, perm_rep);
    } else {
        act.n_tokens = n_tokens; // Q8_0 part intentionally left stale: no Q8_0 consumer reads it
        act.k = k;
        act.n_kb = k / 32;
    }
    if (kq_ok) prepare_q8k_activations(x, n_tokens, k, act, &pool);
}

void matmul_qweight(const JitKernels& jk, ComputePool& pool,
                    const Qwen35TensorRef& w, const Q8ActBatch& act, float* out,
                    vk::GpuVkBackend* gpu = nullptr, bool static_w = true) {
    switch (w.type) {
        case GGMLType::PQ2_0:
        case GGMLType::PTQ1_0: matmul_pq2_0_packed(jk, pool, w.ptr, act, out, w.cols, w.rows); break; // same bit-plane panels
        case GGMLType::Q4_0:  matmul_q4_0_packed(jk, pool, w.ptr, act, out, w.cols, w.rows);  break;
        case GGMLType::Q8_0:
            vk::matmul_q8_0_dispatch((w.pack_type == P_ROWPANEL8) ? gpu : nullptr, jk, pool,
                                     w.ptr, act, out, w.cols, w.rows, static_w);
            break;
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
            if (gpu && gpu->mode() == vk::GpuMode::Cuda && gpu->using_cuda() && gpu->cuda()->model_kquant_enabled() && static_w &&
                w.pack_type == P_ROWPANEL8_KQ && gpu->cuda()->can_cache_weight(w.ptr, w.bytes)) {
                auto r = gpu->cuda()->matmul_kquant(act.kqs.data(), act.kd.data(), w.ptr, out,
                                                    static_cast<uint32_t>(act.k_tokens), static_cast<uint32_t>(w.rows),
                                                    static_cast<uint32_t>(w.cols), w.type, true);
                if (r) return;
                std::fprintf(stderr, "CUDA K-quant fallback: %s\n", r.error().message.c_str());
            }
            matmul_kq_packed(pool, jk, w.ptr, act, out, w.cols, w.rows, w.type);
            break;
        case GGMLType::IQ4_XS:
            matmul_iq4_xs_rowpanel8(pool, w.ptr, act, out, w.cols, w.rows);
            break;
        case GGMLType::BF16:
            if (act.f32 && w.pack_type == P_ROWPANEL8) {
                matmul_bf16_f32(pool, reinterpret_cast<const uint16_t*>(w.ptr), act.f32, act.n_tokens, w.cols, w.rows, out);
            } else {
                std::fprintf(stderr, "BF16 weight needs RowPanel8 packing and plain (non-Hadamard) activations\n");
                std::memset(out, 0, act.n_tokens * static_cast<size_t>(w.rows) * sizeof(float));
            }
            break;
        default: break;
    }
}

void matmul_qweight_multi(const JitKernels& jk, ComputePool& pool,
                          const Qwen35TensorRef* ws, float* const* outs, size_t n_targets,
                          const Q8ActBatch& act, vk::GpuVkBackend* gpu = nullptr, bool static_w = true) {
    if (n_targets == 0) return;
    bool split = is_kquant(ws[0].type) || ws[0].type == GGMLType::BF16 || ws[0].type == GGMLType::IQ4_XS;
    bool all_p8 = (ws[0].pack_type == P_ROWPANEL8);
    for (size_t i = 1; i < n_targets; ++i) {
        split = split || ws[i].type != ws[0].type;
        all_p8 = all_p8 && (ws[i].pack_type == P_ROWPANEL8);
    }
    if (split) {
        for (size_t i = 0; i < n_targets; ++i) matmul_qweight(jk, pool, ws[i], act, outs[i], gpu, static_w);
        return;
    }
    Q8MatmulTarget targets[4]{};
    for (size_t i = 0; i < n_targets; ++i) {
        targets[i] = Q8MatmulTarget{ws[i].ptr, outs[i], static_cast<size_t>(ws[i].rows)};
    }
    const size_t cols = static_cast<size_t>(ws[0].cols);
    switch (ws[0].type) {
        case GGMLType::PQ2_0:
        case GGMLType::PTQ1_0: matmul_pq2_0_multi_packed(jk, pool, targets, n_targets, act, cols); break;
        case GGMLType::Q4_0:  matmul_q4_0_multi_packed(jk, pool, targets, n_targets, act, cols);  break;
        case GGMLType::Q8_0:
            vk::matmul_q8_0_multi_dispatch(all_p8 ? gpu : nullptr, jk, pool, targets, n_targets, act, cols, static_w);
            break;
        default: break;
    }
}

void ffn_swiglu_qweight(const JitKernels& jk, ComputePool& pool,
                        const Qwen35TensorRef& wg, const Qwen35TensorRef& wu,
                        const Q8ActBatch& act, float* out,
                        vk::GpuVkBackend* gpu = nullptr, bool static_w = true) {
    if (is_kquant(wg.type) || is_kquant(wu.type) || wg.type != wu.type || wg.type == GGMLType::BF16 || wg.type == GGMLType::IQ4_XS) {
        const size_t n = act.n_tokens * static_cast<size_t>(wg.rows);
        thread_local std::vector<float> up;
        up.resize(n);
        matmul_qweight(jk, pool, wg, act, out, gpu, static_w);
        matmul_qweight(jk, pool, wu, act, up.data(), gpu, static_w);
        for (size_t i = 0; i < n; ++i) out[i] = (out[i] / (1.0f + std::exp(-out[i]))) * up[i];
        return;
    }
    switch (wg.type) {
        case GGMLType::PQ2_0:
        case GGMLType::PTQ1_0: ffn_swiglu_pq2_0_packed(jk, pool, wg.ptr, wu.ptr, act, out, wg.cols, wg.rows); break;
        case GGMLType::Q4_0:  ffn_swiglu_q4_0_packed(jk, pool, wg.ptr, wu.ptr, act, out, wg.cols, wg.rows);  break;
        case GGMLType::Q8_0:
            vk::ffn_swiglu_q8_0_dispatch((wg.pack_type == P_ROWPANEL8 && wu.pack_type == P_ROWPANEL8) ? gpu : nullptr,
                                         jk, pool, wg.ptr, wu.ptr, act, out, wg.cols, wg.rows, nullptr, static_w);
            break;
        default: break;
    }
}

} // namespace

Qwen35Model::~Qwen35Model() {
    shutdown();
}

Qwen35Model::Qwen35Model() = default;

void Qwen35Model::shutdown() {
    cuda_dec_.reset();
    cuda_q35_dec_.reset();
    gpu_prefix_layers_ = 0;
    dec_rope_inv_.clear();
    gpu_logits_dirty_ = false;
    gpu_logits_row_ = 0;
    gpu_argmax_ = 0;
    gpu_argmax_valid_ = false;
    gpu_.reset();
    gpu_init_attempted_ = false;
    moe_cache_.shutdown(gov_, io_, moe_cache_arena_);
    if (moe_fd_ >= 0 && moe_fd_ != io_fd_) io_.close_file(moe_fd_);
    moe_fd_ = -1;
    if (io_fd_ >= 0) {
        io_.close_file(io_fd_);
        io_fd_ = -1;
    }
    if (map_base_) {
        UnmapViewOfFile(map_base_);
        map_base_ = nullptr;
    }
    if (map_h_) {
        CloseHandle(static_cast<HANDLE>(map_h_));
        map_h_ = nullptr;
    }
    if (file_h_) {
        CloseHandle(static_cast<HANDLE>(file_h_));
        file_h_ = nullptr;
    }
    if (!loaded_) {
        gov_.free_arena(moe_cache_arena_);
        gov_.free_arena(moe_dense_arena_);
        gov_.free_arena(stream_slab_[0]);
        gov_.free_arena(stream_slab_[1]);
        gov_.free_arena(state_work_arena_);
        gov_.free_arena(state_arena_);
        gov_.free_arena(kv_arena_);
        gov_.free_arena(hot_weights_arena_);
        gov_.free_arena(tied_head_arena_);
        io_.shutdown();
        jit_arena_.shutdown();
        gov_.shutdown();
        return;
    }
    pool_.shutdown();
    gov_.free_arena(moe_cache_arena_);
    gov_.free_arena(moe_dense_arena_);
    gov_.free_arena(stream_slab_[0]);
    gov_.free_arena(stream_slab_[1]);
    gov_.free_arena(state_work_arena_);
    gov_.free_arena(state_arena_);
    gov_.free_arena(kv_arena_);
    gov_.free_arena(hot_weights_arena_);
    gov_.free_arena(tied_head_arena_);
    io_.shutdown();
    jit_arena_.shutdown();
    gov_.shutdown();
    layers_.clear();
    layer_groups_.clear();
    hdmd_signs_.clear();
    loaded_ = false;
}

const float* Qwen35Model::signs_for(size_t width) const {
    auto it = hdmd_signs_.find(static_cast<uint32_t>(width));
    return (it != hdmd_signs_.end()) ? it->second.data() : nullptr;
}

Result<void> Qwen35Model::load(const std::wstring& model_path, const Qwen35RunConfig& cfg) {
    shutdown();
    run_cfg_ = cfg;
    load_stats_ = Qwen35LoadStats{};
    timing_ = Qwen35Timing{};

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

    packed_path_ = model_path;
    if (!packed_path_.ends_with(L".packed")) {
        auto pr = packed_for_gguf(model_path);
        if (!pr) return pr.error();
        packed_path_ = *pr;
    }

    auto pf_r = PackedFile::open(packed_path_);
    if (!pf_r) return pf_r.error();
    packed_meta_ = std::move(*pf_r);
    const PackedFile& pf = packed_meta_;

    auto gf_r = GGUFFile::open(packed_path_, pf.footer.hdr_copy_off);
    if (!gf_r) return gf_r.error();
    const GGUFFile& gf = *gf_r;

    const std::string arch = gf.get_str("general.architecture").value_or("");
    if (arch != "qwen35" && arch != "qwen3" && arch != "qwen3moe" && arch != "qwen35moe" && arch != "nanbeige" &&
        arch != "qwen4exp") {
        return fail("Expected general.architecture=qwen35|qwen35moe|qwen3moe|qwen3|nanbeige|qwen4exp, got '" + arch + "'");
    }

    if (auto r = tokenizer_.load_from_gguf(gf); !r) return r.error();

    cfg_.arch               = arch;
    cfg_.vocab_size         = static_cast<uint32_t>(tokenizer_.vocab_size());
    const bool nanbeige = (arch == "nanbeige");
    const bool dense = (arch == "qwen3" || arch == "qwen3moe" || nanbeige);
    auto ak = [&](const char* key) { return arch + "." + key; };
    const bool qwen4 = (arch == "qwen4exp");
    cfg_.moe                  = (arch == "qwen3moe" || arch == "qwen35moe" || qwen4);
    cfg_.n_expert             = static_cast<uint32_t>(gf.get_u64(ak("expert_count")).value_or(0));
    cfg_.n_expert_used        = static_cast<uint32_t>(gf.get_u64(ak("expert_used_count")).value_or(0));
    cfg_.n_ff_exp             = static_cast<uint32_t>(gf.get_u64(ak("expert_feed_forward_length")).value_or(0));
    cfg_.expert_weights_scale = static_cast<float>(gf.get_f64(ak("expert_weights_scale")).value_or(0.0));
    cfg_.n_layer_all          = static_cast<uint32_t>(gf.get_u64(ak("block_count")).value_or(65));
    const uint32_t n_nextn  = static_cast<uint32_t>(gf.get_u64(ak("nextn_predict_layers")).value_or(0));
    cfg_.has_mtp            = (n_nextn > 0 && cfg_.n_layer_all > n_nextn);
    cfg_.n_layer            = cfg_.has_mtp ? (cfg_.n_layer_all - n_nextn) : cfg_.n_layer_all;
    // Some quantizations keep the metadata (nextn_predict_layers, block_count) but drop the MTP tensors: treat the
    // model as one without a head instead of refusing it.
    if (cfg_.has_mtp && !pf.find_tensor(("blk." + std::to_string(cfg_.n_layer) + ".nextn.eh_proj.weight").c_str())) {
        cfg_.has_mtp = false;
        cfg_.n_layer_all = cfg_.n_layer;
    }
    // GGUF conversions usually drop the MTP layer that the original checkpoint has; --mtp-head (the checkpoint's
    // mtp.* tensors, see `ramyainfer pull`) adds it back as one extra layer that lives only in RAM.
    synth_mtp_ = (!cfg_.has_mtp && !cfg.mtp_head.empty());
    if (synth_mtp_) { cfg_.has_mtp = true; cfg_.n_layer_all = cfg_.n_layer + 1; }
    cfg_.n_embd             = static_cast<uint32_t>(gf.get_u64(ak("embedding_length")).value_or(5120));
    cfg_.n_ff               = static_cast<uint32_t>(gf.get_u64(ak("feed_forward_length")).value_or(17408));
    if (cfg_.moe && cfg_.n_ff_exp == 0 && cfg_.n_expert_used > 0) {
        cfg_.n_ff_exp = cfg_.n_ff / cfg_.n_expert_used;
    }
    cfg_.n_head             = static_cast<uint32_t>(gf.get_u64(ak("attention.head_count")).value_or(24));
    cfg_.n_head_kv          = static_cast<uint32_t>(gf.get_u64(ak("attention.head_count_kv")).value_or(4));
    cfg_.head_dim           = static_cast<uint32_t>(gf.get_u64(ak("attention.key_length")).value_or(dense ? cfg_.n_embd / cfg_.n_head : 256));
    cfg_.rotary_dim         = static_cast<uint32_t>(gf.get_u64(ak("rope.dimension_count")).value_or(dense ? cfg_.head_dim : 64));
    cfg_.full_attn_interval = static_cast<uint32_t>(gf.get_u64(ak("full_attention_interval")).value_or(dense ? 1 : 4));
    cfg_.max_seq_model      = static_cast<uint32_t>(gf.get_u64(ak("context_length")).value_or(262144));
    cfg_.rope_freq_base     = static_cast<float>(gf.get_f64(ak("rope.freq_base")).value_or(10000000.0));
    if (const GGUFValue* rs = gf.find_kv(ak("rope.dimension_sections")))
        for (size_t i = 0; i < rs->arr.size() && i < 4; ++i)
            cfg_.rope_sections[i] = static_cast<uint32_t>(rs->arr[i].as_u64().value_or(0));
    cfg_.rms_eps            = static_cast<float>(gf.get_f64(ak("attention.layer_norm_rms_epsilon")).value_or(1e-6));
    cfg_.ssm_conv_kernel    = static_cast<uint32_t>(gf.get_u64(ak("ssm.conv_kernel")).value_or(4));
    cfg_.ssm_d_state        = static_cast<uint32_t>(gf.get_u64(ak("ssm.state_size")).value_or(128));
    cfg_.ssm_n_group        = static_cast<uint32_t>(gf.get_u64(ak("ssm.group_count")).value_or(16));
    cfg_.ssm_dt_rank        = static_cast<uint32_t>(gf.get_u64(ak("ssm.time_step_rank")).value_or(48));
    cfg_.ssm_d_inner        = static_cast<uint32_t>(gf.get_u64(ak("ssm.inner_size")).value_or(6144));
    cfg_.ssm_conv_channels  = cfg_.ssm_d_inner + 2 * cfg_.ssm_n_group * cfg_.ssm_d_state;
    cfg_.rope_norm          = nanbeige;
    cfg_.n_loops            = (std::max)(1u, static_cast<uint32_t>(gf.get_u64(ak("num_loops")).value_or(1)));
    if (const GGUFValue* sk = gf.find_kv(ak("skip_loop_final_norm"))) {
        if (auto bv = sk->as_bool()) cfg_.skip_loop_final_norm = *bv;
        else if (auto uv = sk->as_u64()) cfg_.skip_loop_final_norm = *uv != 0;
    }
    if (cfg_.n_loops > 1 && cfg_.has_mtp) return fail("Looped (num_loops > 1) models with MTP layers are not supported");
    if (qwen4) {
        cfg_.hc = static_cast<uint32_t>(gf.get_u64(ak("hyper_connection.count")).value_or(0));
        cfg_.hc_low_rank = static_cast<uint32_t>(gf.get_u64(ak("hyper_connection.low_rank")).value_or(0));
        if (cfg_.hc < 2 || cfg_.hc_low_rank == 0) return fail("qwen4exp: missing hyper_connection.count / low_rank");
        cfg_.gdn_sigmoid_gate = true;
        if (const GGUFValue* pl = gf.find_kv(ak("ple.layers")); pl && !pl->arr.empty()) {
            if (pl->arr.size() != 1) return fail("qwen4exp: only one PLE layer is supported");
            cfg_.ple_layer = static_cast<int32_t>(pl->arr[0].as_u64().value_or(0));
            cfg_.ple_ngram = static_cast<uint32_t>(gf.get_u64(ak("ple.ngram_size")).value_or(0));
            cfg_.ple_heads_per_ngram = static_cast<uint32_t>(gf.get_u64(ak("ple.heads_per_ngram")).value_or(0));
            cfg_.ple_conv_kernel = static_cast<uint32_t>(gf.get_u64(ak("ple.conv_kernel")).value_or(0));
            cfg_.ple_eos = static_cast<int32_t>(gf.get_u64(ak("ple.eos_token_id")).value_or(0));
            cfg_.ple_dim = static_cast<uint32_t>(gf.get_u64(ak("embedding_length_per_layer_input")).value_or(0));
            cfg_.ple_n_heads = (cfg_.ple_ngram - 1) * cfg_.ple_heads_per_ngram;
            const GGUFValue* mu = gf.find_kv(ak("ple.layer_multipliers"));
            const GGUFValue* ho = gf.find_kv(ak("ple.head_offsets"));
            const GGUFValue* hv = gf.find_kv(ak("ple.head_vocab_sizes"));
            if (cfg_.ple_ngram < 2 || cfg_.ple_ngram > 8 || cfg_.ple_n_heads == 0 || cfg_.ple_n_heads > 32 ||
                cfg_.ple_conv_kernel == 0 || cfg_.ple_dim == 0 || cfg_.ple_dim * cfg_.ple_n_heads != cfg_.n_embd ||
                !mu || !ho || !hv || mu->arr.size() < cfg_.ple_ngram ||
                ho->arr.size() < cfg_.ple_n_heads || hv->arr.size() < cfg_.ple_n_heads) {
                return fail("qwen4exp: unsupported PLE configuration");
            }
            for (uint32_t i = 0; i < cfg_.ple_ngram; ++i) cfg_.ple_mult[i] = mu->arr[i].as_u64().value_or(0);
            for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) {
                cfg_.ple_head_off[h] = ho->arr[h].as_u64().value_or(0);
                cfg_.ple_head_vocab[h] = hv->arr[h].as_u64().value_or(0);
                if (cfg_.ple_head_vocab[h] == 0) return fail("qwen4exp: PLE head with an empty range");
            }
        }
        if (!cfg.loop_adapter.empty() || !cfg.loras.empty()) return fail("Qwen4 models do not support loop adapters or LoRA yet");
        // QSA indexer: one block size for every layer that has one.
        if (const GGUFValue* cr = gf.find_kv(ak("attention.compress_ratios")); cr && !cr->arr.empty()) {
            uint32_t kp = 0;
            for (const auto& v : cr->arr) {
                const uint32_t r = static_cast<uint32_t>(v.as_u64().value_or(0));
                if (r == 0) continue;
                if (kp != 0 && r != kp) return fail("qwen4exp: QSA layers with different block sizes");
                kp = r;
            }
            cfg_.idx_n_head = static_cast<uint32_t>(gf.get_u64(ak("attention.indexer.head_count")).value_or(0));
            cfg_.idx_head_dim = static_cast<uint32_t>(gf.get_u64(ak("attention.indexer.key_length")).value_or(0));
            cfg_.idx_top_k = static_cast<uint32_t>(gf.get_u64(ak("attention.indexer.top_k")).value_or(0));
            if (kp >= 2 && cfg_.idx_n_head > 0 && cfg_.idx_top_k % kp == 0 && cfg_.idx_top_k > 0 &&
                cfg_.idx_head_dim % 32 == 0 && cfg_.idx_head_dim <= 512 && cfg_.idx_head_dim * 2 == cfg_.head_dim && cfg_.rotary_dim <= cfg_.idx_head_dim) {
                cfg_.idx_kpool = kp;
            } else if (kp != 0) {
                return fail("qwen4exp: unsupported QSA indexer configuration");
            }
            if (const char* e = std::getenv("RI_QSA"); e && e[0] == '0') cfg_.idx_kpool = 0; // dense (for comparisons)
        }
    }

    // Load Prism Hadamard metadata & explicit sign vectors
    std::unordered_set<std::string> hdmd_weights;
    if (gf.find_kv("prism.hadamard.version")) {
        cfg_.has_hadamard = true;
        cfg_.hdmd_block_size = static_cast<uint32_t>(gf.get_u64("prism.hadamard.block_size").value_or(1024));
        auto read_bool_kv = [&](const char* key) -> bool {
            const GGUFValue* kv = gf.find_kv(key);
            if (!kv) return false;
            if (auto bv = kv->as_bool()) return *bv;
            if (auto uv = kv->as_u64()) return *uv != 0;
            return false;
        };
        cfg_.hdmd_gdn_v_grouped = read_bool_kv("prism.hadamard.gdn_v_grouped");
        cfg_.hdmd_tied_output = read_bool_kv("prism.hadamard.tied_output");

        if (const auto* wkv = gf.find_kv("prism.hadamard.weight_names")) {
            for (const auto& v : wkv->arr) hdmd_weights.insert(v.str);
        }
        if (const auto* ikv = gf.find_kv("prism.hadamard.inverse_weight_names")) {
            for (const auto& v : ikv->arr) {
                if (v.str == "token_embd.weight") cfg_.hdmd_inv_tok_embd = true;
            }
        }
        const auto* swv = gf.find_kv("prism.hadamard.sign_widths");
        const auto* svv = gf.find_kv("prism.hadamard.sign_values");
        if (swv && svv) {
            size_t off = 0;
            for (const auto& wval : swv->arr) {
                const uint32_t width = static_cast<uint32_t>(wval.as_i64().value_or(0));
                std::vector<float> vec(width);
                for (uint32_t i = 0; i < width && (off + i) < svv->arr.size(); ++i) {
                    vec[i] = static_cast<float>(svv->arr[off + i].as_i64().value_or(1));
                }
                hdmd_signs_.emplace(width, std::move(vec));
                off += width;
            }
        }
    }

    auto make_ref = [&](const char* name, bool required = true) -> Result<Qwen35TensorRef> {
        const WpkTensor* wt = pf.find_tensor(name);
        if (!wt) {
            if (required) return fail(std::string("Missing tensor in .packed: ") + name);
            return Qwen35TensorRef{};
        }
        if (static_cast<GGMLType>(wt->src_type) == GGMLType::PQ2_0 && wt->pack_type == P_ROWPANEL8) {
            return fail(std::string("Stale .packed: PQ2_0 tensor '") + name +
                        "' uses the pre-bit-plane RowPanel8 layout; delete the .packed and re-run "
                        "`ramyainfer pack <model.gguf>`");
        }
        if (is_kquant(static_cast<GGMLType>(wt->src_type)) && wt->pack_type != P_ROWPANEL8_KQ &&
            std::string_view(name) != "token_embd.weight" &&
            !(cfg_.hc && wt->pack_type == P_IDENTITY && std::string_view(name).ends_with("_down_inject.weight"))) {
            return fail(std::string("K-quant tensor '") + name + "' is not RowPanel8-packed (rows must be a multiple of 8; "
                        "use sidecar `pack`, not --inplace)");
        }
        if (static_cast<GGMLType>(wt->src_type) == GGMLType::F16 && !std::string_view(name).ends_with(".ple_conv1d.weight") &&
            (!std::string_view(name).ends_with(".attn_v.weight") || wt->pack_type != P_ROWPANEL8)) {
            return fail(std::string("F16 currently supported only for RowPanel8 attention value projections: ") + name);
        }
        Qwen35TensorRef r;
        r.type = static_cast<GGMLType>(wt->src_type);
        r.pack_type = wt->pack_type;
        r.cols = wt->shape[0];
        r.rows = wt->ndim >= 2 ? wt->shape[1] : 1;
        r.packed_off = wt->off;
        r.bytes = wt->bytes;
        if (wt->ndim == 3) {
            r.n_expert = static_cast<uint32_t>(wt->shape[2]);
            r.expert_stride = wt->bytes / wt->shape[2];
        }
        r.layer = wt->layer;
        r.hadamard = (hdmd_weights.count(name) > 0);
        r.gdn_v_perm = (cfg_.hdmd_gdn_v_grouped && std::string_view(name).find(".ssm_out.") != std::string_view::npos);
        return r;
    };

    if (auto r = make_ref("token_embd.weight"); !r) return r.error(); else token_embd_ = *r;
    if (auto r = make_ref("output_norm.weight", cfg_.hc == 0); !r) return r.error(); else output_norm_ = *r;
    if (cfg_.hc > 0) {
        if (auto r = make_ref("output_hc_norm.weight"); !r) return r.error(); else output_hc_norm_ = *r;
        if (auto r = make_ref("output_hc_down.weight"); !r) return r.error(); else output_hc_down_ = *r;
        if (auto r = make_ref("output_hc_up.weight"); !r) return r.error(); else output_hc_up_ = *r;
    }
    if (cfg_.ple_layer >= 0) {
        if (auto r = make_ref("per_layer_token_embd.weight"); !r) return r.error(); else ple_table_ = *r;
        uint64_t need_rows = 0;
        for (uint32_t h = 0; h < cfg_.ple_n_heads; ++h) need_rows = (std::max)(need_rows, cfg_.ple_head_off[h] + cfg_.ple_head_vocab[h]);
        if (ple_table_.type != GGMLType::IQ4_NL || ple_table_.pack_type != P_IDENTITY || ple_table_.cols != cfg_.ple_dim ||
            ple_table_.rows < need_rows) {
            return fail("qwen4exp: per_layer_token_embd must be a row-major IQ4_NL table covering every PLE head "
                        "(re-pack the model with this version)");
        }
    }
    if (auto r = make_ref("output.weight", false); !r) return r.error(); else output_w_ = *r;
    cfg_.tied_embeddings = (output_w_.bytes == 0);
    if (token_embd_.rows > 0) cfg_.vocab_size = static_cast<uint32_t>(token_embd_.rows);

    // Qwen4: the MTP block costs ~0.4 GB and, with experts read from disk, does not pay off; load it only on request.
    const bool use_mtp = (cfg_.has_mtp && cfg.use_mtp && (cfg_.hc == 0 || cfg.speculate));
    load_stats_.mtp_loaded = use_mtp;

    // Group metadata per block layer (group_id = il + 1 for blk.il)
    layer_groups_.resize(cfg_.n_layer_all);
    mapped_prefetched_.assign(cfg_.n_layer_all, 0);
    size_t max_layer_bytes = 0;
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        const uint32_t target_gid = il + 1;
        for (const auto& g : pf.groups) {
            if (g.group_id == target_gid) {
                layer_groups_[il].file_off = g.off;
                layer_groups_[il].bytes = g.bytes;
                layer_groups_[il].aligned_off = g.off;
                layer_groups_[il].aligned_bytes = static_cast<uint32_t>(align_up_u64(g.bytes, 4096));
                if (il < cfg_.n_layer || use_mtp) {
                    max_layer_bytes = (std::max)(max_layer_bytes, static_cast<size_t>(layer_groups_[il].aligned_bytes));
                }
                break;
            }
        }
        if (layer_groups_[il].bytes == 0 && (il < cfg_.n_layer || (use_mtp && !synth_mtp_))) {
            return fail("Missing layer group in .packed for blk." + std::to_string(il));
        }
    }

    // Compact KV and DeltaNet layer maps
    layer_kv_idx_.assign(cfg_.n_layer_all, -1);
    layer_recr_idx_.assign(cfg_.n_layer_all, -1);
    n_kv_layers_ = 0;
    n_recr_layers_ = 0;
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const bool recr = ((il + 1) % cfg_.full_attn_interval) != 0;
        if (recr) layer_recr_idx_[il] = static_cast<int32_t>(n_recr_layers_++);
        else      layer_kv_idx_[il]   = static_cast<int32_t>(n_kv_layers_++);
    }
    if (use_mtp) {
        layer_kv_idx_[cfg_.n_layer] = static_cast<int32_t>(n_kv_layers_++);
    }

    // Native weight-shared loops (nanbeige num_loops): passes 1..n_loops-1 get their own KV slots.
    if (cfg_.n_loops > 1) {
        if (!cfg.loop_adapter.empty()) return fail("--loop-adapter cannot be combined with a model that already loops (num_loops > 1)");
        loop_kv_idx_.assign(size_t(cfg_.n_loops) * cfg_.n_layer_all, -1);
        loop_recr_idx_.assign(size_t(cfg_.n_loops) * cfg_.n_layer_all, -1);
        for (uint32_t p = 1; p < cfg_.n_loops; ++p)
            for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
                const size_t k = size_t(p) * cfg_.n_layer_all + il;
                if (layer_recr_idx_[il] >= 0) loop_recr_idx_[k] = static_cast<int32_t>(n_recr_layers_++);
                else                          loop_kv_idx_[k]   = static_cast<int32_t>(n_kv_layers_++);
            }
    }

    // Looped-depth adapter: extra KV / DeltaNet slots for core passes 1..T-1.
    loop_.reset();
    loop_T_ = 1;
    loop_omega_ = 0.0f;
    if (!cfg.loop_adapter.empty()) {
        if (cfg_.moe) return fail("loop adapter: only dense hybrid (qwen35) models are supported");
        auto la = std::make_unique<LoopAdapter>();
        if (auto r = la->load(cfg.loop_adapter, static_cast<uint32_t>(cfg_.n_embd), cfg_.n_layer, cfg_.full_attn_interval,
                              cfg_.ssm_n_group, cfg_.ssm_dt_rank / cfg_.ssm_n_group, cfg_.ssm_d_state); !r) {
            return r.error();
        }
        const auto& lc = la->config();
        // Defaults from the adapter authors' depth x LoopCD grid: 1.76-bit Bonsai (Prism Hadamard models) peaks at
        // T=2 + LoopCD 0.25; 4/8-bit bases at T=3 + LoopCD 0.15. Both are overridable (--loop, --loop-cd).
        const bool prism_lowbit = cfg_.has_hadamard;
        loop_T_ = cfg.loop_passes > 0 ? cfg.loop_passes : (prism_lowbit ? 2u : 3u);
        if (loop_T_ > lc.max_passes) return fail("loop adapter: --loop " + std::to_string(loop_T_) + " exceeds max_passes " + std::to_string(lc.max_passes));
        loop_omega_ = (loop_T_ >= 2) ? (cfg.loop_cd_omega < 0.0f ? (prism_lowbit && loop_T_ == 2 ? 0.25f : 0.15f) : cfg.loop_cd_omega) : 0.0f;
        loop_kv_idx_.assign(size_t(loop_T_) * cfg_.n_layer_all, -1);
        loop_recr_idx_.assign(size_t(loop_T_) * cfg_.n_layer_all, -1);
        for (uint32_t p = 1; p < loop_T_; ++p) {
            for (uint32_t il = lc.core_start; il < lc.core_end; ++il) {
                const size_t k = size_t(p) * cfg_.n_layer_all + il;
                if (layer_recr_idx_[il] >= 0) loop_recr_idx_[k] = static_cast<int32_t>(n_recr_layers_++);
                else                          loop_kv_idx_[k]   = static_cast<int32_t>(n_kv_layers_++);
            }
        }
        std::fprintf(stderr, "[loop] adapter %.1fM params | core blk.%u..%u x T=%u | coda LoRA %u layers | LoopCD omega=%.2f%s\n",
                     la->param_count() / 1e6, lc.core_start, lc.core_end - 1, loop_T_, lc.coda_lora_layers, loop_omega_,
                     lc.t_max > 0 ? (" | trained T_max=" + std::to_string(lc.t_max)).c_str() : "");
        loop_ = std::move(la);
    }

    lora_ = LoraSet{};
    if (!cfg.loras.empty()) {
        LoraModelDims ld;
        ld.n_layer = cfg_.n_layer;
        ld.full_attn_interval = cfg_.full_attn_interval > 0 ? cfg_.full_attn_interval : 1;
        if (cfg_.ssm_n_group > 0) {
            ld.n_hk = cfg_.ssm_n_group;
            ld.v_rep = cfg_.ssm_dt_rank / cfg_.ssm_n_group;
            ld.head_dim = cfg_.ssm_d_state;
        }
        auto ls = load_loras(cfg.loras, ld);
        if (!ls) return ls.error();
        lora_ = std::move(*ls);
        std::fprintf(stderr, "[lora] %.1fM parameters\n%s\n", lora_.params / 1e6, lora_.summary.c_str());
    }

    // MemoryGovernor tier planning
    auto snap = gov_.sample();
    const uint32_t max_ctx = (std::min)(cfg.max_context, cfg_.max_seq_model);
    run_cfg_.max_context = max_ctx;

    kv_type_ = (cfg_.head_dim % 32 == 0) ? cfg.kv_cache_type : KvCacheType::BF16;
    kv_row_bytes_ = kv_row_bytes(kv_type_, cfg_.head_dim);
    kv_layer_bytes_ = static_cast<size_t>(cfg_.n_head_kv) * max_ctx * kv_row_bytes_;
    k_heads_store_ = cfg_.n_head_kv + (cfg_.idx_kpool ? 1 : 0);
    k_layer_bytes_ = k_heads_store_ * max_ctx * kv_row_bytes_;
    const size_t kv_bytes = static_cast<size_t>(align_up_u64(uint64_t(n_kv_layers_) * (k_layer_bytes_ + kv_layer_bytes_), 4096));
    recr_s_layer_elems_ = static_cast<size_t>(cfg_.ssm_dt_rank) * cfg_.ssm_d_state * cfg_.ssm_d_state;
    recr_conv_layer_elems_ = static_cast<size_t>(cfg_.ssm_conv_kernel - 1) * cfg_.ssm_conv_channels;
    ple_state_off_ = recr_conv_layer_elems_;
    if (cfg_.ple_layer >= 0) {
        // The PLE conv history (dilated by the n-gram size) and the last ngram-1 tokens (stored as id + 1, 0 = none)
        // ride along in every conv-state slot, so checkpoints, save/restore and parallel sequences carry them.
        if (cfg_.ple_layer >= static_cast<int32_t>(cfg_.n_layer) || layer_recr_idx_[cfg_.ple_layer] < 0)
            return fail("qwen4exp: the PLE layer must be a linear-attention layer");
        recr_conv_layer_elems_ += size_t(cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram * cfg_.hc * cfg_.n_embd + (cfg_.ple_ngram - 1);
    }
    const size_t state_bytes = static_cast<size_t>(align_up_u64(
        static_cast<uint64_t>(n_recr_layers_) * (recr_s_layer_elems_ + recr_conv_layer_elems_) * sizeof(float), 4096));

    // Global head region to pin: output.weight + output_norm.weight (excluding token_embd.weight to save ~322 MiB)
    const uint64_t g0_off = pf.groups[0].off;
    uint64_t g0_head_end = output_norm_.packed_off + output_norm_.bytes;
    if (!cfg_.tied_embeddings && output_w_.packed_off + output_w_.bytes > g0_head_end) {
        g0_head_end = output_w_.packed_off + output_w_.bytes;
    }
    // Note: in case output_norm/output sit after token_embd (different GGUFs), clamp carefully:
    const bool g0_embd_after = (token_embd_.packed_off >= g0_head_end);
    const uint64_t g0_pin_bytes = g0_embd_after
        ? align_up_u64(g0_head_end - g0_off, 4096)
        : align_up_u64(pf.groups[0].bytes, 4096);

    const uint64_t fixed_rw = kv_bytes + state_bytes;
    const uint64_t commit_avail = (snap.commit_limit > snap.commit_total + (192ull << 20))
        ? (snap.commit_limit - snap.commit_total - (192ull << 20))
        : 0;
    const uint64_t commit_or_phys = (snap.avail_phys >= fixed_rw + snap.headroom_ram)
        ? (std::max)(commit_avail, fixed_rw)
        : commit_avail;
    const uint64_t safe_total_cap = (std::min)(snap.budget_ram, (std::max)(commit_avail, commit_or_phys));
    if (safe_total_cap < fixed_rw) {
        return fail("Insufficient RAM/commit budget for Qwen3.5 KV + DeltaNet state");
    }

    const bool prefer_stream = (cfg.mem_mode == Qwen35MemMode::StreamIoRing) ||
                               (cfg.mem_mode == Qwen35MemMode::Auto && snap.total_phys < 12ull * 1024 * 1024 * 1024);
    const uint64_t stream_slabs_est = prefer_stream ? (2ull * max_layer_bytes) : 0ull;
    // Explicit dense CUDA K-quant matrix offload (`--gpu cuda --mem-mode hybrid`) keeps CPU fallbacks mapped.
    const bool cuda_kq_placement = cfg.gpu_mode == vk::GpuMode::Cuda && cfg_.arch == "qwen3" &&
                                   is_kquant(output_w_.type) && cfg.mem_mode == Qwen35MemMode::HybridMap;
    // Dense Qwen3 / hybrid Qwen3.5 whole-model / prefix-VRAM CUDA decoder (active in --gpu auto and --gpu cuda).
    const bool cuda_common_ok = (cfg.gpu_mode == vk::GpuMode::Auto || cfg.gpu_mode == vk::GpuMode::Cuda) &&
                                !use_mtp && !loop_ && lora_.layers.empty() && !cuda_kq_placement &&
                                cfg.mem_mode != Qwen35MemMode::HybridMap &&
                                cfg.mem_mode != Qwen35MemMode::StreamIoRing;
    const bool cuda_dense_dec_try = cuda_common_ok && cfg_.arch == "qwen3" && !cfg_.moe && !cfg_.tied_embeddings &&
                                    cfg_.rotary_dim == cfg_.head_dim;
    const bool cuda_q35_dec_try = cuda_common_ok && (cfg_.arch == "qwen35" || cfg_.moe) && cfg_.hc == 0;
    cuda::DenseDecoderDesc dec_plan{};
    cuda::Qwen35DecoderDesc q35_plan{};
    if (cuda_dense_dec_try) {
        gpu_init_attempted_ = true;
        if (vk::init_gpu_backend(gpu_, cfg.gpu_mode, jit_, pool_, &load_stats_.gpu_info) && gpu_ && gpu_->using_cuda()) {
            dec_plan.n_layer = cfg_.n_layer;
            dec_plan.n_embd = cfg_.n_embd;
            dec_plan.n_ff = cfg_.n_ff;
            dec_plan.n_head = cfg_.n_head;
            dec_plan.n_kv = cfg_.n_head_kv;
            dec_plan.head_dim = cfg_.head_dim;
            dec_plan.vocab = cfg_.vocab_size;
            dec_plan.max_ctx = max_ctx;
            dec_plan.rms_eps = cfg_.rms_eps;
            const float* dummy_f = reinterpret_cast<const float*>(uintptr_t(1));
            const uint8_t* dummy_b = reinterpret_cast<const uint8_t*>(uintptr_t(1));
            dec_plan.rope_inv_freq = dummy_f;
            dec_plan.output_norm = dummy_f;
            dec_plan.lm_head = dummy_b;
            dec_plan.lm_head_type = output_w_.type;
            dec_plan.allow_prefix = true;
            const uint32_t max_c = (std::min<uint32_t>)(max_ctx, 256u);
            const uint32_t want_chunk = (std::max<uint32_t>)(8u, (std::min<uint32_t>)(cfg.prefill_chunk > 0 ? cfg.prefill_chunk : max_c, max_c));
            dec_plan.max_prefill_batch = want_chunk;
            if (snap.has_dxgi_gpu && snap.dxgi_budget > (128ull << 20)) {
                dec_plan.vram_budget_cap = snap.dxgi_budget - (128ull << 20);
            }
            dec_plan.layers.resize(cfg_.n_layer);
            bool meta_ok = true;
            for (uint32_t l = 0; l < cfg_.n_layer && meta_ok; ++l) {
                auto& dl = dec_plan.layers[l];
                dl.attn_norm = dl.q_norm = dl.k_norm = dl.ffn_norm = dummy_f;
                dl.q = dl.k = dl.v = dl.o = dl.gate = dl.up = dl.down = dummy_b;
                const std::string pfx = "blk." + std::to_string(l) + ".";
                auto tr = [&](const char* suf, GGMLType& ot) -> bool {
                    const WpkTensor* wt = pf.find_tensor((pfx + suf).c_str());
                    if (!wt) return false;
                    ot = static_cast<GGMLType>(wt->src_type);
                    return true;
                };
                meta_ok = tr("attn_q.weight", dl.q_type) && tr("attn_k.weight", dl.k_type) &&
                          tr("attn_v.weight", dl.v_type) && tr("attn_output.weight", dl.o_type) &&
                          tr("ffn_gate.weight", dl.gate_type) && tr("ffn_up.weight", dl.up_type) &&
                          tr("ffn_down.weight", dl.down_type);
            }
            if (meta_ok && cuda::CudaDenseDecoder::supports(dec_plan)) {
                gpu_prefix_layers_ = cuda::CudaDenseDecoder::plan_prefix(*gpu_->cuda(), dec_plan);
                if (want_chunk > 256u) {
                    dec_plan.max_prefill_batch = 256u;
                    const uint32_t g256 = cuda::CudaDenseDecoder::plan_prefix(*gpu_->cuda(), dec_plan);
                    if (g256 > gpu_prefix_layers_) gpu_prefix_layers_ = g256;
                    else dec_plan.max_prefill_batch = want_chunk;
                }
                if (dec_plan.max_prefill_batch > 64u) {
                    const uint32_t cur_chunk = dec_plan.max_prefill_batch;
                    dec_plan.max_prefill_batch = 64u;
                    const uint32_t g64 = cuda::CudaDenseDecoder::plan_prefix(*gpu_->cuda(), dec_plan);
                    if (g64 > gpu_prefix_layers_) gpu_prefix_layers_ = g64;
                    else dec_plan.max_prefill_batch = cur_chunk;
                }
                if (cfg_.moe && gpu_prefix_layers_ < cfg_.n_layer) gpu_prefix_layers_ = 0;
                if (gpu_prefix_layers_ > 0) {
                    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
                        layer_kv_idx_[il] = (il < gpu_prefix_layers_) ? -1 : static_cast<int32_t>(il - gpu_prefix_layers_);
                    }
                    n_kv_layers_ = cfg_.n_layer - gpu_prefix_layers_;
                }
            }
        }
    } else if (cuda_q35_dec_try) {
        gpu_init_attempted_ = true;
        if (vk::init_gpu_backend(gpu_, cfg.gpu_mode, jit_, pool_, &load_stats_.gpu_info) && gpu_ && gpu_->using_cuda()) {
            q35_plan.n_layer = cfg_.n_layer;
            q35_plan.n_embd = cfg_.n_embd;
            q35_plan.moe = cfg_.moe;
            q35_plan.n_expert = cfg_.n_expert;
            q35_plan.n_expert_used = cfg_.n_expert_used;
            q35_plan.n_ff = cfg_.n_ff;
            q35_plan.n_ff_shexp = cfg_.n_ff_shexp;
            q35_plan.n_ff_exp = cfg_.n_ff_exp;
            q35_plan.n_head = cfg_.n_head;
            q35_plan.n_kv = cfg_.n_head_kv;
            q35_plan.head_dim = cfg_.head_dim;
            q35_plan.rotary_dim = cfg_.rotary_dim;
            q35_plan.ssm_conv_kernel = cfg_.ssm_conv_kernel;
            q35_plan.ssm_d_state = cfg_.ssm_d_state;
            q35_plan.ssm_n_group = cfg_.ssm_n_group;
            q35_plan.ssm_dt_rank = cfg_.ssm_dt_rank;
            q35_plan.ssm_d_inner = cfg_.ssm_d_inner;
            q35_plan.ssm_conv_channels = cfg_.ssm_conv_channels;
            q35_plan.vocab = cfg_.vocab_size;
            q35_plan.max_ctx = max_ctx;
            q35_plan.rms_eps = cfg_.rms_eps;
            const float* dummy_f = reinterpret_cast<const float*>(uintptr_t(1));
            const uint8_t* dummy_b = reinterpret_cast<const uint8_t*>(uintptr_t(1));
            q35_plan.rope_inv_freq = dummy_f;
            q35_plan.output_norm = dummy_f;
            q35_plan.lm_head = dummy_b;
            q35_plan.lm_head_type = cfg_.tied_embeddings ? token_embd_.type : output_w_.type;
            q35_plan.allow_prefix = true;
            q35_plan.has_hadamard = cfg_.has_hadamard;
            q35_plan.lm_head_hadamard = !cfg_.tied_embeddings && output_w_.hadamard;
            q35_plan.hdmd_block_size = cfg_.hdmd_block_size;
            q35_plan.signs_embd = signs_for(cfg_.n_embd);
            q35_plan.signs_ff = signs_for(cfg_.n_ff);
            q35_plan.signs_di = signs_for(cfg_.ssm_d_inner);
            q35_plan.signs_qdim = signs_for(cfg_.n_head * cfg_.head_dim);
            const uint32_t max_c = (std::min<uint32_t>)(max_ctx, 256u);
            const uint32_t want_chunk = (std::max<uint32_t>)(8u, (std::min<uint32_t>)(cfg.prefill_chunk > 0 ? cfg.prefill_chunk : max_c, max_c));
            q35_plan.max_prefill_batch = want_chunk;
            if (snap.has_dxgi_gpu && snap.dxgi_budget > (128ull << 20)) {
                q35_plan.vram_budget_cap = snap.dxgi_budget - (128ull << 20);
            }
            q35_plan.layers.resize(cfg_.n_layer);
            bool meta_ok = true;
            const uint32_t q_dim = cfg_.n_head * cfg_.head_dim;
            for (uint32_t l = 0; l < cfg_.n_layer && meta_ok; ++l) {
                auto& ql = q35_plan.layers[l];
                ql.is_recr = (cfg_.full_attn_interval > 0) && (((l + 1u) % cfg_.full_attn_interval) != 0u);
                ql.attn_norm = ql.ffn_norm = dummy_f;
                ql.gate = ql.up = ql.down = dummy_b;
                const std::string pfx = "blk." + std::to_string(l) + ".";
                auto has_h = [&](const char* suf) -> bool {
                    return hdmd_weights.count(pfx + suf) > 0;
                };
                auto tr = [&](const char* suf, GGMLType& ot, const WpkTensor** out_wt = nullptr) -> bool {
                    const WpkTensor* wt = pf.find_tensor((pfx + suf).c_str());
                    if (!wt) return false;
                    ot = static_cast<GGMLType>(wt->src_type);
                    if (out_wt) *out_wt = wt;
                    return true;
                };
                if (!cfg_.moe) {
                    meta_ok = tr("ffn_gate.weight", ql.gate_type) && tr("ffn_up.weight", ql.up_type) &&
                              tr("ffn_down.weight", ql.down_type) &&
                              (has_h("ffn_gate.weight") == has_h("ffn_up.weight"));
                } else {
                    if (!tr("ffn_gate_exps.weight", ql.exp_gate_type) || !tr("ffn_up_exps.weight", ql.exp_up_type) ||
                        !tr("ffn_down_exps.weight", ql.exp_down_type)) {
                        meta_ok = false;
                        break;
                    }
                    if (tr("ffn_gate_shexp.weight", ql.gate_type) && tr("ffn_up_shexp.weight", ql.up_type) &&
                        tr("ffn_down_shexp.weight", ql.down_type)) {
                        ql.has_shexp = true;
                        if (tr("ffn_gate_inp_shexp.weight", ql.shexp_gate_inp_type)) ql.shexp_gate_inp = dummy_f;
                    }
                    meta_ok = true;
                }
                if (!meta_ok) break;
                ql.gate_hadamard = has_h("ffn_gate.weight");
                ql.down_hadamard = has_h("ffn_down.weight");
                if (ql.is_recr) {
                    const WpkTensor* cwt = nullptr, *awt = nullptr, *bwt = nullptr;
                    GGMLType ct = GGMLType::F32;
                    meta_ok = tr("attn_qkv.weight", ql.qkv_type) && tr("attn_gate.weight", ql.z_type) &&
                              tr("ssm_alpha.weight", ql.alpha_type, &awt) && tr("ssm_beta.weight", ql.beta_type, &bwt) &&
                              tr("ssm_out.weight", ql.ssm_out_type) && tr("ssm_conv1d.weight", ct, &cwt) &&
                              (has_h("attn_qkv.weight") == has_h("attn_gate.weight"));
                    if (meta_ok) {
                        ql.conv1d_panel8 = (cwt->pack_type == P_ROWPANEL8);
                        ql.alpha_panel8 = (awt->pack_type == P_ROWPANEL8);
                        ql.beta_panel8 = (bwt->pack_type == P_ROWPANEL8);
                        ql.qkv_hadamard = has_h("attn_qkv.weight");
                        ql.ssm_out_hadamard = has_h("ssm_out.weight");
                        ql.ssm_out_gdn_v_perm = cfg_.hdmd_gdn_v_grouped;
                        ql.ssm_a = ql.ssm_dt_bias = ql.ssm_conv1d = ql.ssm_norm = dummy_f;
                        ql.attn_qkv = ql.attn_gate = ql.ssm_alpha = ql.ssm_beta = ql.ssm_out = dummy_b;
                    }
                } else {
                    const WpkTensor* qwt = nullptr;
                    meta_ok = tr("attn_q.weight", ql.q_type, &qwt) && tr("attn_k.weight", ql.k_type) &&
                              tr("attn_v.weight", ql.v_type) && tr("attn_output.weight", ql.o_type) &&
                              (has_h("attn_q.weight") == has_h("attn_k.weight")) &&
                              (has_h("attn_q.weight") == has_h("attn_v.weight"));
                    if (meta_ok) {
                        ql.gated_q = (qwt->shape[1] == 2ull * q_dim);
                        ql.q_hadamard = has_h("attn_q.weight");
                        ql.o_hadamard = has_h("attn_output.weight");
                        ql.q_norm = ql.k_norm = dummy_f;
                        ql.q = ql.k = ql.v = ql.o = dummy_b;
                    }
                }
            }
            if (meta_ok && cuda::CudaQwen35Decoder::supports(q35_plan)) {
                gpu_prefix_layers_ = cuda::CudaQwen35Decoder::plan_prefix(*gpu_->cuda(), q35_plan);
                if (want_chunk > 256u) {
                    q35_plan.max_prefill_batch = 256u;
                    const uint32_t g256 = cuda::CudaQwen35Decoder::plan_prefix(*gpu_->cuda(), q35_plan);
                    if (g256 > gpu_prefix_layers_) gpu_prefix_layers_ = g256;
                    else q35_plan.max_prefill_batch = want_chunk;
                }
                if (q35_plan.max_prefill_batch > 64u) {
                    const uint32_t cur_chunk = q35_plan.max_prefill_batch;
                    q35_plan.max_prefill_batch = 64u;
                    const uint32_t g64 = cuda::CudaQwen35Decoder::plan_prefix(*gpu_->cuda(), q35_plan);
                    if (g64 > gpu_prefix_layers_) gpu_prefix_layers_ = g64;
                    else q35_plan.max_prefill_batch = cur_chunk;
                }
                if (cfg_.moe && gpu_prefix_layers_ < cfg_.n_layer) gpu_prefix_layers_ = 0;
                if (gpu_prefix_layers_ > 0) {
                    n_kv_layers_ = 0;
                    n_recr_layers_ = 0;
                    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
                        const bool recr = (cfg_.full_attn_interval > 0) && (((il + 1u) % cfg_.full_attn_interval) != 0u);
                        if (il < gpu_prefix_layers_) {
                            layer_kv_idx_[il] = -1;
                            layer_recr_idx_[il] = -1;
                        } else if (recr) {
                            layer_recr_idx_[il] = static_cast<int32_t>(n_recr_layers_++);
                            layer_kv_idx_[il] = -1;
                        } else {
                            layer_kv_idx_[il] = static_cast<int32_t>(n_kv_layers_++);
                            layer_recr_idx_[il] = -1;
                        }
                    }
                }
            }
        }
    }
    const size_t cpu_kv_bytes = static_cast<size_t>(align_up_u64(uint64_t(n_kv_layers_) * (k_layer_bytes_ + kv_layer_bytes_), 4096));
    const size_t cpu_state_bytes = static_cast<size_t>(align_up_u64(
        static_cast<uint64_t>(n_recr_layers_) * (recr_s_layer_elems_ + recr_conv_layer_elems_) * sizeof(float), 4096));
    const uint64_t eff_fixed_rw = cpu_kv_bytes + cpu_state_bytes;
    const bool use_gpu_prefix = (gpu_prefix_layers_ > 0);
    const bool pin_g0 = !cuda_kq_placement && !use_gpu_prefix && ((cfg.mem_mode == Qwen35MemMode::RamOnly) ||
                        ((std::min)(snap.budget_ram, commit_avail) >= eff_fixed_rw + g0_pin_bytes + stream_slabs_est + (64ull << 20)));
    const uint64_t pinned_g0_bytes = pin_g0 ? g0_pin_bytes : 0;
    const uint64_t fixed_hot = eff_fixed_rw + pinned_g0_bytes;
    const uint64_t pin_cap = (std::min)(snap.budget_ram, commit_avail);

    const uint64_t reserve = (384ull * 1024 * 1024) + stream_slabs_est;
    const uint64_t layer_pin_budget = !cuda_kq_placement && (pin_cap > fixed_hot + reserve)
        ? (pin_cap - fixed_hot - reserve)
        : 0;

    // Decide pinned layer set: prioritize blk.64 (MTP) if enabled, then blk.0..K_pin-1
    std::vector<uint32_t> pinned_layer_ids;
    uint64_t pinned_layer_bytes = 0;
    bool mtp_pinned = false;
    if (use_mtp && synth_mtp_) {
        mtp_pinned = true; // nothing to read from the file
    } else if (use_mtp) {
        const uint32_t mtp_il = cfg_.n_layer;
        if (cfg.mem_mode == Qwen35MemMode::RamOnly ||
            pinned_layer_bytes + layer_groups_[mtp_il].aligned_bytes <= layer_pin_budget) {
            pinned_layer_ids.push_back(mtp_il);
            pinned_layer_bytes += layer_groups_[mtp_il].aligned_bytes;
            mtp_pinned = true;
        }
    }
    uint32_t pinned_trunk = 0;
    // MoE larger than the pin budget: pinning whole layers would lock all experts of the early layers in
    // RAM although each token uses only a few. Map every layer instead and let the page cache keep the
    // experts that are actually used (selected experts are prefetched right after routing).
    uint64_t all_layer_bytes = 0;
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) all_layer_bytes += layer_groups_[il].aligned_bytes;
    const bool moe_map_all = cfg_.moe && cfg.mem_mode != Qwen35MemMode::RamOnly &&
                             (all_layer_bytes > layer_pin_budget || cfg.moe_cache_mb > 0 || cfg.moe_cache_slots > 0);
    for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer && !moe_map_all; ++il) {
        const uint64_t need = layer_groups_[il].aligned_bytes;
        if (cfg.mem_mode == Qwen35MemMode::RamOnly || pinned_layer_bytes + need <= layer_pin_budget) {
            pinned_layer_ids.push_back(il);
            pinned_layer_bytes += need;
            ++pinned_trunk;
        } else {
            break;
        }
    }

    // Re-check live commit headroom and adaptively trim tail trunk pins if background commit shifted (except RamOnly)
    auto snap2 = gov_.sample();
    bool has_unpinned = (gpu_prefix_layers_ + pinned_trunk < cfg_.n_layer) || (use_mtp && !mtp_pinned);
    bool use_stream_ioring = has_unpinned && prefer_stream && !moe_map_all;
    size_t extra_stream_bytes = use_stream_ioring ? (2 * max_layer_bytes) : 0;
    if (cfg.mem_mode != Qwen35MemMode::RamOnly) {
        while (!pinned_layer_ids.empty() &&
               !gov_.check_commit_safe(snap2, fixed_hot + pinned_layer_bytes + extra_stream_bytes + (64ull << 20))) {
            const uint32_t drop_il = pinned_layer_ids.back();
            pinned_layer_ids.pop_back();
            pinned_layer_bytes -= layer_groups_[drop_il].aligned_bytes;
            if (drop_il == cfg_.n_layer) mtp_pinned = false;
            else --pinned_trunk;
            has_unpinned = (gpu_prefix_layers_ + pinned_trunk < cfg_.n_layer) || (use_mtp && !mtp_pinned);
            use_stream_ioring = has_unpinned && prefer_stream && !moe_map_all;
            extra_stream_bytes = use_stream_ioring ? (2 * max_layer_bytes) : 0;
        }
    }
    std::sort(pinned_layer_ids.begin(), pinned_layer_ids.end());

    if (cfg.mem_mode == Qwen35MemMode::RamOnly && !use_gpu_prefix && (has_unpinned || !pin_g0)) {
        return fail("RamOnly mode requested, but model exceeds MemoryGovernor safe commit/RAM budget");
    }

    uint64_t unpinned_bytes = pin_g0 ? 0 : g0_pin_bytes;
    for (uint32_t il = gpu_prefix_layers_ + pinned_trunk; il < cfg_.n_layer; ++il) unpinned_bytes += layer_groups_[il].aligned_bytes;
    if (use_mtp && !mtp_pinned) unpinned_bytes += layer_groups_[cfg_.n_layer].aligned_bytes;

    const bool use_hybrid_map = (has_unpinned && !use_stream_ioring) || !pin_g0 || use_gpu_prefix;

    if (!has_unpinned && pin_g0) load_stats_.active_mem_mode = "ALL_PINNED";
    else if (use_hybrid_map) load_stats_.active_mem_mode = "HYBRID_MAP";
    else load_stats_.active_mem_mode = "STREAM_IORING";

    // Allocate Hot Arenas
    const size_t total_hot_weights = static_cast<size_t>(pinned_g0_bytes + pinned_layer_bytes);
    if (!gov_.check_commit_safe(snap2, total_hot_weights + cpu_kv_bytes + cpu_state_bytes + extra_stream_bytes)) {
        return fail("Commit check failed allocating Qwen3.5 hot arenas");
    }

    if (total_hot_weights > 0) {
        auto wa_r = gov_.alloc_hot_arena(total_hot_weights, true);
        if (!wa_r) return wa_r.error();
        hot_weights_arena_ = *wa_r;
    }

    if (cpu_kv_bytes > 0) {
        auto ka_r = gov_.alloc_hot_arena(cpu_kv_bytes, false);
        if (!ka_r) return ka_r.error();
        kv_arena_ = *ka_r;
        k_cache_ = static_cast<uint8_t*>(kv_arena_.base);
        v_cache_ = k_cache_ + static_cast<size_t>(n_kv_layers_) * k_layer_bytes_;
    } else {
        k_cache_ = v_cache_ = nullptr;
    }

    if (cpu_state_bytes > 0) { // dense models (qwen3) have no DeltaNet state
        auto sa_r = gov_.alloc_hot_arena(cpu_state_bytes, false);
        if (!sa_r) return sa_r.error();
        state_arena_ = *sa_r;
        std::memset(state_arena_.base, 0, cpu_state_bytes);
        recr_s_curr_ = static_cast<float*>(state_arena_.base);
        recr_conv_ = recr_s_curr_ + static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_;
    } else {
        recr_s_curr_ = nullptr;
        recr_conv_ = nullptr;
    }

    if (use_stream_ioring) {
        stream_slab_bytes_ = max_layer_bytes;
        for (int s = 0; s < 2; ++s) {
            auto sr = gov_.alloc_hot_arena(stream_slab_bytes_, false);
            if (!sr) return sr.error();
            stream_slab_[s] = *sr;
        }
    }

    // Load pinned sections via IoEngine P0 aligned read_batch
    const double t_io0 = qpc_now_ms(qpf);
    std::vector<IoReadRequest> reqs;
    std::vector<std::pair<uint64_t, uint64_t>> pinned_layer_dst(cfg_.n_layer_all, {0, 0}); // {arena_off, group_off}
    uint8_t* hot_base = static_cast<uint8_t*>(hot_weights_arena_.base);
    size_t arena_cursor = static_cast<size_t>(pinned_g0_bytes);

    auto push_read = [&](uint8_t* dst, uint64_t f_off, uint64_t bytes) {
        constexpr uint64_t kChunk = 4ull * 1024 * 1024;
        for (uint64_t d = 0; d < bytes; d += kChunk) {
            const uint32_t sz = static_cast<uint32_t>((std::min)(bytes - d, kChunk));
            reqs.push_back(IoReadRequest{dst + d, f_off + d, sz, IoPriority::P0_Demand, f_off + d});
        }
    };

    if (pin_g0) {
        push_read(hot_base, g0_off, g0_pin_bytes);
    }
    for (uint32_t il : pinned_layer_ids) {
        layer_groups_[il].residency = LayerResidency::PinnedHot;
        pinned_layer_dst[il] = {arena_cursor, layer_groups_[il].file_off};
        push_read(hot_base + arena_cursor, layer_groups_[il].file_off, layer_groups_[il].aligned_bytes);
        arena_cursor += layer_groups_[il].aligned_bytes;
    }

    if (!reqs.empty() || use_stream_ioring) {
        auto fd_r = io_.open_file(packed_path_, false);
        if (!fd_r) return fd_r.error();
        io_fd_ = *fd_r;
        if (!reqs.empty()) {
            if (auto rr = io_.read_batch(io_fd_, reqs, 4); !rr) return rr.error();
        }
        if (!use_stream_ioring) {
            io_.close_file(io_fd_);
            io_fd_ = -1;
        }
    }
    load_stats_.io_ms = qpc_now_ms(qpf) - t_io0;
    load_stats_.bytes_read = total_hot_weights;
    load_stats_.hot_bytes = total_hot_weights + cpu_kv_bytes + state_bytes + extra_stream_bytes;
    load_stats_.pinned_layers = pinned_trunk;

    // Open read handle (+ read-only MapViewOfFile when HybridMap)
    HANDLE fh = CreateFileW(packed_path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return fail("Cannot open .packed handle for embeddings/mapping");
    file_h_ = fh;

    if (use_hybrid_map) {
        HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) return fail("CreateFileMappingW failed for HYBRID_MAP tail");
        map_h_ = mh;
        void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!view) return fail("MapViewOfFile failed for HYBRID_MAP tail");
        map_base_ = static_cast<const uint8_t*>(view);
        map_size_ = pf.footer.file_bytes;
        load_stats_.mapped_bytes = unpinned_bytes;
        if (cfg_.moe) {
            // Mapped MoE experts live in the page cache; a soft working-set minimum sized to the RAM budget
            // makes Windows prefer trimming other pages, so cached experts stay mapped (fewer soft faults).
            // Soft (not hard) so the system can still reclaim them under real memory pressure.
#ifdef _WIN32
            SIZE_T cur_min = 0, cur_max = 0;
            DWORD flags = 0;
            if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &cur_min, &cur_max, &flags)) {
                const SIZE_T want = static_cast<SIZE_T>((std::min)(snap.budget_ram, unpinned_bytes));
                const SIZE_T new_min = (std::max)(cur_min, want);
                const SIZE_T new_max = (std::max)(cur_max, new_min + (1ull << 30));
                SetProcessWorkingSetSizeEx(GetCurrentProcess(), new_min, new_max,
                                           QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE);
            }
#endif
        }
    } else if (use_stream_ioring) {
        load_stats_.streamed_bytes = unpinned_bytes;
    }

    // Resolve global pointers (output_norm_, output_w_, token_embd_)
    const uint8_t* g0_base = pin_g0 ? hot_base : (map_base_ + g0_off);
    output_norm_.ptr = g0_base + (output_norm_.packed_off - g0_off);
    if (!cfg_.tied_embeddings) {
        output_w_.ptr = g0_base + (output_w_.packed_off - g0_off);
    } else {
        // Tied LM head: token_embd is stored row-major (P_IDENTITY) for embedding lookups, so build a
        // RowPanel8-packed copy once for the GEMV kernels.
        if (cfg_.has_hadamard && cfg_.hdmd_tied_output) {
            return fail("Tied output with Prism Hadamard (prism.hadamard.tied_output) is not supported yet");
        }
        const GGMLType et = token_embd_.type;
        if (et != GGMLType::Q8_0 && et != GGMLType::Q4_0 && et != GGMLType::PQ2_0 && et != GGMLType::PTQ1_0 && et != GGMLType::BF16 && !is_kquant(et)) {
            return fail("Tied token_embd type not supported for the LM head");
        }
        const size_t head_bytes = static_cast<size_t>(rowpanel8_packed_bytes(et, token_embd_.cols, token_embd_.rows));
        if (!gov_.check_commit_safe(gov_.sample(), head_bytes)) {
            return fail("Commit check failed allocating tied LM head");
        }
        auto ta_r = gov_.alloc_hot_arena(head_bytes, false);
        if (!ta_r) return ta_r.error();
        tied_head_arena_ = *ta_r;
        std::vector<uint8_t> raw(static_cast<size_t>(token_embd_.bytes));
        if (map_base_) {
            std::memcpy(raw.data(), map_base_ + token_embd_.packed_off, raw.size());
        } else {
            for (size_t done = 0; done < raw.size();) {
                const DWORD chunk = static_cast<DWORD>((std::min)(raw.size() - done, size_t(64) << 20));
                LARGE_INTEGER li{};
                li.QuadPart = static_cast<LONGLONG>(token_embd_.packed_off + done);
                DWORD got = 0;
                if (!SetFilePointerEx(static_cast<HANDLE>(file_h_), li, nullptr, FILE_BEGIN) ||
                    !ReadFile(static_cast<HANDLE>(file_h_), raw.data() + done, chunk, &got, nullptr) || got != chunk) {
                    return fail("Failed reading token_embd for tied LM head");
                }
                done += chunk;
            }
        }
        pack_rowpanel8(raw.data(), static_cast<uint8_t*>(tied_head_arena_.base), token_embd_.cols, token_embd_.rows, et);
        output_w_ = token_embd_;
        output_w_.pack_type = rowpanel8_pack_type(et);
        output_w_.hadamard = false;
        output_w_.ptr = static_cast<const uint8_t*>(tied_head_arena_.base);
        load_stats_.hot_bytes += head_bytes;
    }

    // Populate layer metadata and bind resident/mapped pointers
    layers_.resize(cfg_.n_layer_all);
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        const bool is_mtp = (il >= cfg_.n_layer);
        if (is_mtp && !use_mtp) continue;

        auto& lw = layers_[il];
        lw.is_mtp = is_mtp;
        lw.is_recr = !is_mtp && (((il + 1) % cfg_.full_attn_interval) != 0);
        if (is_mtp && synth_mtp_) continue; // filled by load_mtp_head

        const std::string pfx = "blk." + std::to_string(il) + ".";
        auto load_t = [&](Qwen35TensorRef& dst, const char* suf, bool req = true) -> Result<void> {
            const std::string full = pfx + suf;
            auto r = make_ref(full.c_str(), req);
            if (!r) return r.error();
            dst = *r;
            return {};
        };

        const bool hc = cfg_.hc > 0;
        if (auto r = load_t(lw.attn_norm, "attn_norm.weight", !hc); !r) return r.error();
        if (auto r = load_t(lw.post_attention_norm, "post_attention_norm.weight", false); !r) return r.error();
        if (lw.post_attention_norm.bytes == 0) {
            if (auto r = load_t(lw.post_attention_norm, "ffn_norm.weight", !hc); !r) return r.error();
        }
        if (hc) {
            if (auto r = load_t(lw.hc_attn_norm, "hc_attn_norm.weight"); !r) return r.error();
            if (auto r = load_t(lw.hc_attn_down_inject, "hc_attn_down_inject.weight"); !r) return r.error();
            if (auto r = load_t(lw.hc_attn_up, "hc_attn_up.weight"); !r) return r.error();
            if (auto r = load_t(lw.hc_ffn_norm, "hc_ffn_norm.weight"); !r) return r.error();
            if (auto r = load_t(lw.hc_ffn_down_inject, "hc_ffn_down_inject.weight"); !r) return r.error();
            if (auto r = load_t(lw.hc_ffn_up, "hc_ffn_up.weight"); !r) return r.error();
            const uint64_t hcE = uint64_t(cfg_.hc) * cfg_.n_embd;
            if (lw.hc_attn_down_inject.cols != hcE || lw.hc_attn_down_inject.rows != cfg_.hc_low_rank + cfg_.hc ||
                lw.hc_attn_up.cols != cfg_.hc_low_rank || lw.hc_attn_up.rows != hcE || lw.hc_attn_norm.cols != hcE)
                return fail("qwen4exp: unexpected hyper-connection shapes in blk." + std::to_string(il));
            if (static_cast<int32_t>(il) == cfg_.ple_layer) {
                if (auto r = load_t(lw.ple_key, "ple_key.weight"); !r) return r.error();
                if (auto r = load_t(lw.ple_value, "ple_value.weight"); !r) return r.error();
                if (auto r = load_t(lw.ple_conv1d, "ple_conv1d.weight"); !r) return r.error();
                if (auto r = load_t(lw.ple_norm_key, "ple_norm_key.weight"); !r) return r.error();
                if (auto r = load_t(lw.ple_norm_query, "ple_norm_query.weight"); !r) return r.error();
                if (auto r = load_t(lw.ple_norm_conv, "ple_norm_conv.weight"); !r) return r.error();
                if (lw.ple_key.rows != hcE || lw.ple_value.rows != cfg_.n_embd || lw.ple_conv1d.cols != cfg_.ple_conv_kernel ||
                    lw.ple_conv1d.rows != hcE)
                    return fail("qwen4exp: unexpected PLE shapes");
            }
        }
        lw.is_moe = cfg_.moe && !is_mtp;
        if (cfg_.moe && is_mtp) {
            if (auto r = load_t(lw.ffn_gate_exps, "ffn_gate_exps.weight", false); !r) return r.error();
            lw.is_moe = (lw.ffn_gate_exps.bytes > 0);
        }
        if (lw.is_moe) {
            if (auto r = load_t(lw.ffn_gate_inp, "ffn_gate_inp.weight"); !r) return r.error();
            if (lw.ffn_gate_exps.bytes == 0) {
                if (auto r = load_t(lw.ffn_gate_exps, "ffn_gate_exps.weight"); !r) return r.error();
            }
            if (auto r = load_t(lw.ffn_up_exps, "ffn_up_exps.weight"); !r) return r.error();
            if (auto r = load_t(lw.ffn_down_exps, "ffn_down_exps.weight"); !r) return r.error();
            if (lw.ffn_gate_inp.type != GGMLType::F32 || lw.ffn_gate_exps.n_expert != cfg_.n_expert ||
                lw.ffn_gate_exps.expert_stride == 0) {
                return fail("Unsupported MoE layout (expect F32 router and RowPanel8-packed 3-D experts)");
            }
            if (auto r = load_t(lw.ffn_gate_inp_shexp, "ffn_gate_inp_shexp.weight", false); !r) return r.error();
            if (auto r = load_t(lw.ffn_gate_shexp, "ffn_gate_shexp.weight", false); !r) return r.error();
            if (auto r = load_t(lw.ffn_up_shexp, "ffn_up_shexp.weight", false); !r) return r.error();
            if (auto r = load_t(lw.ffn_down_shexp, "ffn_down_shexp.weight", false); !r) return r.error();
            if (lw.ffn_gate_shexp.bytes > 0) {
                cfg_.n_ff_shexp = (std::max)(cfg_.n_ff_shexp, static_cast<uint32_t>(lw.ffn_gate_shexp.rows));
            }
        } else {
            if (auto r = load_t(lw.ffn_gate, "ffn_gate.weight"); !r) return r.error();
            if (auto r = load_t(lw.ffn_up, "ffn_up.weight"); !r) return r.error();
            if (auto r = load_t(lw.ffn_down, "ffn_down.weight"); !r) return r.error();
        }

        if (lw.is_recr) {
            if (auto r = load_t(lw.attn_qkv, "attn_qkv_gate.weight", false); !r) return r.error();
            lw.qkvz_merged = lw.attn_qkv.bytes > 0;
            if (lw.qkvz_merged) {
                if (lw.attn_qkv.rows != uint64_t(cfg_.ssm_conv_channels) + cfg_.ssm_d_inner)
                    return fail("attn_qkv_gate: unexpected row count in blk." + std::to_string(il));
            } else {
                if (auto r = load_t(lw.attn_qkv, "attn_qkv.weight"); !r) return r.error();
                if (auto r = load_t(lw.attn_gate, "attn_gate.weight"); !r) return r.error();
            }
            if (auto r = load_t(lw.ssm_a, "ssm_a"); !r) return r.error();
            if (auto r = load_t(lw.ssm_dt_bias, "ssm_dt.bias"); !r) return r.error();
            if (auto r = load_t(lw.ssm_beta, "ssm_beta_alpha.weight", false); !r) return r.error();
            lw.ba_merged = lw.ssm_beta.bytes > 0;
            if (lw.ba_merged != lw.qkvz_merged)
                return fail("blk." + std::to_string(il) + ": attn_qkv_gate and ssm_beta_alpha must both be merged or both split");
            if (lw.ba_merged) {
                if (lw.ssm_beta.rows != 2ull * cfg_.ssm_dt_rank || lw.ssm_beta.type == GGMLType::F32)
                    return fail("ssm_beta_alpha: unexpected shape/type in blk." + std::to_string(il));
            } else {
                if (auto r = load_t(lw.ssm_alpha, "ssm_alpha.weight"); !r) return r.error();
                if (auto r = load_t(lw.ssm_beta, "ssm_beta.weight"); !r) return r.error();
            }
            if (auto r = load_t(lw.ssm_conv1d, "ssm_conv1d.weight"); !r) return r.error();
            if (auto r = load_t(lw.ssm_norm, "ssm_norm.weight"); !r) return r.error();
            if (auto r = load_t(lw.ssm_out, "ssm_out.weight"); !r) return r.error();
        } else {
            if (auto r = load_t(lw.attn_q, "attn_q.weight"); !r) return r.error();
            if (auto r = load_t(lw.attn_k, "attn_k.weight"); !r) return r.error();
            if (auto r = load_t(lw.attn_v, "attn_v.weight"); !r) return r.error();
            if (auto r = load_t(lw.attn_output, "attn_output.weight"); !r) return r.error();
            if (auto r = load_t(lw.attn_q_norm, "attn_q_norm.weight", !cfg_.rope_norm); !r) return r.error();
            if (auto r = load_t(lw.attn_k_norm, "attn_k_norm.weight", !cfg_.rope_norm); !r) return r.error();
            if (cfg_.idx_kpool) {
                if (auto r = load_t(lw.idx_q, "indexer.q_proj.weight"); !r) return r.error();
                if (auto r = load_t(lw.idx_k, "indexer.k_proj.weight"); !r) return r.error();
                if (auto r = load_t(lw.idx_q_norm, "indexer.q_norm.weight"); !r) return r.error();
                if (auto r = load_t(lw.idx_k_norm, "indexer.k_norm.weight"); !r) return r.error();
                if (lw.idx_q.cols != cfg_.n_embd || lw.idx_q.rows != uint64_t(cfg_.idx_n_head) * cfg_.idx_head_dim ||
                    lw.idx_k.cols != cfg_.n_embd || lw.idx_k.rows != cfg_.idx_head_dim ||
                    lw.idx_q_norm.cols != cfg_.idx_head_dim || lw.idx_k_norm.cols != cfg_.idx_head_dim ||
                    lw.idx_q_norm.type != GGMLType::F32 || lw.idx_k_norm.type != GGMLType::F32)
                    return fail("qwen4exp: unexpected QSA indexer shapes in blk." + std::to_string(il));
            }
        }

        if (is_mtp) {
            if (auto r = load_t(lw.nextn_enorm, "nextn.enorm.weight"); !r) return r.error();
            if (auto r = load_t(lw.nextn_hnorm, "nextn.hnorm.weight"); !r) return r.error();
            if (auto r = load_t(lw.nextn_eh_proj, "nextn.eh_proj.weight"); !r) return r.error();
            if (auto r = load_t(lw.nextn_shared_head_norm, "nextn.shared_head_norm.weight", false); !r) return r.error();
            if (auto r = load_t(lw.nextn_shared_head, "nextn.shared_head.weight", false); !r) return r.error();
            if (cfg_.hc) {
                if (auto r = load_t(lw.nextn_hc_head_norm, "nextn.hc_head_norm.weight"); !r) return r.error();
                if (auto r = load_t(lw.nextn_hc_head_down, "nextn.hc_head_down.weight"); !r) return r.error();
                if (auto r = load_t(lw.nextn_hc_head_up, "nextn.hc_head_up.weight"); !r) return r.error();
                const uint64_t hcE = uint64_t(cfg_.hc) * cfg_.n_embd;
                if (lw.nextn_hnorm.cols != hcE || lw.nextn_eh_proj.cols != 2ull * cfg_.n_embd ||
                    lw.nextn_eh_proj.rows != cfg_.n_embd || lw.nextn_hc_head_down.cols != hcE ||
                    lw.nextn_hc_head_down.rows != cfg_.hc_low_rank || lw.nextn_hc_head_up.rows != hcE)
                    return fail("qwen4exp: unexpected MTP shapes");
            }
        }

        if (pinned_layer_dst[il].second != 0) {
            layer_groups_[il].residency = LayerResidency::PinnedHot;
            rebind_layer_pointers(il, hot_base + pinned_layer_dst[il].first, layer_groups_[il].file_off);
        } else if (use_hybrid_map) {
            layer_groups_[il].residency = LayerResidency::MappedFile;
            rebind_layer_pointers(il, map_base_ + layer_groups_[il].file_off, layer_groups_[il].file_off);
        } else {
            layer_groups_[il].residency = LayerResidency::StreamedIoRing;
        }
    }

    // K-quant weights consume Q8_K activations (built alongside Q8_0 in prepare_act_kq).
    uses_kq_ = false;
    {
        auto chk = [&](const Qwen35TensorRef& r) { if (r.bytes > 0 && (is_kquant(r.type) || r.type == GGMLType::IQ4_XS)) uses_kq_ = true; };
        chk(output_w_);
        for (const auto& lw : layers_) {
            for (const Qwen35TensorRef* r : {&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down, &lw.attn_qkv, &lw.attn_gate,
                                             &lw.ssm_alpha, &lw.ssm_beta, &lw.ssm_out, &lw.attn_q, &lw.attn_k,
                                             &lw.attn_v, &lw.attn_output, &lw.nextn_eh_proj, &lw.nextn_shared_head,
                                             &lw.ffn_gate_exps, &lw.ffn_up_exps, &lw.ffn_down_exps,
                                             &lw.ffn_gate_shexp, &lw.ffn_up_shexp, &lw.ffn_down_shexp}) {
                chk(*r);
            }
        }
    }
    // Q8_0 activations are only needed if some matmul that reads the shared batch is not a K-quant
    // (ssm_alpha/beta read their own batch unless fused with an identically typed attn_qkv).
    mtp_prenorm_ = false;
    if (!cfg.mtp_head.empty()) {
        if (!cfg_.has_mtp || !load_stats_.mtp_loaded) {
            return fail("--mtp-head needs a model with an MTP (NextN) layer loaded (do not pass --no-mtp)");
        }
        if (auto r = load_mtp_head(cfg.mtp_head); !r) return r.error();
        mtp_prenorm_ = cfg.mtp_head_prenorm;
    }
    mtp_seed_h_.assign(mtp_hd(), 0.0f);
    dflash_.reset();
    if (!cfg.dflash.empty()) {
        if (auto r = load_dflash(cfg.dflash, cfg.dflash_block); !r) return r.error();
    }
    {
        bool need_q80 = false, any_bf16 = false;
        auto q80 = [&](const Qwen35TensorRef& r) {
            if (r.bytes > 0 && r.type != GGMLType::F32 && r.type != GGMLType::BF16 && r.type != GGMLType::IQ4_XS && !is_kquant(r.type)) need_q80 = true;
            if (r.bytes > 0 && r.type == GGMLType::BF16) any_bf16 = true;
        };
        q80(output_w_);
        for (const auto& lw : layers_) {
            for (const Qwen35TensorRef* r : {&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down, &lw.attn_qkv, &lw.attn_gate,
                                             &lw.ssm_out, &lw.attn_q, &lw.attn_k, &lw.attn_v, &lw.attn_output,
                                             &lw.nextn_eh_proj, &lw.nextn_shared_head,
                                             &lw.ffn_gate_exps, &lw.ffn_up_exps, &lw.ffn_down_exps,
                                             &lw.ffn_gate_shexp, &lw.ffn_up_shexp, &lw.ffn_down_shexp}) {
                q80(*r);
            }
        }
        act_mode_ = !uses_kq_ ? ((any_bf16 && !need_q80) ? 3 : 0) : (need_q80 ? 1 : 2);
    }
    if (uses_kq_ && cfg_.has_hadamard) {
        return fail("K-quant weights combined with Prism Hadamard rotation are not supported");
    }

    // Allocate single-token decode scratch
    hidden_.resize(cfg_.n_embd);
    residual_.resize(cfg_.n_embd);
    norm_buf_.resize(cfg_.n_embd);
    q_full_buf_.resize(static_cast<size_t>(cfg_.n_head) * cfg_.head_dim * 2);
    q_buf_.resize(static_cast<size_t>(cfg_.n_head) * cfg_.head_dim);
    k_buf_.resize(static_cast<size_t>(cfg_.n_head_kv) * cfg_.head_dim);
    v_buf_.resize(static_cast<size_t>(cfg_.n_head_kv) * cfg_.head_dim);
    gate_buf_.resize(static_cast<size_t>(cfg_.n_head) * cfg_.head_dim);
    attn_out_buf_.resize(static_cast<size_t>(cfg_.n_head) * cfg_.head_dim);
    ffn_buf_.resize(cfg_.n_ff);
    logits_buf_.resize(cfg_.vocab_size);
    last_h_.resize(cfg_.n_embd);
    mtp_h_.resize(mtp_hd());
    mtp_e_.resize(cfg_.n_embd);
    mtp_concat_.resize(static_cast<size_t>(cfg_.n_embd) * 2);

    gdn_qkv_mixed_.resize(cfg_.ssm_conv_channels);
    gdn_z_.resize(cfg_.ssm_d_inner);
    gdn_alpha_.resize(cfg_.ssm_dt_rank);
    gdn_beta_.resize(cfg_.ssm_dt_rank);
    gdn_gate_.resize(cfg_.ssm_dt_rank);
    gdn_conv_out_.resize(cfg_.ssm_conv_channels);
    gdn_out_.resize(cfg_.ssm_d_inner);

    if (moe_map_all) {
        if (auto mr = init_moe_runtime(cfg, total_hot_weights + cpu_kv_bytes + state_bytes); !mr) return mr.error();
    }

    if (use_gpu_prefix && gpu_ && gpu_->using_cuda() && cuda_q35_dec_try) {
        const uint32_t rdim = cfg_.rotary_dim > 0 ? cfg_.rotary_dim : cfg_.head_dim;
        dec_rope_inv_.resize(rdim / 2);
        for (uint32_t i = 0; i < rdim / 2; ++i) {
            dec_rope_inv_[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_freq_base), -2.0 * double(i) / double(rdim)));
        }
        q35_plan.rope_inv_freq = dec_rope_inv_.data();
        q35_plan.output_norm = reinterpret_cast<const float*>(output_norm_.ptr);
        q35_plan.lm_head = output_w_.ptr;
        q35_plan.lm_head_type = output_w_.type;
        for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
            const auto& L = layers_[l];
            auto& ql = q35_plan.layers[l];
            ql.attn_norm = reinterpret_cast<const float*>(L.attn_norm.ptr);
            ql.ffn_norm = reinterpret_cast<const float*>(L.post_attention_norm.ptr);
            if (!cfg_.moe) {
                ql.gate = L.ffn_gate.ptr; ql.up = L.ffn_up.ptr; ql.down = L.ffn_down.ptr;
            } else if (ql.has_shexp) {
                ql.gate = L.ffn_gate_shexp.ptr; ql.up = L.ffn_up_shexp.ptr; ql.down = L.ffn_down_shexp.ptr;
                ql.shexp_gate_inp = L.ffn_gate_inp_shexp.ptr;
                ql.shexp_gate_inp_type = L.ffn_gate_inp_shexp.type;
            }
            if (ql.is_recr) {
                ql.attn_qkv = L.attn_qkv.ptr; ql.attn_gate = L.attn_gate.ptr;
                ql.ssm_alpha = L.ssm_alpha.ptr; ql.ssm_beta = L.ssm_beta.ptr; ql.ssm_out = L.ssm_out.ptr;
                ql.ssm_a = reinterpret_cast<const float*>(L.ssm_a.ptr);
                ql.ssm_dt_bias = reinterpret_cast<const float*>(L.ssm_dt_bias.ptr);
                ql.ssm_conv1d = reinterpret_cast<const float*>(L.ssm_conv1d.ptr);
                ql.ssm_norm = reinterpret_cast<const float*>(L.ssm_norm.ptr);
            } else {
                ql.q_norm = reinterpret_cast<const float*>(L.attn_q_norm.ptr);
                ql.k_norm = reinterpret_cast<const float*>(L.attn_k_norm.ptr);
                ql.q = L.attn_q.ptr; ql.k = L.attn_k.ptr; ql.v = L.attn_v.ptr; ql.o = L.attn_output.ptr;
            }
        }
        auto dec = std::make_unique<cuda::CudaQwen35Decoder>();
        if (auto dr = dec->init(*gpu_->cuda(), q35_plan); dr) {
            cuda_q35_dec_ = std::move(dec);
            gpu_prefix_layers_ = cuda_q35_dec_->gpu_layers();
            load_stats_.gpu_info += std::string(cfg_.moe ? " | cuda moe trunk: " : " | cuda q35 decode: ") +
                (gpu_prefix_layers_ == cfg_.n_layer
                    ? std::string("whole model in VRAM")
                    : ("prefix " + std::to_string(gpu_prefix_layers_) + "/" + std::to_string(cfg_.n_layer) + " layers + head in VRAM")) +
                " (" + std::to_string(cuda_q35_dec_->allocated_bytes() >> 20) + " MiB)";
            if (cuda_q35_dec_->moe_vram_slots() > 0) {
                load_stats_.gpu_info += " + " + std::to_string(cuda_q35_dec_->moe_vram_slots()) +
                    " moe slots (" + std::to_string(cuda_q35_dec_->moe_vram_bytes() >> 20) + " MiB)";
            }
        } else {
            return fail("cuda q35 decoder init failed after planning: " + dr.error().message);
        }
    } else if (use_gpu_prefix && gpu_ && gpu_->using_cuda()) {
        const uint32_t hdim = cfg_.head_dim;
        dec_rope_inv_.resize(hdim / 2);
        for (uint32_t i = 0; i < hdim / 2; ++i) {
            dec_rope_inv_[i] = std::pow(cfg_.rope_freq_base, -2.0f * float(i) / float(hdim));
        }
        dec_plan.rope_inv_freq = dec_rope_inv_.data();
        dec_plan.output_norm = reinterpret_cast<const float*>(output_norm_.ptr);
        dec_plan.lm_head = output_w_.ptr;
        dec_plan.lm_head_type = output_w_.type;
        for (uint32_t l = 0; l < cfg_.n_layer; ++l) {
            const auto& L = layers_[l];
            auto& dl = dec_plan.layers[l];
            dl.attn_norm = reinterpret_cast<const float*>(L.attn_norm.ptr);
            dl.q_norm = reinterpret_cast<const float*>(L.attn_q_norm.ptr);
            dl.k_norm = reinterpret_cast<const float*>(L.attn_k_norm.ptr);
            dl.ffn_norm = reinterpret_cast<const float*>(L.post_attention_norm.ptr);
            dl.q = L.attn_q.ptr; dl.k = L.attn_k.ptr; dl.v = L.attn_v.ptr; dl.o = L.attn_output.ptr;
            dl.gate = L.ffn_gate.ptr; dl.up = L.ffn_up.ptr; dl.down = L.ffn_down.ptr;
        }
        auto dec = std::make_unique<cuda::CudaDenseDecoder>();
        if (auto dr = dec->init(*gpu_->cuda(), dec_plan); dr) {
            cuda_dec_ = std::move(dec);
            gpu_prefix_layers_ = cuda_dec_->gpu_layers();
            load_stats_.gpu_info += " | cuda decode: " +
                (gpu_prefix_layers_ == cfg_.n_layer
                    ? std::string("whole model in VRAM")
                    : ("prefix " + std::to_string(gpu_prefix_layers_) + "/" + std::to_string(cfg_.n_layer) + " layers + head in VRAM")) +
                " (" + std::to_string(cuda_dec_->allocated_bytes() >> 20) + " MiB)";
        } else {
            return fail("cuda dense decoder init failed after planning: " + dr.error().message);
        }
    } else if (cfg.gpu_mode == vk::GpuMode::Vk || cfg.gpu_mode == vk::GpuMode::Cuda) {
        gpu_init_attempted_ = true;
        if (!gpu_) (void)vk::init_gpu_backend(gpu_, cfg.gpu_mode, jit_, pool_, &load_stats_.gpu_info);
        if (gpu_ && gpu_->using_cuda()) gpu_->cuda()->enable_model_kquant(cuda_kq_placement);
        if (cuda_kq_placement && gpu_ && gpu_->using_cuda()) {
            uint64_t cache_mb = 3072;
            if (const char* value = std::getenv("RI_CUDA_KQ_CACHE_MB")) {
                char* end = nullptr;
                const unsigned long requested = std::strtoul(value, &end, 10);
                if (*value && end && !*end && requested >= 128 && requested <= 4096) cache_mb = requested;
            }
            gpu_->cuda()->limit_weight_cache(cache_mb << 20);
            auto cached = gpu_->cuda()->cache_resident_weight(output_w_.ptr, output_w_.bytes);
            if (!cached) return cached.error();
            load_stats_.gpu_info += " | K-quant resident admission; CPU fallback";
        }
    } else if (cfg.gpu_mode == vk::GpuMode::Off) {
        gpu_init_attempted_ = true;
        load_stats_.gpu_info = "off";
    } else if (!gpu_init_attempted_) {
        gpu_init_attempted_ = false;
        load_stats_.gpu_info = "auto (deferred until pp>=32)";
    }

    if (loop_) {
        // Looped adapter: every adapted projection must match the model's tensor shapes (tensors are resolved now).
        for (uint32_t il = loop_->config().core_start; loop_ && il < loop_->config().core_end + loop_->config().coda_lora_layers && il < cfg_.n_layer; ++il) {
            const bool core = loop_->is_core(il);
            if (!core && !loop_->is_coda_lora(il)) continue;
            const LoopLayerAdapter& ad = core ? loop_->core_layer(il) : loop_->coda_layer(il);
            const auto& L = layers_[il];
            auto chk = [&](LoopLoraTarget t, const Qwen35TensorRef& w) -> bool {
                const LoopLora& l = ad.lora[size_t(t)];
                return !l.present() || (l.in == w.cols && l.out == w.rows);
            };
            using T = LoopLoraTarget;
            const bool ok = L.is_recr
                ? (chk(T::Qkv, L.attn_qkv) && chk(T::Alpha, L.ssm_alpha) && chk(T::Beta, L.ssm_beta) && chk(T::SsmOut, L.ssm_out))
                : (chk(T::Q, L.attn_q) && chk(T::K, L.attn_k) && chk(T::V, L.attn_v) && chk(T::O, L.attn_output));
            if (!ok || !chk(T::Up, L.ffn_up) || !chk(T::Down, L.ffn_down)) {
                return fail("loop adapter: LoRA shapes do not match blk." + std::to_string(il) + " of this model");
            }
        }
    }
    for (uint32_t il = 0; il < lora_.layers.size(); ++il) {
        // User LoRAs: every adapted projection must match the model's tensor shapes.
        const LoraLayer& ul = lora_.layers[il];
        if (!ul.any()) continue;
        const auto& L = layers_[il];
        using T = LoopLoraTarget;
        auto chk = [&](T t, const Qwen35TensorRef& w) {
            const LoraWeights& l = ul.w[size_t(t)];
            return !l.present() || (w.bytes > 0 && l.in == w.cols && l.out == w.rows);
        };
        if (L.is_moe && (ul.w[size_t(T::Gate)].present() || ul.w[size_t(T::Up)].present() || ul.w[size_t(T::Down)].present()))
            return fail("LoRA: blk." + std::to_string(il) + " is a mixture-of-experts layer; only its attention can be adapted");
        const bool ok = chk(T::Qkv, L.attn_qkv) && chk(T::Z, L.attn_gate) && chk(T::Alpha, L.ssm_alpha) && chk(T::Beta, L.ssm_beta) &&
                        chk(T::SsmOut, L.ssm_out) && chk(T::Q, L.attn_q) && chk(T::K, L.attn_k) && chk(T::V, L.attn_v) &&
                        chk(T::O, L.attn_output) && (L.is_moe || (chk(T::Gate, L.ffn_gate) && chk(T::Up, L.ffn_up) && chk(T::Down, L.ffn_down)));
        if (!ok) return fail("LoRA shapes do not match blk." + std::to_string(il) + " of this model (is it for another model?)");
    }
    if (cfg_.hc > 0) {
        // The final stream mix is small: keep private copies (the head group may be mapped or partly pinned).
        auto read_packed = [&](uint64_t off, void* dst, size_t bytes) -> bool {
            uint8_t* d = static_cast<uint8_t*>(dst);
            for (size_t done = 0; done < bytes;) {
                const DWORD chunk = static_cast<DWORD>((std::min)(bytes - done, size_t(64) << 20));
                LARGE_INTEGER li{};
                li.QuadPart = static_cast<LONGLONG>(off + done);
                DWORD got = 0;
                if (!SetFilePointerEx(static_cast<HANDLE>(file_h_), li, nullptr, FILE_BEGIN) ||
                    !ReadFile(static_cast<HANDLE>(file_h_), d + done, chunk, &got, nullptr) || got != chunk) return false;
                done += chunk;
            }
            return true;
        };
        hc_store_.clear();
        for (Qwen35TensorRef* r : {&output_hc_norm_, &output_hc_down_, &output_hc_up_}) {
            hc_store_.emplace_back(static_cast<size_t>(r->bytes));
            if (!read_packed(r->packed_off, hc_store_.back().data(), hc_store_.back().size()))
                return fail("Failed reading the Qwen4 output mixer");
            r->ptr = hc_store_.back().data();
        }
        // Unpacked K-quant down/inject mixers (the Q5_K MTP block: 260 rows): Q8_0 RowPanel8 private copies.
        for (auto& lw : layers_)
            for (Qwen35TensorRef* r : {&lw.hc_attn_down_inject, &lw.hc_ffn_down_inject}) {
                if (r->bytes == 0 || !is_kquant(r->type) || r->pack_type != P_IDENTITY) continue;
                const size_t cols = static_cast<size_t>(r->cols), rows = static_cast<size_t>(r->rows);
                std::vector<uint8_t> raw(static_cast<size_t>(r->bytes));
                if (!read_packed(r->packed_off, raw.data(), raw.size())) return fail("Failed reading an hc mixer");
                const size_t src_rb = raw.size() / rows, q8_rb = cols / 32 * sizeof(BlockQ8_0);
                std::vector<float> f(cols);
                std::vector<uint8_t> q8(rows * q8_rb);
                for (size_t i = 0; i < rows; ++i) {
                    dequantize_row_kq_ref(raw.data() + i * src_rb, f.data(), cols, r->type);
                    quantize_row_q8_0_ref(f.data(), reinterpret_cast<BlockQ8_0*>(q8.data() + i * q8_rb), cols);
                }
                hc_store_.emplace_back(rowpanel8_packed_bytes(GGMLType::Q8_0, cols, rows));
                pack_rowpanel8(q8.data(), hc_store_.back().data(), cols, rows, GGMLType::Q8_0);
                r->type = GGMLType::Q8_0;
                r->pack_type = P_ROWPANEL8;
                r->bytes = hc_store_.back().size();
                r->ptr = hc_store_.back().data();
                r->owned = true;
            }
        if (cfg_.ple_layer >= 0) {
            const Qwen35TensorRef& cw = layers_[cfg_.ple_layer].ple_conv1d;
            std::vector<uint8_t> raw(static_cast<size_t>(cw.bytes)), un(static_cast<size_t>(cw.cols * cw.rows * 2));
            if (!read_packed(cw.packed_off, raw.data(), raw.size())) return fail("Failed reading ple_conv1d");
            if (cw.pack_type == P_IDENTITY) un = raw;
            else unpack_rowpanel8(raw.data(), un.data(), cw.cols, cw.rows, cw.type);
            ple_conv_w_.resize(static_cast<size_t>(cw.cols * cw.rows));
            const uint16_t* hp = reinterpret_cast<const uint16_t*>(un.data());
            const size_t KC = static_cast<size_t>(cw.cols), NC = static_cast<size_t>(cw.rows);
            for (size_t c = 0; c < NC; ++c) // stored [channel][k]; kept as [k][channel]
                for (size_t k = 0; k < KC; ++k)
                    ple_conv_w_[k * NC + c] = cw.type == GGMLType::F16 ? fp16_to_fp32(hp[c * KC + k]) : bf16_to_f32(hp[c * KC + k]);
            if (cw.type != GGMLType::F16 && cw.type != GGMLType::BF16) return fail("ple_conv1d must be F16 or BF16");
            if (!map_base_) {
                // Rows of the n-gram table are read on demand; map the file read-only (never committed to RAM).
                HANDLE mh = CreateFileMappingW(static_cast<HANDLE>(file_h_), nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (!mh) return fail("CreateFileMappingW failed for the PLE table");
                map_h_ = mh;
                void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
                if (!view) return fail("MapViewOfFile failed for the PLE table");
                map_base_ = static_cast<const uint8_t*>(view);
                map_size_ = packed_meta_.footer.file_bytes;
            }
            ple_table_.ptr = map_base_ + ple_table_.packed_off;
        }
    }
    loaded_ = true;
    load_stats_.load_ms = qpc_now_ms(qpf) - t_load0;
    return {};
}

void Qwen35Model::rebind_layer_pointers(uint32_t il, const uint8_t* group_base, uint64_t group_off) {
    auto& lw = layers_[il];
    auto bind = [&](Qwen35TensorRef& r) {
        if (r.bytes > 0 && !r.owned) r.ptr = group_base + (r.packed_off - group_off);
    };
    bind(lw.attn_norm); bind(lw.post_attention_norm);
    bind(lw.ffn_gate);  bind(lw.ffn_up); bind(lw.ffn_down);
    bind(lw.ffn_gate_inp); bind(lw.ffn_gate_exps); bind(lw.ffn_up_exps); bind(lw.ffn_down_exps);
    bind(lw.ffn_gate_inp_shexp); bind(lw.ffn_gate_shexp); bind(lw.ffn_up_shexp); bind(lw.ffn_down_shexp);
    if (lw.is_recr) {
        bind(lw.attn_qkv); bind(lw.attn_gate); bind(lw.ssm_a); bind(lw.ssm_dt_bias);
        bind(lw.ssm_alpha); bind(lw.ssm_beta); bind(lw.ssm_conv1d);
        bind(lw.ssm_norm); bind(lw.ssm_out);
    } else {
        bind(lw.attn_q); bind(lw.attn_k); bind(lw.attn_v);
        bind(lw.attn_output); bind(lw.attn_q_norm); bind(lw.attn_k_norm);
    }
    if (lw.is_mtp) {
        bind(lw.nextn_enorm); bind(lw.nextn_hnorm); bind(lw.nextn_eh_proj);
        bind(lw.nextn_hc_head_norm); bind(lw.nextn_hc_head_down); bind(lw.nextn_hc_head_up);
        bind(lw.nextn_shared_head_norm); bind(lw.nextn_shared_head);
    }
    bind(lw.hc_attn_norm); bind(lw.hc_attn_down_inject); bind(lw.hc_attn_up);
    bind(lw.hc_ffn_norm); bind(lw.hc_ffn_down_inject); bind(lw.hc_ffn_up);
    bind(lw.ple_key); bind(lw.ple_value); bind(lw.ple_conv1d);
    bind(lw.ple_norm_key); bind(lw.ple_norm_query); bind(lw.ple_norm_conv);
    bind(lw.idx_q); bind(lw.idx_k); bind(lw.idx_q_norm); bind(lw.idx_k_norm);
}

void Qwen35Model::prefetch_mapped_layer(uint32_t il) const {
    if (il < layer_groups_.size() && layer_groups_[il].residency == LayerResidency::MappedFile && map_base_) {
        if (il < mapped_prefetched_.size() && mapped_prefetched_[il]) return;
        if (il < mapped_prefetched_.size()) mapped_prefetched_[il] = 1;
        prefetch_va_range(map_base_ + layer_groups_[il].file_off, static_cast<size_t>(layer_groups_[il].aligned_bytes));
    }
}

Result<void> Qwen35Model::ensure_stream_layer_loaded(uint32_t il, int slab_idx, const uint8_t*& out_base) {
    const auto& g = layer_groups_[il];
    if (g.residency == LayerResidency::PinnedHot) {
        out_base = layers_[il].attn_norm.ptr - (layers_[il].attn_norm.packed_off - g.file_off);
        return {};
    }
    if (g.residency == LayerResidency::MappedFile) {
        out_base = map_base_ + g.file_off;
        rebind_layer_pointers(il, out_base, g.file_off);
        return {};
    }
    uint8_t* dst = static_cast<uint8_t*>(stream_slab_[slab_idx & 1].base);
    std::vector<IoReadRequest> reqs;
    constexpr uint64_t kChunk = 4ull * 1024 * 1024;
    for (uint64_t d = 0; d < g.aligned_bytes; d += kChunk) {
        const uint32_t sz = static_cast<uint32_t>((std::min)(static_cast<uint64_t>(g.aligned_bytes) - d, kChunk));
        reqs.push_back(IoReadRequest{dst + d, g.aligned_off + d, sz, IoPriority::P1_Stream, g.aligned_off + d});
    }
    if (auto r = io_.read_batch(io_fd_, reqs, 4); !r) return r.error();
    out_base = dst;
    rebind_layer_pointers(il, dst, g.file_off);
    return {};
}

void Qwen35Model::reset_state() {
    if (cuda_q35_dec_ && cuda_q35_dec_->ready()) (void)cuda_q35_dec_->reset_state();
    if (moe_cache_.has_spec_pending()) (void)moe_cache_.finish_spec(io_, UINT32_MAX, nullptr, timing_.moe_spec_hits);
    state_tokens_.clear();
    gpu_logits_dirty_ = false;
    gpu_argmax_valid_ = false;
    if (recr_s_curr_) std::memset(recr_s_curr_, 0, static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_ * sizeof(float));
    if (recr_conv_)   std::memset(recr_conv_, 0, static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_ * sizeof(float));
    mtp_kv_pos_ = 0;
    ckpt_pos_ = 0;
    spec_pos_ = 0;
}

Result<void> Qwen35Model::set_images(std::vector<ImageSpan> spans) {
    size_t end = 0;
    for (const ImageSpan& s : spans) {
        if (s.gw == 0 || s.gh == 0 || s.embd.size() != size_t(s.gw) * s.gh * cfg_.n_embd || s.pos < end)
            return fail("bad image span");
        end = s.pos + size_t(s.gw) * s.gh;
    }
    if (!spans.empty() && !supports_images()) return fail("this model has no multi-axis rotary positions for images");
    if (!spans.empty() && cuda_active()) return fail("images are not supported while a CUDA GPU holds the model (use --gpu off or vk)");
    if (!spans.empty() && image_pad_id_ < 0) {
        const std::vector<int32_t> pad = tokenizer_.encode("<|image_pad|>", true);
        if (pad.size() != 1) return fail("this model's vocabulary has no <|image_pad|> token");
        image_pad_id_ = pad[0];
    }
    images_ = std::move(spans);
    return {};
}

bool Qwen35Model::rope_position(size_t slot, uint32_t& t, uint32_t& h, uint32_t& w) const {
    return rope_position_in(images_, slot, t, h, w);
}

bool Qwen35Model::rope_position_in(const std::vector<ImageSpan>& images, size_t slot, uint32_t& t, uint32_t& h, uint32_t& w) {
    // Each image of gw x gh positions advances the rotary position by max(gw, gh) instead of gw * gh.
    size_t shift = 0;
    for (const ImageSpan& s : images) {
        const size_t n = size_t(s.gw) * s.gh;
        if (slot < s.pos) break;
        if (slot < s.pos + n) {
            const size_t base = s.pos - shift, i = slot - s.pos;
            t = static_cast<uint32_t>(base);
            h = static_cast<uint32_t>(base + i / s.gw);
            w = static_cast<uint32_t>(base + i % s.gw);
            return true;
        }
        shift += n - (std::max)(s.gw, s.gh);
    }
    t = h = w = static_cast<uint32_t>(slot - shift);
    return false;
}

bool Qwen35Model::cuda_active() const {
    return (cuda_dec_ && cuda_dec_->ready()) || (cuda_q35_dec_ && cuda_q35_dec_->ready());
}

bool Qwen35Model::recr_on_cpu() const {
    return n_recr_layers_ > 0 && recr_s_curr_ && recr_conv_ && !(cuda_dec_ && cuda_dec_->ready()) &&
           !(cuda_q35_dec_ && cuda_q35_dec_->ready());
}

namespace {

constexpr char kStateMagic[8] = {'R', 'I', 'S', 'T', 'A', 'T', 'E', '1'}; // BF16 cache; '8' / '4' = q8_0 / q4_0
inline char state_magic_tail(KvCacheType t) { return t == KvCacheType::Q8_0 ? '8' : t == KvCacheType::Q4_0 ? '4' : '1'; }

// What a state file must match: the shape of every cached tensor and the model file's size.
struct StateHeader {
    char     magic[8];
    uint64_t model_bytes;
    uint32_t vocab, n_embd, n_head_kv, head_dim, n_kv_layers, n_recr_layers;
    uint64_t recr_s_elems, recr_conv_elems;
    uint64_t n_tokens;
    uint64_t ckpt_pos; // DeltaNet checkpoint position, 0 = none
};

} // namespace

std::vector<int32_t> Qwen35Model::cache_view(const std::vector<int32_t>& prompt) const {
    return cache_view_of(images_, prompt);
}

std::vector<int32_t> Qwen35Model::cache_view_of(const std::vector<ImageSpan>& images, const std::vector<int32_t>& prompt) {
    std::vector<int32_t> out = prompt;
    for (const ImageSpan& s : images) {
        const size_t n = size_t(s.gw) * s.gh;
        for (size_t i = 0; i < n && s.pos + i < out.size(); ++i)
            out[s.pos + i] = -1 - static_cast<int32_t>((s.hash + i * 0x9E3779B97F4A7C15ull) % 0x3fffffffull);
    }
    return out;
}

Result<std::string> Qwen35Model::serialize_state(bool allow_images) const {
    if (!loaded_) return fail("model not loaded");
    if (cuda_active()) return fail("saving the conversation is not available while the GPU holds it (use --gpu off or vk)");
    if (!state_tokens_valid_ || state_tokens_.empty()) return fail("there is no conversation to save yet");
    for (int32_t t : state_tokens_)
        if (t < 0 && !allow_images) return fail("conversations with images cannot be saved yet");
    StateHeader h{};
    std::memcpy(h.magic, kStateMagic, sizeof(kStateMagic));
    h.magic[7] = state_magic_tail(kv_type_);
    std::error_code ec;
    h.model_bytes = static_cast<uint64_t>(std::filesystem::file_size(packed_path_, ec));
    h.vocab = cfg_.vocab_size;
    h.n_embd = cfg_.n_embd;
    h.n_head_kv = cfg_.n_head_kv;
    h.head_dim = cfg_.head_dim;
    h.n_kv_layers = n_kv_layers_;
    h.n_recr_layers = n_recr_layers_;
    h.recr_s_elems = recr_s_layer_elems_;
    h.recr_conv_elems = recr_conv_layer_elems_;
    h.n_tokens = state_tokens_.size();
    h.ckpt_pos = (ckpt_pos_ > 0 && ckpt_pos_ <= state_tokens_.size()) ? ckpt_pos_ : 0;
    const size_t max_ctx = run_cfg_.max_context;
    const size_t n = state_tokens_.size();
    const size_t recr_s = static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_;
    const size_t recr_c = static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_;
    std::string out;
    out.reserve(sizeof(h) + n * sizeof(int32_t) + n_kv_layers_ * (k_heads_store_ + cfg_.n_head_kv) * n * kv_row_bytes_ +
                (h.ckpt_pos ? 2 : 1) * (recr_s + recr_c) * sizeof(float));
    auto put = [&](const void* p, size_t bytes) { out.append(static_cast<const char*>(p), bytes); };
    put(&h, sizeof(h));
    put(state_tokens_.data(), n * sizeof(int32_t));
    // KV: [layer][kv_head][pos][head_dim]; only the positions in use.
    for (int kv = 0; kv < 2; ++kv) {
        const uint8_t* cache = kv == 0 ? k_cache_ : v_cache_;
        if (!cache) continue;
        const size_t heads = kv == 0 ? k_heads_store_ : cfg_.n_head_kv, lb = kv == 0 ? k_layer_bytes_ : kv_layer_bytes_;
        for (size_t l = 0; l < n_kv_layers_; ++l)
            for (size_t kh = 0; kh < heads; ++kh)
                put(cache + l * lb + kh * max_ctx * kv_row_bytes_, n * kv_row_bytes_);
    }
    if (recr_s_curr_) put(recr_s_curr_, recr_s * sizeof(float));
    if (recr_conv_) put(recr_conv_, recr_c * sizeof(float));
    if (h.ckpt_pos) {
        put(ckpt_s_.data(), ckpt_s_.size() * sizeof(float));
        put(ckpt_conv_.data(), ckpt_conv_.size() * sizeof(float));
    }
    return out;
}

Result<size_t> Qwen35Model::deserialize_state(std::string_view blob, bool allow_images) {
    if (!loaded_) return fail("model not loaded");
    if (cuda_active()) return fail("restoring a conversation is not available while the GPU holds it (use --gpu off or vk)");
    size_t off = 0;
    auto get = [&](void* p, size_t bytes) {
        if (blob.size() - off < bytes) return false;
        std::memcpy(p, blob.data() + off, bytes);
        off += bytes;
        return true;
    };
    StateHeader h{};
    if (!get(&h, sizeof(h)) || std::memcmp(h.magic, kStateMagic, 7) != 0) return fail("not a ramyainfer state file");
    if (h.magic[7] != state_magic_tail(kv_type_))
        return fail(std::string("this state was saved with a different cache type (now: --cache-type ") +
                    kv_cache_type_name(kv_type_) + ")");
    std::error_code ec;
    const uint64_t model_bytes = static_cast<uint64_t>(std::filesystem::file_size(packed_path_, ec));
    if (h.model_bytes != model_bytes || h.vocab != cfg_.vocab_size || h.n_embd != cfg_.n_embd ||
        h.n_head_kv != cfg_.n_head_kv || h.head_dim != cfg_.head_dim || h.n_kv_layers != n_kv_layers_ ||
        h.n_recr_layers != n_recr_layers_ || h.recr_s_elems != recr_s_layer_elems_ || h.recr_conv_elems != recr_conv_layer_elems_)
        return fail("this state was saved with a different model");
    if (h.ckpt_pos > h.n_tokens || (h.ckpt_pos && n_recr_layers_ == 0)) return fail("corrupt state file (checkpoint)");
    if (h.n_tokens == 0 || h.n_tokens >= run_cfg_.max_context)
        return fail("the saved conversation (" + std::to_string(h.n_tokens) + " tokens) does not fit the context of " +
                    std::to_string(run_cfg_.max_context) + " tokens");
    reset_state();
    state_tokens_valid_ = false; // until everything is read
    std::vector<int32_t> toks(h.n_tokens);
    if (!get(toks.data(), toks.size() * sizeof(int32_t))) return fail("the state file is truncated");
    for (int32_t t : toks)
        if ((t < 0 && !allow_images) || (t >= 0 && static_cast<uint32_t>(t) >= cfg_.vocab_size))
            return fail("corrupt state file (token id)");
    const size_t max_ctx = run_cfg_.max_context;
    const size_t n = toks.size();
    bool ok = true;
    for (int kv = 0; kv < 2; ++kv) {
        uint8_t* cache = kv == 0 ? k_cache_ : v_cache_;
        if (!cache) continue;
        const size_t heads = kv == 0 ? k_heads_store_ : cfg_.n_head_kv, lb = kv == 0 ? k_layer_bytes_ : kv_layer_bytes_;
        for (size_t l = 0; l < n_kv_layers_; ++l)
            for (size_t kh = 0; kh < heads; ++kh)
                ok = ok && get(cache + l * lb + kh * max_ctx * kv_row_bytes_, n * kv_row_bytes_);
    }
    if (recr_s_curr_) ok = ok && get(recr_s_curr_, static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_ * sizeof(float));
    if (recr_conv_) ok = ok && get(recr_conv_, static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_ * sizeof(float));
    if (ok && h.ckpt_pos) {
        ckpt_s_.resize(static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_);
        ckpt_conv_.resize(static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_);
        ok = get(ckpt_s_.data(), ckpt_s_.size() * sizeof(float)) && get(ckpt_conv_.data(), ckpt_conv_.size() * sizeof(float));
    }
    if (!ok) {
        reset_state();
        return fail("the state file is truncated");
    }
    state_tokens_ = std::move(toks);
    state_tokens_valid_ = true;
    ckpt_pos_ = static_cast<size_t>(h.ckpt_pos);
    return state_tokens_.size();
}

Result<size_t> Qwen35Model::save_state(const std::wstring& path) const {
    auto blob = serialize_state();
    if (!blob) return blob.error();
    const std::filesystem::path tmp = std::filesystem::path(path).concat(L".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return fail("cannot write " + tmp.string());
        f.write(blob->data(), static_cast<std::streamsize>(blob->size()));
        if (!f.flush()) return fail("write failed: " + tmp.string());
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec); // complete files only
    if (ec) return fail("cannot rename " + tmp.string() + ": " + ec.message());
    return state_tokens_.size();
}

Result<size_t> Qwen35Model::load_state(const std::wstring& path) {
    if (!loaded_) return fail("model not loaded");
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) return fail("cannot open " + std::filesystem::path(path).string());
    std::string blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return deserialize_state(blob);
}

// ---- Persistent prompt cache -------------------------------------------------------------------------------
// File: "RIPCACH1" | StateHeader | n_snap (u64) | snap positions (u64 each, ascending, < n) | tokens (i32 x n) |
// K rows then V rows ([layer][head][n rows], as serialize_state) | final DeltaNet state (S, conv) |
// one (S, conv) per snapshot. A prompt resumes from the longest saved prefix: any prefix for attention-only
// models; for hybrids the whole saved sequence or a snapshot position (the DeltaNet state cannot be cut).
namespace {
constexpr char kPcMagic[8] = {'R', 'I', 'P', 'C', 'A', 'C', 'H', '1'};

uint64_t pc_hash(const int32_t* t, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = static_cast<uint32_t>(t[i]);
        for (int b = 0; b < 4; ++b) { h ^= (v >> (8 * b)) & 0xFF; h *= 1099511628211ull; }
    }
    return h;
}
} // namespace

bool Qwen35Model::pc_usable(const std::vector<int32_t>& prompt) const {
    if (run_cfg_.prompt_cache_dir.empty() || !loaded_ || cuda_active() || loop_ || !run_cfg_.loras.empty()) return false;
    if (n_recr_layers_ > 0 && !recr_on_cpu()) return false;
    if (prompt.size() < 2) return false;
    for (int32_t t : prompt) if (t < 0) return false; // image positions
    return true;
}

size_t Qwen35Model::pc_try_load(const std::vector<int32_t>& prompt, size_t mem_reuse) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(run_cfg_.prompt_cache_dir);
    if (!fs::is_directory(dir, ec)) return 0;
    const uint64_t model_bytes = static_cast<uint64_t>(fs::file_size(packed_path_, ec));
    const bool hybrid = n_recr_layers_ > 0;
    const size_t recr_s = static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_;
    const size_t recr_c = static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_;
    struct Best { size_t p = 0, n = 0, snap = SIZE_MAX, ns = 0; fs::path path; std::vector<int32_t> toks; } best;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        if (e.path().extension() != L".ripc") continue;
        std::ifstream f(e.path(), std::ios::binary);
        char mg[8]{};
        StateHeader h{};
        uint64_t ns = 0;
        if (!f.read(mg, 8) || std::memcmp(mg, kPcMagic, 8) != 0) continue;
        if (!f.read(reinterpret_cast<char*>(&h), sizeof(h)) || std::memcmp(h.magic, kStateMagic, 7) != 0) continue;
        if (h.magic[7] != state_magic_tail(kv_type_) || h.model_bytes != model_bytes || h.vocab != cfg_.vocab_size ||
            h.n_embd != cfg_.n_embd || h.n_head_kv != cfg_.n_head_kv || h.head_dim != cfg_.head_dim ||
            h.n_kv_layers != n_kv_layers_ || h.n_recr_layers != n_recr_layers_ || h.recr_s_elems != recr_s_layer_elems_ ||
            h.recr_conv_elems != recr_conv_layer_elems_ || h.n_tokens == 0 || h.n_tokens >= run_cfg_.max_context)
            continue;
        if (!f.read(reinterpret_cast<char*>(&ns), 8) || ns > 4096) continue;
        std::vector<uint64_t> sp(ns);
        std::vector<int32_t> toks(h.n_tokens);
        if (ns && !f.read(reinterpret_cast<char*>(sp.data()), ns * 8)) continue;
        if (!f.read(reinterpret_cast<char*>(toks.data()), toks.size() * 4)) continue;
        const size_t n = toks.size(), lim = (std::min)(n, prompt.size() - 1);
        size_t common = 0;
        while (common < lim && toks[common] == prompt[common]) ++common;
        size_t p = 0, snap = SIZE_MAX;
        if (!hybrid) p = common;
        else if (common == n) p = n;
        else
            for (size_t i = 0; i < ns; ++i)
                if (sp[i] <= common && sp[i] > p && sp[i] < n) { p = static_cast<size_t>(sp[i]); snap = i; }
        if (p > best.p) { best.p = p; best.n = n; best.snap = snap; best.ns = ns; best.path = e.path(); best.toks = std::move(toks); }
    }
    if (best.p == 0 || best.p < mem_reuse + 16) return 0; // what is in memory already is as good

    std::ifstream f(best.path, std::ios::binary);
    if (!f) return 0;
    reset_state();
    state_tokens_valid_ = false;
    const size_t n = best.n, pk = best.p, row = kv_row_bytes_, max_ctx = run_cfg_.max_context;
    uint64_t off = 8 + sizeof(StateHeader) + 8 + best.ns * 8 + n * 4;
    bool ok = true;
    for (int kv = 0; kv < 2 && ok; ++kv) {
        uint8_t* cache = kv == 0 ? k_cache_ : v_cache_;
        if (!cache) continue;
        const size_t heads = kv == 0 ? k_heads_store_ : cfg_.n_head_kv, lb = kv == 0 ? k_layer_bytes_ : kv_layer_bytes_;
        for (size_t l = 0; l < n_kv_layers_ && ok; ++l)
            for (size_t kh = 0; kh < heads && ok; ++kh) {
                ok = static_cast<bool>(f.seekg(static_cast<std::streamoff>(off)) &&
                                       f.read(reinterpret_cast<char*>(cache + l * lb + kh * max_ctx * row),
                                              static_cast<std::streamsize>(pk * row)));
                off += n * row;
            }
    }
    if (ok && hybrid) {
        if (best.snap != SIZE_MAX) off += (1 + best.snap) * (recr_s + recr_c) * sizeof(float);
        ok = static_cast<bool>(f.seekg(static_cast<std::streamoff>(off)) &&
                               f.read(reinterpret_cast<char*>(recr_s_curr_), static_cast<std::streamsize>(recr_s * sizeof(float))) &&
                               f.read(reinterpret_cast<char*>(recr_conv_), static_cast<std::streamsize>(recr_c * sizeof(float))));
    }
    if (!ok) { reset_state(); return 0; }
    state_tokens_.assign(best.toks.begin(), best.toks.begin() + static_cast<ptrdiff_t>(pk));
    state_tokens_valid_ = true;
    f.close();
    fs::last_write_time(best.path, fs::file_time_type::clock::now(), ec); // recently used: evicted last
    pc_loaded_ = pk;
    return pk;
}

void Qwen35Model::pc_save(const std::vector<int32_t>& prompt) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir(run_cfg_.prompt_cache_dir);
    fs::create_directories(dir, ec);
    if (!state_tokens_valid_ || state_tokens_ != prompt) return;
    const size_t n = prompt.size();
    char name[40];
    std::snprintf(name, sizeof(name), "%016llx.ripc", static_cast<unsigned long long>(pc_hash(prompt.data(), n)));
    const fs::path path = dir / name;
    if (fs::exists(path, ec)) { fs::last_write_time(path, fs::file_time_type::clock::now(), ec); return; }
    const bool hybrid = n_recr_layers_ > 0;
    std::vector<const PcSnap*> snaps;
    if (hybrid)
        for (const PcSnap& sn : pc_snaps_)
            if (sn.pos > 0 && sn.pos < n && (snaps.empty() || sn.pos > snaps.back()->pos)) snaps.push_back(&sn);
    StateHeader h{};
    std::memcpy(h.magic, kStateMagic, sizeof(kStateMagic));
    h.magic[7] = state_magic_tail(kv_type_);
    h.model_bytes = static_cast<uint64_t>(fs::file_size(packed_path_, ec));
    h.vocab = cfg_.vocab_size;
    h.n_embd = cfg_.n_embd;
    h.n_head_kv = cfg_.n_head_kv;
    h.head_dim = cfg_.head_dim;
    h.n_kv_layers = n_kv_layers_;
    h.n_recr_layers = n_recr_layers_;
    h.recr_s_elems = recr_s_layer_elems_;
    h.recr_conv_elems = recr_conv_layer_elems_;
    h.n_tokens = n;
    const fs::path tmp = fs::path(path).concat(L".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        auto put = [&](const void* p, size_t bytes) { f.write(static_cast<const char*>(p), static_cast<std::streamsize>(bytes)); };
        put(kPcMagic, 8);
        put(&h, sizeof(h));
        const uint64_t ns = snaps.size();
        put(&ns, 8);
        for (const PcSnap* sn : snaps) { const uint64_t q = sn->pos; put(&q, 8); }
        put(prompt.data(), n * sizeof(int32_t));
        const size_t max_ctx = run_cfg_.max_context;
        for (int kv = 0; kv < 2; ++kv) {
            const uint8_t* cache = kv == 0 ? k_cache_ : v_cache_;
            if (!cache) continue;
            const size_t heads = kv == 0 ? k_heads_store_ : cfg_.n_head_kv, lb = kv == 0 ? k_layer_bytes_ : kv_layer_bytes_;
            for (size_t l = 0; l < n_kv_layers_; ++l)
                for (size_t kh = 0; kh < heads; ++kh) put(cache + l * lb + kh * max_ctx * kv_row_bytes_, n * kv_row_bytes_);
        }
        if (hybrid) {
            put(recr_s_curr_, static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_ * sizeof(float));
            put(recr_conv_, static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_ * sizeof(float));
            for (const PcSnap* sn : snaps) {
                put(sn->s.data(), sn->s.size() * sizeof(float));
                put(sn->conv.data(), sn->conv.size() * sizeof(float));
            }
        }
        if (!f.flush()) { f.close(); fs::remove(tmp, ec); return; }
    }
    fs::rename(tmp, path, ec);
    if (ec) { fs::remove(tmp, ec); return; }
    pc_saved_ = true;
    // Keep the folder under its size limit: remove the least recently used files (never the one just written).
    struct F { fs::file_time_type t; uint64_t bytes; fs::path p; };
    std::vector<F> files;
    uint64_t total = 0;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        if (e.path().extension() != L".ripc") continue;
        F x{e.last_write_time(ec), static_cast<uint64_t>(e.file_size(ec)), e.path()};
        total += x.bytes;
        files.push_back(std::move(x));
    }
    std::sort(files.begin(), files.end(), [](const F& a, const F& b) { return a.t < b.t; });
    const uint64_t cap = run_cfg_.prompt_cache_mb << 20;
    for (const F& x : files) {
        if (total <= cap) break;
        if (x.p == path) continue;
        if (fs::remove(x.p, ec)) total -= x.bytes;
    }
}

size_t Qwen35Model::reusable_prefix(const std::vector<int32_t>& cached, size_t ckpt_pos, bool hybrid,
                                    const std::vector<int32_t>& prompt) {
    if (prompt.empty()) return 0;
    size_t common = 0;
    const size_t lim = (std::min)(cached.size(), prompt.size() - 1);
    while (common < lim && cached[common] == prompt[common]) ++common;
    if (!hybrid || common == cached.size()) return common;
    return (ckpt_pos > 0 && ckpt_pos <= common) ? ckpt_pos : 0;
}

size_t Qwen35Model::reusable_prefix(const std::vector<int32_t>& prompt) const {
    if (!state_tokens_valid_) return 0;
    return reusable_prefix(state_tokens_, ckpt_pos_, n_recr_layers_ > 0, prompt);
}

Result<void> Qwen35Model::lookup_embeddings(const int32_t* tokens, size_t n_tokens, float* out_embd) {
    const size_t E = cfg_.n_embd;
    const auto tr = ggml_type_traits(token_embd_.type);
    const size_t n_kb = E / tr.block_elems;
    const size_t row_bytes = n_kb * tr.block_bytes;
    thread_local std::vector<uint8_t> raw_row;
    raw_row.resize(row_bytes);

    for (size_t t = 0; t < n_tokens; ++t) {
        const uint64_t tok = static_cast<uint64_t>(tokens[t]);
        if (tok >= cfg_.vocab_size) return fail("Token ID out of vocabulary range");
        const uint64_t off = token_embd_.packed_off + tok * row_bytes;
        const uint8_t* row_src = nullptr;
        if (map_base_) {
            row_src = map_base_ + off;
        } else {
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(off);
            HANDLE fh = static_cast<HANDLE>(file_h_);
            DWORD got = 0;
            if (!SetFilePointerEx(fh, li, nullptr, FILE_BEGIN) ||
                !ReadFile(fh, raw_row.data(), static_cast<DWORD>(row_bytes), &got, nullptr) ||
                got != row_bytes) {
                return fail("Failed reading token_embd row from .packed");
            }
            row_src = raw_row.data();
        }

        float* dst = out_embd + t * E;
        switch (token_embd_.type) {
            case GGMLType::PQ2_0: dequantize_row_pq2_0_ref(reinterpret_cast<const BlockPQ2_0*>(row_src), dst, E); break;
            case GGMLType::PTQ1_0: dequantize_row_ptq1_0_ref(reinterpret_cast<const BlockPTQ1_0*>(row_src), dst, E); break;
            case GGMLType::Q4_K:
            case GGMLType::Q5_K:
            case GGMLType::Q6_K:   dequantize_row_kq_ref(row_src, dst, E, token_embd_.type); break;
            case GGMLType::Q4_0:  dequantize_row_q4_0_ref(reinterpret_cast<const BlockQ4_0*>(row_src), dst, E); break;
            case GGMLType::Q8_0:  dequantize_row_q8_0_ref(reinterpret_cast<const BlockQ8_0*>(row_src), dst, E); break;
            case GGMLType::F32:   std::memcpy(dst, row_src, E * sizeof(float)); break;
            case GGMLType::BF16: {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(row_src);
                for (size_t i = 0; i < E; ++i) dst[i] = bf16_to_f32(h[i]);
                break;
            }
            default: return fail("Unsupported token_embd type");
        }
        if (cfg_.hdmd_inv_tok_embd) {
            hadamard_inverse_f32_avx2(dst, dst, E, cfg_.hdmd_block_size, signs_for(E));
        }
    }
    return {};
}

void Qwen35Model::run_gdn_layer(uint32_t il, size_t M, bool deferred_verify, const float* saved_conv,
                                float* out_replay_qkv, float* out_replay_g, float* out_replay_beta) {
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd;
    const size_t C = cfg_.ssm_conv_channels;
    const size_t Di = cfg_.ssm_d_inner;
    const size_t Hk = cfg_.ssm_n_group;
    const size_t Hv = cfg_.ssm_dt_rank;
    const size_t S = cfg_.ssm_d_state;
    const size_t rep = Hv / Hk;
    const int32_t lr = recr_slot(il);
    set_layer_lora(il);

    gdn_qkv_mixed_.resize(M * C);
    gdn_z_.resize(M * Di);
    gdn_alpha_.resize(M * Hv);
    gdn_beta_.resize(M * Hv);
    gdn_gate_.resize(M * Hv);
    gdn_conv_out_.resize(M * C);
    gdn_out_.resize(M * Di);

    // 1. RMSNorm into primal norm_buf_ (needed by ssm_alpha & ssm_beta), then Hadamard->Q8 for attn_qkv + attn_gate
    if (!pre_normed_) {
        rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(L.attn_norm.ptr),
                          norm_buf_.data(), M, E, cfg_.rms_eps);
    }
    const bool st_w0 = (layer_groups_[il].residency != LayerResidency::StreamedIoRing);
    if (L.qkvz_merged) {
        // Qwen4: one [qkv | z] and one [beta | alpha] projection.
        prepare_act_kq(act_mode_, pool_, norm_buf_.data(), q8_act_, M, E, false, cfg_.hdmd_block_size, nullptr);
        gdn_qkvz_tmp_.resize(M * (C + Di));
        gdn_ba_tmp_.resize(M * 2 * Hv);
        const Qwen35TensorRef ws[2]{L.attn_qkv, L.ssm_beta};
        float* outs[2]{gdn_qkvz_tmp_.data(), gdn_ba_tmp_.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 2, q8_act_, gpu_.get(), st_w0);
        for (size_t t = 0; t < M; ++t) {
            const float* src = gdn_qkvz_tmp_.data() + t * (C + Di);
            std::memcpy(gdn_qkv_mixed_.data() + t * C, src, C * sizeof(float));
            std::memcpy(gdn_z_.data() + t * Di, src + C, Di * sizeof(float));
            const float* ba = gdn_ba_tmp_.data() + t * 2 * Hv;
            std::memcpy(gdn_beta_.data() + t * Hv, ba, Hv * sizeof(float));
            std::memcpy(gdn_alpha_.data() + t * Hv, ba + Hv, Hv * sizeof(float));
        }
    }

    // ssm_alpha / ssm_beta are F32 in Bonsai but quantized (e.g. Q8_0) in stock Qwen3.5 GGUFs; quantized
    // ones see the primal (un-rotated) normed input, like every reference CPU path.
    const bool ab_quant = (L.ssm_alpha.type != GGMLType::F32);
    const bool ab_fused = ab_quant && !L.attn_qkv.hadamard &&
                          L.ssm_alpha.type == L.attn_qkv.type && L.ssm_beta.type == L.attn_qkv.type &&
                          L.attn_gate.type == L.attn_qkv.type;
    const bool st_w = st_w0;
    if (L.qkvz_merged) {
        // done above
    } else if (!ab_quant) {
        matmul_f32_weight(pool_, L.ssm_alpha, norm_buf_.data(), gdn_alpha_.data(), M);
        matmul_f32_weight(pool_, L.ssm_beta,  norm_buf_.data(), gdn_beta_.data(), M);
    } else if (!ab_fused) {
        prepare_q8_activations(norm_buf_.data(), M, E, q8_aux_, &pool_);
        matmul_qweight(jit_, pool_, L.ssm_alpha, q8_aux_, gdn_alpha_.data(), gpu_.get(), st_w);
        matmul_qweight(jit_, pool_, L.ssm_beta,  q8_aux_, gdn_beta_.data(), gpu_.get(), st_w);
    }

    if (!L.qkvz_merged) {
    prepare_act_kq(act_mode_, pool_, norm_buf_.data(), q8_act_, M, E, L.attn_qkv.hadamard,
                               cfg_.hdmd_block_size, signs_for(E));
    if (ab_fused) {
        const Qwen35TensorRef ws[4]{L.attn_qkv, L.attn_gate, L.ssm_alpha, L.ssm_beta};
        float* outs[4]{gdn_qkv_mixed_.data(), gdn_z_.data(), gdn_alpha_.data(), gdn_beta_.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 4, q8_act_, gpu_.get(), st_w);
    } else {
        const Qwen35TensorRef qkv_ws[2]{L.attn_qkv, L.attn_gate};
        float* qkv_outs[2]{gdn_qkv_mixed_.data(), gdn_z_.data()};
        matmul_qweight_multi(jit_, pool_, qkv_ws, qkv_outs, 2, q8_act_, gpu_.get(), st_w);
    }
    } // !qkvz_merged
    if (any_lora()) { // LoRAs on the input projections (input: primal normed hidden)
        loop_lora(LoopLoraTarget::Qkv,   norm_buf_.data(), E, gdn_qkv_mixed_.data(), C, M);
        loop_lora(LoopLoraTarget::Z,     norm_buf_.data(), E, gdn_z_.data(), Di, M);
        loop_lora(LoopLoraTarget::Alpha, norm_buf_.data(), E, gdn_alpha_.data(), Hv, M);
        loop_lora(LoopLoraTarget::Beta,  norm_buf_.data(), E, gdn_beta_.data(), Hv, M);
    }

    if (out_replay_qkv) {
        std::memcpy(out_replay_qkv, gdn_qkv_mixed_.data(), M * C * sizeof(float));
    }

    // 2. Per-token conv1d + SiLU + decay/beta activations + Q/K L2 norm
    const float* ssm_dt = reinterpret_cast<const float*>(L.ssm_dt_bias.ptr);
    const float* ssm_a  = reinterpret_cast<const float*>(L.ssm_a.ptr);
    float* conv_state = recr_conv_ + static_cast<size_t>(lr) * recr_conv_layer_elems_;
    if (saved_conv) {
        std::memcpy(conv_state, saved_conv, recr_conv_layer_elems_ * sizeof(float));
    }

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));
    const bool use_batch_conv = (!multi_ && M >= 4 && pool_.num_threads() > 1 &&
                                 cfg_.ssm_conv_kernel == 4 && L.ssm_conv1d.pack_type == P_ROWPANEL8 &&
                                 (C % 8) == 0 && (S % 8) == 0 && (2 * Hk * S) <= C);
    for (size_t t = 0; t < M; ++t) {
        float* ab = gdn_alpha_.data() + t * Hv;
        float* bb = gdn_beta_.data() + t * Hv;
        float* gb = gdn_gate_.data() + t * Hv;
        for (size_t hv = 0; hv < Hv; ++hv) {
            bb[hv] = sigmoid_f32(bb[hv]);
            gb[hv] = std::exp(softplus_f32(ab[hv] + ssm_dt[hv]) * ssm_a[hv]);
        }
        if (!use_batch_conv) {
            float* cout = gdn_conv_out_.data() + t * C;
            float* cs = multi_ ? rows_[t].conv + static_cast<size_t>(lr) * recr_conv_layer_elems_ : conv_state;
            ssm_conv_silu_step(L.ssm_conv1d, cs, gdn_qkv_mixed_.data() + t * C, cout, C, cfg_.ssm_conv_kernel);
            for (size_t kh = 0; kh < Hk; ++kh) {
                l2_norm_scale_avx2(cout + kh * S, S, cfg_.rms_eps, q_scale);
                l2_norm_scale_avx2(cout + Hk * S + kh * S, S, cfg_.rms_eps, 1.0f);
            }
        }
    }
    if (use_batch_conv) {
        ssm_conv_silu_l2norm_batch(pool_, L.ssm_conv1d, conv_state, gdn_qkv_mixed_.data(),
                                   gdn_conv_out_.data(), M, C, Hk, S, cfg_.rms_eps, q_scale);
    }
    if (out_replay_g)    std::memcpy(out_replay_g, gdn_gate_.data(), M * Hv * sizeof(float));
    if (out_replay_beta) std::memcpy(out_replay_beta, gdn_beta_.data(), M * Hv * sizeof(float));

    // 3. Head-parallel DeltaNet recurrence (L2-hot inside M-token time loop!)
    float* s_in_layer  = recr_s_curr_ + static_cast<size_t>(lr) * recr_s_layer_elems_;
    float* s_out_layer = deferred_verify
        ? (recr_s_work_ + static_cast<size_t>(lr) * recr_s_layer_elems_)
        : s_in_layer;

    auto gdn_work = [&](uint64_t hb, uint64_t he, uint32_t) {
        for (uint64_t hv = hb; hv < he; ++hv) {
            const size_t kh = static_cast<size_t>(hv % Hk);
            const float* sin_h  = s_in_layer  + hv * S * S;
            float* sout_h       = s_out_layer + hv * S * S;
            for (size_t t = 0; t < M; ++t) {
                const float* cout = gdn_conv_out_.data() + t * C;
                const float* qv   = cout + kh * S;
                const float* kv   = cout + Hk * S + kh * S;
                const float* vv   = cout + 2 * Hk * S + hv * S;
                float* ov         = gdn_out_.data() + t * Di + hv * S;
                float* srow = multi_ ? rows_[t].s + static_cast<size_t>(lr) * recr_s_layer_elems_ + hv * S * S : nullptr;
                gdn_head_step_avx2(multi_ ? srow : (t == 0 ? sin_h : sout_h), multi_ ? srow : sout_h,
                                   kv, qv, vv,
                                   gdn_gate_[t * Hv + hv], gdn_beta_[t * Hv + hv], S, ov);
            }
        }
    };
    if (pool_.num_threads() > 1) {
        pool_.parallel_for_dynamic(Hv, 2, gdn_work, M >= 16, 1, 8);
    } else {
        gdn_work(0, Hv, 0);
    }

    // 4. Gated RMSNorm(ssm_norm, z) + Hadamard(gdn_v_perm [128, 16, 3] + signs_6144) + ssm_out + residual
    const float* ssm_norm_w = reinterpret_cast<const float*>(L.ssm_norm.ptr);
    auto norm_gate_range = [&](size_t idx0, size_t idx1) {
        for (size_t idx = idx0; idx < idx1; ++idx) {
            const size_t t = idx / Hv;
            const size_t hv = idx % Hv;
            float* head = gdn_out_.data() + t * Di + hv * S;
            const float* zv = gdn_z_.data() + t * Di + hv * S;
            rmsnorm_f32_avx2(head, ssm_norm_w, head, S, cfg_.rms_eps);
            if (cfg_.gdn_sigmoid_gate) vec_mul_sigmoid_f32_avx2(head, zv, S);
            else vec_mul_silu_f32_avx2(head, zv, S);
        }
    };
    if (M >= 4 && pool_.num_threads() > 1) {
        pool_.parallel_for_dynamic(M * Hv, 8, [&](uint64_t b, uint64_t e, uint32_t) {
            norm_gate_range(static_cast<size_t>(b), static_cast<size_t>(e));
        }, true, 4, 32);
    } else {
        norm_gate_range(0, M * Hv);
    }

    prepare_act_kq(act_mode_, pool_, gdn_out_.data(), q8_act_, M, Di, L.ssm_out.hadamard,
                               cfg_.hdmd_block_size, signs_for(Di),
                               L.ssm_out.gdn_v_perm ? S : 0,
                               L.ssm_out.gdn_v_perm ? Hk : 0,
                               L.ssm_out.gdn_v_perm ? rep : 0);
    matmul_qweight(jit_, pool_, L.ssm_out, q8_act_, residual_.data(), gpu_.get(), st_w);
    if (any_lora()) loop_lora(LoopLoraTarget::SsmOut, gdn_out_.data(), Di, residual_.data(), E, M);
    add_inplace_avx2(&pool_, hidden_.data(), residual_.data(), M * E);
}

void Qwen35Model::run_full_attn_layer(uint32_t il, size_t M, uint32_t pos0, bool kv_only) {
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd;
    const size_t H = cfg_.n_head;
    const size_t Hkv = cfg_.n_head_kv;
    const size_t D = cfg_.head_dim;
    const size_t q_dim = H * D;
    const size_t kv_dim = Hkv * D;
    const int32_t kvi = kv_slot(il);
    const bool gated = (L.attn_q.rows == 2 * q_dim); // qwen35 output-gated attention vs plain qwen3
    set_layer_lora(il);

    // Assume caller already ran attn_norm into norm_buf_ unless called directly for non-normed input?
    // Wait: both main layer loop AND MTP normalize hidden_ -> norm_buf_ BEFORE calling!
    prepare_act_kq(act_mode_, pool_, norm_buf_.data(), q8_act_, M, E, L.attn_q.hadamard,
                               cfg_.hdmd_block_size, signs_for(E));

    q_full_buf_.resize(M * q_dim * 2);
    q_buf_.resize(M * q_dim);
    k_buf_.resize(M * kv_dim);
    v_buf_.resize(M * kv_dim);
    gate_buf_.resize(M * q_dim);
    attn_out_buf_.resize(M * q_dim);

    const bool st_w = (layer_groups_[il].residency != LayerResidency::StreamedIoRing);
    if (kv_only) {
        const Qwen35TensorRef ws[2]{L.attn_k, L.attn_v};
        float* outs[2]{k_buf_.data(), v_buf_.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 2, q8_act_, gpu_.get(), st_w);
    } else {
        const Qwen35TensorRef ws[3]{L.attn_q, L.attn_k, L.attn_v};
        float* outs[3]{q_full_buf_.data(), k_buf_.data(), v_buf_.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 3, q8_act_, gpu_.get(), st_w);
    }
    // Some mixed Q4_K_M GGUFs preserve attention V in F16. This projection consumes
    // the original normalized activations, not their Q8 approximation.
    if (L.attn_v.type == GGMLType::F16) {
        matmul_f16_rowpanel8(pool_, reinterpret_cast<const uint16_t*>(L.attn_v.ptr),
                             norm_buf_.data(), v_buf_.data(), M, E, kv_dim);
    }
    if (any_lora()) {
        if (!kv_only) loop_lora(LoopLoraTarget::Q, norm_buf_.data(), E, q_full_buf_.data(), L.attn_q.rows, M);
        loop_lora(LoopLoraTarget::K, norm_buf_.data(), E, k_buf_.data(), kv_dim, M);
        loop_lora(LoopLoraTarget::V, norm_buf_.data(), E, v_buf_.data(), kv_dim, M);
    }

    // QSA indexer: a raw key per position (pooled per block below) and, for the queries, multi-head scores.
    const bool qsa = cfg_.idx_kpool > 0 && L.idx_k.bytes > 0;
    const size_t IH = cfg_.idx_n_head, ID = cfg_.idx_head_dim, KP = cfg_.idx_kpool;
    if (qsa) {
        prepare_act_kq(3, pool_, norm_buf_.data(), idx_act_, M, E, false, cfg_.hdmd_block_size, nullptr);
        idx_k_buf_.resize(M * ID);
        if (kv_only) {
            matmul_qweight(jit_, pool_, L.idx_k, idx_act_, idx_k_buf_.data());
        } else {
            idx_q_buf_.resize(M * IH * ID);
            const Qwen35TensorRef ws[2]{L.idx_k, L.idx_q};
            float* outs[2]{idx_k_buf_.data(), idx_q_buf_.data()};
            matmul_qweight_multi(jit_, pool_, ws, outs, 2, idx_act_);
        }
    }

    const float* qn_w = L.attn_q_norm.bytes ? reinterpret_cast<const float*>(L.attn_q_norm.ptr) : nullptr;
    const float* kn_w = L.attn_k_norm.bytes ? reinterpret_cast<const float*>(L.attn_k_norm.ptr) : nullptr;
    auto* const rope_fn = cfg_.rope_norm ? &rope_norm_f32_ref : &rope_neox_f32_avx2;
    const size_t max_ctx = run_cfg_.max_context;
    uint8_t* kc_layer = k_cache_ + static_cast<size_t>(kvi) * k_layer_bytes_;
    uint8_t* vc_layer = v_cache_ + static_cast<size_t>(kvi) * kv_layer_bytes_;
    const size_t rb = kv_row_bytes_;

    // With images in the prompt: text uses its shifted position; image tokens rotate each frequency pair by the
    // time, row or column position, interleaved pair by pair (pair i: i % 3 == 0 -> t, 1 -> h, 2 -> w, within the
    // section sizes), on the NeoX pair layout (i, i + rotary_dim / 2).
    auto rope_slot = [&](float* x, size_t n_heads, size_t slot, const std::vector<ImageSpan>& imgs, size_t D = 0) {
        if (D == 0) D = cfg_.head_dim;
        uint32_t pt, ph, pw;
        if (!rope_position_in(imgs, slot, pt, ph, pw)) {
            rope_neox_f32_avx2(x, n_heads, D, cfg_.rotary_dim, pt, cfg_.rope_freq_base);
            return;
        }
        const size_t half = cfg_.rotary_dim / 2;
        const uint32_t* sec = cfg_.rope_sections;
        for (size_t hh = 0; hh < n_heads; ++hh) {
            float* v = x + hh * D;
            for (size_t i = 0; i < half; ++i) {
                uint32_t p = pt;
                if (i % 3 == 1 && i < 3 * sec[1]) p = ph;
                else if (i % 3 == 2 && i < 3 * sec[2]) p = pw;
                const double inv = std::pow(static_cast<double>(cfg_.rope_freq_base), -2.0 * double(i) / double(cfg_.rotary_dim));
                const double ang = double(p) * inv;
                const float c = static_cast<float>(std::cos(ang)), s = static_cast<float>(std::sin(ang));
                const float x0 = v[i], x1 = v[i + half];
                v[i] = x0 * c - x1 * s;
                v[i + half] = x0 * s + x1 * c;
            }
        }
    };
    auto qk_prep_tokens = [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            const std::vector<ImageSpan>& imgs = multi_ ? *rows_[t].images : images_;
            const size_t pos = multi_ ? rows_[t].pos : pos0 + t;
            if (!kv_only) {
                float* qt = q_buf_.data() + t * q_dim;
                if (gated) {
                    const float* qf_t = q_full_buf_.data() + t * q_dim * 2;
                    float* gt = gate_buf_.data() + t * q_dim;
                    for (size_t h = 0; h < H; ++h) {
                        rmsnorm_f32_avx2(qf_t + h * (2 * D), qn_w, qt + h * D, D, cfg_.rms_eps);
                        std::memcpy(gt + h * D, qf_t + h * (2 * D) + D, D * sizeof(float));
                    }
                } else {
                    const float* qf_t = q_full_buf_.data() + t * q_dim;
                    if (qn_w) for (size_t h = 0; h < H; ++h) rmsnorm_f32_avx2(qf_t + h * D, qn_w, qt + h * D, D, cfg_.rms_eps);
                    else std::memcpy(qt, qf_t, q_dim * sizeof(float));
                }
                if (imgs.empty()) rope_fn(qt, H, D, cfg_.rotary_dim, static_cast<uint32_t>(pos), cfg_.rope_freq_base);
                else rope_slot(qt, H, pos, imgs);
            }

            float* kt = k_buf_.data() + t * kv_dim;
            const float* vt = v_buf_.data() + t * kv_dim;
            if (kn_w) for (size_t kvh = 0; kvh < Hkv; ++kvh) {
                rmsnorm_f32_avx2(kt + kvh * D, kn_w, kt + kvh * D, D, cfg_.rms_eps);
            }
            if (imgs.empty()) rope_fn(kt, Hkv, D, cfg_.rotary_dim, static_cast<uint32_t>(pos), cfg_.rope_freq_base);
            else rope_slot(kt, Hkv, pos, imgs);

            uint8_t* kcl = multi_ ? rows_[t].k + static_cast<size_t>(kvi) * k_layer_bytes_ : kc_layer;
            uint8_t* vcl = multi_ ? rows_[t].v + static_cast<size_t>(kvi) * kv_layer_bytes_ : vc_layer;
            if (qsa) {
                kv_store_row(kv_type_, idx_k_buf_.data() + t * ID, kcl + (Hkv * max_ctx + pos) * rb, ID);
                if (!kv_only) {
                    float* iq = idx_q_buf_.data() + t * IH * ID;
                    const float* qnw = reinterpret_cast<const float*>(L.idx_q_norm.ptr);
                    for (size_t h = 0; h < IH; ++h) rmsnorm_f32_avx2(iq + h * ID, qnw, iq + h * ID, ID, cfg_.rms_eps);
                    if (imgs.empty()) rope_neox_f32_avx2(iq, IH, ID, cfg_.rotary_dim, static_cast<uint32_t>(pos), cfg_.rope_freq_base);
                    else rope_slot(iq, IH, pos, imgs, ID);
                }
            }
            for (size_t kvh = 0; kvh < Hkv; ++kvh) {
                uint8_t* kd = kcl + (kvh * max_ctx + pos) * rb;
                uint8_t* vd = vcl + (kvh * max_ctx + pos) * rb;
                if (kv_type_ == KvCacheType::BF16) {
                    store_bf16_row_avx2(kt + kvh * D, reinterpret_cast<uint16_t*>(kd), D);
                    store_bf16_row_avx2(vt + kvh * D, reinterpret_cast<uint16_t*>(vd), D);
                } else {
                    kv_store_row(kv_type_, kt + kvh * D, kd, D);
                    kv_store_row(kv_type_, vt + kvh * D, vd, D);
                }
            }
        }
    };
    if (M >= 4 && pool_.num_threads() > 1) {
        pool_.parallel_for_range(M, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            qk_prep_tokens(static_cast<size_t>(b), static_cast<size_t>(e));
        });
    } else {
        qk_prep_tokens(0, M);
    }

    // QSA: each token that finishes a block (its position + 1 a multiple of KP) pools the block's raw keys: the mean,
    // RMS-normed and rotated to the block's first position, stored in the second half of that first position's row.
    const size_t half_rb = qsa ? kv_row_bytes(kv_type_, ID) : 0;
    if (qsa) {
        auto pool_tok = [&](size_t t) {
            const size_t pos = multi_ ? rows_[t].pos : pos0 + t;
            if ((pos + 1) % KP != 0) return;
            const std::vector<ImageSpan>& imgs = multi_ ? *rows_[t].images : images_;
            uint8_t* irows = (multi_ ? rows_[t].k + static_cast<size_t>(kvi) * k_layer_bytes_ : kc_layer) + Hkv * max_ctx * rb;
            const size_t first = pos + 1 - KP;
            float acc[512], row[512];
            kv_load_row(kv_type_, irows + first * rb, acc, ID);
            for (size_t k = 1; k < KP; ++k) {
                kv_load_row(kv_type_, irows + (first + k) * rb, row, ID);
                for (size_t i = 0; i < ID; ++i) acc[i] += row[i];
            }
            const float inv = 1.0f / static_cast<float>(KP);
            for (size_t i = 0; i < ID; ++i) acc[i] *= inv;
            rmsnorm_f32_avx2(acc, reinterpret_cast<const float*>(L.idx_k_norm.ptr), acc, ID, cfg_.rms_eps);
            if (imgs.empty()) rope_neox_f32_avx2(acc, 1, ID, cfg_.rotary_dim, static_cast<uint32_t>(first), cfg_.rope_freq_base);
            else rope_slot(acc, 1, first, imgs, ID);
            kv_store_row(kv_type_, acc, irows + first * rb + half_rb, ID);
        };
        if (M >= 16 && pool_.num_threads() > 1)
            pool_.parallel_for_range(M, 4, [&](uint64_t b, uint64_t e, uint32_t) { for (uint64_t t = b; t < e; ++t) pool_tok(t); });
        else
            for (size_t t = 0; t < M; ++t) pool_tok(t);
    }

    if (kv_only) return;

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
    // QSA tokens: those that see more finished blocks than the indexer keeps (earlier ones attend densely, exactly).
    const size_t n_top = qsa ? cfg_.idx_top_k / KP : 0;
    auto sparse_tok = [&](size_t pos) { return qsa && (pos + 1) / KP > n_top; };
    size_t m_dense = M;
    if (qsa) {
        if (multi_) {
            m_dense = 0; // decided per row below
        } else {
            m_dense = 0;
            while (m_dense < M && !sparse_tok(pos0 + m_dense)) ++m_dense;
        }
    }
    if (qsa) {
        // Pick each sparse token's blocks and attend to them (and its unfinished block) only.
        std::vector<size_t> sp;
        for (size_t t = 0; t < M; ++t) {
            const size_t pos = multi_ ? rows_[t].pos : pos0 + t;
            if ((multi_ || t >= m_dense) && sparse_tok(pos)) sp.push_back(t);
        }
        if (!sp.empty()) {
            const size_t cap = n_top * KP + KP - 1;
            qsa_cells_.resize(sp.size() * cap);
            qsa_ncells_.resize(sp.size());
            // Without parallel rows all sparse tokens share one cache: decode its pooled keys once.
            size_t max_blocks = 0;
            for (size_t t : sp) max_blocks = (std::max)(max_blocks, ((multi_ ? rows_[t].pos : pos0 + t) + 1) / KP);
            const bool shared_pool = !multi_;
            if (shared_pool) {
                idx_pool_f32_.resize(max_blocks * ID);
                const uint8_t* irows = kc_layer + Hkv * max_ctx * rb;
                pool_.parallel_for_range(max_blocks, 256, [&](uint64_t b, uint64_t e, uint32_t) {
                    for (uint64_t j = b; j < e; ++j)
                        kv_load_row(kv_type_, irows + (j * KP) * rb + half_rb, idx_pool_f32_.data() + j * ID, ID);
                });
            }
            const float iscale = 1.0f / std::sqrt(static_cast<float>(ID));
            auto select = [&](size_t i) {
                const size_t t = sp[i];
                const size_t pos = multi_ ? rows_[t].pos : pos0 + t;
                const size_t nv = (pos + 1) / KP;
                thread_local std::vector<float> score, pk;
                thread_local std::vector<int32_t> order;
                score.resize(nv);
                order.resize(nv);
                const float* iq = idx_q_buf_.data() + t * IH * ID;
                const uint8_t* irows = (multi_ ? rows_[t].k + static_cast<size_t>(kvi) * k_layer_bytes_ : kc_layer) + Hkv * max_ctx * rb;
                if (!shared_pool) pk.resize(ID);
                for (size_t j = 0; j < nv; ++j) {
                    const float* p = shared_pool ? idx_pool_f32_.data() + j * ID : pk.data();
                    if (!shared_pool) kv_load_row(kv_type_, irows + (j * KP) * rb + half_rb, pk.data(), ID);
                    float s = 0.0f;
                    for (size_t h = 0; h < IH; ++h) {
                        const float* qh = iq + h * ID;
                        __m256 a = _mm256_setzero_ps();
                        for (size_t d = 0; d < ID; d += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(p + d), a);
                        s += (std::max)(0.0f, hsum256_local(a));
                    }
                    score[j] = s * iscale;
                    order[j] = static_cast<int32_t>(j);
                }
                // The n_top best blocks (ties: the earlier block), then in position order.
                auto better = [&](int32_t a, int32_t b) { return score[a] > score[b] || (score[a] == score[b] && a < b); };
                std::nth_element(order.begin(), order.begin() + n_top, order.end(), better);
                std::sort(order.begin(), order.begin() + n_top);
                int32_t* cl = qsa_cells_.data() + i * cap;
                uint32_t n = 0;
                for (size_t k = 0; k < n_top; ++k)
                    for (size_t m = 0; m < KP; ++m) cl[n++] = order[k] * static_cast<int32_t>(KP) + static_cast<int32_t>(m);
                for (size_t p = nv * KP; p <= pos; ++p) cl[n++] = static_cast<int32_t>(p); // the unfinished block
                qsa_ncells_[i] = n;
            };
            if (sp.size() >= 2 && pool_.num_threads() > 1)
                pool_.parallel_for_dynamic(sp.size(), 1, [&](uint64_t b, uint64_t e, uint32_t) { for (uint64_t i = b; i < e; ++i) select(i); });
            else
                for (size_t i = 0; i < sp.size(); ++i) select(i);
            std::vector<const float*> qp(sp.size());
            std::vector<float*> op(sp.size());
            std::vector<const uint8_t*> kp(sp.size()), vp(sp.size());
            std::vector<const int32_t*> cp(sp.size());
            for (size_t i = 0; i < sp.size(); ++i) {
                const size_t t = sp[i];
                qp[i] = q_buf_.data() + t * q_dim;
                op[i] = attn_out_buf_.data() + t * q_dim;
                kp[i] = multi_ ? rows_[t].k + static_cast<size_t>(kvi) * k_layer_bytes_ : kc_layer;
                vp[i] = multi_ ? rows_[t].v + static_cast<size_t>(kvi) * kv_layer_bytes_ : vc_layer;
                cp[i] = qsa_cells_.data() + i * cap;
            }
            attn_cells(pool_, kv_type_, sp.size(), qp.data(), kp.data(), vp.data(), cp.data(), qsa_ncells_.data(), op.data(),
                       H, Hkv, D, max_ctx, attn_scale);
        }
    }
    if (multi_) { // one query per sequence, each against its own cache
        for (size_t t = 0; t < M; ++t) {
            if (sparse_tok(rows_[t].pos)) continue; // done above
            const uint8_t* kcl = rows_[t].k + static_cast<size_t>(kvi) * k_layer_bytes_;
            const uint8_t* vcl = rows_[t].v + static_cast<size_t>(kvi) * kv_layer_bytes_;
            float* qt = q_buf_.data() + t * q_dim;
            float* ot = attn_out_buf_.data() + t * q_dim;
            if (kv_type_ != KvCacheType::BF16)
                attn_quant_small(pool_, kv_type_, qt, kcl, vcl, ot, 1, rows_[t].pos, H, Hkv, D, max_ctx, attn_scale);
            else
                attn_decode_chunked_avx2(pool_, qt, reinterpret_cast<const uint16_t*>(kcl), reinterpret_cast<const uint16_t*>(vcl),
                                         ot, H, Hkv, D, max_ctx, rows_[t].pos + 1, attn_scale, nullptr);
        }
    } else if (m_dense == 0) {
        // every token was sparse
    } else if (kv_type_ != KvCacheType::BF16) {
        if (m_dense <= 16) { // decode and speculative verification: read the quantized rows directly
            attn_quant_small(pool_, kv_type_, q_buf_.data(), kc_layer, vc_layer, attn_out_buf_.data(),
                             m_dense, pos0, H, Hkv, D, max_ctx, attn_scale);
        } else { // prefill: one BF16 copy of the rows in use, then the tiled prefill kernel
            const size_t n = pos0 + m_dense;
            kv_deq_k_.resize(Hkv * n * D);
            kv_deq_v_.resize(Hkv * n * D);
            kv_dequant_bf16(pool_, kv_type_, kc_layer, Hkv, D, max_ctx, n, kv_deq_k_.data());
            kv_dequant_bf16(pool_, kv_type_, vc_layer, Hkv, D, max_ctx, n, kv_deq_v_.data());
            attn_prefill_avx2(pool_, q_buf_.data(), kv_deq_k_.data(), kv_deq_v_.data(), attn_out_buf_.data(),
                              m_dense, pos0, H, Hkv, D, n, attn_scale);
        }
    } else if (m_dense == 1) {
        attn_decode_chunked_avx2(pool_, q_buf_.data(), reinterpret_cast<const uint16_t*>(kc_layer),
                                 reinterpret_cast<const uint16_t*>(vc_layer), attn_out_buf_.data(),
                                 H, Hkv, D, max_ctx, pos0 + 1, attn_scale, nullptr);
    } else {
        attn_prefill_avx2(pool_, q_buf_.data(), reinterpret_cast<const uint16_t*>(kc_layer),
                          reinterpret_cast<const uint16_t*>(vc_layer), attn_out_buf_.data(),
                          m_dense, pos0, H, Hkv, D, max_ctx, attn_scale);
    }

    if (gated) mul_sigmoid_gate_avx2(&pool_, attn_out_buf_.data(), gate_buf_.data(), M * q_dim);

    prepare_act_kq(act_mode_, pool_, attn_out_buf_.data(), q8_act_, M, q_dim, L.attn_output.hadamard,
                               cfg_.hdmd_block_size, signs_for(q_dim));
    matmul_qweight(jit_, pool_, L.attn_output, q8_act_, residual_.data(), gpu_.get(), st_w);
    if (any_lora()) loop_lora(LoopLoraTarget::O, attn_out_buf_.data(), q_dim, residual_.data(), E, M);
    add_inplace_avx2(&pool_, hidden_.data(), residual_.data(), M * E);
}

// Mixture-of-experts FFN (qwen3moe): softmax router -> top-k -> renormalised weights; tokens are grouped
// per expert so each expert's matmuls run once per batch. Each token sums its experts in ascending expert
// order, so the result per token does not depend on the batch (decode == batched verify, bit for bit).
Result<void> Qwen35Model::init_moe_runtime(const Qwen35RunConfig& cfg, uint64_t reserved_hot_bytes) {
    if (!cfg_.moe || cfg_.n_layer == 0 || cfg_.n_expert == 0) return {};
    if (io_fd_ < 0) {
        auto fd_r = io_.open_file(packed_path_, false);
        if (!fd_r) return fd_r.error();
        io_fd_ = *fd_r;
    }
    // Expert-cache misses read through the OS file cache (llama.cpp-style mmap benefit): experts evicted from our
    // pinned cache often still sit in Windows standby memory, which uses all free RAM and survives restarts.
    moe_fd_ = io_fd_;
    if (cfg.moe_buffered_io) {
        if (auto bf = io_.open_file(packed_path_, false, true); bf) moe_fd_ = *bf;
    }

    // 1. Pin all dense non-expert trunk (+ optional MoE MTP) weights (attention, norms, router, shared expert)
    //    into moe_dense_arena_ via unbuffered aligned reads so cold expert streaming never evicts dense weights.
    struct DenseRefEntry { Qwen35TensorRef* ref; size_t arena_off; };
    std::vector<DenseRefEntry> dense_refs;
    size_t dense_total = 0;
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        if (il >= cfg_.n_layer && !load_stats_.mtp_loaded) continue;
        if (layer_groups_[il].residency == LayerResidency::PinnedHot) continue;
        if (il < gpu_prefix_layers_) { if (layers_[il].ffn_gate_inp.bytes > 0) { dense_refs.push_back({&layers_[il].ffn_gate_inp, dense_total}); dense_total += static_cast<size_t>(align_up_u64(layers_[il].ffn_gate_inp.bytes, 64)); } continue; }
        for_each_dense_moe_tensor(layers_[il], [&](Qwen35TensorRef& r) {
            dense_refs.push_back({&r, dense_total});
            dense_total += static_cast<size_t>(align_up_u64(r.bytes, 64));
        });
    }
    dense_total = static_cast<size_t>(align_up_u64(dense_total, 4096));

    auto snap = gov_.sample();
    if (dense_total > 0 &&
        dense_total + (512ull << 20) <= (std::min)(snap.avail_phys, snap.budget_ram) &&
        gov_.check_commit_safe(snap, dense_total + (512ull << 20))) {
        auto da_r = gov_.alloc_hot_arena(dense_total, false);
        if (da_r) {
            moe_dense_arena_ = *da_r;
            uint8_t* dense_base = static_cast<uint8_t*>(moe_dense_arena_.base);
            constexpr uint64_t kScratch = 8ull * 1024 * 1024;
            uint8_t* scratch = static_cast<uint8_t*>(
                VirtualAlloc(nullptr, static_cast<SIZE_T>(kScratch), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            if (scratch) {
                std::sort(dense_refs.begin(), dense_refs.end(), [](const DenseRefEntry& a, const DenseRefEntry& b) {
                    return a.ref->packed_off < b.ref->packed_off;
                });
                size_t i = 0;
                bool ok = true;
                while (i < dense_refs.size() && ok) {
                    const uint64_t off0 = dense_refs[i].ref->packed_off & ~4095ull;
                    uint64_t end0 = align_up_u64(dense_refs[i].ref->packed_off + dense_refs[i].ref->bytes, 4096);
                    if (end0 - off0 > kScratch) {
                        uint64_t copied = 0;
                        const uint64_t raw_off = dense_refs[i].ref->packed_off;
                        const uint64_t total_b = dense_refs[i].ref->bytes;
                        uint8_t* dst_base = dense_base + dense_refs[i].arena_off;
                        while (copied < total_b) {
                            const uint64_t cur = raw_off + copied;
                            const uint64_t aoff = cur & ~4095ull;
                            const uint64_t head = cur - aoff;
                            const uint64_t take = (std::min)(total_b - copied, kScratch - head);
                            const uint32_t ab = static_cast<uint32_t>(align_up_u64(head + take, 4096));
                            if (!io_.read_aligned(io_fd_, aoff, ab, scratch)) { ok = false; break; }
                            std::memcpy(dst_base + copied, scratch + head, static_cast<size_t>(take));
                            copied += take;
                        }
                        if (ok) dense_refs[i].ref->ptr = dst_base;
                        ++i;
                        continue;
                    }
                    size_t j = i + 1;
                    while (j < dense_refs.size()) {
                        const uint64_t n_off0 = dense_refs[j].ref->packed_off & ~4095ull;
                        const uint64_t n_end0 = align_up_u64(dense_refs[j].ref->packed_off + dense_refs[j].ref->bytes, 4096);
                        if (n_off0 <= end0 + 65536 && (std::max)(end0, n_end0) - off0 <= kScratch) {
                            end0 = (std::max)(end0, n_end0);
                            ++j;
                        } else {
                            break;
                        }
                    }
                    const uint32_t rbytes = static_cast<uint32_t>(end0 - off0);
                    if (!io_.read_aligned(io_fd_, off0, rbytes, scratch)) { ok = false; break; }
                    for (size_t k = i; k < j; ++k) {
                        uint8_t* dst_p = dense_base + dense_refs[k].arena_off;
                        std::memcpy(dst_p, scratch + (dense_refs[k].ref->packed_off - off0),
                                    static_cast<size_t>(dense_refs[k].ref->bytes));
                        dense_refs[k].ref->ptr = dst_p;
                    }
                    i = j;
                }
                VirtualFree(scratch, 0, MEM_RELEASE);
                if (ok) {
                    load_stats_.moe_dense_pinned = true;
                    load_stats_.hot_bytes += dense_total;
                    load_stats_.bytes_read += dense_total;
                } else {
                    for (auto& dr : dense_refs) {
                        if (map_base_) dr.ref->ptr = map_base_ + dr.ref->packed_off;
                    }
                    gov_.free_arena(moe_dense_arena_);
                }
            }
        }
    }

    // 2. Plan & allocate Strata++ Frequency-Protected unbuffered MoE expert cache + staging waves
    std::vector<MoELayerSpec> specs(cfg_.n_layer_all);
    for (uint32_t il = 0; il < cfg_.n_layer_all; ++il) {
        if (il >= cfg_.n_layer && !load_stats_.mtp_loaded) continue;
        const auto& L = layers_[il];
        if (!L.is_moe) continue;
        const Qwen35TensorRef* refs[3] = {&L.ffn_gate_exps, &L.ffn_up_exps, &L.ffn_down_exps};
        for (int p = 0; p < 3; ++p) {
            specs[il].off[p] = refs[p]->packed_off;
            specs[il].stride[p] = refs[p]->expert_stride;
        }
    }
    MoECacheConfig mcfg;
    mcfg.n_layers = cfg_.n_layer_all;
    mcfg.n_experts = cfg_.n_expert;
    mcfg.n_expert_used = cfg_.n_expert_used;
    mcfg.n_pieces = 3;
    mcfg.cache_mb = cfg.moe_cache_mb;
    mcfg.cache_slots = cfg.moe_cache_slots;
    mcfg.reserved_hot_bytes = reserved_hot_bytes;
    mcfg.dense_bytes = dense_total;

    uint32_t n_cache = 0;
    if (auto r = moe_cache_.init(gov_, mcfg, std::move(specs), moe_cache_arena_, n_cache); !r) return r.error();
    if (!moe_cache_.enabled()) return {};

    load_stats_.moe_cache_slots = n_cache;
    load_stats_.moe_cache_bytes = moe_cache_arena_.size;
    load_stats_.hot_bytes += moe_cache_arena_.size;
    load_stats_.used_ioring = io_.capabilities().ioring_available;
    load_stats_.active_mem_mode = "MOE_STRATA_CACHE";
    pool_.prefer_pcores_for_decode();
    return {};
}

void Qwen35Model::moe_spec_prefetch_next(uint32_t next_il) {
    if (!moe_cache_.enabled() || !run_cfg_.moe_spec_prefetch || next_il >= cfg_.n_layer || cfg_.hc > 0) return;
    if (moe_cache_.has_spec_pending() || layer_groups_[next_il].residency == LayerResidency::PinnedHot) return;
    const auto& L = layers_[next_il];
    if (!L.is_moe) return;

    const size_t E = cfg_.n_embd;
    const size_t NE = cfg_.n_expert;
    const size_t K = cfg_.n_expert_used;
    moe_spec_norm_.resize(E);
    rmsnorm_f32_avx2(hidden_.data(), reinterpret_cast<const float*>(L.post_attention_norm.ptr),
                     moe_spec_norm_.data(), E, cfg_.rms_eps);
    moe_logits_.resize(NE);
    matmul_f32_weight(pool_, L.ffn_gate_inp, moe_spec_norm_.data(), moe_logits_.data(), 1);

    std::vector<std::pair<float, int32_t>> pr(NE);
    for (size_t e = 0; e < NE; ++e) pr[e] = {moe_logits_[e], static_cast<int32_t>(e)};
    const size_t topk = (std::min)(K, NE);
    std::partial_sort(pr.begin(), pr.begin() + static_cast<ptrdiff_t>(topk), pr.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    std::vector<uint32_t> top_e(topk);
    for (size_t k = 0; k < topk; ++k) top_e[k] = static_cast<uint32_t>(pr[k].second);
    moe_cache_.issue_spec(io_, moe_fd_, next_il, top_e.data(), topk, timing_.moe_spec_issued);
}

Result<void> Qwen35Model::run_moe_ffn(uint32_t il, size_t M, bool norm_on_gpu) {
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd;
    const size_t NE = cfg_.n_expert;
    const size_t K = cfg_.n_expert_used;
    const size_t F = cfg_.n_ff_exp;
    const bool prof = run_cfg_.profile;
    LARGE_INTEGER fq{};
    uint64_t qpf = 10000000ull;
    if (prof) { QueryPerformanceFrequency(&fq); if (fq.QuadPart) qpf = static_cast<uint64_t>(fq.QuadPart); }
    if (!norm_on_gpu && !pre_normed_) {

    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(L.post_attention_norm.ptr),
                      norm_buf_.data(), M, E, cfg_.rms_eps);
    } // !norm_on_gpu
    moe_logits_.resize(M * NE);
    matmul_f32_weight(pool_, L.ffn_gate_inp, norm_buf_.data(), moe_logits_.data(), M);

    moe_sel_.resize(M * K);
    moe_w_.resize(M * K);
    std::vector<std::pair<float, int32_t>> pr(NE);
    std::vector<uint8_t> used(NE, 0);
    for (size_t t = 0; t < M; ++t) {
        const float* lg = moe_logits_.data() + t * NE;
        float mx = lg[0];
        for (size_t e = 1; e < NE; ++e) mx = (std::max)(mx, lg[e]);
        float sum = 0.0f;
        for (size_t e = 0; e < NE; ++e) { pr[e] = {std::exp(lg[e] - mx), static_cast<int32_t>(e)}; sum += pr[e].first; }
        for (size_t e = 0; e < NE; ++e) pr[e].first /= sum;
        std::partial_sort(pr.begin(), pr.begin() + static_cast<ptrdiff_t>(K), pr.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        float wsum = 0.0f;
        for (size_t k = 0; k < K; ++k) wsum += pr[k].first;
        const float w_scale = (cfg_.expert_weights_scale != 0.0f && cfg_.expert_weights_scale != 1.0f)
            ? cfg_.expert_weights_scale : 1.0f;
        for (size_t k = 0; k < K; ++k) {
            moe_sel_[t * K + k] = pr[k].second;
            moe_w_[t * K + k] = (pr[k].first / wsum) * w_scale;
            used[static_cast<size_t>(pr[k].second)] = 1;
        }
    }

    if (moe_cache_.has_spec_pending()) {
        const double tio0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (auto r = moe_cache_.finish_spec(io_, il, &used, timing_.moe_spec_hits); !r) return r.error();
        if (prof) timing_.moe_io_ms += qpc_now_ms(qpf) - tio0;
    }

    moe_gpu_acc_active_ = false;
    moe_cpu_res_active_ = false;
    const bool use_vram_moe = norm_on_gpu && cuda_q35_dec_ && cuda_q35_dec_->moe_vram_slots() > 0;

    struct Grp { size_t e, off, m; };
    std::vector<Grp> grps;
    std::vector<cuda::CudaQwen35Decoder::MoeGpuGroup> gpu_grps;
    std::vector<int32_t> gpu_tok, gpu_tok_slots;
    std::vector<float> gpu_wts;
    grps.reserve(M * K);
    moe_tok_.clear();
    std::vector<float> wts;
    wts.reserve(M * K);
    std::vector<uint32_t> gpu_tok_cnt;
    if (use_vram_moe) {
        gpu_grps.reserve(M * K);
        gpu_tok.reserve(M * K);
        gpu_wts.reserve(M * K);
        gpu_tok_slots.assign(M * K, -1);
        gpu_tok_cnt.assign(M, 0);
    }
    for (size_t e = 0; e < NE; ++e) {
        if (!used[e]) continue;
        if (use_vram_moe && cuda_q35_dec_->moe_expert_resident(il, static_cast<uint32_t>(e))) {
            const uint32_t off = static_cast<uint32_t>(gpu_tok.size());
            for (size_t t = 0; t < M; ++t) {
                for (size_t k = 0; k < K; ++k) {
                    if (moe_sel_[t * K + k] == static_cast<int32_t>(e)) {
                        const int32_t slot = static_cast<int32_t>(gpu_tok.size());
                        gpu_tok.push_back(static_cast<int32_t>(t));
                        gpu_wts.push_back(moe_w_[t * K + k]);
                        gpu_tok_slots[t * K + gpu_tok_cnt[t]++] = slot;
                    }
                }
            }
            const uint32_t gm = static_cast<uint32_t>(gpu_tok.size()) - off;
            if (gm > 0) gpu_grps.push_back({static_cast<uint32_t>(e), off, gm});
            if (prof) timing_.moe_hits += 1;
            continue;
        }
        const size_t off = moe_tok_.size();
        for (size_t t = 0; t < M; ++t) {
            for (size_t k = 0; k < K; ++k) {
                if (moe_sel_[t * K + k] == static_cast<int32_t>(e)) {
                    moe_tok_.push_back(static_cast<int32_t>(t));
                    wts.push_back(moe_w_[t * K + k]);
                }
            }
        }
        if (moe_tok_.size() > off) grps.push_back({e, off, moe_tok_.size() - off});
    }
    if (!gpu_grps.empty()) {
        if (auto gr = cuda_q35_dec_->moe_launch_gpu_experts(
                il, static_cast<uint32_t>(M), gpu_grps.data(), gpu_grps.size(),
                static_cast<uint32_t>(gpu_tok.size()), gpu_tok.data(), gpu_wts.data(),
                gpu_tok_slots.data(), static_cast<uint32_t>(K)); !gr) {
            return gr.error();
        }
        moe_gpu_acc_active_ = true;
    }
    const size_t R = moe_tok_.size();
    const size_t n_grps = grps.size();
    const bool has_shexp = !norm_on_gpu && (L.ffn_up_shexp.bytes > 0 && L.ffn_gate_shexp.bytes > 0 && L.ffn_down_shexp.bytes > 0);
    if (n_grps == 0 && !has_shexp) {
        return {};
    }
    residual_.assign(M * E, 0.0f);
    if (n_grps > 0) {
        moe_g_.resize(R * F);
        moe_u_.resize(R * F);
        moe_y_.resize(R * E);
    }

    // IQ4_XS reads the same Q8_K activations as the K-quants, so it rides the fused multi-target path too.
    auto kq_like = [](GGMLType t) { return is_kquant(t) || t == GGMLType::IQ4_XS; };
    const bool all_kq = kq_like(L.ffn_gate_exps.type) && kq_like(L.ffn_up_exps.type) && kq_like(L.ffn_down_exps.type) &&
                        L.ffn_gate_exps.rows % 8 == 0 && L.ffn_down_exps.rows % 8 == 0;

    std::vector<const Q8ActBatch*> grp_in_acts(n_grps, nullptr);
    if (n_grps > 0) {
        if (all_kq) {
            prepare_act_kq(act_mode_, pool_, norm_buf_.data(), moe_norm_q8_, M, E, false, cfg_.hdmd_block_size, nullptr);
            if (M == 1) {
                if (jit_.kq_nt_max > 0) ensure_kq_rl(pool_, moe_norm_q8_, jit_.kq_nt_max);
                for (size_t gi = 0; gi < n_grps; ++gi) grp_in_acts[gi] = &moe_norm_q8_;
            } else {
                if (moe_acts_.size() < n_grps) moe_acts_.resize(n_grps);
                std::vector<KqGatherGroup> gg(n_grps);
                for (size_t gi = 0; gi < n_grps; ++gi) {
                    gg[gi] = {moe_tok_.data() + grps[gi].off, 0, grps[gi].m, &moe_acts_[gi]};
                    grp_in_acts[gi] = &moe_acts_[gi];
                }
                gather_q8k_groups_rl(pool_, moe_norm_q8_, jit_.kq_nt_max, gg.data(), n_grps);
            }
        } else {
            prepare_act_kq(act_mode_, pool_, norm_buf_.data(), moe_act_, M, E, false, cfg_.hdmd_block_size, nullptr);
        }
    }
    bool shexp_done = false;
    auto run_shared_expert = [&]() {
        if (!has_shexp || shexp_done) return;
        shexp_done = true;
        moe_shexp_g_.resize(M);
        if (L.ffn_gate_inp_shexp.bytes > 0) {
            for (size_t t = 0; t < M; ++t) {
                const float* x = norm_buf_.data() + t * E;
                float dot = 0.0f;
                if (L.ffn_gate_inp_shexp.type == GGMLType::F32) {
                    const float* w = reinterpret_cast<const float*>(L.ffn_gate_inp_shexp.ptr);
                    __m256 acc = _mm256_setzero_ps();
                    size_t c = 0;
                    for (; c + 8 <= E; c += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(w + c), _mm256_loadu_ps(x + c), acc);
                    dot = hsum256_local(acc);
                    for (; c < E; ++c) dot = std::fmaf(w[c], x[c], dot);
                } else if (L.ffn_gate_inp_shexp.type == GGMLType::BF16) {
                    const uint16_t* w = reinterpret_cast<const uint16_t*>(L.ffn_gate_inp_shexp.ptr);
                    for (size_t c = 0; c < E; ++c) {
                        uint32_t u = static_cast<uint32_t>(w[c]) << 16;
                        float wf; std::memcpy(&wf, &u, 4);
                        dot = std::fmaf(wf, x[c], dot);
                    }
                } else {
                    const uint16_t* w = reinterpret_cast<const uint16_t*>(L.ffn_gate_inp_shexp.ptr);
                    for (size_t c = 0; c < E; ++c) dot = std::fmaf(fp16_to_fp32(w[c]), x[c], dot);
                }
                moe_shexp_g_[t] = 1.0f / (1.0f + std::exp(-dot));
            }
        } else {
            std::fill(moe_shexp_g_.begin(), moe_shexp_g_.end(), 1.0f);
        }
        const size_t F_sh = static_cast<size_t>(L.ffn_gate_shexp.rows);
        const bool reuse_moe_norm = (all_kq && M == 1 && is_kquant(L.ffn_gate_shexp.type) && is_kquant(L.ffn_up_shexp.type));
        const Q8ActBatch* sh_in = nullptr;
        if (reuse_moe_norm) {
            sh_in = &moe_norm_q8_;
        } else {
            prepare_act_kq(act_mode_, pool_, norm_buf_.data(), q8_act_, M, E, L.ffn_gate_shexp.hadamard,
                           cfg_.hdmd_block_size, signs_for(E));
            sh_in = &q8_act_;
        }
        ffn_buf_.resize((std::max)(ffn_buf_.size(), M * F_sh));
        ffn_swiglu_qweight(jit_, pool_, L.ffn_gate_shexp, L.ffn_up_shexp, *sh_in, ffn_buf_.data(), gpu_.get(), true);
        prepare_act_kq(act_mode_, pool_, ffn_buf_.data(), q8_act_, M, F_sh, L.ffn_down_shexp.hadamard,
                       cfg_.hdmd_block_size, signs_for(F_sh));
        moe_shexp_y_.resize(M * E);
        matmul_qweight(jit_, pool_, L.ffn_down_shexp, q8_act_, moe_shexp_y_.data(), gpu_.get(), true);
    };

    if (moe_down_acts_.size() < n_grps) moe_down_acts_.resize(n_grps);
    uint32_t prom_cnt = 0;
    Result<void> prom_err;

    auto compute_subset = [&](const size_t* sub_idx, size_t n_sub, const uint8_t* const* exp_ptrs) {
        if (n_sub == 0) return;
        const double tc0 = prof ? qpc_now_ms(qpf) : 0.0;
        auto ep = [&](size_t gi, int p) { return exp_ptrs[gi * 3 + p]; };
        if (all_kq) {
            std::vector<KqTarget> tg;
            tg.reserve(n_sub * 2);
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                tg.push_back({ep(gi, 0), grp_in_acts[gi], moe_g_.data() + g.off * F, E, F, L.ffn_gate_exps.type});
                tg.push_back({ep(gi, 1), grp_in_acts[gi], moe_u_.data() + g.off * F, E, F, L.ffn_up_exps.type});
            }
            matmul_kq_multi(pool_, jit_, tg.data(), tg.size());
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                vec_mul_silu_f32_avx2(moe_u_.data() + g.off * F, moe_g_.data() + g.off * F, g.m * F);
            }
            tg.clear();
            if (n_sub == 1) {
                const size_t gi = sub_idx[0];
                const Grp& g = grps[gi];
                prepare_act_kq(act_mode_, pool_, moe_u_.data() + g.off * F, moe_down_acts_[gi], g.m, F, false, cfg_.hdmd_block_size, nullptr);
                tg.push_back({ep(gi, 2), &moe_down_acts_[gi], moe_y_.data() + g.off * E, F, E, L.ffn_down_exps.type});
            } else if (n_sub == n_grps) {
                prepare_act_kq(act_mode_, pool_, moe_u_.data(), moe_down_q8_, R, F, false, cfg_.hdmd_block_size, nullptr);
                std::vector<KqGatherGroup> gg(n_grps);
                for (size_t gi = 0; gi < n_grps; ++gi) {
                    gg[gi] = {nullptr, grps[gi].off, grps[gi].m, &moe_down_acts_[gi]};
                    tg.push_back({ep(gi, 2), &moe_down_acts_[gi], moe_y_.data() + grps[gi].off * E, F, E, L.ffn_down_exps.type});
                }
                gather_q8k_groups_rl(pool_, moe_down_q8_, jit_.kq_nt_max, gg.data(), n_grps);
            } else {
                size_t sub_rows = 0;
                for (size_t k = 0; k < n_sub; ++k) sub_rows += grps[sub_idx[k]].m;
                moe_sub_u_.resize(sub_rows * F);
                std::vector<KqGatherGroup> gg;
                gg.reserve(n_sub);
                size_t cur_off = 0;
                for (size_t k = 0; k < n_sub; ++k) {
                    const size_t gi = sub_idx[k];
                    const Grp& g = grps[gi];
                    std::memcpy(moe_sub_u_.data() + cur_off * F, moe_u_.data() + g.off * F, g.m * F * sizeof(float));
                    gg.push_back({nullptr, cur_off, g.m, &moe_down_acts_[gi]});
                    tg.push_back({ep(gi, 2), &moe_down_acts_[gi], moe_y_.data() + g.off * E, F, E, L.ffn_down_exps.type});
                    cur_off += g.m;
                }
                prepare_act_kq(act_mode_, pool_, moe_sub_u_.data(), moe_down_q8_, sub_rows, F, false, cfg_.hdmd_block_size, nullptr);
                gather_q8k_groups_rl(pool_, moe_down_q8_, jit_.kq_nt_max, gg.data(), gg.size());
            }
            matmul_kq_multi(pool_, jit_, tg.data(), tg.size());
        } else {
            for (size_t k = 0; k < n_sub; ++k) {
                const size_t gi = sub_idx[k];
                const Grp& g = grps[gi];
                auto view = [&](const Qwen35TensorRef& ref, const uint8_t* p) {
                    Qwen35TensorRef v = ref; v.ptr = p; return v;
                };
                if (M == 1) {
                    matmul_qweight(jit_, pool_, view(L.ffn_gate_exps, ep(gi, 0)), moe_act_, moe_g_.data() + g.off * F);
                    matmul_qweight(jit_, pool_, view(L.ffn_up_exps,   ep(gi, 1)), moe_act_, moe_u_.data() + g.off * F);
                    vec_mul_silu_f32_avx2(moe_u_.data() + g.off * F, moe_g_.data() + g.off * F, g.m * F);
                    prepare_act_kq(act_mode_, pool_, moe_u_.data() + g.off * F, moe_down_acts_[gi], g.m, F, false, cfg_.hdmd_block_size, nullptr);
                    matmul_qweight(jit_, pool_, view(L.ffn_down_exps, ep(gi, 2)), moe_down_acts_[gi], moe_y_.data() + g.off * E);
                } else {
                    moe_x_.resize(g.m * E);
                    for (size_t j = 0; j < g.m; ++j) {
                        std::memcpy(moe_x_.data() + j * E, norm_buf_.data() + moe_tok_[g.off + j] * E, E * sizeof(float));
                    }
                    prepare_act_kq(act_mode_, pool_, moe_x_.data(), moe_down_acts_[gi], g.m, E, false, cfg_.hdmd_block_size, nullptr);
                    matmul_qweight(jit_, pool_, view(L.ffn_gate_exps, ep(gi, 0)), moe_down_acts_[gi], moe_g_.data() + g.off * F);
                    matmul_qweight(jit_, pool_, view(L.ffn_up_exps,   ep(gi, 1)), moe_down_acts_[gi], moe_u_.data() + g.off * F);
                    vec_mul_silu_f32_avx2(moe_u_.data() + g.off * F, moe_g_.data() + g.off * F, g.m * F);
                    prepare_act_kq(act_mode_, pool_, moe_u_.data() + g.off * F, moe_down_acts_[gi], g.m, F, false, cfg_.hdmd_block_size, nullptr);
                    matmul_qweight(jit_, pool_, view(L.ffn_down_exps, ep(gi, 2)), moe_down_acts_[gi], moe_y_.data() + g.off * E);
                }
            }
        }
        if (prof) timing_.moe_compute_ms += qpc_now_ms(qpf) - tc0;
        if (use_vram_moe && prom_err) {
            const uint32_t prom_cap = (M == 1) ? 1u : 24u;
            for (size_t k = 0; k < n_sub && prom_cnt < prom_cap; ++k) {
                const size_t gi = sub_idx[k];
                const uint32_t exp_id = static_cast<uint32_t>(grps[gi].e);
                if (cuda_q35_dec_->moe_expert_should_promote(il, exp_id)) {
                    prom_err = cuda_q35_dec_->moe_promote_expert(il, exp_id, ep(gi, 0), ep(gi, 1), ep(gi, 2));
                    if (!prom_err) break;
                    ++prom_cnt;
                }
            }
        }
    };

    if (n_grps == 0) {
    } else if (!moe_cache_.enabled() || layer_groups_[il].residency == LayerResidency::PinnedHot) {
        if (layer_groups_[il].residency == LayerResidency::MappedFile) {
            for (const Grp& g : grps) {
                for (const Qwen35TensorRef* w : {&L.ffn_gate_exps, &L.ffn_up_exps, &L.ffn_down_exps}) {
                    prefetch_va_range(w->ptr + g.e * w->expert_stride, static_cast<size_t>(w->expert_stride));
                }
            }
        }
        std::vector<size_t> all_idx(n_grps);
        std::vector<const uint8_t*> ptrs(n_grps * 3, nullptr);
        for (size_t gi = 0; gi < n_grps; ++gi) {
            const size_t e = grps[gi].e;
            ptrs[gi * 3 + 0] = L.ffn_gate_exps.ptr + e * L.ffn_gate_exps.expert_stride;
            ptrs[gi * 3 + 1] = L.ffn_up_exps.ptr   + e * L.ffn_up_exps.expert_stride;
            ptrs[gi * 3 + 2] = L.ffn_down_exps.ptr + e * L.ffn_down_exps.expert_stride;
            all_idx[gi] = gi;
        }
        compute_subset(all_idx.data(), all_idx.size(), ptrs.data());
    } else {
        struct CbCtx { decltype(compute_subset)* cmp; decltype(run_shared_expert)* sh; };
        CbCtx cctx{&compute_subset, &run_shared_expert};
        MoERunCallbacks cb{
            [](void* ctx, const size_t* gi, size_t n, const uint8_t* const* ptrs) {
                (*static_cast<CbCtx*>(ctx)->cmp)(gi, n, ptrs);
            },
            [](void* ctx) { (*static_cast<CbCtx*>(ctx)->sh)(); },
            &cctx
        };
        std::vector<uint32_t> grp_experts(n_grps);
        for (size_t gi = 0; gi < n_grps; ++gi) grp_experts[gi] = static_cast<uint32_t>(grps[gi].e);
        if (auto r = moe_cache_.dispatch_layer(io_, moe_fd_, il, M, grp_experts.data(), n_grps, cb,
                                               prof, qpf, timing_.moe_hits, timing_.moe_misses, timing_.moe_io_ms); !r) {
            return r.error();
        }
    }

    if (!prom_err) return prom_err.error();
    run_shared_expert();
    if (n_grps > 0) {
        for (size_t j = 0; j < R; ++j) {
            vec_fmadd_scalar_avx2(residual_.data() + moe_tok_[j] * E, moe_y_.data() + j * E, wts[j], E);
        }
    }
    if (has_shexp) {
        for (size_t t = 0; t < M; ++t) {
            vec_fmadd_scalar_avx2(residual_.data() + t * E, moe_shexp_y_.data() + t * E, moe_shexp_g_[t], E);
        }
    }
    if (n_grps > 0 || has_shexp) {
        if (norm_on_gpu) moe_cpu_res_active_ = true;
        else add_inplace_avx2(&pool_, hidden_.data(), residual_.data(), M * E);
    }
    return {};
}

Result<void> Qwen35Model::eval_moe_cuda_chunk(const float* embd, uint32_t m, uint32_t pos0,
                                              bool compute_logits, bool all_token_logits,
                                              float* logits_out, uint32_t* argmax_out,
                                              bool prof, uint64_t qpf, uint32_t pf0) {
    if (auto r = cuda_q35_dec_->moe_begin_eval(embd, m, pos0); !r) return r;
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const double tl0 = prof ? qpc_now_ms(qpf) : 0.0;
        const double ta0 = tl0;
        if (auto r = cuda_q35_dec_->moe_attn_step(il, m, pos0, norm_buf_.data()); !r) return r;
        const double tf0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (prof) {
            if (layers_[il].is_recr) timing_.decode_gdn_ms += tf0 - ta0;
            else timing_.decode_attn_ms += tf0 - ta0;
        }
        if (auto fr = run_moe_ffn(il, m, true); !fr) return fr;
        if (auto cr = cuda_q35_dec_->moe_ffn_commit(il, m, moe_cpu_res_active_ ? residual_.data() : nullptr, moe_gpu_acc_active_, compute_logits); !cr) return cr;
        if (prof) {
            const double dt_now = qpc_now_ms(qpf);
            timing_.decode_ffn_ms += dt_now - tf0;
            if (layer_groups_[il].residency == LayerResidency::PinnedHot) timing_.pin_layers_ms += dt_now - tl0;
            else timing_.map_layers_ms += dt_now - tl0;
        }
    }
    if (compute_logits) {
        const double tlm0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (auto r = cuda_q35_dec_->moe_finish_head(m, logits_out, all_token_logits, argmax_out); !r) return r;
        if (prof) timing_.decode_lm_head_ms += qpc_now_ms(qpf) - tlm0;
    }
    if (prof) {
        PROCESS_MEMORY_COUNTERS pmc{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            timing_.eval_page_faults += (pmc.PageFaultCount - pf0);
        }
    }
    return {};
}

Result<void> Qwen35Model::run_ffn_layer(uint32_t il, size_t M) {
    if (layers_[il].is_moe) {
        return run_moe_ffn(il, M);
    }
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd;
    const size_t F = cfg_.n_ff;
    set_layer_lora(il);

    const bool st_w = (layer_groups_[il].residency != LayerResidency::StreamedIoRing);
    if (!pre_normed_) {
        rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(L.post_attention_norm.ptr),
                          norm_buf_.data(), M, E, cfg_.rms_eps);
    }
    prepare_act_kq(act_mode_, pool_, norm_buf_.data(), q8_act_, M, E, L.ffn_gate.hadamard,
                               cfg_.hdmd_block_size, signs_for(E));
    ffn_buf_.resize(M * F);
    if (loop_has(LoopLoraTarget::Up) || loop_has(LoopLoraTarget::Gate)) {
        // up = W_up x + LoRA(x), so gate and up are computed separately, then out = silu(gate) * up.
        ffn_gate_buf_.resize(M * F);
        const Qwen35TensorRef ws[2]{L.ffn_gate, L.ffn_up};
        float* outs[2]{ffn_gate_buf_.data(), ffn_buf_.data()};
        matmul_qweight_multi(jit_, pool_, ws, outs, 2, q8_act_, gpu_.get(), st_w);
        loop_lora(LoopLoraTarget::Up, norm_buf_.data(), E, ffn_buf_.data(), F, M);
        loop_lora(LoopLoraTarget::Gate, norm_buf_.data(), E, ffn_gate_buf_.data(), F, M);
        for (size_t t = 0; t < M; ++t) vec_mul_silu_f32_avx2(ffn_buf_.data() + t * F, ffn_gate_buf_.data() + t * F, F);
    } else {
        ffn_swiglu_qweight(jit_, pool_, L.ffn_gate, L.ffn_up, q8_act_, ffn_buf_.data(), gpu_.get(), st_w);
    }

    prepare_act_kq(act_mode_, pool_, ffn_buf_.data(), q8_act_, M, F, L.ffn_down.hadamard,
                               cfg_.hdmd_block_size, signs_for(F));
    matmul_qweight(jit_, pool_, L.ffn_down, q8_act_, residual_.data(), gpu_.get(), st_w);
    if (any_lora()) loop_lora(LoopLoraTarget::Down, ffn_buf_.data(), F, residual_.data(), E, M);
    add_inplace_avx2(&pool_, hidden_.data(), residual_.data(), M * E);
    return {};
}

uint64_t Qwen35Model::cuda_dispatch_count() const {
    const uint64_t dec_d = (cuda_dec_ && cuda_dec_->ready()) ? cuda_dec_->dispatches()
                         : ((cuda_q35_dec_ && cuda_q35_dec_->ready()) ? cuda_q35_dec_->dispatches() : 0);
    return dec_d + (gpu_ && gpu_->using_cuda() ? gpu_->dispatch_count() : 0);
}
uint64_t Qwen35Model::cuda_cached_weight_bytes() const {
    const uint64_t dec_b = (cuda_dec_ && cuda_dec_->ready()) ? cuda_dec_->allocated_bytes()
                         : ((cuda_q35_dec_ && cuda_q35_dec_->ready()) ? cuda_q35_dec_->allocated_bytes() : 0);
    return dec_b + (gpu_ && gpu_->using_cuda() ? gpu_->cuda()->cached_weight_bytes() : 0);
}

void Qwen35Model::run_lm_head(const Qwen35TensorRef& head_w, const float* hidden_vec, float* out_logits) {
    const size_t E = cfg_.n_embd;
    prepare_act_kq(act_mode_, pool_, hidden_vec, q8_act_, 1, E, head_w.hadamard,
                               cfg_.hdmd_block_size, signs_for(E));
    matmul_qweight(jit_, pool_, head_w, q8_act_, out_logits, gpu_.get());
}

void Qwen35Model::maybe_shrink_moe_cache() {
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

namespace {
// Grouped RMSNorm over [rows = M * hc][E]: each stream normalized on its own, scaled by its slice w[s*E ..].
void grouped_rmsnorm(ComputePool& pool, const float* x, const float* w, float* y, size_t M, size_t hc, size_t E, float eps) {
    const size_t rows = M * hc;
    auto body = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t r = b; r < e; ++r) rmsnorm_f32_avx2(x + r * E, w + (r % hc) * E, y + r * E, E, eps);
    };
    if (rows >= 8 && pool.num_threads() > 1) pool.parallel_for_range(rows, 1, body);
    else body(0, rows, 0);
}
} // namespace

void Qwen35Model::final_norm(const float* in, float* out, size_t n) {
    const size_t E = cfg_.n_embd;
    if (cfg_.hc > 0) { // the trunk already ended in the head mix, which is the output norm
        if (in != out) std::memcpy(out, in, n * E * sizeof(float));
        return;
    }
    rmsnorm_batch_f32(pool_, in, reinterpret_cast<const float*>(output_norm_.ptr), out, n, E, cfg_.rms_eps);
}

// Hyper-connection mix (Qwen4): xn = grouped RMSNorm of the streams; [lo | inject] = W_down xn / hc;
// gate = W_up silu(lo); block input = mean over streams of xn * sigmoid(gate).
void Qwen35Model::hc_mix(size_t M, const Qwen35TensorRef& w_norm, const Qwen35TensorRef& w_down,
                         const Qwen35TensorRef& w_up, bool inject) {
    const size_t E = cfg_.n_embd, H = cfg_.hc, HE = H * E, R = cfg_.hc_low_rank;
    const size_t D = static_cast<size_t>(w_down.rows); // R, or R + H with the inject rows
    hc_xn_.resize(M * HE);
    hc_lo_.resize(M * D);
    hc_loc_.resize(M * R);
    hc_gate_.resize(M * HE);
    grouped_rmsnorm(pool_, hc_res_.data(), reinterpret_cast<const float*>(w_norm.ptr), hc_xn_.data(), M, H, E, cfg_.rms_eps);
    prepare_act_kq(act_mode_, pool_, hc_xn_.data(), hc_act_, M, HE, false, cfg_.hdmd_block_size, nullptr);
    matmul_qweight(jit_, pool_, w_down, hc_act_, hc_lo_.data());
    const float inv_h = 1.0f / static_cast<float>(H);
    if (inject) hc_inject_.resize(M * H);
    for (size_t t = 0; t < M; ++t) {
        const float* lo = hc_lo_.data() + t * D;
        float* lc = hc_loc_.data() + t * R;
        for (size_t i = 0; i < R; ++i) lc[i] = silu_f32(lo[i] * inv_h);
        if (inject) for (size_t s = 0; s < H; ++s) hc_inject_[t * H + s] = lo[R + s] * inv_h;
    }
    prepare_act_kq(act_mode_, pool_, hc_loc_.data(), hc_act_, M, R, false, cfg_.hdmd_block_size, nullptr);
    matmul_qweight(jit_, pool_, w_up, hc_act_, hc_gate_.data());
    norm_buf_.resize((std::max)(norm_buf_.size(), M * E));
    auto body = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            float* xn = hc_xn_.data() + t * HE;
            vec_mul_sigmoid_f32_avx2(xn, hc_gate_.data() + t * HE, HE);
            float* out = norm_buf_.data() + t * E;
            for (size_t i = 0; i < E; ++i) {
                float acc = xn[i];
                for (size_t s = 1; s < H; ++s) acc += xn[s * E + i];
                out[i] = acc * inv_h;
            }
        }
    };
    if (M >= 2 && pool_.num_threads() > 1) pool_.parallel_for_range(M, 1, body);
    else body(0, M, 0);
}

void Qwen35Model::hc_combine(size_t M) {
    const size_t E = cfg_.n_embd, H = cfg_.hc;
    auto body = [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t t = b; t < e; ++t) {
            const float* out = hidden_.data() + t * E;
            for (size_t s = 0; s < H; ++s) {
                const float w = 2.0f * sigmoid_f32(hc_inject_[t * H + s]);
                vec_fmadd_scalar_avx2(hc_res_.data() + (t * H + s) * E, out, w, E);
            }
        }
    };
    if (M >= 2 && pool_.num_threads() > 1) pool_.parallel_for_range(M, 1, body);
    else body(0, M, 0);
}

// PLE (Qwen4 n-gram hash embeddings, see llama.cpp qwen4exp build_ple): each token gathers ple_n_heads rows of the
// shared table (rows picked by hashes of the token and its 1..ngram-1 predecessors; an EOS cuts the window), projects
// them to a key and a value, gates the value per stream by sign(s)*sqrt|s| of the key/stream similarity, and adds the
// gated value plus a depthwise causal conv (dilated by ngram) of its normalization to every stream.
Result<void> Qwen35Model::run_ple(uint32_t il, size_t M) {
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd, H = cfg_.hc, HE = H * E;
    const size_t NG = cfg_.ple_ngram, NP = NG - 1, NH = cfg_.ple_n_heads, PD = cfg_.ple_dim, PER = cfg_.ple_heads_per_ngram;
    const size_t K = cfg_.ple_conv_kernel, dil = NG, hist = (K - 1) * dil;
    const int64_t eos = cfg_.ple_eos;
    const int32_t lr = recr_slot(il);
    if (lr < 0 || !cur_tokens_) return fail("PLE: no state slot / tokens");
    auto state_of = [&](size_t t) -> float* {
        float* base = multi_ ? rows_[t].conv : recr_conv_;
        return base + static_cast<size_t>(lr) * recr_conv_layer_elems_ + ple_state_off_;
    };

    // 1. Row indices.
    ple_rows_.resize(M * NH);
    for (size_t t = 0; t < M; ++t) {
        const float* prev = state_of(t) + hist * HE; // most recent first, id + 1 (0 = none)
        int64_t ctx[8]{};
        ctx[0] = cur_tokens_[t];
        bool cut = false;
        for (size_t s = 1; s < NG; ++s) {
            int64_t tk = -1;
            if (!cut) {
                if (!multi_ && t >= s) tk = cur_tokens_[t - s];
                else {
                    const size_t back = multi_ ? s : s - t; // 1 = the token just before this eval
                    tk = back <= NP ? static_cast<int64_t>(prev[back - 1]) - 1 : -1;
                }
            }
            cut = cut || tk < 0 || tk == eos;
            ctx[s] = cut ? eos : tk;
        }
        for (size_t n = 2; n <= NG; ++n) {
            uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg_.ple_mult[0];
            for (size_t j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * cfg_.ple_mult[j];
            const size_t base = (n - 2) * PER;
            for (size_t g = 0; g < PER; ++g) {
                const size_t h = base + g;
                ple_rows_[t * NH + h] = static_cast<int32_t>(mixed % cfg_.ple_head_vocab[h] + cfg_.ple_head_off[h]);
            }
        }
    }

    // 2. Gather (IQ4_NL rows from the mapped table), key / value projections.
    const size_t row_bytes = PD / 32 * 18;
    ple_emb_.resize(M * E);
    pool_.parallel_for_range(M * NH, 4, [&](uint64_t b, uint64_t e, uint32_t) {
        for (uint64_t i = b; i < e; ++i)
            dequantize_row_iq4_nl(ple_table_.ptr + static_cast<uint64_t>(ple_rows_[i]) * row_bytes, ple_emb_.data() + i * PD, PD);
    });
    ple_key_.resize(M * HE);
    ple_val_.resize(M * E);
    prepare_act_kq(3, pool_, ple_emb_.data(), ple_act_, M, E, false, cfg_.hdmd_block_size, nullptr);
    matmul_qweight(jit_, pool_, L.ple_key, ple_act_, ple_key_.data());
    matmul_qweight(jit_, pool_, L.ple_value, ple_act_, ple_val_.data());

    // 3. Per-stream gate.
    ple_q_.resize(M * HE);
    grouped_rmsnorm(pool_, ple_key_.data(), reinterpret_cast<const float*>(L.ple_norm_key.ptr), ple_key_.data(), M, H, E, cfg_.rms_eps);
    grouped_rmsnorm(pool_, hc_res_.data(), reinterpret_cast<const float*>(L.ple_norm_query.ptr), ple_q_.data(), M, H, E, cfg_.rms_eps);
    ple_gated_.resize(M * HE);
    const float inv_sqrt_e = 1.0f / std::sqrt(static_cast<float>(E));
    for (size_t t = 0; t < M; ++t) {
        for (size_t s = 0; s < H; ++s) {
            const float* kk = ple_key_.data() + (t * H + s) * E;
            const float* qq = ple_q_.data() + (t * H + s) * E;
            float dot = 0.0f;
            for (size_t i = 0; i < E; ++i) dot += kk[i] * qq[i];
            const float sc = dot * inv_sqrt_e;
            const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            const float g = sigmoid_f32(sg * std::sqrt((std::max)(std::fabs(sc), 1e-6f)));
            float* gd = ple_gated_.data() + (t * H + s) * E;
            const float* vv = ple_val_.data() + t * E;
            for (size_t i = 0; i < E; ++i) gd[i] = vv[i] * g;
        }
    }

    // 4. Normalize, causal dilated depthwise conv over [history ; new rows], silu, add to the streams.
    const float* cw = ple_conv_w_.data(); // [k][channel]
    auto conv_row = [&](const float* pad, size_t t, float* res) { // pad rows: hist + t + 1 rows; output for row hist+t
        for (size_t c = 0; c < HE; ++c) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) acc += cw[k * HE + c] * pad[(t + k * dil) * HE + c];
            res[c] += silu_f32(acc);
        }
    };
    if (!multi_) {
        ple_pad_.resize((hist + M) * HE);
        float* st = state_of(0);
        std::memcpy(ple_pad_.data(), st, hist * HE * sizeof(float));
        grouped_rmsnorm(pool_, ple_gated_.data(), reinterpret_cast<const float*>(L.ple_norm_conv.ptr),
                        ple_pad_.data() + hist * HE, M, H, E, cfg_.rms_eps);
        pool_.parallel_for_range(M, 1, [&](uint64_t b, uint64_t e, uint32_t) {
            for (uint64_t t = b; t < e; ++t) {
                float* res = hc_res_.data() + t * HE;
                add_inplace_avx2(nullptr, res, ple_gated_.data() + t * HE, HE);
                conv_row(ple_pad_.data(), t, res);
            }
        });
        std::memcpy(st, ple_pad_.data() + M * HE, hist * HE * sizeof(float));
        float* prev = st + hist * HE;
        std::vector<float> old(prev, prev + NP);
        for (size_t j = 0; j < NP; ++j) // j = 0: the last token
            prev[j] = (j < M) ? static_cast<float>(cur_tokens_[M - 1 - j] + 1) : old[j - M];
    } else {
        ple_pad_.resize((hist + 1) * HE);
        for (size_t t = 0; t < M; ++t) {
            float* st = state_of(t);
            std::memcpy(ple_pad_.data(), st, hist * HE * sizeof(float));
            grouped_rmsnorm(pool_, ple_gated_.data() + t * HE, reinterpret_cast<const float*>(L.ple_norm_conv.ptr),
                            ple_pad_.data() + hist * HE, 1, H, E, cfg_.rms_eps);
            float* res = hc_res_.data() + t * HE;
            add_inplace_avx2(nullptr, res, ple_gated_.data() + t * HE, HE);
            conv_row(ple_pad_.data(), 0, res);
            std::memcpy(st, ple_pad_.data() + HE, hist * HE * sizeof(float));
            float* prev = st + hist * HE;
            for (size_t j = NP; j-- > 1;) prev[j] = prev[j - 1];
            prev[0] = static_cast<float>(cur_tokens_[t] + 1);
        }
    }
    return {};
}

// Trunk with hyper-connections (Qwen4): hidden_ holds the embeddings on entry and the final mixed (normed) state on exit.
void Qwen35Model::ple_commit_prefix(size_t k) {
    // run_ple left [old history ; the normed rows of every token] in ple_pad_ (single sequence).
    const size_t E = cfg_.n_embd, HE = size_t(cfg_.hc) * E, NP = cfg_.ple_ngram - 1;
    const size_t hist = (cfg_.ple_conv_kernel - 1) * cfg_.ple_ngram;
    const int32_t lr = recr_slot(static_cast<uint32_t>(cfg_.ple_layer));
    if (lr < 0 || k == 0 || !cur_tokens_ || ple_pad_.size() < (hist + k) * HE) return;
    float* st = recr_conv_ + static_cast<size_t>(lr) * recr_conv_layer_elems_ + ple_state_off_;
    std::memcpy(st, ple_pad_.data() + k * HE, hist * HE * sizeof(float));
    float* prev = st + hist * HE;
    std::vector<float> old(prev, prev + NP);
    for (size_t j = 0; j < NP; ++j) prev[j] = (j < k) ? static_cast<float>(cur_tokens_[k - 1 - j] + 1) : old[j - k];
}

Result<void> Qwen35Model::run_trunk_hc(size_t n_tokens, uint32_t pos0, bool deferred, bool prof, uint64_t qpf) {
    const size_t E = cfg_.n_embd, H = cfg_.hc, M = n_tokens;
    hc_res_.resize(M * H * E);
    for (size_t t = 0; t < M; ++t)
        for (size_t s = 0; s < H; ++s) std::memcpy(hc_res_.data() + (t * H + s) * E, hidden_.data() + t * E, E * sizeof(float));
    struct PreNormed { bool& f; PreNormed(bool& x) : f(x) { f = true; } ~PreNormed() { f = false; } } pre_on{pre_normed_};
    cur_pass_ = 0;
    cur_lada_ = nullptr;
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const auto& L = layers_[il];
        const double tl0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (layer_groups_[il].residency == LayerResidency::StreamedIoRing) {
            const uint8_t* s_base = nullptr;
            if (auto r = ensure_stream_layer_loaded(il, static_cast<int>(il & 1u), s_base); !r) return r.error();
            if (prof) timing_.decode_stream_io_ms += qpc_now_ms(qpf) - tl0;
        }
        const double ta0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (static_cast<int32_t>(il) == cfg_.ple_layer) {
            if (auto r = run_ple(il, M); !r) return r;
        }
        hc_mix(M, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
        std::fill(hidden_.begin(), hidden_.begin() + M * E, 0.0f);
        if (L.is_recr) {
            if (deferred) {
                const size_t lr = static_cast<size_t>(recr_slot(il));
                run_gdn_layer(il, M, true, nullptr,
                              replay_qkv_.data() + lr * M * cfg_.ssm_conv_channels,
                              replay_g_.data()   + lr * M * cfg_.ssm_dt_rank,
                              replay_beta_.data()+ lr * M * cfg_.ssm_dt_rank);
            } else {
                run_gdn_layer(il, M, false, nullptr, nullptr, nullptr, nullptr);
            }
            if (prof) timing_.decode_gdn_ms += qpc_now_ms(qpf) - ta0;
        } else {
            run_full_attn_layer(il, M, pos0, false);
            if (prof) timing_.decode_attn_ms += qpc_now_ms(qpf) - ta0;
        }
        hc_combine(M);
        const double tf0 = prof ? qpc_now_ms(qpf) : 0.0;
        hc_mix(M, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
        std::fill(hidden_.begin(), hidden_.begin() + M * E, 0.0f);
        if (auto fr = run_ffn_layer(il, M); !fr) return fr.error();
        hc_combine(M);
        if (prof) {
            const double dt_now = qpc_now_ms(qpf);
            timing_.decode_ffn_ms += dt_now - tf0;
            if (layer_groups_[il].residency == LayerResidency::PinnedHot) timing_.pin_layers_ms += dt_now - tl0;
            else timing_.map_layers_ms += dt_now - tl0;
        }
    }
    hc_mix(M, output_hc_norm_, output_hc_down_, output_hc_up_, false);
    std::memcpy(hidden_.data(), norm_buf_.data(), M * E * sizeof(float));
    return {};
}

void Qwen35Model::native_loop_norm(size_t n_tokens) {
    if (cfg_.skip_loop_final_norm) return;
    const size_t E = cfg_.n_embd;
    norm_buf_.resize((std::max)(norm_buf_.size(), n_tokens * E));
    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(output_norm_.ptr), norm_buf_.data(),
                      n_tokens, E, cfg_.rms_eps);
    std::memcpy(hidden_.data(), norm_buf_.data(), n_tokens * E * sizeof(float));
}

// Runs the trunk (all non-MTP layers) over hidden_[n_tokens, E], including the looped-depth schedule.
// deferred = speculative verify: DeltaNet layers write S_work and record replay inputs per state slot.
Result<void> Qwen35Model::run_trunk(size_t n_tokens, uint32_t pos0, bool deferred, bool prof, uint64_t qpf) {
    if (cfg_.hc > 0) return run_trunk_hc(n_tokens, pos0, deferred, prof, qpf);
    const size_t E = cfg_.n_embd;
    auto run_layer = [&](uint32_t il) -> Result<void> {
        if (il + 2 < cfg_.n_layer && !cfg_.moe) prefetch_mapped_layer(il + 2);
        const double tl0 = prof ? qpc_now_ms(qpf) : 0.0;
        const uint8_t* s_base = nullptr;
        if (layer_groups_[il].residency == LayerResidency::StreamedIoRing) {
            if (auto r = ensure_stream_layer_loaded(il, static_cast<int>(il & 1u), s_base); !r) return r.error();
            if (prof) timing_.decode_stream_io_ms += qpc_now_ms(qpf) - tl0;
        }
        const double ta0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (layers_[il].is_recr) {
            if (deferred) {
                const size_t lr = static_cast<size_t>(recr_slot(il));
                run_gdn_layer(il, n_tokens, true, nullptr,
                              replay_qkv_.data() + lr * n_tokens * cfg_.ssm_conv_channels,
                              replay_g_.data()   + lr * n_tokens * cfg_.ssm_dt_rank,
                              replay_beta_.data()+ lr * n_tokens * cfg_.ssm_dt_rank);
            } else {
                run_gdn_layer(il, n_tokens, false, nullptr, nullptr, nullptr, nullptr);
            }
            if (prof) timing_.decode_gdn_ms += qpc_now_ms(qpf) - ta0;
        } else {
            rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                              norm_buf_.data(), n_tokens, E, cfg_.rms_eps);
            run_full_attn_layer(il, n_tokens, pos0, false);
            if (prof) timing_.decode_attn_ms += qpc_now_ms(qpf) - ta0;
        }
        const double tf0 = prof ? qpc_now_ms(qpf) : 0.0;
        if (auto fr = run_ffn_layer(il, n_tokens); !fr) return fr.error();
        if (n_tokens == 1 && cfg_.moe && il + 1 < cfg_.n_layer) {
            moe_spec_prefetch_next(il + 1);
        }
        if (prof) {
            const double dt_now = qpc_now_ms(qpf);
            timing_.decode_ffn_ms += dt_now - tf0;
            if (layer_groups_[il].residency == LayerResidency::PinnedHot) timing_.pin_layers_ms += dt_now - tl0;
            else timing_.map_layers_ms += dt_now - tl0;
        }
        return Result<void>{};
    };

    if (cfg_.n_loops > 1) {
        cur_lada_ = nullptr;
        for (uint32_t p = 0; p < cfg_.n_loops; ++p) {
            cur_pass_ = p;
            for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
                if (auto r = run_layer(il); !r) { cur_pass_ = 0; return r; }
            }
            if (p + 1 < cfg_.n_loops) native_loop_norm(n_tokens);
        }
        cur_pass_ = 0;
    } else if (!loop_ || loop_T_ <= 1) {
        cur_pass_ = 0;
        cur_lada_ = nullptr;
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            if (auto r = run_layer(il); !r) return r;
            if (dflash_capture_) dflash_tap(il, n_tokens);
        }
    } else {
        // Looped depth: prelude -> T core passes (each with its own state slots) -> LoopCD -> coda.
        const auto& lc = loop_->config();
        const size_t ME = n_tokens * E;
        cur_pass_ = 0;
        cur_lada_ = nullptr;
        for (uint32_t il = 0; il < lc.core_start; ++il) {
            if (auto r = run_layer(il); !r) return r;
        }
        loop_anchor_.assign(hidden_.begin(), hidden_.begin() + ME);
        loop_prev_.resize(ME);
        loop_prev2_.resize(ME);
        for (uint32_t p = 0; p < loop_T_; ++p) {
            cur_pass_ = p;
            if (p >= 1) {
                cur_pidx_ = p - 1;
                cur_ridx_ = loop_T_ - 1 - p;
                cur_gated_ = true;
                loop_->workspace_entry(pool_, loop_anchor_.data(), loop_prev_.data(), hidden_.data(), n_tokens, cur_pidx_, cur_ridx_);
            }
            for (uint32_t il = lc.core_start; il < lc.core_end; ++il) {
                if (p >= 1) {
                    cur_lada_ = &loop_->core_layer(il);
                    loop_->mixer(pool_, *cur_lada_, hidden_.data(), loop_prev_.data(), n_tokens, cur_pidx_, cur_ridx_);
                } else {
                    cur_lada_ = nullptr;
                }
                auto r = run_layer(il);
                cur_lada_ = nullptr;
                if (!r) { cur_pass_ = 0; return r; }
            }
            if (p + 1 < loop_T_ || loop_omega_ != 0.0f) loop_prev2_.swap(loop_prev_);
            std::copy(hidden_.begin(), hidden_.begin() + ME, loop_prev_.begin()); // core_outs[p]
        }
        cur_pass_ = 0;
        if (loop_omega_ != 0.0f) {
            LoopAdapter::loop_cd(loop_prev_.data(), loop_prev2_.data(), hidden_.data(), n_tokens, E, loop_omega_);
        }
        cur_gated_ = false;
        for (uint32_t il = lc.core_end; il < cfg_.n_layer; ++il) {
            cur_lada_ = loop_->is_coda_lora(il) ? &loop_->coda_layer(il) : nullptr;
            auto r = run_layer(il);
            cur_lada_ = nullptr;
            if (!r) return r;
        }
    }

    return {};
}

Result<void> Qwen35Model::eval_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                      bool compute_logits, std::vector<float>* capture_h) {
    if (!loaded_) return fail("Model not loaded");
    maybe_shrink_moe_cache();
    if (!in_generate_) { state_tokens_.clear(); state_tokens_valid_ = false; }
    if (n_tokens == 0) return {};
    // Image positions carry negative ids in the cache bookkeeping (derived from the image hash); feed the model
    // their embeddings instead of a token lookup.
    std::vector<int32_t> img_tok;
    if (!images_.empty()) {
        img_tok.assign(tokens, tokens + n_tokens);
        for (int32_t& t : img_tok) if (t < 0) t = image_pad_id_;
        tokens = img_tok.data();
    }
    if (active_sampler_) for (size_t i = 0; i < n_tokens; ++i) active_sampler_->note(pos0 + i, tokens[i]);
    if (pos0 + n_tokens > run_cfg_.max_context) {
        return fail("Sequence exceeds max_context (" + std::to_string(run_cfg_.max_context) + ")");
    }
    if (!gpu_init_attempted_ && n_tokens >= 32) {
        gpu_init_attempted_ = true;
        (void)vk::init_gpu_backend(gpu_, run_cfg_.gpu_mode, jit_, pool_, &load_stats_.gpu_info);
    }

    const bool prof = run_cfg_.profile;
    uint64_t qpf = 0;
    uint32_t pf0 = 0;
    if (prof) {
        LARGE_INTEGER fq{};
        QueryPerformanceFrequency(&fq);
        qpf = static_cast<uint64_t>(fq.QuadPart ? fq.QuadPart : 10000000ll);
        PROCESS_MEMORY_COUNTERS pmc{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) pf0 = pmc.PageFaultCount;
    }

    const size_t E = cfg_.n_embd;
    hidden_.resize(n_tokens * E);
    residual_.resize(n_tokens * E);
    norm_buf_.resize(n_tokens * E);

    if (moe_cache_.has_spec_pending()) {
        if (auto sr = moe_cache_.finish_spec(io_, UINT32_MAX, nullptr, timing_.moe_spec_hits); !sr) return sr.error();
    }
    gpu_argmax_valid_ = false;
    gpu_logits_dirty_ = false;
    if (auto r = lookup_embeddings(tokens, n_tokens, hidden_.data()); !r) return r.error();
    cur_tokens_ = tokens;
    for (const ImageSpan& s : images_) { // image positions take the image's embeddings
        const size_t n = size_t(s.gw) * s.gh;
        const size_t lo = (std::max)(s.pos, size_t(pos0)), hi = (std::min)(s.pos + n, size_t(pos0) + n_tokens);
        for (size_t slot = lo; slot < hi; ++slot)
            std::memcpy(hidden_.data() + (slot - pos0) * E, s.embd.data() + (slot - s.pos) * E, E * sizeof(float));
    }

    if (cuda_q35_dec_ && cuda_q35_dec_->ready() && !capture_h && cuda_q35_dec_->is_moe()) {
        const uint32_t chunk = cuda_q35_dec_->max_prefill_batch();
        if (n_tokens <= chunk) {
            uint32_t* am = (compute_logits && !active_sampler_) ? &gpu_argmax_ : nullptr;
            float* lg = (compute_logits && active_sampler_) ? logits_buf_.data() : nullptr;
            if (auto r = eval_moe_cuda_chunk(hidden_.data(), static_cast<uint32_t>(n_tokens), pos0, compute_logits, false, lg, am, prof, qpf, pf0); !r) return r;
            if (am) { gpu_argmax_valid_ = true; gpu_logits_row_ = 0; gpu_logits_dirty_ = true; }
        } else {
            std::vector<float> all_h = std::move(hidden_);
            for (size_t off = 0; off < n_tokens; off += chunk) {
                const uint32_t mc = static_cast<uint32_t>((std::min)(size_t(chunk), n_tokens - off));
                const uint32_t pcur = pos0 + static_cast<uint32_t>(off);
                const bool last = (off + mc == n_tokens && compute_logits);
                hidden_.resize(size_t(mc) * E);
                uint32_t* am = (last && !active_sampler_) ? &gpu_argmax_ : nullptr;
                float* lg = (last && active_sampler_) ? logits_buf_.data() : nullptr;
                if (auto r = eval_moe_cuda_chunk(all_h.data() + off * E, mc, pcur, last, false, lg, am, prof, qpf, pf0); !r) return r;
                if (am) { gpu_argmax_valid_ = true; gpu_logits_row_ = 0; gpu_logits_dirty_ = true; }
            }
        }
        return {};
    }
    if (cuda_q35_dec_ && cuda_q35_dec_->ready() && !capture_h) {
        auto run_cpu_tail = [&](size_t mc, uint32_t pcur) -> Result<void> {
            for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                const double tl0 = prof ? qpc_now_ms(qpf) : 0.0;
                const double ta0 = tl0;
                if (layers_[il].is_recr) {
                    run_gdn_layer(il, mc, false, nullptr, nullptr, nullptr, nullptr);
                    if (prof) timing_.decode_gdn_ms += qpc_now_ms(qpf) - ta0;
                } else {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), mc, E, cfg_.rms_eps);
                    run_full_attn_layer(il, mc, pcur, false);
                    if (prof) timing_.decode_attn_ms += qpc_now_ms(qpf) - ta0;
                }
                const double tf0 = prof ? qpc_now_ms(qpf) : 0.0;
                if (auto fr = run_ffn_layer(il, mc); !fr) return fr;
                if (prof) {
                    const double dt_now = qpc_now_ms(qpf);
                    timing_.decode_ffn_ms += dt_now - tf0;
                    if (layer_groups_[il].residency == LayerResidency::PinnedHot) timing_.pin_layers_ms += dt_now - tl0;
                    else timing_.map_layers_ms += dt_now - tl0;
                }
            }
            if (prof) {
                PROCESS_MEMORY_COUNTERS pmc{};
                if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
                    timing_.eval_page_faults += (pmc.PageFaultCount - pf0);
                }
            }
            return {};
        };
        if (n_tokens <= cuda::CudaQwen35Decoder::kMaxBatch) {
            const uint32_t m = static_cast<uint32_t>(n_tokens);
            if (cuda_q35_dec_->is_whole_model()) {
                if (!compute_logits) {
                    if (auto r = cuda_q35_dec_->step_batch(hidden_.data(), m, pos0, nullptr, false, nullptr); !r) return r;
                } else if (!active_sampler_) {
                    if (auto r = cuda_q35_dec_->step_batch(hidden_.data(), m, pos0, nullptr, false, &gpu_argmax_); !r) return r;
                    gpu_argmax_valid_ = true;
                    gpu_logits_row_ = 0;
                    gpu_logits_dirty_ = true;
                } else {
                    if (auto r = cuda_q35_dec_->step_batch(hidden_.data(), m, pos0, logits_buf_.data(), false, nullptr); !r) return r;
                }
                return {};
            } else {
                if (auto r = cuda_q35_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                if (auto r = run_cpu_tail(n_tokens, pos0); !r) return r;
                if (compute_logits) {
                    if (!active_sampler_) {
                        if (auto r = cuda_q35_dec_->step_head(hidden_.data(), m, nullptr, false, &gpu_argmax_); !r) return r;
                        gpu_argmax_valid_ = true;
                        gpu_logits_row_ = 0;
                        gpu_logits_dirty_ = true;
                    } else {
                        if (auto r = cuda_q35_dec_->step_head(hidden_.data(), m, logits_buf_.data(), false, nullptr); !r) return r;
                    }
                }
                return {};
            }
        } else {
            std::vector<float> all_h = std::move(hidden_);
            const uint32_t chunk = cuda_q35_dec_->max_prefill_batch();
            const bool whole = cuda_q35_dec_->is_whole_model();
            for (size_t off = 0; off < n_tokens; off += chunk) {
                const uint32_t mc = static_cast<uint32_t>((std::min)(size_t(chunk), n_tokens - off));
                const uint32_t pcur = pos0 + static_cast<uint32_t>(off);
                const bool last_need_logits = (off + mc == n_tokens && compute_logits);
                hidden_.resize(size_t(mc) * E);
                float* out_p = (!whole || last_need_logits) ? hidden_.data() : nullptr;
                if (auto r = cuda_q35_dec_->prefill_prefix(all_h.data() + off * E, mc, pcur, out_p); !r) return r;
                if (!whole) {
                    if (auto r = run_cpu_tail(mc, pcur); !r) return r;
                }
                if (last_need_logits) {
                    const float* h_last = hidden_.data() + size_t(mc - 1u) * E;
                    if (!active_sampler_) {
                        if (auto r = cuda_q35_dec_->step_head(h_last, 1u, nullptr, false, &gpu_argmax_); !r) return r;
                        gpu_argmax_valid_ = true;
                        gpu_logits_row_ = 0;
                        gpu_logits_dirty_ = true;
                    } else {
                        if (auto r = cuda_q35_dec_->step_head(h_last, 1u, logits_buf_.data(), false, nullptr); !r) return r;
                    }
                }
            }
            return {};
        }
    }
    if (cuda_dec_ && cuda_dec_->ready() && !capture_h) {
        if (n_tokens <= cuda::CudaDenseDecoder::kMaxBatch) {
            const uint32_t m = static_cast<uint32_t>(n_tokens);
            if (cuda_dec_->is_whole_model()) {
                if (!compute_logits) {
                    if (auto r = cuda_dec_->step_batch(hidden_.data(), m, pos0, nullptr, false, nullptr); !r) return r;
                } else if (!active_sampler_) {
                    if (auto r = cuda_dec_->step_batch(hidden_.data(), m, pos0, nullptr, false, &gpu_argmax_); !r) return r;
                    gpu_argmax_valid_ = true;
                    gpu_logits_row_ = 0;
                    gpu_logits_dirty_ = true;
                } else {
                    if (auto r = cuda_dec_->step_batch(hidden_.data(), m, pos0, logits_buf_.data(), false, nullptr); !r) return r;
                }
                return {};
            } else {
                if (auto r = cuda_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), n_tokens, E, cfg_.rms_eps);
                    run_full_attn_layer(il, n_tokens, pos0, false);
                    if (auto fr = run_ffn_layer(il, n_tokens); !fr) return fr;
                }
                if (compute_logits) {
                    if (!active_sampler_) {
                        if (auto r = cuda_dec_->step_head(hidden_.data(), m, nullptr, false, &gpu_argmax_); !r) return r;
                        gpu_argmax_valid_ = true;
                        gpu_logits_row_ = 0;
                        gpu_logits_dirty_ = true;
                    } else {
                        if (auto r = cuda_dec_->step_head(hidden_.data(), m, logits_buf_.data(), false, nullptr); !r) return r;
                    }
                }
                return {};
            }
        } else {
            // Chunked GPU prefill (+ CPU tail if prefix offload)
            std::vector<float> all_h = std::move(hidden_);
            const uint32_t chunk = cuda_dec_->max_prefill_batch();
            for (size_t off = 0; off < n_tokens; off += chunk) {
                const uint32_t mc = static_cast<uint32_t>((std::min)(size_t(chunk), n_tokens - off));
                const uint32_t pcur = pos0 + static_cast<uint32_t>(off);
                hidden_.resize(size_t(mc) * E);
                if (auto r = cuda_dec_->prefill_prefix(all_h.data() + off * E, mc, pcur, hidden_.data()); !r) return r;
                for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), mc, E, cfg_.rms_eps);
                    run_full_attn_layer(il, mc, pcur, false);
                    if (auto fr = run_ffn_layer(il, mc); !fr) return fr;
                }
                if (off + mc == n_tokens && compute_logits) {
                    const float* h_last = hidden_.data() + size_t(mc - 1u) * E;
                    if (!active_sampler_) {
                        if (auto r = cuda_dec_->step_head(h_last, 1u, nullptr, false, &gpu_argmax_); !r) return r;
                        gpu_argmax_valid_ = true;
                        gpu_logits_row_ = 0;
                        gpu_logits_dirty_ = true;
                    } else {
                        if (auto r = cuda_dec_->step_head(h_last, 1u, logits_buf_.data(), false, nullptr); !r) return r;
                    }
                }
            }
            return {};
        }
    }

    if (auto r = run_trunk(n_tokens, pos0, false, prof, qpf); !r) return r;

    // Final output_norm across all tokens if capture_h is requested (needed for MTP catch-up!), else final token only
    if (cfg_.hc > 0) { // MTP reads the residual streams before the head mix; hidden_ is already the head output
        const size_t HD = mtp_hd();
        if (capture_h) capture_h->assign(hc_res_.begin(), hc_res_.begin() + static_cast<ptrdiff_t>(n_tokens * HD));
        std::memcpy(last_h_.data(), hidden_.data() + (n_tokens - 1) * E, E * sizeof(float));
        std::memcpy(mtp_seed_h_.data(), hc_res_.data() + (n_tokens - 1) * HD, HD * sizeof(float));
    } else if (capture_h) {
        capture_h->resize(n_tokens * E);
        final_norm(hidden_.data(), capture_h->data(), n_tokens);
        std::memcpy(last_h_.data(), capture_h->data() + (n_tokens - 1) * E, E * sizeof(float));
        if (mtp_prenorm_) std::memcpy(capture_h->data(), hidden_.data(), n_tokens * E * sizeof(float));
    } else if (compute_logits) {
        final_norm(hidden_.data() + (n_tokens - 1) * E, last_h_.data(), 1);
    }
    if ((capture_h || compute_logits) && cfg_.hc == 0) {
        std::memcpy(mtp_seed_h_.data(), mtp_prenorm_ ? hidden_.data() + (n_tokens - 1) * E : last_h_.data(), E * sizeof(float));
    }

    if (compute_logits && output_w_.ptr) {
        const double tlm0 = prof ? qpc_now_ms(qpf) : 0.0;
        run_lm_head(output_w_, last_h_.data(), logits_buf_.data());
        if (prof) timing_.decode_lm_head_ms += qpc_now_ms(qpf) - tlm0;
    }
    if (prof) {
        PROCESS_MEMORY_COUNTERS pmc{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
            timing_.eval_page_faults += (pmc.PageFaultCount - pf0);
        }
    }
    return {};
}

// Replacement MTP head from HF-layout safetensors (BF16/F16/F32). Matrices -> Q8_0 P_ROWPANEL8 (GGUF Q8_0 rounding),
// norms -> F32 (with +1 folded in when stored zero-centered, detected like the Looped-Qwen3.8 mlx-serve plugin:
// > 5% negative values in the probe norms).
Result<void> Qwen35Model::load_mtp_head(const std::wstring& path) {
    auto sf = SafetensorsFile::open(path);
    if (!sf) return fail("--mtp-head: " + sf.error().message);
    std::map<std::string, const SafetensorInfo*, std::less<>> by;
    for (const auto& t : sf->tensors) by[t.name] = &t;
    std::string pfx = by.count("language_model.mtp.fc.weight") ? "language_model.mtp." : "mtp.";
    HANDLE fh = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) return fail("--mtp-head: cannot open file");
    struct Closer { HANDLE h; ~Closer() { CloseHandle(h); } } closer{fh};

    auto read_f32 = [&](const std::string& leaf, std::vector<uint64_t> want, std::vector<float>& out) -> Result<void> {
        auto it = by.find(pfx + leaf);
        if (it == by.end()) return fail("--mtp-head: missing " + pfx + leaf);
        const SafetensorInfo& ti = *it->second;
        if (ti.shape != want) return fail("--mtp-head: " + leaf + " has an unexpected shape for this model");
        uint64_t n = 1;
        for (auto d : want) n *= d;
        const size_t esz = (ti.dtype == "F32") ? 4 : (ti.dtype == "BF16" || ti.dtype == "F16") ? 2 : 0;
        if (esz == 0 || ti.byte_size != n * esz) return fail("--mtp-head: " + leaf + " dtype " + ti.dtype + " not supported");
        std::vector<uint8_t> raw(ti.byte_size);
        LARGE_INTEGER off{};
        off.QuadPart = static_cast<LONGLONG>(ti.data_offset);
        if (!SetFilePointerEx(fh, off, nullptr, FILE_BEGIN)) return fail("--mtp-head: seek failed");
        for (uint64_t done = 0; done < raw.size();) {
            DWORD got = 0;
            const DWORD chunk = static_cast<DWORD>((std::min<uint64_t>)(raw.size() - done, 64ull << 20));
            if (!ReadFile(fh, raw.data() + done, chunk, &got, nullptr) || got == 0) return fail("--mtp-head: read failed");
            done += got;
        }
        out.resize(n);
        if (esz == 4) {
            std::memcpy(out.data(), raw.data(), n * 4);
        } else if (ti.dtype == "BF16") {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < n; ++i) { const uint32_t u = uint32_t(p[i]) << 16; std::memcpy(&out[i], &u, 4); }
        } else {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(p[i]);
        }
        return {};
    };

    const uint64_t E = cfg_.n_embd, F = cfg_.n_ff, D = cfg_.head_dim;
    const uint64_t qd = uint64_t(cfg_.n_head) * D, kvd = uint64_t(cfg_.n_head_kv) * D;
    auto& L = layers_[cfg_.n_layer];

    // Zero-centered ("delta") norm detection on the probe norms.
    bool fold = false;
    // (Official Qwen3.5 heads: only the pre-fc norms are clearly negative, the others happen to stay positive.)
    for (const char* leaf : {"layers.0.input_layernorm.weight", "layers.0.self_attn.q_norm.weight", "norm.weight",
                             "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight"}) {
        std::vector<float> v;
        const uint64_t n = std::string_view(leaf).find("q_norm") != std::string_view::npos ? D : E;
        if (auto r = read_f32(leaf, {n}, v); !r) return r;
        size_t neg = 0;
        for (float x : v) neg += (x < 0.0f);
        if (double(neg) / double(v.size()) > 0.05) fold = true;
    }

    auto put_norm = [&](const char* leaf, uint64_t n, Qwen35TensorRef& ref) -> Result<void> {
        std::vector<float> v;
        if (auto r = read_f32(leaf, {n}, v); !r) return r;
        if (fold) for (float& x : v) x += 1.0f;
        mtp_head_store_.emplace_back(n * 4);
        std::memcpy(mtp_head_store_.back().data(), v.data(), n * 4);
        ref = Qwen35TensorRef{};
        ref.type = GGMLType::F32;
        ref.cols = n;
        ref.rows = 1;
        ref.ptr = mtp_head_store_.back().data();
        ref.bytes = n * 4;
        ref.layer = cfg_.n_layer;
        return {};
    };
    auto put_matrix = [&](const char* leaf, uint64_t rows, uint64_t cols, Qwen35TensorRef& ref) -> Result<void> {
        if (cols % 32) return fail(std::string("--mtp-head: ") + leaf + " width is not a multiple of 32");
        std::vector<float> w;
        if (auto r = read_f32(leaf, {rows, cols}, w); !r) return r;
        const uint64_t nkb = cols / 32;
        std::vector<BlockQ8_0> raw(rows * nkb);
        for (uint64_t r = 0; r < rows; ++r) {
            for (uint64_t kb = 0; kb < nkb; ++kb) {
                const float* x = w.data() + r * cols + kb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(x[i]));
                const float d = amax / 127.0f;
                const float id = d != 0.0f ? 1.0f / d : 0.0f;
                BlockQ8_0& b = raw[r * nkb + kb];
                b.d = fp32_to_fp16(d);
                for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(std::lround(x[i] * id));
            }
        }
        const uint64_t pb = rowpanel8_packed_bytes(GGMLType::Q8_0, cols, rows);
        mtp_head_store_.emplace_back(pb);
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), mtp_head_store_.back().data(), cols, rows, GGMLType::Q8_0);
        ref = Qwen35TensorRef{};
        ref.type = GGMLType::Q8_0;
        ref.pack_type = P_ROWPANEL8;
        ref.cols = cols;
        ref.rows = rows;
        ref.ptr = mtp_head_store_.back().data();
        ref.bytes = pb;
        ref.layer = cfg_.n_layer;
        return {};
    };

    mtp_head_store_.clear();
    mtp_head_store_.reserve(32);
    if (auto r = put_matrix("fc.weight", E, 2 * E, L.nextn_eh_proj); !r) return r;
    if (auto r = put_norm("pre_fc_norm_embedding.weight", E, L.nextn_enorm); !r) return r;
    if (auto r = put_norm("pre_fc_norm_hidden.weight", E, L.nextn_hnorm); !r) return r;
    if (auto r = put_norm("norm.weight", E, L.nextn_shared_head_norm); !r) return r;
    if (auto r = put_norm("layers.0.input_layernorm.weight", E, L.attn_norm); !r) return r;
    if (auto r = put_norm("layers.0.post_attention_layernorm.weight", E, L.post_attention_norm); !r) return r;
    if (auto r = put_norm("layers.0.self_attn.q_norm.weight", D, L.attn_q_norm); !r) return r;
    if (auto r = put_norm("layers.0.self_attn.k_norm.weight", D, L.attn_k_norm); !r) return r;
    if (auto r = put_matrix("layers.0.self_attn.q_proj.weight", 2 * qd, E, L.attn_q); !r) return r;
    if (auto r = put_matrix("layers.0.self_attn.k_proj.weight", kvd, E, L.attn_k); !r) return r;
    if (auto r = put_matrix("layers.0.self_attn.v_proj.weight", kvd, E, L.attn_v); !r) return r;
    if (auto r = put_matrix("layers.0.self_attn.o_proj.weight", E, qd, L.attn_output); !r) return r;
    if (auto r = put_matrix("layers.0.mlp.gate_proj.weight", F, E, L.ffn_gate); !r) return r;
    if (auto r = put_matrix("layers.0.mlp.up_proj.weight", F, E, L.ffn_up); !r) return r;
    if (auto r = put_matrix("layers.0.mlp.down_proj.weight", E, F, L.ffn_down); !r) return r;
    L.nextn_shared_head = Qwen35TensorRef{}; // logits through the model's own LM head
    L.is_moe = false;
    // The head lives in RAM now: never stream/rebind blk.N from the file again.
    layer_groups_[cfg_.n_layer].residency = LayerResidency::PinnedHot;
    uint64_t bytes = 0;
    for (const auto& b : mtp_head_store_) bytes += b.size();
    std::fprintf(stderr, "[mtp-head] replaced blk.%u with %s (%.0f MiB as Q8_0%s)\n", cfg_.n_layer,
                 posix_name_of(path).c_str(), bytes / 1048576.0, fold ? ", +1 folded into zero-centered norms" : "");
    return {};
}

Result<void> Qwen35Model::verify_draft_tokens(const int32_t* tokens, size_t n_tokens, uint32_t pos0,
                                              size_t& out_accepted, std::vector<int32_t>& out_tokens,
                                              std::vector<float>* out_h_accepted) {
    if (!loaded_) return fail("Model not loaded");
    if (!in_generate_) { state_tokens_.clear(); state_tokens_valid_ = false; }
    if (n_tokens == 0) return {};
    // Draft tokens are noted before verification so each row's penalties see sequential decoding's history.
    if (active_sampler_) for (size_t i = 0; i < n_tokens; ++i) active_sampler_->note(pos0 + i, tokens[i]);
    if (n_tokens == 1) {
        std::vector<float> cap;
        if (auto r = eval_tokens(tokens, 1, pos0, true, out_h_accepted ? &cap : nullptr); !r) return r.error();
        out_accepted = 1;
        out_tokens = {static_cast<int32_t>(pick_token(logits_buf_.data(), pos0 + 1))};
        if (out_h_accepted) *out_h_accepted = std::move(cap);
        return {};
    }
    if (pos0 + n_tokens > run_cfg_.max_context) {
        return fail("Verify batch exceeds max_context");
    }

    LARGE_INTEGER vfq{};
    QueryPerformanceFrequency(&vfq);
    const uint64_t vqpf = static_cast<uint64_t>(vfq.QuadPart);
    const double tv0 = qpc_now_ms(vqpf);
    ++timing_.verify_calls;
    timing_.verify_rows += n_tokens;

    // Lazily allocate DeltaNet deferred-commit S_work arena (zero overhead when non-speculative)
    if (!state_work_arena_.base && n_recr_layers_ > 0) {
        const size_t s_bytes = static_cast<size_t>(align_up_u64(
            static_cast<uint64_t>(n_recr_layers_) * recr_s_layer_elems_ * sizeof(float), 4096));
        auto snap = gov_.sample();
        if (!gov_.check_commit_safe(snap, s_bytes)) {
            return fail("Insufficient commit headroom for DeltaNet S_work deferred-commit buffer");
        }
        auto wa_r = gov_.alloc_hot_arena(s_bytes, false);
        if (!wa_r) return wa_r.error();
        state_work_arena_ = *wa_r;
        recr_s_work_ = static_cast<float*>(state_work_arena_.base);
    }

    const size_t E = cfg_.n_embd;
    const size_t C = cfg_.ssm_conv_channels;
    const size_t Hv = cfg_.ssm_dt_rank;
    const size_t S = cfg_.ssm_d_state;
    const size_t Hk = cfg_.ssm_n_group;

    // Backup conv_states (tiny: ~5.6 MiB) + prepare replay buffers (~10 MiB)
    replay_conv_backup_.resize(static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_);
    if (!replay_conv_backup_.empty()) std::memcpy(replay_conv_backup_.data(), recr_conv_, replay_conv_backup_.size() * sizeof(float));
    replay_qkv_.resize(static_cast<size_t>(n_recr_layers_) * n_tokens * C);
    replay_g_.resize(static_cast<size_t>(n_recr_layers_) * n_tokens * Hv);
    replay_beta_.resize(static_cast<size_t>(n_recr_layers_) * n_tokens * Hv);

    hidden_.resize(n_tokens * E);
    residual_.resize(n_tokens * E);
    norm_buf_.resize(n_tokens * E);
    gpu_argmax_valid_ = false;
    gpu_logits_dirty_ = false;
    if (auto r = lookup_embeddings(tokens, n_tokens, hidden_.data()); !r) return r.error();

    if (cuda_q35_dec_ && cuda_q35_dec_->ready() && !out_h_accepted && n_tokens <= cuda::CudaQwen35Decoder::kMaxBatch) {
        const uint32_t m = static_cast<uint32_t>(n_tokens);
        cuda::CudaQwen35Decoder::GdnSnapshot gdn_snap;
        if (auto sr = cuda_q35_dec_->download_gdn_state(gdn_snap); !sr) return sr;
        std::vector<float> emb_copy;
        if (!cuda_q35_dec_->is_whole_model() || cuda_q35_dec_->is_moe()) emb_copy = hidden_;
        std::vector<float> cpu_conv_bak;
        std::vector<float> cpu_s_bak;
        if (n_recr_layers_ > 0 && recr_conv_ && recr_s_curr_) {
            const size_t ce = size_t(n_recr_layers_) * recr_conv_layer_elems_;
            const size_t se = size_t(n_recr_layers_) * recr_s_layer_elems_;
            cpu_conv_bak.assign(recr_conv_, recr_conv_ + ce);
            cpu_s_bak.assign(recr_s_curr_, recr_s_curr_ + se);
        }
        auto run_cpu_tail = [&](size_t mc) -> Result<void> {
            for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                if (layers_[il].is_recr) {
                    run_gdn_layer(il, mc, false, nullptr, nullptr, nullptr, nullptr);
                } else {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), mc, E, cfg_.rms_eps);
                    run_full_attn_layer(il, mc, pos0, false);
                }
                if (auto fr = run_ffn_layer(il, mc); !fr) return fr;
            }
            return {};
        };
        out_tokens.clear();
        out_accepted = 0;
        if (!active_sampler_) {
            uint32_t argmax_arr[cuda::CudaQwen35Decoder::kMaxBatch]{};
            if (cuda_q35_dec_->is_moe()) {
                if (auto r = eval_moe_cuda_chunk(hidden_.data(), m, pos0, true, true, nullptr, argmax_arr, false, 0, 0); !r) return r;
            } else if (cuda_q35_dec_->is_whole_model()) {
                if (auto r = cuda_q35_dec_->step_batch(hidden_.data(), m, pos0, nullptr, true, argmax_arr); !r) return r;
            } else {
                if (auto r = cuda_q35_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                if (auto r = run_cpu_tail(n_tokens); !r) return r;
                if (auto r = cuda_q35_dec_->step_head(hidden_.data(), m, nullptr, true, argmax_arr); !r) return r;
            }
            for (size_t i = 0; i < n_tokens; ++i) {
                const int32_t pred = static_cast<int32_t>(argmax_arr[i]);
                out_tokens.push_back(pred);
                ++out_accepted;
                if (i + 1 < n_tokens && pred != tokens[i + 1]) break;
            }
            if (out_accepted < n_tokens) {
                if (auto ur = cuda_q35_dec_->upload_gdn_state(gdn_snap); !ur) return ur;
                if (!cpu_conv_bak.empty()) std::memcpy(recr_conv_, cpu_conv_bak.data(), cpu_conv_bak.size() * 4);
                if (!cpu_s_bak.empty()) std::memcpy(recr_s_curr_, cpu_s_bak.data(), cpu_s_bak.size() * 4);
                const float* eptr = emb_copy.empty() ? hidden_.data() : emb_copy.data();
                if (cuda_q35_dec_->is_moe()) {
                    hidden_.assign(eptr, eptr + out_accepted * E);
                    if (auto r = eval_moe_cuda_chunk(hidden_.data(), static_cast<uint32_t>(out_accepted), pos0, false, false, nullptr, nullptr, false, 0, 0); !r) return r;
                } else if (cuda_q35_dec_->is_whole_model()) {
                    if (auto r = cuda_q35_dec_->step_batch(eptr, static_cast<uint32_t>(out_accepted), pos0, nullptr, false, nullptr); !r) return r;
                } else {
                    hidden_.assign(eptr, eptr + out_accepted * E);
                    if (auto r = cuda_q35_dec_->step_prefix(hidden_.data(), static_cast<uint32_t>(out_accepted), pos0, hidden_.data()); !r) return r;
                    if (auto r = run_cpu_tail(out_accepted); !r) return r;
                }
            }
            gpu_logits_row_ = static_cast<uint32_t>(out_accepted - 1);
            gpu_logits_dirty_ = true;
            gpu_argmax_ = static_cast<uint32_t>(out_tokens.back());
            gpu_argmax_valid_ = true;
            return {};
        } else {
            std::vector<float> logits_all(n_tokens * cfg_.vocab_size);
            if (cuda_q35_dec_->is_moe()) {
                if (auto r = eval_moe_cuda_chunk(hidden_.data(), m, pos0, true, true, logits_all.data(), nullptr, false, 0, 0); !r) return r;
            } else if (cuda_q35_dec_->is_whole_model()) {
                if (auto r = cuda_q35_dec_->step_batch(hidden_.data(), m, pos0, logits_all.data(), true, nullptr); !r) return r;
            } else {
                if (auto r = cuda_q35_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                if (auto r = run_cpu_tail(n_tokens); !r) return r;
                if (auto r = cuda_q35_dec_->step_head(hidden_.data(), m, logits_all.data(), true, nullptr); !r) return r;
            }
            for (size_t i = 0; i < n_tokens; ++i) {
                const uint32_t pred = pick_token(logits_all.data() + i * cfg_.vocab_size, pos0 + i + 1);
                out_tokens.push_back(static_cast<int32_t>(pred));
                ++out_accepted;
                if (i + 1 < n_tokens && static_cast<int32_t>(pred) != tokens[i + 1]) break;
            }
            if (out_accepted < n_tokens) {
                if (auto ur = cuda_q35_dec_->upload_gdn_state(gdn_snap); !ur) return ur;
                if (!cpu_conv_bak.empty()) std::memcpy(recr_conv_, cpu_conv_bak.data(), cpu_conv_bak.size() * 4);
                if (!cpu_s_bak.empty()) std::memcpy(recr_s_curr_, cpu_s_bak.data(), cpu_s_bak.size() * 4);
                const float* eptr = emb_copy.empty() ? hidden_.data() : emb_copy.data();
                if (cuda_q35_dec_->is_moe()) {
                    hidden_.assign(eptr, eptr + out_accepted * E);
                    if (auto r = eval_moe_cuda_chunk(hidden_.data(), static_cast<uint32_t>(out_accepted), pos0, false, false, nullptr, nullptr, false, 0, 0); !r) return r;
                } else if (cuda_q35_dec_->is_whole_model()) {
                    if (auto r = cuda_q35_dec_->step_batch(eptr, static_cast<uint32_t>(out_accepted), pos0, nullptr, false, nullptr); !r) return r;
                } else {
                    hidden_.assign(eptr, eptr + out_accepted * E);
                    if (auto r = cuda_q35_dec_->step_prefix(hidden_.data(), static_cast<uint32_t>(out_accepted), pos0, hidden_.data()); !r) return r;
                    if (auto r = run_cpu_tail(out_accepted); !r) return r;
                }
            }
            std::memcpy(logits_buf_.data(), logits_all.data() + (out_accepted - 1) * cfg_.vocab_size, cfg_.vocab_size * sizeof(float));
            return {};
        }
    }
    if (cuda_dec_ && cuda_dec_->ready() && !out_h_accepted && n_tokens <= cuda::CudaDenseDecoder::kMaxBatch) {
        const uint32_t m = static_cast<uint32_t>(n_tokens);
        out_tokens.clear();
        out_accepted = 0;
        if (!active_sampler_) {
            uint32_t argmax_arr[cuda::CudaDenseDecoder::kMaxBatch]{};
            if (cuda_dec_->is_whole_model()) {
                if (auto r = cuda_dec_->step_batch(hidden_.data(), m, pos0, nullptr, true, argmax_arr); !r) return r;
            } else {
                if (auto r = cuda_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), n_tokens, E, cfg_.rms_eps);
                    run_full_attn_layer(il, n_tokens, pos0, false);
                    if (auto fr = run_ffn_layer(il, n_tokens); !fr) return fr;
                }
                if (auto r = cuda_dec_->step_head(hidden_.data(), m, nullptr, true, argmax_arr); !r) return r;
            }
            for (size_t i = 0; i < n_tokens; ++i) {
                const int32_t pred = static_cast<int32_t>(argmax_arr[i]);
                out_tokens.push_back(pred);
                ++out_accepted;
                if (i + 1 < n_tokens && pred != tokens[i + 1]) break;
            }
            gpu_logits_row_ = static_cast<uint32_t>(out_accepted - 1);
            gpu_logits_dirty_ = true;
            gpu_argmax_ = static_cast<uint32_t>(out_tokens.back());
            gpu_argmax_valid_ = true;
            return {};
        } else {
            std::vector<float> logits_all(n_tokens * cfg_.vocab_size);
            if (cuda_dec_->is_whole_model()) {
                if (auto r = cuda_dec_->step_batch(hidden_.data(), m, pos0, logits_all.data(), true, nullptr); !r) return r;
            } else {
                if (auto r = cuda_dec_->step_prefix(hidden_.data(), m, pos0, hidden_.data()); !r) return r;
                for (uint32_t il = gpu_prefix_layers_; il < cfg_.n_layer; ++il) {
                    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                      norm_buf_.data(), n_tokens, E, cfg_.rms_eps);
                    run_full_attn_layer(il, n_tokens, pos0, false);
                    if (auto fr = run_ffn_layer(il, n_tokens); !fr) return fr;
                }
                if (auto r = cuda_dec_->step_head(hidden_.data(), m, logits_all.data(), true, nullptr); !r) return r;
            }
            for (size_t i = 0; i < n_tokens; ++i) {
                const uint32_t pred = pick_token(logits_all.data() + i * cfg_.vocab_size, pos0 + i + 1);
                out_tokens.push_back(static_cast<int32_t>(pred));
                ++out_accepted;
                if (i + 1 < n_tokens && static_cast<int32_t>(pred) != tokens[i + 1]) break;
            }
            std::memcpy(logits_buf_.data(), logits_all.data() + (out_accepted - 1) * cfg_.vocab_size, cfg_.vocab_size * sizeof(float));
            return {};
        }
    }

    cur_tokens_ = tokens;
    if (auto r = run_trunk(n_tokens, pos0, true, false, 0); !r) return r;

    // Normalize all n_tokens final hidden states & compare argmax predictions for 0..n_tokens-1
    std::vector<float> h_all(n_tokens * E);
    final_norm(hidden_.data(), h_all.data(), n_tokens);

    // Batched LM head across all n_tokens rows once (n_tokens <= 6 fits 4x3 GEMM tile!)
    std::vector<float> logits_all(n_tokens * cfg_.vocab_size);
    const double tlm0 = qpc_now_ms(vqpf);
    prepare_act_kq(act_mode_, pool_, h_all.data(), q8_act_, n_tokens, E, output_w_.hadamard,
                               cfg_.hdmd_block_size, signs_for(E));
    matmul_qweight(jit_, pool_, output_w_, q8_act_, logits_all.data());
    timing_.verify_lm_ms += qpc_now_ms(vqpf) - tlm0;

    out_tokens.clear();
    out_accepted = 0;
    for (size_t i = 0; i < n_tokens; ++i) {
        // Row i evaluates tokens[i] at pos0 + i and predicts the token at pos0 + i + 1.
        const uint32_t pred = pick_token(logits_all.data() + i * cfg_.vocab_size, pos0 + i + 1);
        out_tokens.push_back(static_cast<int32_t>(pred));
        ++out_accepted;
        if (i + 1 < n_tokens && static_cast<int32_t>(pred) != tokens[i + 1]) {
            break;
        }
    }

    // Deferred-commit DeltaNet state finalize:
    // - If ALL tokens matched (out_accepted == n_tokens): O(0)-copy pointer swap!
    // - Otherwise: S_curr STILL holds clean pre-verify state -> replay ONLY 0..out_accepted-1 (<2ms)!
    const double trp0 = qpc_now_ms(vqpf);
    timing_.verify_ms += trp0 - tv0;
    if (out_accepted == n_tokens) {
        std::swap(recr_s_curr_, recr_s_work_);
    } else {
        if (!replay_conv_backup_.empty()) std::memcpy(recr_conv_, replay_conv_backup_.data(), replay_conv_backup_.size() * sizeof(float));
        const size_t K_acc = out_accepted;
        if (cfg_.ple_layer >= 0) ple_commit_prefix(K_acc); // the PLE history rides in the restored conv slot
        const float q_scale = 1.0f / std::sqrt(static_cast<float>(S));

        std::vector<std::pair<uint32_t, int32_t>> slots; // (layer, DeltaNet state slot) incl. looped passes
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            if (!layers_[il].is_recr) continue;
            slots.emplace_back(il, layer_recr_idx_[il]);
            if (loop_ && loop_T_ > 1 && loop_->is_core(il)) {
                for (uint32_t p = 1; p < loop_T_; ++p) slots.emplace_back(il, loop_recr_idx_[size_t(p) * cfg_.n_layer_all + il]);
            }
        }
        for (const auto& [il, lr] : slots) {
            const auto& L = layers_[il];
            const float* qkv_saved  = replay_qkv_.data()  + static_cast<size_t>(lr) * n_tokens * C;
            const float* g_saved    = replay_g_.data()    + static_cast<size_t>(lr) * n_tokens * Hv;
            const float* beta_saved = replay_beta_.data() + static_cast<size_t>(lr) * n_tokens * Hv;
            float* cstate = recr_conv_ + static_cast<size_t>(lr) * recr_conv_layer_elems_;

            if (layer_groups_[il].residency == LayerResidency::StreamedIoRing) {
                const uint8_t* dummy = nullptr;
                if (auto r = ensure_stream_layer_loaded(il, static_cast<int>(il & 1u), dummy); !r) return r.error();
            }

            for (size_t t = 0; t < K_acc; ++t) {
                float* cout = gdn_conv_out_.data() + t * C;
                ssm_conv_silu_step(L.ssm_conv1d, cstate, qkv_saved + t * C, cout, C, cfg_.ssm_conv_kernel);
                for (size_t kh = 0; kh < Hk; ++kh) {
                    l2_norm_scale_avx2(cout + kh * S, S, cfg_.rms_eps, q_scale);
                    l2_norm_scale_avx2(cout + Hk * S + kh * S, S, cfg_.rms_eps, 1.0f);
                }
            }
            float* s_in_layer  = recr_s_curr_ + static_cast<size_t>(lr) * recr_s_layer_elems_;
            float* s_out_layer = recr_s_work_ + static_cast<size_t>(lr) * recr_s_layer_elems_;
            auto rep_work = [&](uint64_t hb, uint64_t he, uint32_t) {
                for (uint64_t hv = hb; hv < he; ++hv) {
                    const size_t kh = static_cast<size_t>(hv % Hk);
                    const float* sin_h = s_in_layer + hv * S * S;
                    float* sout_h = s_out_layer + hv * S * S;
                    for (size_t t = 0; t < K_acc; ++t) {
                        const float* cout = gdn_conv_out_.data() + t * C;
                        gdn_head_step_avx2(t == 0 ? sin_h : sout_h, sout_h,
                                           cout + Hk * S + kh * S, cout + kh * S, cout + 2 * Hk * S + hv * S,
                                           g_saved[t * Hv + hv], beta_saved[t * Hv + hv], S,
                                           gdn_out_.data() + t * cfg_.ssm_d_inner + hv * S);
                    }
                }
            };
            if (pool_.num_threads() > 1) pool_.parallel_for_dynamic(Hv, 2, rep_work, true, 1, 8);
            else rep_work(0, Hv, 0);
        }
        std::swap(recr_s_curr_, recr_s_work_);
    }
    timing_.verify_replay_ms += qpc_now_ms(vqpf) - trp0;

    std::memcpy(last_h_.data(), h_all.data() + (out_accepted - 1) * E, E * sizeof(float));
    std::memcpy(logits_buf_.data(), logits_all.data() + (out_accepted - 1) * cfg_.vocab_size, cfg_.vocab_size * sizeof(float));
    const std::vector<float>& h_mtp = cfg_.hc ? hc_res_ : (mtp_prenorm_ ? hidden_ : h_all); // the rows MTP reads
    const size_t HD = mtp_hd();
    std::memcpy(mtp_seed_h_.data(), h_mtp.data() + (out_accepted - 1) * HD, HD * sizeof(float));
    if (out_h_accepted) {
        out_h_accepted->assign(h_mtp.begin(), h_mtp.begin() + static_cast<ptrdiff_t>(out_accepted * HD));
    }
    return {};
}

Result<void> Qwen35Model::mtp_catchup_and_step(const int32_t* tokens, const float* h_ptr, size_t n_rows,
                                               uint32_t start_pos, bool produce_logits) {
    if (!cfg_.has_mtp || !load_stats_.mtp_loaded || n_rows == 0) return {};
    const uint32_t il = cfg_.n_layer;
    const auto& L = layers_[il];
    const size_t E = cfg_.n_embd;

    if (start_pos + n_rows > run_cfg_.max_context) {
        return fail("MTP exceeds max_context");
    }
    if (layer_groups_[il].residency == LayerResidency::StreamedIoRing) {
        const uint8_t* dummy = nullptr;
        if (auto r = ensure_stream_layer_loaded(il, 0, dummy); !r) return r.error();
    }

    std::vector<float> e_all(n_rows * E);
    if (auto r = lookup_embeddings(tokens, n_rows, e_all.data()); !r) return r.error();

    if (cfg_.hc > 0) {
        // Qwen4: hnorm over all hc streams, [enorm(e) | stream] -> eh_proj per stream, then one hc block and the
        // MTP's own head mix. h_ptr rows are hc * n_embd wide.
        const size_t Hs = cfg_.hc, HE = Hs * E;
        std::vector<float> cat(n_rows * Hs * 2 * E), en(E), hn(HE);
        for (size_t t = 0; t < n_rows; ++t) {
            rmsnorm_f32_avx2(e_all.data() + t * E, reinterpret_cast<const float*>(L.nextn_enorm.ptr), en.data(), E, cfg_.rms_eps);
            rmsnorm_f32_avx2(h_ptr + t * HE, reinterpret_cast<const float*>(L.nextn_hnorm.ptr), hn.data(), HE, cfg_.rms_eps);
            for (size_t s = 0; s < Hs; ++s) {
                float* row = cat.data() + (t * Hs + s) * 2 * E;
                std::memcpy(row, en.data(), E * sizeof(float));
                std::memcpy(row + E, hn.data() + s * E, E * sizeof(float));
            }
        }
        hc_res_.resize(n_rows * HE);
        prepare_act_kq(act_mode_, pool_, cat.data(), q8_act_, n_rows * Hs, 2 * E, false, cfg_.hdmd_block_size, nullptr);
        matmul_qweight(jit_, pool_, L.nextn_eh_proj, q8_act_, hc_res_.data());
        hidden_.resize((std::max)(hidden_.size(), n_rows * E));
        residual_.resize((std::max)(residual_.size(), n_rows * E));
        struct PreNormed { bool& f; PreNormed(bool& x) : f(x) { f = true; } ~PreNormed() { f = false; } } pre_on{pre_normed_};
        hc_mix(n_rows, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_up, true);
        std::fill(hidden_.begin(), hidden_.begin() + n_rows * E, 0.0f);
        if (!produce_logits) {
            run_full_attn_layer(il, n_rows, start_pos, true);
            return {};
        }
        run_full_attn_layer(il, n_rows, start_pos, false);
        hc_combine(n_rows);
        hc_mix(n_rows, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_up, true);
        std::fill(hidden_.begin(), hidden_.begin() + n_rows * E, 0.0f);
        if (auto fr = run_ffn_layer(il, n_rows); !fr) return fr.error();
        hc_combine(n_rows);
        std::memcpy(mtp_h_.data(), hc_res_.data() + (n_rows - 1) * HE, HE * sizeof(float)); // seeds the next draft
        hc_mix(n_rows, L.nextn_hc_head_norm, L.nextn_hc_head_down, L.nextn_hc_head_up, false);
        run_lm_head(output_w_, norm_buf_.data() + (n_rows - 1) * E, logits_buf_.data());
        return {};
    }

    // 1. Apply nextn.enorm & nextn.hnorm -> concat [e_norm, h_norm] -> nextn.eh_proj
    std::vector<float> concat_all(n_rows * 2 * E);
    const float* ew = reinterpret_cast<const float*>(L.nextn_enorm.ptr);
    const float* hw = reinterpret_cast<const float*>(L.nextn_hnorm.ptr);
    for (size_t t = 0; t < n_rows; ++t) {
        rmsnorm_f32_avx2(e_all.data() + t * E, ew, concat_all.data() + t * (2 * E),     E, cfg_.rms_eps);
        rmsnorm_f32_avx2(h_ptr + t * E,        hw, concat_all.data() + t * (2 * E) + E, E, cfg_.rms_eps);
    }

    hidden_.resize(n_rows * E);
    residual_.resize(n_rows * E);
    norm_buf_.resize(n_rows * E);
    prepare_act_kq(act_mode_, pool_, concat_all.data(), q8_act_, n_rows, 2 * E, L.nextn_eh_proj.hadamard,
                               cfg_.hdmd_block_size, signs_for(2 * E));
    matmul_qweight(jit_, pool_, L.nextn_eh_proj, q8_act_, hidden_.data());

    // 2. Run blk.64 full attention (kv_only if !produce_logits, else full anchor + FFN + head)
    rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(L.attn_norm.ptr),
                      norm_buf_.data(), n_rows, E, cfg_.rms_eps);

    if (!produce_logits) {
        run_full_attn_layer(il, n_rows, start_pos, true);
        return {};
    }

    run_full_attn_layer(il, n_rows, start_pos, false);
    if (auto fr = run_ffn_layer(il, n_rows); !fr) return fr.error();

    const float* shnorm_w = reinterpret_cast<const float*>(
        L.nextn_shared_head_norm.ptr ? L.nextn_shared_head_norm.ptr : output_norm_.ptr);
    rmsnorm_f32_avx2(hidden_.data() + (n_rows - 1) * E, shnorm_w, mtp_h_.data(), E, cfg_.rms_eps);
    const Qwen35TensorRef& head_w = L.nextn_shared_head.ptr ? L.nextn_shared_head : output_w_;
    run_lm_head(head_w, mtp_h_.data(), logits_buf_.data());
    return {};
}

const float* Qwen35Model::logits() const {
    if (gpu_logits_dirty_ && cuda_dec_ && cuda_dec_->ready()) {
        auto r = cuda_dec_->download_logits(const_cast<float*>(logits_buf_.data()), gpu_logits_row_);
        if (r) gpu_logits_dirty_ = false;
    } else if (gpu_logits_dirty_ && cuda_q35_dec_ && cuda_q35_dec_->ready()) {
        auto r = cuda_q35_dec_->download_logits(const_cast<float*>(logits_buf_.data()), gpu_logits_row_);
        if (r) gpu_logits_dirty_ = false;
    }
    return logits_buf_.data();
}

uint32_t Qwen35Model::sample_greedy() const {
    if (gpu_argmax_valid_) return gpu_argmax_;
    return sample_argmax_f32(logits(), cfg_.vocab_size);
}

uint32_t Qwen35Model::pick_token(const float* lg, uint64_t pos) {
    if (!active_sampler_ && gpu_argmax_valid_ && lg == logits_buf_.data()) return gpu_argmax_;
    if (lg == logits_buf_.data() && gpu_logits_dirty_) lg = logits();
    return active_sampler_ ? active_sampler_->sample(lg, cfg_.vocab_size, pos)
                           : sample_argmax_f32(lg, cfg_.vocab_size);
}

// Prompt-prefix reuse: state_tokens_ lists exactly the tokens whose effects are in the KV cache and DeltaNet
// state. Attention-only models can keep any common prefix (stale KV past it is overwritten); the recurrent
// DeltaNet state can only be extended, so hybrids need the cached sequence to be a full prefix of the prompt,
// or a snapshot taken at a position the prompt still matches. At least one prompt token is always evaluated to
// produce logits. MTP keeps its own draft-head cache, so reuse is off while MTP drafting is active.
Result<size_t> Qwen35Model::prefill_prompt(const std::vector<int32_t>& prompt_ids, bool use_mtp_spec,
                                           std::vector<float>* prompt_hs) {
    size_t reuse = 0;
    pc_loaded_ = 0;
    pc_saved_ = false;
    pc_snaps_.clear();
    const bool pc_on = !use_mtp_spec && pc_usable(prompt_ids);
    if (pc_on) pc_try_load(prompt_ids, reusable_prefix(prompt_ids));
    // With MTP drafting the reused prefix keeps the draft head's own cache rows too (see generate); rows the head
    // never filled only lower its acceptance, never the output (every draft is verified).
    if (state_tokens_valid_) {
        size_t common = 0;
        const size_t lim = (std::min)(state_tokens_.size(), prompt_ids.size() - 1);
        while (common < lim && state_tokens_[common] == prompt_ids[common]) ++common;
        const bool is_hybrid = (n_recr_layers_ > 0) || (cuda_q35_dec_ && cuda_q35_dec_->gpu_recr_layers() > 0);
        if (!is_hybrid || common == state_tokens_.size()) {
            reuse = common;
        } else if (recr_on_cpu()) {
            // The prompt diverges from the cache: rewind the DeltaNet state to the newest snapshot it still
            // matches. Attention KV is indexed by position, so its entries before that point are still right.
            if (spec_pos_ > 0 && spec_pos_ <= common && spec_pos_ >= ckpt_pos_) {
                std::memcpy(recr_s_curr_, spec_s_.data(), spec_s_.size() * sizeof(float));
                std::memcpy(recr_conv_, spec_conv_.data(), spec_conv_.size() * sizeof(float));
                reuse = spec_pos_;
            } else if (ckpt_pos_ > 0 && ckpt_pos_ <= common) {
                std::memcpy(recr_s_curr_, ckpt_s_.data(), ckpt_s_.size() * sizeof(float));
                std::memcpy(recr_conv_, ckpt_conv_.data(), ckpt_conv_.size() * sizeof(float));
                reuse = ckpt_pos_;
            }
        }
    }
    if (reuse == 0) reset_state();
    if (ckpt_pos_ > reuse) ckpt_pos_ = 0; // no longer a prefix of what the cache will hold
    if (spec_pos_ > reuse) spec_pos_ = 0;
    // Where to checkpoint this prompt: before its last <|im_start|> (the reply header). Chat templates re-render
    // the previous reply differently, so the next turn's prompt only matches the cache up to there.
    size_t ckpt_at = 0;
    if (recr_on_cpu()) {
        for (size_t i = prompt_ids.size(); i-- > reuse + 1;)
            if (prompt_ids[i] == tokenizer_.im_start_id()) { ckpt_at = i; break; }
    }
    // Prompt cache: DeltaNet snapshots at the new message starts (the last few) and one token before the end,
    // the positions where a later prompt that shares this one's beginning can resume.
    std::vector<size_t> cuts;
    const bool pc_save_this = pc_on && prompt_ids.size() - reuse >= run_cfg_.prompt_cache_min;
    if (pc_save_this && n_recr_layers_ > 0) {
        for (size_t i = reuse + 1; i + 1 < prompt_ids.size(); ++i)
            if (prompt_ids[i] == tokenizer_.im_start_id()) cuts.push_back(i);
        if (cuts.size() > 6) cuts.erase(cuts.begin(), cuts.end() - 6);
        // After the last two paragraph breaks: a question asked after the same document resumes there.
        for (size_t i = prompt_ids.size() - 1, found = 0; i-- > reuse + 1 && found < 2;) {
            if (tokenizer_.decode_token(prompt_ids[i - 1]).find("\n\n") == std::string::npos) continue;
            cuts.push_back(i);
            ++found;
        }
        std::sort(cuts.begin(), cuts.end());
        cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        if (prompt_ids.size() - 1 > reuse && (cuts.empty() || cuts.back() != prompt_ids.size() - 1))
            cuts.push_back(prompt_ids.size() - 1);
    }
    state_tokens_valid_ = true;
    state_tokens_.assign(prompt_ids.begin(), prompt_ids.end());
    if (dflash_capture_) dflash_begin(prompt_ids, reuse);

    // Chunked prefill bounds scratch memory (buffers scale with tokens x FFN width); KV / DeltaNet state
    // carry across chunks and every kernel is row-independent, so the result equals one-shot prefill.
    const size_t chunk = (std::max)(size_t(1), static_cast<size_t>(run_cfg_.prefill_chunk));
    std::vector<float> chunk_hs;
    for (size_t c0 = reuse, n = 0; c0 < prompt_ids.size(); c0 += n) {
        n = (std::min)(chunk, prompt_ids.size() - c0);
        if (ckpt_at > c0 && ckpt_at < c0 + n) n = ckpt_at - c0; // end a chunk at the checkpoint
        for (size_t cut : cuts) if (cut > c0 && cut < c0 + n) { n = cut - c0; break; }
        const bool last = (c0 + n == prompt_ids.size());
        if (auto r = eval_tokens(prompt_ids.data() + c0, n, static_cast<uint32_t>(c0), last,
                                 prompt_hs ? &chunk_hs : nullptr); !r) {
            state_tokens_valid_ = false;
            return r.error();
        }
        if (prompt_hs) prompt_hs->insert(prompt_hs->end(), chunk_hs.begin(), chunk_hs.end());
        if (dflash_capture_) {
            if (auto r = dflash_feed(prompt_ids.data() + c0, n, static_cast<uint32_t>(c0)); !r) {
                state_tokens_valid_ = false;
                return r.error();
            }
        }
        if (ckpt_at > 0 && c0 + n == ckpt_at) {
            ckpt_s_.assign(recr_s_curr_, recr_s_curr_ + static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_);
            ckpt_conv_.assign(recr_conv_, recr_conv_ + static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_);
            ckpt_pos_ = ckpt_at;
        }
        if (std::find(cuts.begin(), cuts.end(), c0 + n) != cuts.end()) {
            PcSnap sn;
            sn.pos = c0 + n;
            sn.s.assign(recr_s_curr_, recr_s_curr_ + static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_);
            sn.conv.assign(recr_conv_, recr_conv_ + static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_);
            pc_snaps_.push_back(std::move(sn));
        }
    }
    if (pc_save_this) pc_save(prompt_ids);
    pc_snaps_.clear();
    pc_snaps_.shrink_to_fit();
    return reuse;
}

void Qwen35Model::prepare_sampling(SamplerParams& sp) const {
    prepare_dry_breakers(sp, cfg_.vocab_size, [&](int32_t t) { return tokenizer_.decode_token(t); });
    if (sp.grammar) {
        sp.token_bytes = &tokenizer_.token_bytes();
        sp.special_tokens = &tokenizer_.special_mask();
        if (sp.eog_tokens.empty()) sp.eog_tokens = {tokenizer_.im_end_id(), tokenizer_.eos_id()};
    }
}

Result<size_t> Qwen35Model::prefill(const std::vector<int32_t>& ids) {
    if (!loaded_) return fail("Model not loaded");
    if (ids.empty()) return fail("Prompt cannot be empty");
    if (ids.size() > run_cfg_.max_context) return fail("Sequence exceeds max_context (" + std::to_string(run_cfg_.max_context) + ")");
    struct InGenerate { bool& f; InGenerate(bool& x) : f(x) { f = true; } ~InGenerate() { f = false; } } in_gen{in_generate_};
    active_sampler_ = nullptr;
    stop_requested_ = false;
    if (images_.empty()) return prefill_prompt(ids, false, nullptr);
    for (const ImageSpan& s : images_) {
        const size_t n = size_t(s.gw) * s.gh;
        if (s.pos + n > ids.size()) return fail("image span past the end of the prompt");
        for (size_t i = 0; i < n; ++i)
            if (ids[s.pos + i] != image_pad_id_) return fail("image span does not cover image-pad tokens");
    }
    return prefill_prompt(cache_view(ids), false, nullptr);
}

Result<std::vector<float>> Qwen35Model::embed(const std::vector<int32_t>& ids, bool last_token) {
    if (!loaded_) return fail("Model not loaded");
    if (ids.empty()) return fail("nothing to embed (empty input)");
    if (ids.size() > run_cfg_.max_context)
        return fail("the input (" + std::to_string(ids.size()) + " tokens) is longer than the context (" +
                    std::to_string(run_cfg_.max_context) + "; raise --ctx)");
    if (cuda_active()) return fail("embeddings are not available while a CUDA GPU holds the model (use --gpu vk or off)");
    reset_state();
    images_.clear();
    active_sampler_ = nullptr;
    const size_t E = cfg_.n_embd;
    const float* onw = reinterpret_cast<const float*>(output_norm_.ptr);
    std::vector<double> acc(E, 0.0);
    std::vector<float> h, hn, last(E);
    const size_t chunk = (std::max)(size_t(1), static_cast<size_t>(run_cfg_.prefill_chunk));
    for (size_t c0 = 0, n = 0; c0 < ids.size(); c0 += n) {
        n = (std::min)(chunk, ids.size() - c0);
        if (auto r = eval_tokens(ids.data() + c0, n, static_cast<uint32_t>(c0), false, &h); !r) {
            reset_state();
            return r.error();
        }
        const float* hp = h.data();
        if (mtp_prenorm_) { // the capture holds pre-norm states on these models
            hn.resize(n * E);
            rmsnorm_batch_f32(pool_, h.data(), onw, hn.data(), n, E, cfg_.rms_eps);
            hp = hn.data();
        }
        for (size_t t = 0; t < n; ++t)
            for (size_t i = 0; i < E; ++i) acc[i] += hp[t * E + i];
        std::memcpy(last.data(), hp + (n - 1) * E, E * sizeof(float));
    }
    reset_state();
    std::vector<float> out(E);
    double norm = 0.0;
    for (size_t i = 0; i < E; ++i) {
        out[i] = last_token ? last[i] : static_cast<float>(acc[i] / static_cast<double>(ids.size()));
        norm += double(out[i]) * out[i];
    }
    if (norm > 0.0) {
        const float s = static_cast<float>(1.0 / std::sqrt(norm));
        for (float& v : out) v *= s;
    }
    return out;
}

Result<void> Qwen35Model::decode_step(int32_t tok) {
    if (!loaded_ || !state_tokens_valid_ || state_tokens_.empty()) return fail("no sequence to continue");
    const uint32_t pos = static_cast<uint32_t>(state_tokens_.size());
    if (pos + 1 > run_cfg_.max_context) return fail("Sequence exceeds max_context (" + std::to_string(run_cfg_.max_context) + ")");
    struct InGenerate { bool& f; InGenerate(bool& x) : f(x) { f = true; } ~InGenerate() { f = false; } } in_gen{in_generate_};
    active_sampler_ = nullptr;
    if (auto r = eval_tokens(&tok, 1, pos, true, nullptr); !r) {
        state_tokens_valid_ = false;
        return r.error();
    }
    state_tokens_.push_back(tok);
    return {};
}

size_t Qwen35Model::seq_reusable(size_t i, const std::vector<int32_t>& ids) const {
    if (i == cur_seq_) return state_tokens_valid_ ? reusable_prefix(ids) : 0;
    if (i >= seqs_.size() || !seqs_[i].tokens_valid) return 0;
    return reusable_prefix(seqs_[i].tokens, seqs_[i].ckpt_pos, is_hybrid(), ids);
}

Result<void> Qwen35Model::select_seq(size_t i) {
    if (i == cur_seq_) return {};
    if (!loaded_) return fail("model not loaded");
    if (!can_batch()) return fail("parallel conversations need the CPU path (not CUDA whole-model decode or a looped adapter)");
    if (seqs_.size() <= (std::max)(i, cur_seq_)) seqs_.resize((std::max)(i, cur_seq_) + 1);
    SeqSlot& n = seqs_[i];
    if (!n.k && i != 0) {
        try {
            n.kv_mem.assign(size_t(n_kv_layers_) * (k_layer_bytes_ + kv_layer_bytes_), 0);
            n.st_mem.assign(size_t(n_recr_layers_) * (recr_s_layer_elems_ + recr_conv_layer_elems_), 0.0f);
        } catch (const std::bad_alloc&) {
            n.kv_mem.clear();
            n.st_mem.clear();
            return fail("not enough memory for another conversation");
        }
        n.k = n.kv_mem.data();
        n.v = n.k + size_t(n_kv_layers_) * k_layer_bytes_;
        n.s = n.st_mem.data();
        n.conv = n.s + size_t(n_recr_layers_) * recr_s_layer_elems_;
    }
    SeqSlot& c = seqs_[cur_seq_];
    c.k = k_cache_;
    c.v = v_cache_;
    c.s = recr_s_curr_;
    c.conv = recr_conv_;
    c.tokens = std::move(state_tokens_);
    c.tokens_valid = state_tokens_valid_;
    c.ckpt_s.swap(ckpt_s_);
    c.ckpt_conv.swap(ckpt_conv_);
    c.ckpt_pos = ckpt_pos_;
    c.images = std::move(images_);
    k_cache_ = n.k;
    v_cache_ = n.v;
    recr_s_curr_ = n.s;
    recr_conv_ = n.conv;
    state_tokens_ = std::move(n.tokens);
    state_tokens_valid_ = n.tokens_valid;
    ckpt_s_.swap(n.ckpt_s);
    ckpt_conv_.swap(n.ckpt_conv);
    ckpt_pos_ = n.ckpt_pos;
    images_ = std::move(n.images);
    n.tokens.clear();
    n.images.clear();
    spec_pos_ = 0; // the draft-rewind snapshot belonged to the other sequence
    mtp_kv_pos_ = 0;
    cur_seq_ = i;
    return {};
}

const std::vector<int32_t>& Qwen35Model::seq_tokens(size_t i) const {
    static const std::vector<int32_t> kEmpty;
    if (i == cur_seq_) return state_tokens_;
    return i < seqs_.size() ? seqs_[i].tokens : kEmpty;
}

bool Qwen35Model::seq_tokens_valid(size_t i) const {
    if (i == cur_seq_) return state_tokens_valid_;
    return i < seqs_.size() && seqs_[i].tokens_valid;
}

void Qwen35Model::invalidate_seq(size_t i) {
    if (i == cur_seq_) { state_tokens_valid_ = false; state_tokens_.clear(); return; }
    if (i < seqs_.size()) { seqs_[i].tokens_valid = false; seqs_[i].tokens.clear(); }
}

Result<void> Qwen35Model::decode_batch(const std::vector<size_t>& seqs, const std::vector<int32_t>& tokens,
                                       std::vector<float>& logits) {
    const size_t N = seqs.size();
    if (N == 0 || tokens.size() != N) return fail("decode_batch: one token per sequence");
    if (!can_batch()) return fail("decode_batch needs the CPU path");
    rows_.resize(N);
    for (size_t r = 0; r < N; ++r) {
        const size_t i = seqs[r];
        for (size_t q = 0; q < r; ++q) if (seqs[q] == i) return fail("decode_batch: a sequence appears twice");
        if (i == cur_seq_) {
            rows_[r] = {k_cache_, v_cache_, recr_s_curr_, recr_conv_, static_cast<uint32_t>(state_tokens_.size()), &images_};
        } else {
            if (i >= seqs_.size() || !seqs_[i].k) return fail("decode_batch: sequence " + std::to_string(i) + " has no state");
            SeqSlot& s = seqs_[i];
            rows_[r] = {s.k, s.v, s.s, s.conv, static_cast<uint32_t>(s.tokens.size()), &s.images};
        }
        if (rows_[r].pos + 1 > run_cfg_.max_context) return fail("Sequence exceeds max_context (" + std::to_string(run_cfg_.max_context) + ")");
    }
    if (moe_cache_.has_spec_pending()) {
        if (auto sr = moe_cache_.finish_spec(io_, UINT32_MAX, nullptr, timing_.moe_spec_hits); !sr) return sr.error();
    }
    const size_t E = cfg_.n_embd;
    hidden_.resize(N * E);
    residual_.resize(N * E);
    norm_buf_.resize(N * E);
    gpu_argmax_valid_ = false;
    gpu_logits_dirty_ = false;
    if (auto r = lookup_embeddings(tokens.data(), N, hidden_.data()); !r) return r.error();
    struct Multi { bool& m; Multi(bool& x) : m(x) { m = true; } ~Multi() { m = false; } } multi_on{multi_};
    cur_lada_ = nullptr;
    cur_tokens_ = tokens.data();
    if (cfg_.hc > 0) {
        if (auto r = run_trunk_hc(N, 0, false, false, 0); !r) return r.error();
    } else
    for (uint32_t p = 0; p < cfg_.n_loops; ++p) {
        cur_pass_ = p;
        for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
            if (layers_[il].is_recr) {
                run_gdn_layer(il, N, false, nullptr, nullptr, nullptr, nullptr);
            } else {
                rmsnorm_batch_f32(pool_, hidden_.data(), reinterpret_cast<const float*>(layers_[il].attn_norm.ptr),
                                  norm_buf_.data(), N, E, cfg_.rms_eps);
                run_full_attn_layer(il, N, 0, false);
            }
            if (auto fr = run_ffn_layer(il, N); !fr) { cur_pass_ = 0; return fr.error(); }
        }
        if (p + 1 < cfg_.n_loops) native_loop_norm(N);
    }
    cur_pass_ = 0;
    std::vector<float> h_all(N * E);
    final_norm(hidden_.data(), h_all.data(), N);
    logits.resize(N * cfg_.vocab_size);
    prepare_act_kq(act_mode_, pool_, h_all.data(), q8_act_, N, E, output_w_.hadamard, cfg_.hdmd_block_size, signs_for(E));
    matmul_qweight(jit_, pool_, output_w_, q8_act_, logits.data());
    for (size_t r = 0; r < N; ++r) {
        if (seqs[r] == cur_seq_) state_tokens_.push_back(tokens[r]);
        else seqs_[seqs[r]].tokens.push_back(tokens[r]);
    }
    return {};
}

Result<void> Qwen35Model::set_draft_model(Qwen35Model* draft) {
    draft_ = nullptr;
    if (!draft) return {};
    if (!loaded_ || !draft->loaded_) return fail("draft model not loaded");
    if (draft == this) return fail("the draft model must be a different model");
    if (draft->tokenizer_.vocab_size() != tokenizer_.vocab_size() ||
        draft->tokenizer_.im_end_id() != tokenizer_.im_end_id() || draft->tokenizer_.eos_id() != tokenizer_.eos_id())
        return fail("the draft model uses a different vocabulary; pick a smaller model of the same family");
    if (draft->n_recr_layers_ > 0 && !draft->recr_on_cpu())
        return fail("the draft model must run on the CPU");
    draft_ = draft;
    draft_k_ = 4;
    return {};
}

Result<std::vector<int32_t>> Qwen35Model::draft_propose(const std::vector<int32_t>& ctx, size_t k) {
    std::vector<int32_t> out;
    if (!loaded_) return fail("draft model not loaded");
    if (ctx.empty() || k == 0) return out;
    if (ctx.size() + k > run_cfg_.max_context) return out;
    struct InGenerate { bool& f; InGenerate(bool& x) : f(x) { f = true; } ~InGenerate() { f = false; } } in_gen{in_generate_};
    active_sampler_ = nullptr; // greedy drafts
    auto r = prefill_prompt(ctx, false, nullptr);
    if (!r) return r.error();
    if (recr_on_cpu()) { // so the next call can rewind past rejected drafts
        spec_s_.assign(recr_s_curr_, recr_s_curr_ + static_cast<size_t>(n_recr_layers_) * recr_s_layer_elems_);
        spec_conv_.assign(recr_conv_, recr_conv_ + static_cast<size_t>(n_recr_layers_) * recr_conv_layer_elems_);
        spec_pos_ = ctx.size();
    }
    int32_t d = static_cast<int32_t>(pick_token(logits_buf_.data(), ctx.size()));
    for (size_t i = 0; i < k; ++i) {
        out.push_back(d);
        if (d == tokenizer_.eos_id() || d == tokenizer_.im_end_id() || i + 1 == k) break;
        if (auto er = eval_tokens(&d, 1, static_cast<uint32_t>(ctx.size() + i), true, nullptr); !er) {
            state_tokens_valid_ = false;
            return er.error();
        }
        state_tokens_.push_back(d);
        d = static_cast<int32_t>(pick_token(logits_buf_.data(), ctx.size() + i + 1));
    }
    return out;
}

Result<Qwen35GenStats> Qwen35Model::generate_greedy(const std::vector<int32_t>& prompt_ids,
                                                    size_t max_new_tokens,
                                                    bool speculate,
                                                    const std::function<void(int32_t)>& on_token) {
    return generate(prompt_ids, max_new_tokens, speculate, SamplerParams{}, on_token);
}

Result<Qwen35GenStats> Qwen35Model::generate(const std::vector<int32_t>& prompt_ids,
                                             size_t max_new_tokens,
                                             bool speculate,
                                             const SamplerParams& sampling,
                                             const std::function<void(int32_t)>& on_token) {
    stop_requested_ = false;
    SamplerParams sp = sampling;
    prepare_sampling(sp);
    // Grammars work with speculation: verify_draft_tokens samples its rows in order through the same Sampler
    // and stops at the first mismatch, so the grammar state advances exactly as in token-by-token decoding.
    Sampler sampler(sp);
    active_sampler_ = sp.plain_greedy() ? nullptr : &sampler;
    struct ResetSampler { Sampler*& p; ~ResetSampler() { p = nullptr; } } reset_sampler{active_sampler_};
    if (!loaded_) return fail("Model not loaded");
    if (prompt_ids.empty()) return fail("Prompt cannot be empty");
    sampler.set_history(prompt_ids.data(), prompt_ids.size());
    // The cache bookkeeping marks image positions with ids derived from the image, so a different picture at the
    // same place is never mistaken for a cached one.
    std::vector<int32_t> cache_ids;
    if (!images_.empty()) {
        for (const ImageSpan& s : images_) {
            const size_t n = size_t(s.gw) * s.gh;
            if (s.pos + n > prompt_ids.size()) return fail("image span past the end of the prompt");
            for (size_t i = 0; i < n; ++i)
                if (prompt_ids[s.pos + i] != image_pad_id_) return fail("image span does not cover image-pad tokens");
        }
        cache_ids = cache_view(prompt_ids);
        speculate = false; // drafts cannot see the image
    }
    const std::vector<int32_t>& prefill_ids = images_.empty() ? prompt_ids : cache_ids;
    if (prompt_ids.size() + max_new_tokens > run_cfg_.max_context) {
        return fail("Prompt + max_new_tokens exceeds max_context");
    }

    LARGE_INTEGER freq_li{};
    QueryPerformanceFrequency(&freq_li);
    const uint64_t qpf = static_cast<uint64_t>(freq_li.QuadPart);
    const size_t E = cfg_.n_embd;

    struct InGenerate { bool& f; InGenerate(bool& x) : f(x) { f = true; } ~InGenerate() { f = false; } } in_gen{in_generate_};
    Qwen35GenStats st{};
    st.prompt_tokens = prompt_ids.size();

    SuffixDecoder suffix;
    if (speculate) suffix.append_batch(prompt_ids.data(), prompt_ids.size());

    const bool use_mtp_spec = (speculate && cfg_.has_mtp && load_stats_.mtp_loaded && run_cfg_.mtp_draft_steps > 0);
    // DFlash drafts first; when its block is not worth checking (prose), the MTP head, if any, drafts instead.
    const bool use_dflash = speculate && dflash_usable();
    const bool use_draft_model = draft_ && !use_mtp_spec && !use_dflash && images_.empty() && cfg_.hc == 0;
    struct DfCapture { bool& f; ~DfCapture() { f = false; } } df_capture{dflash_capture_};
    dflash_capture_ = use_dflash; // prefill and verify rows hand the tapped layers to the DFlash drafter
    std::vector<float> prompt_hs;
    std::vector<int32_t> mtp_pending_toks;
    std::vector<float> mtp_pending_hs;

    const double t0 = qpc_now_ms(qpf);
    auto reuse_r = prefill_prompt(prefill_ids, use_mtp_spec, use_mtp_spec ? &prompt_hs : nullptr);
    if (!reuse_r) return reuse_r.error();
    st.reused_prompt_tokens = *reuse_r;
    st.disk_cached_tokens = pc_loaded_;
    st.prompt_cache_saved = pc_saved_;
    st.prefill_ms = qpc_now_ms(qpf) - t0;
    st.ttft_ms = st.prefill_ms;
    if (st.prefill_ms > 0.0) st.prefill_tps = (prompt_ids.size() * 1000.0) / st.prefill_ms;

    // Seed MTP pending catch-up pairs: for p = R .. T-2, cell[p] = (x_{p+1}, h[p]), R = reused prompt tokens
    // (prompt_hs holds the states of the tokens evaluated now, R .. T-1; the head's rows before R are kept).
    if (use_mtp_spec && prompt_ids.size() >= 2) {
        const size_t R = st.reused_prompt_tokens, n_pre = prompt_ids.size() - 1;
        mtp_pending_toks.assign(prompt_ids.begin() + static_cast<ptrdiff_t>(R + 1), prompt_ids.end());
        mtp_pending_hs.assign(prompt_hs.begin(), prompt_hs.begin() + static_cast<ptrdiff_t>((n_pre - R) * mtp_hd()));
        mtp_kv_pos_ = static_cast<uint32_t>(R);
    }

    std::vector<int32_t> generated;
    if (max_new_tokens == 0) return st;

    int32_t next_tok = static_cast<int32_t>(pick_token(logits_buf_.data(), prompt_ids.size()));
    generated.push_back(next_tok);
    if (speculate) suffix.append(next_tok);
    if (on_token) on_token(next_tok);

    if (next_tok == tokenizer_.eos_id() || next_tok == tokenizer_.im_end_id()) {
        st.generated_tokens = generated.size();
        st.stop_reason = 1;
        return st;
    }

    uint32_t pos = static_cast<uint32_t>(prompt_ids.size());
    const double t_dec0 = qpc_now_ms(qpf);

    while (generated.size() < max_new_tokens && pos < run_cfg_.max_context && !stop_requested_) {
        std::vector<int32_t> draft;
        bool anchored_mtp = false;
        if (use_dflash) {
            const size_t k = (std::min)(max_new_tokens - generated.size(), static_cast<size_t>(run_cfg_.max_context - pos - 1));
            if (auto r = dflash_propose(next_tok, pos, k, draft); !r) return r.error();
            st.spec_dflash_drafted += draft.size();
        } else if (use_draft_model) {
            const size_t k = (std::min)(draft_k_, (std::min)(max_new_tokens - generated.size(),
                                                             static_cast<size_t>(run_cfg_.max_context - pos - 1)));
            std::vector<int32_t> ctx(state_tokens_);
            ctx.push_back(next_tok);
            const double dt0 = qpc_now_ms(qpf);
            auto dr = draft_->draft_propose(ctx, k);
            timing_.decode_mtp_ms += qpc_now_ms(qpf) - dt0;
            if (!dr) return dr.error();
            draft = std::move(*dr);
            st.spec_model_drafted += draft.size();
            if (speculate) { // a long verbatim repeat from the suffix index is free; prefer it
                auto suf_d = suffix.propose((std::min)(size_t(8), max_new_tokens - generated.size()), 2);
                if (suf_d.size() > draft.size()) { draft = std::move(suf_d); st.spec_suffix_drafted += draft.size(); }
            }
        } else if (speculate) {
            const size_t max_d = (std::min)(size_t(5), max_new_tokens - generated.size());
            auto suf_d = suffix.propose(max_d, 2);
            if (!use_mtp_spec || suf_d.size() > run_cfg_.mtp_draft_steps) {
                draft = std::move(suf_d);
                st.spec_suffix_drafted += draft.size();
            }
        }

        if (draft.empty() && use_mtp_spec && (pos + 2 <= run_cfg_.max_context)) {
            const size_t max_mtp_d = (std::min)(static_cast<size_t>(run_cfg_.mtp_draft_steps),
                                                (std::min)(max_new_tokens - generated.size(),
                                                           static_cast<size_t>(run_cfg_.max_context - pos - 1)));
            // Flush pending pairs covering [mtp_kv_pos_ .. pos - 2] into blk.64 KV (KV-only)
            if (!mtp_pending_toks.empty()) {
                const double mt0 = qpc_now_ms(qpf);
                if (auto r = mtp_catchup_and_step(mtp_pending_toks.data(), mtp_pending_hs.data(),
                                                  mtp_pending_toks.size(), mtp_kv_pos_, false); !r) {
                    return r.error();
                }
                timing_.decode_mtp_ms += qpc_now_ms(qpf) - mt0;
                mtp_kv_pos_ += static_cast<uint32_t>(mtp_pending_toks.size());
                mtp_pending_toks.clear();
                mtp_pending_hs.clear();
            }
            // Anchor step at mtp_kv_pos_ == pos - 1: (tok = next_tok, h = last_h_) -> d_1
            int32_t cur_tok = next_tok;
            std::vector<float> cur_h = mtp_seed_h_;
            for (size_t step = 0; step < max_mtp_d && (mtp_kv_pos_ < run_cfg_.max_context); ++step) {
                const double mt0 = qpc_now_ms(qpf);
                if (auto r = mtp_catchup_and_step(&cur_tok, cur_h.data(), 1, mtp_kv_pos_, true); !r) {
                    return r.error();
                }
                timing_.decode_mtp_ms += qpc_now_ms(qpf) - mt0;
                ++mtp_kv_pos_;
                if (step == 0) anchored_mtp = true;
                const int32_t d = static_cast<int32_t>(sample_greedy());
                draft.push_back(d);
                ++st.spec_mtp_drafted;
                cur_tok = d;
                cur_h = mtp_h_;
            }
        }

        if (draft.empty() || pos + 1 + draft.size() > run_cfg_.max_context) {
            if (use_mtp_spec && !anchored_mtp) {
                mtp_pending_toks.push_back(next_tok);
                mtp_pending_hs.insert(mtp_pending_hs.end(), mtp_seed_h_.begin(), mtp_seed_h_.end());
            } else if (use_mtp_spec && anchored_mtp) {
                mtp_kv_pos_ = pos;
            }
            if (auto r = eval_tokens(&next_tok, 1, pos, true, nullptr); !r) {
                state_tokens_valid_ = false;
                return r.error();
            }
            if (use_dflash) if (auto r = dflash_feed(&next_tok, 1, pos, true); !r) return r.error();
            state_tokens_.push_back(next_tok);
            next_tok = static_cast<int32_t>(pick_token(logits_buf_.data(), pos + 1));
            ++pos;
            generated.push_back(next_tok);
            if (speculate) suffix.append(next_tok);
            if (on_token) on_token(next_tok);
            if (next_tok == tokenizer_.eos_id() || next_tok == tokenizer_.im_end_id()) {
                st.stop_reason = 1;
                break;
            }
            continue;
        }

        // Speculative verify batch: [next_tok, d_0, d_1, ...]
        std::vector<int32_t> batch;
        batch.reserve(1 + draft.size());
        batch.push_back(next_tok);
        batch.insert(batch.end(), draft.begin(), draft.end());

        std::vector<float> pre_last_h;
        if (use_mtp_spec && !anchored_mtp) pre_last_h = mtp_seed_h_;

        size_t accepted = 0;
        std::vector<int32_t> preds;
        std::vector<float> acc_hs;
        if (auto r = verify_draft_tokens(batch.data(), batch.size(), pos, accepted, preds,
                                         use_mtp_spec ? &acc_hs : nullptr); !r) {
            state_tokens_valid_ = false;
            return r.error();
        }
        state_tokens_.insert(state_tokens_.end(), batch.begin(), batch.begin() + static_cast<ptrdiff_t>(accepted));
        if (use_dflash) {
            if (auto r = dflash_feed(batch.data(), accepted, pos, true); !r) return r.error();
            if (!anchored_mtp) dflash_note(draft.size(), accepted > 0 ? accepted - 1 : 0); // only DFlash's own blocks
        }
        ++st.spec_verifications;
        st.spec_drafted += draft.size();
        st.spec_accepted += (accepted > 0) ? (accepted - 1) : 0;
        if (use_draft_model) { // draft length follows the acceptance rate
            const size_t ok = (accepted > 0) ? (accepted - 1) : 0;
            if (ok == draft.size() && draft.size() == draft_k_) draft_k_ = (std::min)(draft_k_ + 1, size_t(10));
            else if (ok * 2 < draft.size()) draft_k_ = (std::max)(draft_k_ - 1, size_t(2));
        }

        if (use_mtp_spec) {
            if (anchored_mtp) {
                mtp_kv_pos_ = pos;
            } else {
                mtp_pending_toks.push_back(next_tok);
                mtp_pending_hs.insert(mtp_pending_hs.end(), pre_last_h.begin(), pre_last_h.end());
            }
            for (size_t k = 0; k + 1 < accepted; ++k) {
                mtp_pending_toks.push_back(preds[k]);
                mtp_pending_hs.insert(mtp_pending_hs.end(),
                                      acc_hs.begin() + static_cast<ptrdiff_t>(k * mtp_hd()),
                                      acc_hs.begin() + static_cast<ptrdiff_t>((k + 1) * mtp_hd()));
            }
        }

        bool hit_eos = false;
        for (size_t k = 0; k < accepted; ++k) {
            const int32_t tok_k = preds[k];
            ++pos;
            generated.push_back(tok_k);
            if (speculate) suffix.append(tok_k);
            if (on_token) on_token(tok_k);
            if (tok_k == tokenizer_.eos_id() || tok_k == tokenizer_.im_end_id()) {
                st.stop_reason = 1;
                hit_eos = true;
                break;
            }
            if (generated.size() >= max_new_tokens) break;
        }
        next_tok = preds.back();
        if (hit_eos) break;
    }

    st.decode_ms = qpc_now_ms(qpf) - t_dec0;
    st.generated_tokens = generated.size();
    if (st.decode_ms > 0.0 && st.generated_tokens > 1) {
        st.decode_tps = ((st.generated_tokens - 1) * 1000.0) / st.decode_ms;
    }
    if (use_dflash && std::getenv("RI_DFLASH_STATS")) dflash_report(st.spec_verifications, st.spec_accepted);
    return st;
}

#include "models/qwen35_dflash.inc"

} // namespace winfer
