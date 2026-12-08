// Device-resident single-token decode kernels for dense Qwen3-style transformers (compiled to PTX by
// scripts/gen_cuda_ptx.py, no CUDA headers). Together with q8p8_gemv (matmul.cu) they run a whole decode step on
// the GPU: weights, KV cache and activations stay in VRAM; only the embedding row goes up and the logits come down.
//
// The token position is read from device memory (pos_p) instead of a kernel argument, so one captured CUDA graph
// replays every decode step unchanged.
//
// KV cache layout (same as the CPU engine, so ranges copy 1:1): [layer][kv_head][max_ctx][head_dim] of BF16.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Sum over the whole block (blockDim.x a multiple of 32, <= 1024). sh must hold 32 floats.
// Safe for one reduction per kernel (2 barriers instead of 3).
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < nw) ? sh[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

// Round-to-nearest-even F32 -> BF16, quiet NaNs (bit-identical to the CPU store_bf16_row_avx2).
__device__ __forceinline__ u16 f2bf(float f) {
    const u32 x = __float_as_uint(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (u16)((x >> 16) | 0x40u);
    return (u16)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }

template <int D>
__device__ __forceinline__ void load_bf_vec(const u16* p, float* dst) {
    if constexpr (D == 2) {
        const u32 v = *reinterpret_cast<const u32*>(p);
        dst[0] = bf2f((u16)(v & 0xffffu));
        dst[1] = bf2f((u16)(v >> 16));
    } else if constexpr (D == 4) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        dst[0] = bf2f((u16)(v.x & 0xffffu)); dst[1] = bf2f((u16)(v.x >> 16));
        dst[2] = bf2f((u16)(v.y & 0xffffu)); dst[3] = bf2f((u16)(v.y >> 16));
    } else if constexpr (D == 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        dst[0] = bf2f((u16)(v.x & 0xffffu)); dst[1] = bf2f((u16)(v.x >> 16));
        dst[2] = bf2f((u16)(v.y & 0xffffu)); dst[3] = bf2f((u16)(v.y >> 16));
        dst[4] = bf2f((u16)(v.z & 0xffffu)); dst[5] = bf2f((u16)(v.z >> 16));
        dst[6] = bf2f((u16)(v.w & 0xffffu)); dst[7] = bf2f((u16)(v.w >> 16));
    } else {
#pragma unroll
        for (int d = 0; d < D; ++d) dst[d] = bf2f(p[d]);
    }
}

// y = x / sqrt(mean(x^2) + eps) * w. One block.
extern "C" __global__ void __launch_bounds__(1024)
rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, u32 n, float eps) {
    const u32 tok = blockIdx.y; x += (u64)tok * n; y += (u64)tok * n;
    __shared__ float sh[32];
    if ((n & 3u) == 0u) {
        const u32 n4 = n >> 2, tid = threadIdx.x;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 h0 = (tid < n4) ? x4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ss = (tid < n4) ? fmaf(h0.x, h0.x, fmaf(h0.y, h0.y, fmaf(h0.z, h0.z, h0.w * h0.w))) : 0.0f;
        for (u32 j = tid + blockDim.x; j < n4; j += blockDim.x) {
            const float4 v = x4[j];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
        if (tid < n4) {
            const float4 wt = w4[tid];
            y4[tid] = make_float4(h0.x * inv * wt.x, h0.y * inv * wt.y, h0.z * inv * wt.z, h0.w * inv * wt.w);
        }
        for (u32 j = tid + blockDim.x; j < n4; j += blockDim.x) {
            const float4 v = x4[j], wt = w4[j];
            y4[j] = make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w);
        }
    } else {
        float ss = 0.0f;
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
        const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
    }
}

// hidden += r; y = rmsnorm(hidden) * w. One block.
extern "C" __global__ void __launch_bounds__(1024)
add_rmsnorm_f32(float* __restrict__ hidden, const float* __restrict__ r, const float* __restrict__ w,
                float* __restrict__ y, u32 n, float eps) {
    const u32 tok = blockIdx.y; hidden += (u64)tok * n; r += (u64)tok * n; y += (u64)tok * n;
    __shared__ float sh[32];
    if ((n & 3u) == 0u) {
        const u32 n4 = n >> 2, tid = threadIdx.x;
        float4* h4 = reinterpret_cast<float4*>(hidden);
        const float4* r4 = reinterpret_cast<const float4*>(r);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(y);
        float4 h0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ss = 0.0f;
        if (tid < n4) {
            const float4 a = h4[tid], b = r4[tid];
            h0 = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            h4[tid] = h0;
            ss = fmaf(h0.x, h0.x, fmaf(h0.y, h0.y, fmaf(h0.z, h0.z, h0.w * h0.w)));
        }
        for (u32 j = tid + blockDim.x; j < n4; j += blockDim.x) {
            const float4 a = h4[j], b = r4[j];
            const float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            h4[j] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
        if (tid < n4) {
            const float4 wt = w4[tid];
            y4[tid] = make_float4(h0.x * inv * wt.x, h0.y * inv * wt.y, h0.z * inv * wt.z, h0.w * inv * wt.w);
        }
        for (u32 j = tid + blockDim.x; j < n4; j += blockDim.x) {
            const float4 v = h4[j], wt = w4[j];
            y4[j] = make_float4(v.x * inv * wt.x, v.y * inv * wt.y, v.z * inv * wt.z, v.w * inv * wt.w);
        }
    } else {
        float ss = 0.0f;
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) {
            const float h = hidden[i] + r[i];
            hidden[i] = h;
            ss = fmaf(h, h, ss);
        }
        const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) y[i] = hidden[i] * inv * w[i];
    }
}

// Per-head Q/K RMSNorm + NeoX RoPE, K and V appended to the BF16 cache at position *pos_p.
// qkv = [q (n_head*hd) | k (n_kv*hd) | v (n_kv*hd)]. Grid: n_head + 2*n_kv blocks of hd/2 threads
// (blocks [0,n_head) = q heads, then k heads, then v heads). Thread i owns the rotary pair (i, i + hd/2).
extern "C" __global__ void __launch_bounds__(512)
qk_norm_rope_kv(float* __restrict__ qkv, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                const float* __restrict__ inv_freq, const u32* __restrict__ pos_p, u16* __restrict__ k_cache,
                u16* __restrict__ v_cache, u32 n_head, u32 n_kv, u32 hd, u32 max_ctx, float eps) {
    __shared__ float sh[32];
    const u32 b = blockIdx.x, tok = blockIdx.y, i = threadIdx.x, half = hd >> 1;
    const u32 pos = *pos_p + tok;
    const u32 q_dim = n_head * hd, kv_dim = n_kv * hd;
    qkv += (u64)tok * (q_dim + 2u * kv_dim);
    if (b >= n_head + n_kv) { // V head: convert + append
        const u32 kh = b - n_head - n_kv;
        const float* v = qkv + q_dim + kv_dim + kh * hd;
        u16* dst = v_cache + ((u64)kh * max_ctx + pos) * hd;
        dst[i] = f2bf(v[i]);
        dst[i + half] = f2bf(v[i + half]);
        return;
    }
    const bool is_q = b < n_head;
    float* a = is_q ? (qkv + b * hd) : (qkv + q_dim + (b - n_head) * hd);
    const float* w = is_q ? q_norm : k_norm;
    float x0 = a[i], x1 = a[i + half];
    const float inv = rsqrtf(block_sum(fmaf(x0, x0, x1 * x1), sh) / (float)hd + eps);
    x0 = x0 * inv * w[i];
    x1 = x1 * inv * w[i + half];
    float s, c;
    sincosf((float)pos * inv_freq[i], &s, &c);
    const float y0 = x0 * c - x1 * s;
    const float y1 = x0 * s + x1 * c;
    if (is_q) {
        a[i] = y0;
        a[i + half] = y1;
    } else {
        u16* dst = k_cache + ((u64)(b - n_head) * max_ctx + pos) * hd;
        dst[i] = f2bf(y0);
        dst[i + half] = f2bf(y1);
    }
}

// Single-query causal GQA attention over cache positions [0, *pos_p]. One 512-thread block per query head;
// each of the 16 warps streams every 16th position with an online softmax (lane owns D = hd/32 contiguous dims),
// then the warps' partial (max, sum, acc) are merged in shared memory.
#define ATTN_WARPS 16
template <int D>
__device__ __forceinline__ void attn_decode_impl(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                                 const u16* __restrict__ v_cache, float* __restrict__ out,
                                                 const u32* __restrict__ pos_p, u32 n_head, u32 n_kv, u32 max_ctx,
                                                 float scale) {
    constexpr u32 hd = 32u * D;
    __shared__ float sm_m[ATTN_WARPS], sm_l[ATTN_WARPS];
    __shared__ float sm_acc[ATTN_WARPS][hd];
    const u32 h = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const u32 kh = h / (n_head / n_kv);
    const u32 n_ctx = *pos_p + tok + 1u;
    q += (u64)tok * (n_head + 2u * n_kv) * hd;
    out += (u64)tok * n_head * hd;
    float qr[D], acc[D];
#pragma unroll
    for (int d = 0; d < D; ++d) {
        qr[d] = q[h * hd + lane * D + d] * scale;
        acc[d] = 0.0f;
    }
    const u16* kb = k_cache + (u64)kh * max_ctx * hd + lane * D;
    const u16* vb = v_cache + (u64)kh * max_ctx * hd + lane * D;
    float m = NEG_INF, l = 0.0f;
    u32 p = warp;
    // Two positions per iteration with coalesced 64/128-bit BF16 loads.
    for (; p + ATTN_WARPS < n_ctx; p += 2 * ATTN_WARPS) {
        float kv0[D], kv1[D];
        load_bf_vec<D>(kb + (u64)p * hd, kv0);
        load_bf_vec<D>(kb + (u64)(p + ATTN_WARPS) * hd, kv1);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            s0 = fmaf(qr[d], kv0[d], s0);
            s1 = fmaf(qr[d], kv1[d], s1);
        }
        s0 = warp_sum(s0);
        s1 = warp_sum(s1);
        const float mn = fmaxf(m, fmaxf(s0, s1));
        const float corr = __expf(m - mn), e0 = __expf(s0 - mn), e1 = __expf(s1 - mn);
        l = l * corr + e0 + e1;
        float vv0[D], vv1[D];
        load_bf_vec<D>(vb + (u64)p * hd, vv0);
        load_bf_vec<D>(vb + (u64)(p + ATTN_WARPS) * hd, vv1);
#pragma unroll
        for (int d = 0; d < D; ++d) acc[d] = fmaf(e1, vv1[d], fmaf(e0, vv0[d], acc[d] * corr));
        m = mn;
    }
    if (p < n_ctx) {
        float kv0[D], vv0[D];
        load_bf_vec<D>(kb + (u64)p * hd, kv0);
        load_bf_vec<D>(vb + (u64)p * hd, vv0);
        float s0 = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) s0 = fmaf(qr[d], kv0[d], s0);
        s0 = warp_sum(s0);
        const float mn = fmaxf(m, s0);
        const float corr = __expf(m - mn), e0 = __expf(s0 - mn);
        l = l * corr + e0;
#pragma unroll
        for (int d = 0; d < D; ++d) acc[d] = fmaf(e0, vv0[d], acc[d] * corr);
        m = mn;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int d = 0; d < D; ++d) sm_acc[warp][lane * D + d] = acc[d];
    __syncthreads();
    for (u32 t = threadIdx.x; t < hd; t += blockDim.x) {
        float M = NEG_INF;
#pragma unroll
        for (int w = 0; w < ATTN_WARPS; ++w) M = fmaxf(M, sm_m[w]);
        float L = 0.0f, o = 0.0f;
#pragma unroll
        for (int w = 0; w < ATTN_WARPS; ++w) {
            if (sm_l[w] > 0.0f) {
                const float f = __expf(sm_m[w] - M);
                L = fmaf(sm_l[w], f, L);
                o = fmaf(sm_acc[w][t], f, o);
            }
        }
        out[h * hd + t] = o / L;
    }
}

extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd64(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                 u32 max_ctx, float scale) {
    attn_decode_impl<2>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd128(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                  u32 max_ctx, float scale) {
    attn_decode_impl<4>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_decode_hd256(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 n_head, u32 n_kv,
                  u32 max_ctx, float scale) {
    attn_decode_impl<8>(q, k, v, o, pos_p, n_head, n_kv, max_ctx, scale);
}

// GQA-grouped Split-K Flash-Decoding: 1 block per (kv_head, tok, split) loads each K/V position ONCE via
// coalesced 64/128-bit loads and updates all G query heads in the group simultaneously.
#define SPLIT_WARPS 8
#define SPLIT_DIRECT_THRESH 128u
template <int D, int G>
__device__ __forceinline__ void attn_gqa_split_impl(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                                    const u16* __restrict__ v_cache, float* __restrict__ out,
                                                    float* __restrict__ partial, const u32* __restrict__ pos_p,
                                                    u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    constexpr u32 hd = 32u * D;
    const u32 kh = blockIdx.x, tok = blockIdx.y, s = blockIdx.z, lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const u32 n_ctx = *pos_p + tok + 1u;
    const bool direct = (n_ctx < SPLIT_DIRECT_THRESH);
    if (direct && s > 0u) return;

    __shared__ float sm_m[SPLIT_WARPS], sm_l[SPLIT_WARPS];
    __shared__ float sm_acc[SPLIT_WARPS][hd];
    const u32 h0 = kh * G;
    const u32 p_start = direct ? 0u : (u32)(((u64)n_ctx * s) / n_splits);
    const u32 p_end   = direct ? n_ctx : (u32)(((u64)n_ctx * (s + 1u)) / n_splits);

    q += (u64)tok * (n_head + 2u * n_kv) * hd;
    out += (u64)tok * n_head * hd;
    float qr[G][D], acc[G][D], m[G], l[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = NEG_INF;
        l[g] = 0.0f;
#pragma unroll
        for (int d = 0; d < D; ++d) {
            qr[g][d] = q[(h0 + g) * hd + lane * D + d] * scale;
            acc[g][d] = 0.0f;
        }
    }
    const u16* kb = k_cache + (u64)kh * max_ctx * hd + lane * D;
    const u16* vb = v_cache + (u64)kh * max_ctx * hd + lane * D;
    u32 p = p_start + warp;
    for (; p + SPLIT_WARPS < p_end; p += 2u * SPLIT_WARPS) {
        float kv0[D], kv1[D];
        load_bf_vec<D>(kb + (u64)p * hd, kv0);
        load_bf_vec<D>(kb + (u64)(p + SPLIT_WARPS) * hd, kv1);
        float s0[G], s1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int d = 0; d < D; ++d) {
                d0 = fmaf(qr[g][d], kv0[d], d0);
                d1 = fmaf(qr[g][d], kv1[d], d1);
            }
            s0[g] = warp_sum(d0);
            s1[g] = warp_sum(d1);
        }
        float vv0[D], vv1[D];
        load_bf_vec<D>(vb + (u64)p * hd, vv0);
        load_bf_vec<D>(vb + (u64)(p + SPLIT_WARPS) * hd, vv1);
        float corr[G], e0[G], e1[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mn = fmaxf(m[g], fmaxf(s0[g], s1[g]));
            corr[g] = __expf(m[g] - mn);
            e0[g] = __expf(s0[g] - mn);
            e1[g] = __expf(s1[g] - mn);
            l[g] = l[g] * corr[g] + e0[g] + e1[g];
            m[g] = mn;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int d = 0; d < D; ++d) acc[g][d] = fmaf(e1[g], vv1[d], fmaf(e0[g], vv0[d], acc[g][d] * corr[g]));
        }
    }
    if (p < p_end) {
        float kv0[D];
        load_bf_vec<D>(kb + (u64)p * hd, kv0);
        float s0[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float d0 = 0.0f;
#pragma unroll
            for (int d = 0; d < D; ++d) d0 = fmaf(qr[g][d], kv0[d], d0);
            s0[g] = warp_sum(d0);
        }
        float vv0[D];
        load_bf_vec<D>(vb + (u64)p * hd, vv0);
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float mn = fmaxf(m[g], s0[g]);
            const float corr = __expf(m[g] - mn), e0 = __expf(s0[g] - mn);
            l[g] = l[g] * corr + e0;
#pragma unroll
            for (int d = 0; d < D; ++d) acc[g][d] = fmaf(e0, vv0[d], acc[g][d] * corr);
            m[g] = mn;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (lane == 0) {
            sm_m[warp] = m[g];
            sm_l[warp] = l[g];
        }
#pragma unroll
        for (int d = 0; d < D; ++d) sm_acc[warp][lane * D + d] = acc[g][d];
        __syncthreads();
        const u32 h = h0 + (u32)g;
        if (direct) {
            for (u32 t = threadIdx.x; t < hd; t += blockDim.x) {
                float M = NEG_INF;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) M = fmaxf(M, sm_m[w]);
                float L = 0.0f, o = 0.0f;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) {
                    if (sm_l[w] > 0.0f) {
                        const float f = __expf(sm_m[w] - M);
                        L = fmaf(sm_l[w], f, L);
                        o = fmaf(sm_acc[w][t], f, o);
                    }
                }
                out[h * hd + t] = o / L;
            }
        } else {
            const u64 p_base = (((u64)tok * n_head + h) * n_splits + s) * (hd + 2u);
            if (threadIdx.x == 0) {
                float M = NEG_INF;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) M = fmaxf(M, sm_m[w]);
                float L = 0.0f;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) {
                    if (sm_l[w] > 0.0f) L = fmaf(sm_l[w], __expf(sm_m[w] - M), L);
                }
                partial[p_base + hd] = M;
                partial[p_base + hd + 1u] = L;
            }
            for (u32 t = threadIdx.x; t < hd; t += blockDim.x) {
                float M = NEG_INF;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) M = fmaxf(M, sm_m[w]);
                float o = 0.0f;
#pragma unroll
                for (int w = 0; w < SPLIT_WARPS; ++w) {
                    if (sm_l[w] > 0.0f) o = fmaf(sm_acc[w][t], __expf(sm_m[w] - M), o);
                }
                partial[p_base + t] = o;
            }
        }
        if (g + 1 < G) __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256)
attn_gqa2_split_hd64(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                     u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<2, 2>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}
extern "C" __global__ void __launch_bounds__(256)
attn_gqa2_split_hd128(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                      u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<4, 2>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}
extern "C" __global__ void __launch_bounds__(256)
attn_gqa2_split_hd256(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                      u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<8, 2>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}
extern "C" __global__ void __launch_bounds__(256)
attn_gqa4_split_hd64(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                     u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<2, 4>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}
extern "C" __global__ void __launch_bounds__(256)
attn_gqa4_split_hd128(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                      u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<4, 4>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}
extern "C" __global__ void __launch_bounds__(256)
attn_gqa4_split_hd256(const float* q, const u16* k, const u16* v, float* o, float* partial, const u32* pos_p,
                      u32 n_head, u32 n_kv, u32 max_ctx, float scale, u32 n_splits) {
    attn_gqa_split_impl<8, 4>(q, k, v, o, partial, pos_p, n_head, n_kv, max_ctx, scale, n_splits);
}

// Tiled causal GQA prefill attention: 512 threads (16 warps) process bq = 32/G tokens x G heads = 32 queries per block.
// K_sh and V_sh cache 16 BF16 KV positions per tile, cutting KV global memory reads by up to 32x.
template <int D>
__device__ __forceinline__ void attn_prefill_impl(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                                   const u16* __restrict__ v_cache, float* __restrict__ out,
                                                   const u32* __restrict__ pos_p, u32 m, u32 n_head, u32 n_kv,
                                                   u32 max_ctx, float scale) {
    constexpr u32 hd = 32u * D;
    __shared__ u16 K_sh[16][hd], V_sh[16][hd];
    const u32 kh = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 G = n_head / n_kv;
    const u32 bw = 16u / G; // query-token slots per warp step (2 steps per warp -> bq = 2 * bw)
    const u32 bq = bw * 2u;
    const u32 t0 = blockIdx.y * bq + (wid / G);
    const u32 t1 = t0 + bw;
    const u32 h = kh * G + (wid % G);
    const u32 pos0 = *pos_p;
    const u32 p_max = pos0 + ((m < (blockIdx.y + 1u) * bq) ? m : (blockIdx.y + 1u) * bq);
    const u32 n0 = (t0 < m) ? (pos0 + t0 + 1u) : 0u;
    const u32 n1 = (t1 < m) ? (pos0 + t1 + 1u) : 0u;
    const u32 q_stride = (n_head + 2u * n_kv) * hd;

    float qr0[D], qr1[D], acc0[D], acc1[D];
    float m0 = NEG_INF, l0 = 0.0f, m1 = NEG_INF, l1 = 0.0f;
#pragma unroll
    for (int d = 0; d < D; ++d) {
        qr0[d] = (t0 < m) ? q[(u64)t0 * q_stride + h * hd + lane * D + d] * scale : 0.0f;
        qr1[d] = (t1 < m) ? q[(u64)t1 * q_stride + h * hd + lane * D + d] * scale : 0.0f;
        acc0[d] = 0.0f;
        acc1[d] = 0.0f;
    }

    const u16* kb = k_cache + (u64)kh * max_ctx * hd + lane * D;
    const u16* vb = v_cache + (u64)kh * max_ctx * hd + lane * D;
    for (u32 p0 = 0u; p0 < p_max; p0 += 16u) {
        const u32 pl = p0 + wid;
        if (pl < p_max) {
            if constexpr (D == 2) {
                *reinterpret_cast<u32*>(&K_sh[wid][lane * 2u]) = *reinterpret_cast<const u32*>(kb + (u64)pl * hd);
                *reinterpret_cast<u32*>(&V_sh[wid][lane * 2u]) = *reinterpret_cast<const u32*>(vb + (u64)pl * hd);
            } else if constexpr (D == 4) {
                *reinterpret_cast<uint2*>(&K_sh[wid][lane * 4u]) = *reinterpret_cast<const uint2*>(kb + (u64)pl * hd);
                *reinterpret_cast<uint2*>(&V_sh[wid][lane * 4u]) = *reinterpret_cast<const uint2*>(vb + (u64)pl * hd);
            } else {
                *reinterpret_cast<uint4*>(&K_sh[wid][lane * 8u]) = *reinterpret_cast<const uint4*>(kb + (u64)pl * hd);
                *reinterpret_cast<uint4*>(&V_sh[wid][lane * 8u]) = *reinterpret_cast<const uint4*>(vb + (u64)pl * hd);
            }
        }
        __syncthreads();
        const u32 tile_end = (p_max - p0 < 16u) ? (p_max - p0) : 16u;
        if (t0 < m) {
            for (u32 kp = 0u; kp < tile_end; ++kp) {
                const u32 p = p0 + kp;
                float kv[D], vv[D];
                load_bf_vec<D>(&K_sh[kp][lane * D], kv);
                load_bf_vec<D>(&V_sh[kp][lane * D], vv);
                if (p < n0) {
                    float d0 = 0.0f;
#pragma unroll
                    for (int d = 0; d < D; ++d) d0 = fmaf(qr0[d], kv[d], d0);
                    const float s0 = warp_sum(d0);
                    const float mn = fmaxf(m0, s0), corr = __expf(m0 - mn), ex = __expf(s0 - mn);
                    l0 = l0 * corr + ex;
#pragma unroll
                    for (int d = 0; d < D; ++d) acc0[d] = fmaf(ex, vv[d], acc0[d] * corr);
                    m0 = mn;
                }
                if (t1 < m && p < n1) {
                    float d1 = 0.0f;
#pragma unroll
                    for (int d = 0; d < D; ++d) d1 = fmaf(qr1[d], kv[d], d1);
                    const float s1 = warp_sum(d1);
                    const float mn = fmaxf(m1, s1), corr = __expf(m1 - mn), ex = __expf(s1 - mn);
                    l1 = l1 * corr + ex;
#pragma unroll
                    for (int d = 0; d < D; ++d) acc1[d] = fmaf(ex, vv[d], acc1[d] * corr);
                    m1 = mn;
                }
            }
        }
        __syncthreads();
    }
    if (t0 < m) {
        const float inv0 = 1.0f / l0;
        float* o0 = out + ((u64)t0 * n_head + h) * hd + lane * D;
#pragma unroll
        for (int d = 0; d < D; ++d) o0[d] = acc0[d] * inv0;
    }
    if (t1 < m) {
        const float inv1 = 1.0f / l1;
        float* o1 = out + ((u64)t1 * n_head + h) * hd + lane * D;
#pragma unroll
        for (int d = 0; d < D; ++d) o1[d] = acc1[d] * inv1;
    }
}

extern "C" __global__ void __launch_bounds__(512)
attn_prefill_hd64(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                  u32 max_ctx, float scale) {
    attn_prefill_impl<2>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_prefill_hd128(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                   u32 max_ctx, float scale) {
    attn_prefill_impl<4>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void __launch_bounds__(512)
attn_prefill_hd256(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                   u32 max_ctx, float scale) {
    attn_prefill_impl<8>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}

extern "C" __global__ void __launch_bounds__(256)
attn_combine(const float* __restrict__ partial, float* __restrict__ out, const u32* __restrict__ pos_p,
             u32 n_head, u32 hd, u32 n_splits) {
    const u32 h = blockIdx.x, tok = blockIdx.y, t = threadIdx.x;
    if (*pos_p + tok + 1u < SPLIT_DIRECT_THRESH) return;
    const u32 stride = hd + 2u;
    const u64 base = (((u64)tok * n_head + h) * n_splits) * stride;
    float M = NEG_INF;
    for (u32 s = 0; s < n_splits; ++s) M = fmaxf(M, partial[base + (u64)s * stride + hd]);
    float L = 0.0f, o = 0.0f;
    for (u32 s = 0; s < n_splits; ++s) {
        const u64 sb = base + (u64)s * stride;
        const float ls = partial[sb + hd + 1u];
        if (ls > 0.0f) {
            const float f = __expf(partial[sb + hd] - M);
            L = fmaf(ls, f, L);
            o = fmaf(partial[sb + t], f, o);
        }
    }
    out[((u64)tok * n_head + h) * hd + t] = o / L;
}

// out[i] = silu(gu[i]) * gu[ff + i]  (gu = [gate | up] from one concatenated GEMV).
extern "C" __global__ void __launch_bounds__(256)
swiglu_f32(const float* __restrict__ gu, float* __restrict__ out, u32 ff) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    gu += (u64)tok * (2u * ff);
    out += (u64)tok * ff;
    if (i >= ff) return;
    const float g = gu[i];
    out[i] = g / (1.0f + expf(-g)) * gu[ff + i];
}

// out[tok, i] = silu(gate[tok, i]) * up[tok, i] for unfused gate/up at M > 1.
extern "C" __global__ void __launch_bounds__(256)
swiglu_split_f32(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, u32 ff) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    if (i >= ff) return;
    const u64 idx = (u64)tok * ff + i;
    const float g = gate[idx];
    out[idx] = g / (1.0f + expf(-g)) * up[idx];
}

// Repack planar [Q (M, q_dim) | K (M, kv_dim) | V (M, kv_dim)] -> interleaved [tok, q|k|v] for unfused M > 1.
extern "C" __global__ void __launch_bounds__(256)
pack_qkv_rows(const float* __restrict__ src, float* __restrict__ dst, u32 m, u32 q_dim, u32 kv_dim) {
    const u32 tok = blockIdx.y, qkv_dim = q_dim + 2u * kv_dim;
    const u32 stride = gridDim.x * blockDim.x;
    const float* qs = src + (u64)tok * q_dim;
    const float* ks = src + (u64)m * q_dim + (u64)tok * kv_dim;
    const float* vs = src + (u64)m * (q_dim + kv_dim) + (u64)tok * kv_dim;
    float* dt = dst + (u64)tok * qkv_dim;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < qkv_dim; i += stride) {
        dt[i] = (i < q_dim) ? qs[i] : (i < q_dim + kv_dim) ? ks[i - q_dim] : vs[i - q_dim - kv_dim];
    }
}


__device__ __forceinline__ void argmax_warp(float& v, u32& idx) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const u32 oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
}

// Stage 1 greedy argmax: grid (n_blocks <= 256, M), 256 threads/block. Smallest index wins ties.
extern "C" __global__ void __launch_bounds__(256)
argmax_stage1(const float* __restrict__ x, float* __restrict__ p_val, u32* __restrict__ p_idx, u32 n, u32 n_blocks) {
    __shared__ float sv[8];
    __shared__ u32 si[8];
    const u32 tok = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    x += (u64)tok * n;
    const u32 stride = n_blocks * 256u;
    float bv = NEG_INF;
    u32 bi = 0xffffffffu;
    for (u32 i = blockIdx.x * 256u + tid; i < n; i += stride) {
        const float v = x[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    argmax_warp(bv, bi);
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float tv = (lane < 8u) ? sv[lane] : NEG_INF;
        u32 ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        argmax_warp(tv, ti);
        if (lane == 0) {
            const u64 out_off = (u64)tok * n_blocks + blockIdx.x;
            p_val[out_off] = tv;
            p_idx[out_off] = ti;
        }
    }
}

// Stage 2 greedy argmax: grid (1, M), 256 threads/block, reduces n_blocks <= 256 partials -> out_idx[M].
extern "C" __global__ void __launch_bounds__(256)
argmax_stage2(const float* __restrict__ p_val, const u32* __restrict__ p_idx, u32* __restrict__ out_idx, u32 n_blocks) {
    __shared__ float sv[8];
    __shared__ u32 si[8];
    const u32 tok = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const u64 base = (u64)tok * n_blocks;
    float bv = (tid < n_blocks) ? p_val[base + tid] : NEG_INF;
    u32 bi = (tid < n_blocks) ? p_idx[base + tid] : 0xffffffffu;
    argmax_warp(bv, bi);
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float tv = (lane < 8u) ? sv[lane] : NEG_INF;
        u32 ti = (lane < 8u) ? si[lane] : 0xffffffffu;
        argmax_warp(tv, ti);
        if (lane == 0) out_idx[tok] = ti;
    }
}

// Warp helper: quantize one 256-col superblock (8 floats per lane) into Q8_K (q8x, q8d).
__device__ __forceinline__ void quantize_q8k_warp8(const float* vs, u32 sb, u32 lane,
                                                     signed char* __restrict__ qx, float* __restrict__ qd) {
    float amax = 0.0f, mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float a = fabsf(vs[i]);
        if (a > amax) { amax = a; mx = vs[i]; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, amax, o);
        const float om = __shfl_xor_sync(0xffffffffu, mx, o);
        if (oa > amax) { amax = oa; mx = om; }
    }
    signed char* qb = qx + (u64)sb * 256u + lane * 8u;
    if (amax == 0.0f) {
        if (lane == 0u) qd[sb] = 0.0f;
        *reinterpret_cast<uint2*>(qb) = make_uint2(0u, 0u);
        return;
    }
    const float iscale = -127.0f / mx;
    if (lane == 0u) qd[sb] = 1.0f / iscale;
    u32 p0 = 0u, p1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(iscale * vs[i]);
        if (q > 127) q = 127;
        p0 |= ((u32)(u8)(signed char)q) << (i * 8);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(iscale * vs[4 + i]);
        if (q > 127) q = 127;
        p1 |= ((u32)(u8)(signed char)q) << (i * 8);
    }
    *reinterpret_cast<uint2*>(qb) = make_uint2(p0, p1);
}

// M=1 RMSNorm + direct Q8_K quantization (n % 256 == 0, blockDim.x = 256). Optionally also writes float y.
extern "C" __global__ void __launch_bounds__(256)
rmsnorm_q8k_f32(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                signed char* __restrict__ qx, float* __restrict__ qd, u32 n, float eps) {
    __shared__ float sh[32];
    const u32 n4 = n >> 2, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, nw = blockDim.x >> 5;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float ss = 0.0f;
    for (u32 j = tid; j < n4; j += blockDim.x) {
        const float4 v = x4[j];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
    const u32 nsb = n >> 8;
    for (u32 sb = wid; sb < nsb; sb += nw) {
        const u32 off = sb * 256u + lane * 8u;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + off));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + off + 4u));
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + off));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + off + 4u));
        const float vs[8] = {x0.x * inv * w0.x, x0.y * inv * w0.y, x0.z * inv * w0.z, x0.w * inv * w0.w,
                             x1.x * inv * w1.x, x1.y * inv * w1.y, x1.z * inv * w1.z, x1.w * inv * w1.w};
        if (y) {
            *reinterpret_cast<float4*>(y + off)      = make_float4(vs[0], vs[1], vs[2], vs[3]);
            *reinterpret_cast<float4*>(y + off + 4u) = make_float4(vs[4], vs[5], vs[6], vs[7]);
        }
        quantize_q8k_warp8(vs, sb, lane, qx, qd);
    }
}

// M=1 hidden += r; RMSNorm + direct Q8_K quantization (n % 256 == 0, blockDim.x = 256).
extern "C" __global__ void __launch_bounds__(256)
add_rmsnorm_q8k_f32(float* __restrict__ hidden, const float* __restrict__ r, const float* __restrict__ w,
                    float* __restrict__ y, signed char* __restrict__ qx, float* __restrict__ qd, u32 n, float eps) {
    __shared__ float sh[32];
    const u32 n4 = n >> 2, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5, nw = blockDim.x >> 5;
    float4* h4 = reinterpret_cast<float4*>(hidden);
    const float4* r4 = reinterpret_cast<const float4*>(r);
    float ss = 0.0f;
    for (u32 j = tid; j < n4; j += blockDim.x) {
        const float4 a = h4[j], b = r4[j];
        const float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        h4[j] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float inv = rsqrtf(block_sum(ss, sh) / (float)n + eps);
    const u32 nsb = n >> 8;
    for (u32 sb = wid; sb < nsb; sb += nw) {
        const u32 off = sb * 256u + lane * 8u;
        const float4 h0 = *reinterpret_cast<const float4*>(hidden + off);
        const float4 h1 = *reinterpret_cast<const float4*>(hidden + off + 4u);
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + off));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + off + 4u));
        const float vs[8] = {h0.x * inv * w0.x, h0.y * inv * w0.y, h0.z * inv * w0.z, h0.w * inv * w0.w,
                             h1.x * inv * w1.x, h1.y * inv * w1.y, h1.z * inv * w1.z, h1.w * inv * w1.w};
        if (y) {
            *reinterpret_cast<float4*>(y + off)      = make_float4(vs[0], vs[1], vs[2], vs[3]);
            *reinterpret_cast<float4*>(y + off + 4u) = make_float4(vs[4], vs[5], vs[6], vs[7]);
        }
        quantize_q8k_warp8(vs, sb, lane, qx, qd);
    }
}

// M=1 SwiGLU + direct Q8_K quantization (one 256-thread block = one 256-col superblock).
extern "C" __global__ void __launch_bounds__(256)
swiglu_q8k_f32(const float* __restrict__ gu, signed char* __restrict__ qx, float* __restrict__ qd, u32 ff) {
    __shared__ float sa[8], sm[8];
    const u32 sb = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    gu += (u64)tok * 2u * ff;
    qx += (u64)tok * ff;
    qd += (u64)tok * (ff >> 8);
    const u32 idx = sb * 256u + tid;
    const float g = gu[idx];
    const float v = (g / (1.0f + expf(-g))) * gu[ff + idx];
    float amax = fabsf(v), mx = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, amax, o);
        const float om = __shfl_xor_sync(0xffffffffu, mx, o);
        if (oa > amax) { amax = oa; mx = om; }
    }
    if (lane == 0u) { sa[wid] = amax; sm[wid] = mx; }
    __syncthreads();
    if (wid == 0u) {
        float ba = (lane < 8u) ? sa[lane] : 0.0f;
        float bm = (lane < 8u) ? sm[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float oa = __shfl_xor_sync(0xffffffffu, ba, o);
            const float om = __shfl_xor_sync(0xffffffffu, bm, o);
            if (oa > ba) { ba = oa; bm = om; }
        }
        if (lane == 0u) { sa[0] = ba; sm[0] = bm; }
    }
    __syncthreads();
    const float ba = sa[0], bm = sm[0];
    if (ba == 0.0f) {
        if (tid == 0u) qd[sb] = 0.0f;
        qx[idx] = 0;
        return;
    }
    const float iscale = -127.0f / bm;
    if (tid == 0u) qd[sb] = 1.0f / iscale;
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    qx[idx] = (signed char)q;
}

// hidden += r (final residual add for prefix-offload GPU boundary layer).
extern "C" __global__ void __launch_bounds__(256)
add_f32(float* __restrict__ hidden, const float* __restrict__ r, u32 n) {
    const u32 tok = blockIdx.y; hidden += (u64)tok * n; r += (u64)tok * n;
    if ((n & 3u) == 0u) {
        const u32 n4 = n >> 2;
        float4* h4 = reinterpret_cast<float4*>(hidden);
        const float4* r4 = reinterpret_cast<const float4*>(r);
        for (u32 i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 a = h4[i], b = r4[i];
            h4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else {
        for (u32 i = threadIdx.x; i < n; i += blockDim.x) hidden[i] += r[i];
    }
}
