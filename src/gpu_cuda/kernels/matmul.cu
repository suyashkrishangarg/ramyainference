// ramyainference CUDA kernels (compiled to PTX by scripts/gen_cuda_ptx.py; the PTX is embedded in the binary and
// JIT-compiled by the installed NVIDIA driver for whatever GPU it finds). No CUDA headers are used, so NVRTC can
// compile this file stand-alone.
//
// Weight layout P_ROWPANEL8 / Q8_0 (see core/packed_format.cpp): rows are grouped in panels of 8 (the last panel
// may hold fewer "lanes"); within a panel, each 32-column K-block stores lanes x fp16 scales followed by
// lanes x 32 quants, each quant stored as (int8 ^ 0x80).
//
// All kernels compute Y[M, N] = X[M, K] * W[N, K]^T with row-major F32 X/Y.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// Byte offset of (row n, K-block kb) inside a P_ROWPANEL8 Q8_0 matrix. lanes = rows held by n's panel.
__device__ __forceinline__ u64 q8p8_block(u32 n, u32 kb, u32 n_kb, u32 N, u32* lane, u32* lanes) {
    const u32 p = n >> 3;
    const u32 full = N >> 3;
    *lane = n & 7u;
    *lanes = (p < full) ? 8u : (N & 7u);
    return (u64)p * (u64)n_kb * 8ull * 34ull + (u64)kb * (u64)(*lanes) * 34ull;
}

// ---------------------------------------------------------------------------------------------------------------
// Tiled GEMM for M >= 4: 64x64 output tile per 256-thread block, each thread 4x4, K step = one 32-col block.
// ---------------------------------------------------------------------------------------------------------------
#define TM 64
#define TN 64
#define TK 32

extern "C" __global__ void __launch_bounds__(256)
q8p8_gemm(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float Xs[TK][TM + 4]; // k-major so the inner product reads contiguous m
    __shared__ float Ws[TK][TN + 4];
    const u32 tid = threadIdx.x;
    const u32 tx = tid & 15u, ty = tid >> 4;
    const u32 m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    const u32 n_kb = K / 32u;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (u32 kb = 0; kb < n_kb; ++kb) {
        // X tile: 64 rows x 32 cols, 8 loads per thread, coalesced along k.
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 mm = idx >> 5, kk = idx & 31u;
            const u32 gm = m0 + mm;
            Xs[kk][mm] = (gm < M) ? X[(u64)gm * K + (u64)kb * 32u + kk] : 0.0f;
        }
        // W tile: 64 rows x 32 quants, dequantized on load.
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 nn = idx >> 5, kk = idx & 31u;
            const u32 gn = n0 + nn;
            float w = 0.0f;
            if (gn < N) {
                u32 lane, lanes;
                const u64 off = q8p8_block(gn, kb, n_kb, N, &lane, &lanes);
                const u8* blk = W + off;
                const u16 d = (u16)blk[lane * 2u] | ((u16)blk[lane * 2u + 1u] << 8);
                const signed char q = (signed char)(blk[lanes * 2u + lane * 32u + kk] ^ 0x80u);
                w = h2f(d) * (float)q;
            }
            Ws[kk][nn] = w;
        }
        __syncthreads();
#pragma unroll 8
        for (u32 kk = 0; kk < TK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Xs[kk][ty * 4u + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Ws[kk][tx * 4u + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 gm = m0 + ty * 4u + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 gn = n0 + tx * 4u + j;
            if (gn < N) Y[(u64)gm * N + gn] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GEMV for small M (decode): one warp per 8-row panel, 4 warps per block. Lane = (row r = lane/4, segment seg =
// lane%4): per 32-col block each lane loads 8 quant bytes (the warp reads the panel's 256 contiguous bytes in one
// coalesced request) + its row's fp16 scale, and keeps up to 4 activation rows in flight. Quants are stored as
// q ^ 0x80 == byte - 128. Partial sums are reduced across the 4 segments of a row with shuffles.
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float dot8(const u8* qb, const float* x) {
    const uint2 v = *reinterpret_cast<const uint2*>(qb);
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(x));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + 4));
    float s = (float)((int)(v.x & 0xFFu) - 128) * x0.x;
    s = fmaf((float)((int)((v.x >> 8) & 0xFFu) - 128), x0.y, s);
    s = fmaf((float)((int)((v.x >> 16) & 0xFFu) - 128), x0.z, s);
    s = fmaf((float)((int)(v.x >> 24) - 128), x0.w, s);
    s = fmaf((float)((int)(v.y & 0xFFu) - 128), x1.x, s);
    s = fmaf((float)((int)((v.y >> 8) & 0xFFu) - 128), x1.y, s);
    s = fmaf((float)((int)((v.y >> 16) & 0xFFu) - 128), x1.z, s);
    s = fmaf((float)((int)(v.y >> 24) - 128), x1.w, s);
    return s;
}

extern "C" __global__ void __launch_bounds__(128)
q8p8_gemv(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    // One warp per 8-row panel. Lane = (kb_off = lane / 4, seg = lane % 4): the warp walks 8 K-blocks at a time;
    // each lane handles one 8-column segment of one block for all 8 rows (8-byte loads, every 32-byte sector fully
    // used), so each activation segment is read once per 8 rows. Up to 4 activation rows per launch.
    const u32 panel = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 lane = threadIdx.x & 31u;
    const u32 n_panels = (N + 7u) >> 3;
    if (panel >= n_panels) return;
    const u32 n_kb = K >> 5;
    const u32 full = N >> 3;
    const u32 kb_off = lane >> 2, seg = lane & 3u;
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[r][m] = 0.0f;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u64 base_off = (u64)panel * n_kb * 272ull;
    const u32 blk_bytes = lanes * 34u;
    for (u32 kb0 = 0; kb0 < n_kb; kb0 += 8u) {
        const u32 kb = kb0 + kb_off;
        if (kb >= n_kb) continue;
        const u8* blk = W + base_off + (u64)kb * blk_bytes;
        float xv[4][8];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if ((u32)m < M) {
                const float* x = X + (u64)m * K + kb * 32u + seg * 8u;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(x));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + 4));
                xv[m][0] = x0.x; xv[m][1] = x0.y; xv[m][2] = x0.z; xv[m][3] = x0.w;
                xv[m][4] = x1.x; xv[m][5] = x1.y; xv[m][6] = x1.z; xv[m][7] = x1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[m][i] = 0.0f;
            }
        }
        if (lanes == 8u) {
            const uint4 dv = *reinterpret_cast<const uint4*>(blk); // 8 fp16 row scales
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const u32 dpair = (r < 2) ? dv.x : (r < 4) ? dv.y : (r < 6) ? dv.z : dv.w; // r is unrolled: no array
                const float d = h2f((u16)(dpair >> ((r & 1) * 16)));
                const uint2 v = *reinterpret_cast<const uint2*>(blk + 16u + r * 32u + seg * 8u);
                float q[8];
                q[0] = (float)((int)(v.x & 0xFFu) - 128); q[1] = (float)((int)((v.x >> 8) & 0xFFu) - 128);
                q[2] = (float)((int)((v.x >> 16) & 0xFFu) - 128); q[3] = (float)((int)(v.x >> 24) - 128);
                q[4] = (float)((int)(v.y & 0xFFu) - 128); q[5] = (float)((int)((v.y >> 8) & 0xFFu) - 128);
                q[6] = (float)((int)((v.y >> 16) & 0xFFu) - 128); q[7] = (float)((int)(v.y >> 24) - 128);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float sdot = q[0] * xv[m][0];
#pragma unroll
                    for (int i = 1; i < 8; ++i) sdot = fmaf(q[i], xv[m][i], sdot);
                    acc[r][m] = fmaf(d, sdot, acc[r][m]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) { // partial last panel (unaligned): byte loads; unrolled so acc stays in registers
                if ((u32)r >= lanes) break;
                const float d = h2f((u16)blk[r * 2u] | ((u16)blk[r * 2u + 1u] << 8));
                const u8* qb = blk + lanes * 2u + r * 32u + seg * 8u;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float sdot = 0.0f;
                    for (int i = 0; i < 8; ++i) sdot = fmaf((float)((int)qb[i] - 128), xv[m][i], sdot);
                    acc[r][m] = fmaf(d, sdot, acc[r][m]);
                }
            }
        }
    }
    // Reduce each (row, m) over all 32 lanes; lane r writes row r.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
        }
    }
    if (lane < 8u && lane < lanes) {
        const u32 n = panel * 8u + lane;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((u32)r == lane) {
#pragma unroll
                for (int m = 0; m < 4; ++m) if ((u32)m < M) Y[(u64)m * N + n] = acc[r][m];
            }
        }
    }
}

// Cooperative 4-warps-per-panel GEMV: 128 threads (4 warps) share one 8-row panel by splitting K-blocks across
// warps, raising block/warp occupancy 4x on narrow projections (e.g. N=1024 -> 128 blocks / 25.6 warps per SM).
extern "C" __global__ void __launch_bounds__(128)
q8p8_gemv_coop1(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 N, u32 K) {
    __shared__ float sh[4][8];
    const u32 panel = blockIdx.x;
    const u32 wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 n_kb = K >> 5;
    const u32 full = N >> 3;
    const u32 kb_off = lane >> 2, seg = lane & 3u;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u64 base_off = (u64)panel * n_kb * 272ull;
    const u32 blk_bytes = lanes * 34u;
    for (u32 kb0 = wid * 8u; kb0 < n_kb; kb0 += 32u) {
        const u32 kb = kb0 + kb_off;
        if (kb >= n_kb) continue;
        const u8* blk = W + base_off + (u64)kb * blk_bytes;
        const float* x = X + kb * 32u + seg * 8u;
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + 4));
        if (lanes == 8u) {
            const uint4 dv = *reinterpret_cast<const uint4*>(blk);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const u32 dpair = (r < 2) ? dv.x : (r < 4) ? dv.y : (r < 6) ? dv.z : dv.w;
                const float d = h2f((u16)(dpair >> ((r & 1) * 16)));
                const uint2 v = *reinterpret_cast<const uint2*>(blk + 16u + r * 32u + seg * 8u);
                float sdot = (float)((int)(v.x & 0xFFu) - 128) * x0.x;
                sdot = fmaf((float)((int)((v.x >> 8) & 0xFFu) - 128), x0.y, sdot);
                sdot = fmaf((float)((int)((v.x >> 16) & 0xFFu) - 128), x0.z, sdot);
                sdot = fmaf((float)((int)(v.x >> 24) - 128), x0.w, sdot);
                sdot = fmaf((float)((int)(v.y & 0xFFu) - 128), x1.x, sdot);
                sdot = fmaf((float)((int)((v.y >> 8) & 0xFFu) - 128), x1.y, sdot);
                sdot = fmaf((float)((int)((v.y >> 16) & 0xFFu) - 128), x1.z, sdot);
                sdot = fmaf((float)((int)(v.y >> 24) - 128), x1.w, sdot);
                acc[r] = fmaf(d, sdot, acc[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if ((u32)r >= lanes) break;
                const float d = h2f((u16)blk[r * 2u] | ((u16)blk[r * 2u + 1u] << 8));
                const u8* qb = blk + lanes * 2u + r * 32u + seg * 8u;
                float sdot = (float)((int)qb[0] - 128) * x0.x;
                sdot = fmaf((float)((int)qb[1] - 128), x0.y, sdot);
                sdot = fmaf((float)((int)qb[2] - 128), x0.z, sdot);
                sdot = fmaf((float)((int)qb[3] - 128), x0.w, sdot);
                sdot = fmaf((float)((int)qb[4] - 128), x1.x, sdot);
                sdot = fmaf((float)((int)qb[5] - 128), x1.y, sdot);
                sdot = fmaf((float)((int)qb[6] - 128), x1.z, sdot);
                sdot = fmaf((float)((int)qb[7] - 128), x1.w, sdot);
                acc[r] = fmaf(d, sdot, acc[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r] = v;
    }
    if (lane < 8u && lane < lanes) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((u32)r == lane) sh[wid][lane] = acc[r];
        }
    }
    __syncthreads();
    if (wid == 0u && lane < 8u && lane < lanes) {
        Y[panel * 8u + lane] = (sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]);
    }
}

extern "C" __global__ void __launch_bounds__(128)
q8p8_gemv_coop4(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float sh[4][4][8];
    const u32 panel = blockIdx.x;
    const u32 wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 n_kb = K >> 5;
    const u32 full = N >> 3;
    const u32 kb_off = lane >> 2, seg = lane & 3u;
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[r][m] = 0.0f;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u64 base_off = (u64)panel * n_kb * 272ull;
    const u32 blk_bytes = lanes * 34u;
    for (u32 kb0 = wid * 8u; kb0 < n_kb; kb0 += 32u) {
        const u32 kb = kb0 + kb_off;
        if (kb >= n_kb) continue;
        const u8* blk = W + base_off + (u64)kb * blk_bytes;
        float xv[4][8];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if ((u32)m < M) {
                const float* x = X + (u64)m * K + kb * 32u + seg * 8u;
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(x));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + 4));
                xv[m][0] = x0.x; xv[m][1] = x0.y; xv[m][2] = x0.z; xv[m][3] = x0.w;
                xv[m][4] = x1.x; xv[m][5] = x1.y; xv[m][6] = x1.z; xv[m][7] = x1.w;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[m][i] = 0.0f;
            }
        }
        if (lanes == 8u) {
            const uint4 dv = *reinterpret_cast<const uint4*>(blk);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const u32 dpair = (r < 2) ? dv.x : (r < 4) ? dv.y : (r < 6) ? dv.z : dv.w;
                const float d = h2f((u16)(dpair >> ((r & 1) * 16)));
                const uint2 v = *reinterpret_cast<const uint2*>(blk + 16u + r * 32u + seg * 8u);
                float q[8];
                q[0] = (float)((int)(v.x & 0xFFu) - 128); q[1] = (float)((int)((v.x >> 8) & 0xFFu) - 128);
                q[2] = (float)((int)((v.x >> 16) & 0xFFu) - 128); q[3] = (float)((int)(v.x >> 24) - 128);
                q[4] = (float)((int)(v.y & 0xFFu) - 128); q[5] = (float)((int)((v.y >> 8) & 0xFFu) - 128);
                q[6] = (float)((int)((v.y >> 16) & 0xFFu) - 128); q[7] = (float)((int)(v.y >> 24) - 128);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float sdot = q[0] * xv[m][0];
#pragma unroll
                    for (int i = 1; i < 8; ++i) sdot = fmaf(q[i], xv[m][i], sdot);
                    acc[r][m] = fmaf(d, sdot, acc[r][m]);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if ((u32)r >= lanes) break;
                const float d = h2f((u16)blk[r * 2u] | ((u16)blk[r * 2u + 1u] << 8));
                const u8* qb = blk + lanes * 2u + r * 32u + seg * 8u;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float sdot = 0.0f;
                    for (int i = 0; i < 8; ++i) sdot = fmaf((float)((int)qb[i] - 128), xv[m][i], sdot);
                    acc[r][m] = fmaf(d, sdot, acc[r][m]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            acc[r][m] = v;
        }
    }
    if (lane < 8u && lane < lanes) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((u32)r == lane) {
#pragma unroll
                for (int m = 0; m < 4; ++m) sh[wid][m][lane] = acc[r][m];
            }
        }
    }
    __syncthreads();
    if (wid == 0u && lane < 8u && lane < lanes) {
        const u32 n = panel * 8u + lane;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if ((u32)m < M) Y[(u64)m * N + n] = (sh[0][m][lane] + sh[1][m][lane]) + (sh[2][m][lane] + sh[3][m][lane]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// F32 GEMM (Y = X * W^T, W row-major [N, K]); same tiling as q8p8_gemm, K need not be a multiple of 32.
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
f32_gemm(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float Xs[TK][TM + 4];
    __shared__ float Ws[TK][TN + 4];
    const u32 tid = threadIdx.x;
    const u32 tx = tid & 15u, ty = tid >> 4;
    const u32 m0 = blockIdx.y * TM, n0 = blockIdx.x * TN;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (u32 k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const u32 idx = tid + 256u * r;
            const u32 rr = idx >> 5, kk = idx & 31u;
            const u32 gk = k0 + kk;
            const u32 gm = m0 + rr, gn = n0 + rr;
            Xs[kk][rr] = (gm < M && gk < K) ? X[(u64)gm * K + gk] : 0.0f;
            Ws[kk][rr] = (gn < N && gk < K) ? W[(u64)gn * K + gk] : 0.0f;
        }
        __syncthreads();
#pragma unroll 8
        for (u32 kk = 0; kk < TK; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = Xs[kk][ty * 4u + i];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Ws[kk][tx * 4u + j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 gm = m0 + ty * 4u + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32 gn = n0 + tx * 4u + j;
            if (gn < N) Y[(u64)gm * N + gn] = acc[i][j];
        }
    }
}


// Q8_K x P_ROWPANEL8_KQ: pair-wise nibble/uint2 activation loads + scale/min reuse (bit-exact vs CPU ref).
#include "kquant_index.hpp"

template <u32 type>
__device__ __forceinline__ float kq_sb_accum(const u8* __restrict__ b, const signed char* __restrict__ x, float dx,
                                             u32 row, u32 part, float sum) {
    const float dd = (part == 0u) ? (h2f(reinterpret_cast<const u16*>(b)[row]) * dx) : 0.0f;
    const float dm = (type != 6u && part == 0u) ? (h2f(reinterpret_cast<const u16*>(b + 16u)[row]) * dx) : 0.0f;
    int si = 0, mi = 0;
#pragma unroll
    for (u32 j = 0; j < 8u; ++j) {
        const u32 k = j * 4u + part;
        const u32 qpair = ri_kq::load4(b + (type == 6u ? 144u : 160u) + k * 32u + row * 4u);
        u32 q0 = qpair & 0x0f0f0f0fu;
        u32 q1 = (qpair >> 4) & 0x0f0f0f0fu;
        if (type == 5u) {
            const u32 hi = ri_kq::load4(b + 1184u + j * 32u + row * 4u);
            q0 |= ((hi >> (2u * part)) & 0x01010101u) << 4;
            q1 |= ((hi >> (2u * part + 1u)) & 0x01010101u) << 4;
        } else if (type == 6u) {
            const u32 hi = ri_kq::load4(b + 1168u + (2u * j + (part >> 1)) * 32u + row * 4u);
            const u32 sh = (part & 1u) * 4u;
            q0 |= ((hi >> sh) & 0x03030303u) << 4;
            q1 |= ((hi >> (sh + 2u)) & 0x03030303u) << 4;
        }
        const uint2 a2 = *reinterpret_cast<const uint2*>(x + j * 32u + part * 8u);
        int dot0, dot1, ax0, ax1;
        asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(dot0) : "r"(q0), "r"(a2.x));
        asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(dot1) : "r"(q1), "r"(a2.y));
        asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(ax0)  : "r"(0x01010101u), "r"(a2.x));
        asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(ax1)  : "r"(0x01010101u), "r"(a2.y));
        if (type == 6u) {
            const int sc = (int)(signed char)b[16u + (2u * j + (part >> 1)) * 8u + row];
            si += sc * ((dot0 + dot1) - 32 * (ax0 + ax1));
        } else {
            const int sc = (int)b[32u + j * 8u + row];
            const int mn = (int)b[96u + j * 8u + row];
            si += sc * (dot0 + dot1);
            mi += mn * (ax0 + ax1);
        }
    }
    si += __shfl_xor_sync(0xffffffffu, si, 2, 4);
    si += __shfl_xor_sync(0xffffffffu, si, 1, 4);
    mi += __shfl_xor_sync(0xffffffffu, mi, 2, 4);
    mi += __shfl_xor_sync(0xffffffffu, mi, 1, 4);
    if (part != 0u) return sum;
    sum = fmaf(dd, (float)si, sum);
    if (type != 6u) sum = fmaf(-dm, (float)mi, sum);
    return sum;
}

template <u32 type>
__device__ __forceinline__ void kq_body(const signed char* __restrict__ X, const float* __restrict__ D,
                                       const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    const u32 panel = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 token = blockIdx.y;
    if (panel >= N / 8u || token >= M) return;
    const u32 lane = threadIdx.x & 31u, row = lane >> 2, part = lane & 3u;
    const u32 nsb = K / 256u, bytes = ri_kq::panel_bytes(type);
    float sum = 0.0f;
#pragma unroll 2
    for (u32 sb = 0; sb < nsb; ++sb) {
        const u8* b = W + ((u64)panel * nsb + sb) * bytes;
        const signed char* x = X + (u64)token * K + sb * 256u;
        const float dx = D[(u64)token * nsb + sb];
        sum = kq_sb_accum<type>(b, x, dx, row, part, sum);
    }
    if (part == 0u) Y[(u64)token * N + panel * 8u + row] = sum;
}

template <u32 type>
__device__ __forceinline__ void kq_coop1_panel(const signed char* __restrict__ X, const float* __restrict__ D,
                                               const u8* __restrict__ W, float* __restrict__ Y,
                                               u32 panel, u32 K, float sh[4][8]) {
    const u32 wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 row = lane >> 2, part = lane & 3u, nsb = K / 256u, bytes = ri_kq::panel_bytes(type);
    float sum = 0.0f;
#pragma unroll 2
    for (u32 sb = wid; sb < nsb; sb += 4u) {
        const u8* b = W + ((u64)panel * nsb + sb) * bytes;
        const signed char* x = X + sb * 256u;
        const float dx = D[sb];
        sum = kq_sb_accum<type>(b, x, dx, row, part, sum);
    }
    if (part == 0u) sh[wid][row] = sum;
    __syncthreads();
    if (wid == 0u && part == 0u) {
        Y[panel * 8u + row] = (sh[0][row] + sh[1][row]) + (sh[2][row] + sh[3][row]);
    }
}

template <u32 type>
__device__ __forceinline__ void kq_coop1_body(const signed char* __restrict__ X, const float* __restrict__ D,
                                              const u8* __restrict__ W, float* __restrict__ Y, u32 N, u32 K) {
    __shared__ float sh[4][8];
    kq_coop1_panel<type>(X, D, W, Y, blockIdx.x, K, sh);
}

template <u32 type>
__device__ __forceinline__ void kq_coop8_body(const signed char* __restrict__ X, const float* __restrict__ D,
                                              const u8* __restrict__ W, float* __restrict__ Y, u32 N, u32 K) {
    __shared__ float sh[8][8];
    const u32 panel = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 row = lane >> 2, part = lane & 3u, nsb = K / 256u, bytes = ri_kq::panel_bytes(type);
    float sum = 0.0f;
#pragma unroll 2
    for (u32 sb = wid; sb < nsb; sb += 8u) {
        const u8* b = W + ((u64)panel * nsb + sb) * bytes;
        const signed char* x = X + sb * 256u;
        const float dx = D[sb];
        sum = kq_sb_accum<type>(b, x, dx, row, part, sum);
    }
    if (part == 0u) sh[wid][row] = sum;
    __syncthreads();
    if (wid == 0u && part == 0u) {
        Y[panel * 8u + row] = ((sh[0][row] + sh[1][row]) + (sh[2][row] + sh[3][row])) +
                              ((sh[4][row] + sh[5][row]) + (sh[6][row] + sh[7][row]));
    }
}

template <u32 type, int BM>
__device__ __forceinline__ void kq_gemm_body(const signed char* __restrict__ X, const float* __restrict__ D,
                                             const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    const u32 panel = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 m0 = blockIdx.y * (u32)BM;
    if (panel >= N / 8u || m0 >= M) return;
    const u32 mc = (M - m0 < (u32)BM) ? (M - m0) : (u32)BM;
    const u32 lane = threadIdx.x & 31u, row = lane >> 2, part = lane & 3u;
    const u32 nsb = K / 256u, bytes = ri_kq::panel_bytes(type);
    float sum[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) sum[m] = 0.0f;
    for (u32 sb = 0; sb < nsb; ++sb) {
        const u8* b = W + ((u64)panel * nsb + sb) * bytes;
        int si[BM], mi[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) { si[m] = 0; mi[m] = 0; }
#pragma unroll 2
        for (u32 j = 0; j < 8u; ++j) {
            const u32 k = j * 4u + part;
            const u32 qpair = ri_kq::load4(b + (type == 6u ? 144u : 160u) + k * 32u + row * 4u);
            u32 q0 = qpair & 0x0f0f0f0fu;
            u32 q1 = (qpair >> 4) & 0x0f0f0f0fu;
            if (type == 5u) {
                const u32 hi = ri_kq::load4(b + 1184u + j * 32u + row * 4u);
                q0 |= ((hi >> (2u * part)) & 0x01010101u) << 4;
                q1 |= ((hi >> (2u * part + 1u)) & 0x01010101u) << 4;
            } else if (type == 6u) {
                const u32 hi = ri_kq::load4(b + 1168u + (2u * j + (part >> 1)) * 32u + row * 4u);
                const u32 sh = (part & 1u) * 4u;
                q0 |= ((hi >> sh) & 0x03030303u) << 4;
                q1 |= ((hi >> (sh + 2u)) & 0x03030303u) << 4;
            }
            const int sc = (type == 6u) ? (int)(signed char)b[16u + (2u * j + (part >> 1)) * 8u + row]
                                        : (int)b[32u + j * 8u + row];
            const int mn = (type == 6u) ? 0 : (int)b[96u + j * 8u + row];
            const u32 xoff = sb * 256u + j * 32u + part * 8u;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if ((u32)m < mc) {
                    const uint2 a2 = *reinterpret_cast<const uint2*>(X + (u64)(m0 + m) * K + xoff);
                    int dot0, dot1, ax0, ax1;
                    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(dot0) : "r"(q0), "r"(a2.x));
                    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(dot1) : "r"(q1), "r"(a2.y));
                    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(ax0)  : "r"(0x01010101u), "r"(a2.x));
                    asm("dp4a.u32.s32 %0, %1, %2, 0;" : "=r"(ax1)  : "r"(0x01010101u), "r"(a2.y));
                    if (type == 6u) si[m] += sc * ((dot0 + dot1) - 32 * (ax0 + ax1));
                    else { si[m] += sc * (dot0 + dot1); mi[m] += mn * (ax0 + ax1); }
                }
            }
        }
        const float dd_raw = (part == 0u) ? h2f((u16)b[2u * row] | ((u16)b[2u * row + 1u] << 8)) : 0.0f;
        const float dm_raw = (part == 0u && type != 6u) ? h2f((u16)b[16u + 2u * row] | ((u16)b[17u + 2u * row] << 8)) : 0.0f;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            si[m] += __shfl_xor_sync(0xffffffffu, si[m], 2, 4);
            si[m] += __shfl_xor_sync(0xffffffffu, si[m], 1, 4);
            mi[m] += __shfl_xor_sync(0xffffffffu, mi[m], 2, 4);
            mi[m] += __shfl_xor_sync(0xffffffffu, mi[m], 1, 4);
            if (part == 0u && (u32)m < mc) {
                const float dx = D[(u64)(m0 + m) * nsb + sb];
                sum[m] = fmaf(dd_raw * dx, (float)si[m], sum[m]);
                if (type != 6u) sum[m] = fmaf(-dm_raw * dx, (float)mi[m], sum[m]);
            }
        }
    }
    if (part == 0u) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if ((u32)m < mc) Y[(u64)(m0 + m) * N + panel * 8u + row] = sum[m];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
q4k_gemv(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_body<4>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q5k_gemv(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_body<5>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q6k_gemv(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_body<6>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q4k_gemv_coop1(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop1_body<4>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q5k_gemv_coop1(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop1_body<5>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q6k_gemv_coop1(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop1_body<6>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(256)
q4k_gemv_coop8(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop8_body<4>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(256)
q5k_gemv_coop8(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop8_body<5>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(256)
q6k_gemv_coop8(const signed char* X, const float* D, const u8* W, float* Y, u32 N, u32 K) {
    kq_coop8_body<6>(X, D, W, Y, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
kq_gemv_qkv_coop1(const signed char* __restrict__ X, const float* __restrict__ D,
                  const u8* __restrict__ Wq, const u8* __restrict__ Wk, const u8* __restrict__ Wv,
                  float* __restrict__ Y, u32 Nq, u32 Nk, u32 K, u32 tq, u32 tk, u32 tv) {
    __shared__ float sh[4][8];
    const u32 pq = Nq >> 3, pk = Nk >> 3, b = blockIdx.x;
    const u8* W; float* Yo; u32 panel, tp;
    if (b < pq) { W = Wq; Yo = Y; panel = b; tp = tq; }
    else if (b < pq + pk) { W = Wk; Yo = Y + Nq; panel = b - pq; tp = tk; }
    else { W = Wv; Yo = Y + Nq + Nk; panel = b - pq - pk; tp = tv; }
    if (tp == 4u) kq_coop1_panel<4>(X, D, W, Yo, panel, K, sh);
    else if (tp == 5u) kq_coop1_panel<5>(X, D, W, Yo, panel, K, sh);
    else kq_coop1_panel<6>(X, D, W, Yo, panel, K, sh);
}
// Batched M=1 MoE gate+up K-quant GEMV across r_gpu resident experts.
// Grid: ((2 * Fe + 7) / 8, r_gpu) when gu_fused, else (2 * ((Fe + 7) / 8), r_gpu); block = 128.
extern "C" __global__ void __launch_bounds__(128)
kq_moe_gu_m1(const signed char* __restrict__ X, const float* __restrict__ D,
             const u64* __restrict__ exp_bases, float* __restrict__ Y_gu,
             u32 Fe, u32 K, u32 off_up, u32 t_g, u32 t_u, u32 gu_fused) {
    __shared__ float sh[4][8];
    const u32 r = blockIdx.y, b = blockIdx.x;
    const u64 ebase = exp_bases[r];
    if (gu_fused) {
        const u8* W = reinterpret_cast<const u8*>(ebase);
        float* Yo = Y_gu + (u64)r * (2u * Fe);
        if (t_g == 4u) kq_coop1_panel<4>(X, D, W, Yo, b, K, sh);
        else if (t_g == 5u) kq_coop1_panel<5>(X, D, W, Yo, b, K, sh);
        else kq_coop1_panel<6>(X, D, W, Yo, b, K, sh);
    } else {
        const u32 pf = (Fe + 7u) >> 3;
        const bool is_up = (b >= pf);
        const u32 panel = is_up ? (b - pf) : b;
        const u32 tp = is_up ? t_u : t_g;
        const u8* W = reinterpret_cast<const u8*>(ebase + (is_up ? (u64)off_up : 0ull));
        float* Yo = Y_gu + (u64)r * (2u * Fe) + (is_up ? Fe : 0u);
        if (tp == 4u) kq_coop1_panel<4>(X, D, W, Yo, panel, K, sh);
        else if (tp == 5u) kq_coop1_panel<5>(X, D, W, Yo, panel, K, sh);
        else kq_coop1_panel<6>(X, D, W, Yo, panel, K, sh);
    }
}
// Batched M=1 MoE down K-quant GEMV across r_gpu resident experts.
// Grid: ((E + 7) / 8, r_gpu); block = 128.
extern "C" __global__ void __launch_bounds__(128)
kq_moe_dn_m1(const signed char* __restrict__ X, const float* __restrict__ D,
             const u64* __restrict__ exp_bases, float* __restrict__ Y,
             u32 E, u32 Fe, u32 off_down, u32 t_d) {
    __shared__ float sh[4][8];
    const u32 r = blockIdx.y, panel = blockIdx.x, nsb = Fe >> 8;
    const signed char* Xr = X + (u64)r * Fe;
    const float* Dr = D + (u64)r * nsb;
    const u8* W = reinterpret_cast<const u8*>(exp_bases[r] + (u64)off_down);
    float* Yo = Y + (u64)r * E;
    if (t_d == 4u) kq_coop1_panel<4>(Xr, Dr, W, Yo, panel, Fe, sh);
    else if (t_d == 5u) kq_coop1_panel<5>(Xr, Dr, W, Yo, panel, Fe, sh);
    else kq_coop1_panel<6>(Xr, Dr, W, Yo, panel, Fe, sh);
}
extern "C" __global__ void __launch_bounds__(128)
q4k_gemm(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_body<4, 8>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q5k_gemm(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_body<5, 8>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(128)
q6k_gemm(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_body<6, 8>(X, D, W, Y, M, N, K);
}

// One warp per 256-col Q8_K superblock: blockIdx.x = sb, blockIdx.y = tok.
extern "C" __global__ void __launch_bounds__(32)
quantize_q8k_f32(const float* __restrict__ X, signed char* __restrict__ Q, float* __restrict__ D, u32 K) {
    const u32 sb = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x, nsb = K >> 8;
    const float* xb = X + (u64)tok * K + sb * 256u + lane * 8u;
    const float4 v0 = __ldg(reinterpret_cast<const float4*>(xb));
    const float4 v1 = __ldg(reinterpret_cast<const float4*>(xb + 4));
    const float vs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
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
    signed char* qb = Q + (u64)tok * K + sb * 256u + lane * 8u;
    if (amax == 0.0f) {
        if (lane == 0u) D[(u64)tok * nsb + sb] = 0.0f;
        *reinterpret_cast<uint2*>(qb) = make_uint2(0u, 0u);
        return;
    }
    const float iscale = -127.0f / mx;
    if (lane == 0u) D[(u64)tok * nsb + sb] = 1.0f / iscale;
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

// Cooperative 4-warp P_ROWPANEL8 F16 GEMV (for mixed Q4_K_M models with F16 attn_v).
extern "C" __global__ void __launch_bounds__(128)
f16_gemv_coop1(const float* __restrict__ X, const u16* __restrict__ W, float* __restrict__ Y, u32 N, u32 K) {
    __shared__ float sh[4][8];
    const u32 panel = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const u32 full = N >> 3, lanes = (panel < full) ? 8u : (N & 7u);
    const u16* wp = W + (u64)panel * K * 8u;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (u32 k = threadIdx.x; k < K; k += 128u) {
        const float xk = X[k];
        if (lanes == 8u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wp + (u64)k * 8u);
            acc[0] = fmaf(h2f((u16)(wv.x & 0xFFFFu)), xk, acc[0]);
            acc[1] = fmaf(h2f((u16)(wv.x >> 16)), xk, acc[1]);
            acc[2] = fmaf(h2f((u16)(wv.y & 0xFFFFu)), xk, acc[2]);
            acc[3] = fmaf(h2f((u16)(wv.y >> 16)), xk, acc[3]);
            acc[4] = fmaf(h2f((u16)(wv.z & 0xFFFFu)), xk, acc[4]);
            acc[5] = fmaf(h2f((u16)(wv.z >> 16)), xk, acc[5]);
            acc[6] = fmaf(h2f((u16)(wv.w & 0xFFFFu)), xk, acc[6]);
            acc[7] = fmaf(h2f((u16)(wv.w >> 16)), xk, acc[7]);
        } else {
            const u16* wk = wp + (u64)k * lanes;
            for (u32 r = 0; r < lanes; ++r) acc[r] = fmaf(h2f(wk[r]), xk, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r] = v;
    }
    if (lane < lanes) {
#pragma unroll
        for (int r = 0; r < 8; ++r) if ((u32)r == lane) sh[wid][lane] = acc[r];
    }
    __syncthreads();
    if (wid == 0u && lane < lanes) Y[panel * 8u + lane] = (sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]);
}

extern "C" __global__ void __launch_bounds__(128)
f16_gemm(const float* __restrict__ X, const u16* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    const u32 panel = blockIdx.x, tok = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (tok >= M) return;
    __shared__ float sh[4][8];
    const u32 full = N >> 3, lanes = (panel < full) ? 8u : (N & 7u);
    const u16* wp = W + (u64)panel * K * 8u;
    const float* xt = X + (u64)tok * K;
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
    for (u32 k = threadIdx.x; k < K; k += 128u) {
        const float xk = xt[k];
        if (lanes == 8u) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wp + (u64)k * 8u);
            acc[0] = fmaf(h2f((u16)(wv.x & 0xFFFFu)), xk, acc[0]);
            acc[1] = fmaf(h2f((u16)(wv.x >> 16)), xk, acc[1]);
            acc[2] = fmaf(h2f((u16)(wv.y & 0xFFFFu)), xk, acc[2]);
            acc[3] = fmaf(h2f((u16)(wv.y >> 16)), xk, acc[3]);
            acc[4] = fmaf(h2f((u16)(wv.z & 0xFFFFu)), xk, acc[4]);
            acc[5] = fmaf(h2f((u16)(wv.z >> 16)), xk, acc[5]);
            acc[6] = fmaf(h2f((u16)(wv.w & 0xFFFFu)), xk, acc[6]);
            acc[7] = fmaf(h2f((u16)(wv.w >> 16)), xk, acc[7]);
        } else {
            const u16* wk = wp + (u64)k * lanes;
            for (u32 r = 0; r < lanes; ++r) acc[r] = fmaf(h2f(wk[r]), xk, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[r] = v;
    }
    if (lane < lanes) {
#pragma unroll
        for (int r = 0; r < 8; ++r) if ((u32)r == lane) sh[wid][lane] = acc[r];
    }
    __syncthreads();
    if (wid == 0u && lane < lanes) Y[(u64)tok * N + panel * 8u + lane] = (sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]);
}

// ---------------------------------------------------------------------------------------------------------------
// Achievable VRAM bandwidth probes (used by test_cuda to establish the physical hardware ceiling).
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
bw_read_u4(const uint4* __restrict__ src, u32* __restrict__ sink, u32 n_u4) {
    u32 acc = 0u;
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = __ldg(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31u) == 0 && (threadIdx.x >> 5) == 0) sink[blockIdx.x] = acc;
}

extern "C" __global__ void __launch_bounds__(256)
bw_copy_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, u32 n_u4) {
    const u32 stride = gridDim.x * blockDim.x;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        dst[i] = __ldg(src + i);
    }
}
