// Ampere/Ada/Hopper/Blackwell (compute_80+) Tensor Core K-quant GEMM kernels.
// BM=64, BN=64 (8 panels), 256 threads (8 warps = 2 M-warps of 32 x 4 N-warps of 16), TK=128 (4 sub-blocks/barrier -> 4 barriers/sb).
// Each warp covers 2 M-tiles x 2 N-panels (sharing unpacked Ws & scales) with deferred Q4_K/Q5_K min-sums outside
// the mma loop, keeping 0 register spills under __launch_bounds__(256, 3) and bit-exact integer + FMA order.

#include "kquant_index.hpp"

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f_sm80(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

template <u32 type>
__device__ __forceinline__ void kq_gemm_tc_body(const signed char* __restrict__ X, const float* __restrict__ D,
                                                 const u8* __restrict__ W, float* __restrict__ Y,
                                                 u32 M, u32 N, u32 K) {
    __shared__ u32 Xs_u32[4][64 * 8];
    __shared__ u32 Ws_u32[8][4][8 * 9];
    __shared__ int ax_s[8][64];
    __shared__ int ax6_s[4][64][2];
    __shared__ u16 sc_s[8][4][8];
    __shared__ u16 sc6_hi_s[8][4][8];

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 mw = wid >> 2, nw = wid & 3u;
    const u32 gid = lane >> 2, tid4 = lane & 3u;
    const u32 p0 = blockIdx.x * 8u;
    const u32 p_warp0 = p0 + nw * 2u;
    const u32 n_panels = N >> 3;
    const u32 m0 = blockIdx.y * 64u;
    if (p0 >= n_panels || m0 >= M) return;
    const u32 mc = (M - m0 < 64u) ? (M - m0) : 64u;
    const u32 nsb = K >> 8;
    const u32 bytes = ri_kq::panel_bytes(type);
    const bool warp_active = (mw * 32u) < mc && (p_warp0 < n_panels);

    float sum[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[mt][p][q] = 0.0f;

    const u32 mr0 = mw * 32u + gid;
    const u32 swz0 = (gid >> 2) * 4u, swz1 = swz0 ^ 4u;
    const u32 c0 = tid4 * 2u;
    const u32 w_panel = p0 + wid;

    for (u32 sb = 0; sb < nsb; ++sb) {
        int si[2][2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int q = 0; q < 4; ++q) si[mt][p][q] = 0;

        const u8* w_base_wid = (w_panel < n_panels) ? (W + ((u64)w_panel * nsb + sb) * bytes) : nullptr;
#pragma unroll 1
        for (u32 jj = 0; jj < 8u; jj += 4u) {
            const u32 load_kk_base = tid >> 7;
            const u32 lt = tid & 127u;
            const u32 load_row = lt >> 1, load_half = lt & 1u;
            const u32 swz_store = load_half ^ ((load_row >> 2) & 1u);
            for (int kh = 0; kh < 2; ++kh) {
                const u32 sk = (u32)(kh * 2) + load_kk_base;
                const u32 jx = jj + sk;
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (load_row < mc) {
                    xv = __ldg(reinterpret_cast<const uint4*>(X + (u64)(m0 + load_row) * K + sb * 256u + jx * 32u + load_half * 16u));
                }
                reinterpret_cast<uint4*>(Xs_u32[sk])[load_row * 2u + swz_store] = xv;
                int s16 = 0;
                asm("dp4a.u32.s32 %0, 0x01010101, %1, 0;" : "=r"(s16) : "r"(xv.x));
                asm("dp4a.u32.s32 %0, 0x01010101, %1, %0;" : "+r"(s16) : "r"(xv.y));
                asm("dp4a.u32.s32 %0, 0x01010101, %1, %0;" : "+r"(s16) : "r"(xv.z));
                asm("dp4a.u32.s32 %0, 0x01010101, %1, %0;" : "+r"(s16) : "r"(xv.w));
                if constexpr (type == 6u) {
                    ax6_s[sk][load_row][load_half] = s16;
                } else {
                    const int partner = __shfl_xor_sync(0xffffffffu, s16, 1);
                    if (load_half == 0u) ax_s[jx][load_row] = s16 + partner;
                }
            }
            if (w_panel < n_panels) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const u32 j = jj + (u32)kk;
                    const u32 kq_off = j * 4u + tid4;
                    const u32 qpair = __ldg(reinterpret_cast<const u32*>(w_base_wid + (type == 6u ? 144u : 160u) + kq_off * 32u + gid * 4u));
                    u32 q0 = qpair & 0x0f0f0f0fu;
                    u32 q1 = (qpair >> 4) & 0x0f0f0f0fu;
                    if constexpr (type == 5u) {
                        const u32 hi = __ldg(reinterpret_cast<const u32*>(w_base_wid + 1184u + j * 32u + gid * 4u));
                        q0 |= ((hi >> (2u * tid4)) & 0x01010101u) << 4;
                        q1 |= ((hi >> (2u * tid4 + 1u)) & 0x01010101u) << 4;
                    } else if constexpr (type == 6u) {
                        const u32 hi = __ldg(reinterpret_cast<const u32*>(w_base_wid + 1168u + (2u * j + (tid4 >> 1)) * 32u + gid * 4u));
                        const u32 sh = (tid4 & 1u) * 4u;
                        q0 |= ((hi >> sh) & 0x03030303u) << 4;
                        q1 |= ((hi >> (sh + 2u)) & 0x03030303u) << 4;
                    }
                    Ws_u32[wid][kk][gid * 9u + tid4 * 2u]      = q0;
                    Ws_u32[wid][kk][gid * 9u + tid4 * 2u + 1u] = q1;
                    if (gid == 0u && tid4 < 4u) {
                        const u32 rr = tid4 * 2u;
                        if constexpr (type == 6u) {
                            sc_s[wid][kk][rr]     = (u16)(u8)w_base_wid[16u + (2u * j) * 8u + rr] |
                                                    ((u16)(u8)w_base_wid[16u + (2u * j) * 8u + rr + 1u] << 8);
                            sc6_hi_s[wid][kk][rr] = (u16)(u8)w_base_wid[16u + (2u * j + 1u) * 8u + rr] |
                                                    ((u16)(u8)w_base_wid[16u + (2u * j + 1u) * 8u + rr + 1u] << 8);
                        } else {
                            sc_s[wid][kk][rr]     = (u16)w_base_wid[32u + j * 8u + rr] |
                                                    ((u16)w_base_wid[32u + j * 8u + rr + 1u] << 8);
                        }
                    }
                }
            }
            __syncthreads();

            if (warp_active) {
                const u32 wp = nw * 2u;
                const u32 mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
                if constexpr (type == 6u) {
#pragma unroll 1
                    for (int kk = 0; kk < 4; ++kk) {
                        for (int mt = 0; mt < 2; ++mt) {
                            const u32 ra = (mt == 0) ? mr0 : mr2, rb = (mt == 0) ? mr1 : mr3;
                            const u32 a0 = Xs_u32[kk][ra * 8u + tid4 + swz0];
                            const u32 a1 = Xs_u32[kk][rb * 8u + tid4 + swz0];
                            const u32 a2 = Xs_u32[kk][ra * 8u + tid4 + swz1];
                            const u32 a3 = Xs_u32[kk][rb * 8u + tid4 + swz1];
#pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                if (p_warp0 + (u32)p >= n_panels) continue;
                                int d0, d1, d2, d3;
                                const u32 b0 = Ws_u32[wp + p][kk][gid * 9u + tid4];
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0), "r"(0));
                                const u16 scp = sc_s[wp + p][kk][c0];
                                const int sc0 = (int)(signed char)(scp & 0xffu), sc1 = (int)(signed char)(scp >> 8);
                                const int axa = ax6_s[kk][ra][0], axb = ax6_s[kk][rb][0];
                                si[mt][p][0] += sc0 * (d0 - 32 * axa);
                                si[mt][p][1] += sc1 * (d1 - 32 * axa);
                                si[mt][p][2] += sc0 * (d2 - 32 * axb);
                                si[mt][p][3] += sc1 * (d3 - 32 * axb);
                                const u32 b1 = Ws_u32[wp + p][kk][gid * 9u + tid4 + 4u];
                                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                                const u16 hip = sc6_hi_s[wp + p][kk][c0];
                                const int sc0h = (int)(signed char)(hip & 0xffu), sc1h = (int)(signed char)(hip >> 8);
                                const int axah = ax6_s[kk][ra][1], axbh = ax6_s[kk][rb][1];
                                si[mt][p][0] += sc0h * (d0 - 32 * axah);
                                si[mt][p][1] += sc1h * (d1 - 32 * axah);
                                si[mt][p][2] += sc0h * (d2 - 32 * axbh);
                                si[mt][p][3] += sc1h * (d3 - 32 * axbh);
                            }
                        }
                    }
                } else {
#pragma unroll 2
                    for (int kk = 0; kk < 4; ++kk) {
                        const u32 a00 = Xs_u32[kk][mr0 * 8u + tid4 + swz0];
                        const u32 a01 = Xs_u32[kk][mr1 * 8u + tid4 + swz0];
                        const u32 a02 = Xs_u32[kk][mr0 * 8u + tid4 + swz1];
                        const u32 a03 = Xs_u32[kk][mr1 * 8u + tid4 + swz1];
                        const u32 a10 = Xs_u32[kk][mr2 * 8u + tid4 + swz0];
                        const u32 a11 = Xs_u32[kk][mr3 * 8u + tid4 + swz0];
                        const u32 a12 = Xs_u32[kk][mr2 * 8u + tid4 + swz1];
                        const u32 a13 = Xs_u32[kk][mr3 * 8u + tid4 + swz1];
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            if (p_warp0 + (u32)p >= n_panels) continue;
                            const u32 b0 = Ws_u32[wp + p][kk][gid * 9u + tid4];
                            const u32 b1 = Ws_u32[wp + p][kk][gid * 9u + tid4 + 4u];
                            int d00, d01, d02, d03, d10, d11, d12, d13;
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                : "=r"(d00), "=r"(d01), "=r"(d02), "=r"(d03)
                                : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                                : "=r"(d10), "=r"(d11), "=r"(d12), "=r"(d13)
                                : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                            const u16 scp = sc_s[wp + p][kk][c0];
                            const int sc0 = (int)(scp & 0xffu), sc1 = (int)(scp >> 8);
                            si[0][p][0] += sc0 * d00; si[0][p][1] += sc1 * d01;
                            si[0][p][2] += sc0 * d02; si[0][p][3] += sc1 * d03;
                            si[1][p][0] += sc0 * d10; si[1][p][1] += sc1 * d11;
                            si[1][p][2] += sc0 * d12; si[1][p][3] += sc1 * d13;
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (warp_active) {
            const u32 mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
            const float dx0 = (mr0 < mc) ? D[(u64)(m0 + mr0) * nsb + sb] : 0.0f;
            const float dx1 = (mr1 < mc) ? D[(u64)(m0 + mr1) * nsb + sb] : 0.0f;
            const float dx2 = (mr2 < mc) ? D[(u64)(m0 + mr2) * nsb + sb] : 0.0f;
            const float dx3 = (mr3 < mc) ? D[(u64)(m0 + mr3) * nsb + sb] : 0.0f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const u32 panel = p_warp0 + (u32)p;
                if (panel >= n_panels) continue;
                const u8* bp = W + ((u64)panel * nsb + sb) * bytes;
                const float dd0 = h2f_sm80((u16)bp[2u * c0] | ((u16)bp[2u * c0 + 1u] << 8));
                const float dd1 = h2f_sm80((u16)bp[2u * (c0 + 1u)] | ((u16)bp[2u * (c0 + 1u) + 1u] << 8));
                sum[0][p][0] = fmaf(dd0 * dx0, (float)si[0][p][0], sum[0][p][0]);
                sum[0][p][1] = fmaf(dd1 * dx0, (float)si[0][p][1], sum[0][p][1]);
                sum[0][p][2] = fmaf(dd0 * dx1, (float)si[0][p][2], sum[0][p][2]);
                sum[0][p][3] = fmaf(dd1 * dx1, (float)si[0][p][3], sum[0][p][3]);
                sum[1][p][0] = fmaf(dd0 * dx2, (float)si[1][p][0], sum[1][p][0]);
                sum[1][p][1] = fmaf(dd1 * dx2, (float)si[1][p][1], sum[1][p][1]);
                sum[1][p][2] = fmaf(dd0 * dx3, (float)si[1][p][2], sum[1][p][2]);
                sum[1][p][3] = fmaf(dd1 * dx3, (float)si[1][p][3], sum[1][p][3]);
                if constexpr (type != 6u) {
                    int m00 = 0, m01 = 0, m02 = 0, m03 = 0;
                    int m10 = 0, m11 = 0, m12 = 0, m13 = 0;
#pragma unroll 1
                    for (u32 j = 0; j < 8u; ++j) {
                        const int mn0 = (int)bp[96u + j * 8u + c0];
                        const int mn1 = (int)bp[96u + j * 8u + c0 + 1u];
                        const int ax0 = ax_s[j][mr0], ax1 = ax_s[j][mr1];
                        const int ax2 = ax_s[j][mr2], ax3 = ax_s[j][mr3];
                        m00 += mn0 * ax0; m01 += mn1 * ax0;
                        m02 += mn0 * ax1; m03 += mn1 * ax1;
                        m10 += mn0 * ax2; m11 += mn1 * ax2;
                        m12 += mn0 * ax3; m13 += mn1 * ax3;
                    }
                    const float dm0 = h2f_sm80((u16)bp[16u + 2u * c0] | ((u16)bp[17u + 2u * c0] << 8));
                    const float dm1 = h2f_sm80((u16)bp[16u + 2u * (c0 + 1u)] | ((u16)bp[17u + 2u * (c0 + 1u)] << 8));
                    sum[0][p][0] = fmaf(-dm0 * dx0, (float)m00, sum[0][p][0]);
                    sum[0][p][1] = fmaf(-dm1 * dx0, (float)m01, sum[0][p][1]);
                    sum[0][p][2] = fmaf(-dm0 * dx1, (float)m02, sum[0][p][2]);
                    sum[0][p][3] = fmaf(-dm1 * dx1, (float)m03, sum[0][p][3]);
                    sum[1][p][0] = fmaf(-dm0 * dx2, (float)m10, sum[1][p][0]);
                    sum[1][p][1] = fmaf(-dm1 * dx2, (float)m11, sum[1][p][1]);
                    sum[1][p][2] = fmaf(-dm0 * dx3, (float)m12, sum[1][p][2]);
                    sum[1][p][3] = fmaf(-dm1 * dx3, (float)m13, sum[1][p][3]);
                }
            }
        }
        if constexpr (type != 6u) {
            if (sb + 1u < nsb) __syncthreads();
        }
    }
    if (warp_active) {
        const u32 mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const u32 panel = p_warp0 + (u32)p;
            if (panel >= n_panels) continue;
            const u32 n0 = panel * 8u + c0;
            if (mr0 < mc) { Y[(u64)(m0 + mr0) * N + n0] = sum[0][p][0]; Y[(u64)(m0 + mr0) * N + n0 + 1u] = sum[0][p][1]; }
            if (mr1 < mc) { Y[(u64)(m0 + mr1) * N + n0] = sum[0][p][2]; Y[(u64)(m0 + mr1) * N + n0 + 1u] = sum[0][p][3]; }
            if (mr2 < mc) { Y[(u64)(m0 + mr2) * N + n0] = sum[1][p][0]; Y[(u64)(m0 + mr2) * N + n0 + 1u] = sum[1][p][1]; }
            if (mr3 < mc) { Y[(u64)(m0 + mr3) * N + n0] = sum[1][p][2]; Y[(u64)(m0 + mr3) * N + n0 + 1u] = sum[1][p][3]; }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3)
q4k_gemm_tc(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_tc_body<4>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 3)
q5k_gemm_tc(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_tc_body<5>(X, D, W, Y, M, N, K);
}
extern "C" __global__ void __launch_bounds__(256, 3)
q6k_gemm_tc(const signed char* X, const float* D, const u8* W, float* Y, u32 M, u32 N, u32 K) {
    kq_gemm_tc_body<6>(X, D, W, Y, M, N, K);
}

// Q8_0 Tensor Core GEMM (BM=64, BN=64, TK=64): quantizes float X per 32-elem K-block on the fly
// and runs mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 on signed int8 weights (q ^ 0x80).
// Handles arbitrary M >= 1, N >= 1 (including partial N panels) and any (K % 32) == 0.
extern "C" __global__ void __launch_bounds__(256)
q8p8_gemm_tc(const float* __restrict__ X, const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ u32 Xs_u32[2][64 * 8];
    __shared__ u32 Ws_u32[8][2][8 * 9];
    __shared__ float dx_s[2][64];
    __shared__ float dw_s[8][2][8];

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 mw = wid >> 2, nw = wid & 3u;
    const u32 gid = lane >> 2, tid4 = lane & 3u;
    const u32 p0 = blockIdx.x * 8u;
    const u32 m0 = blockIdx.y * 64u;
    const u32 full_panels = N >> 3;
    const u32 total_panels = (N + 7u) >> 3;
    if (p0 >= total_panels || m0 >= M) return;

    const u32 mc = (M - m0 < 64u) ? (M - m0) : 64u;
    const u32 n_kb = K >> 5;
    const u32 p_warp0 = p0 + nw * 2u;
    const bool warp_active = (mw * 32u) < mc && (p_warp0 < total_panels);

    float sum[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[mt][p][q] = 0.0f;

    const u32 xg = tid >> 2, xsub = tid & 3u;
    const u32 x_half = xsub >> 1, x_off_u32 = (xsub & 1u) * 2u;
    const u32 x_swz = x_half ^ ((xg >> 2) & 1u);
    const u32 swz0 = (gid >> 2) * 4u, swz1 = swz0 ^ 4u;
    const u32 c0 = tid4 * 2u;
    const u32 w_panel = p0 + wid;

    for (u32 kb_base = 0u; kb_base < n_kb; kb_base += 2u) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const u32 kb = kb_base + (u32)ks;
            if (kb < n_kb) {
                float4 xv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 xv1 = xv0;
                if (xg < mc) {
                    const float* xp = X + (u64)(m0 + xg) * K + (u64)kb * 32u + xsub * 8u;
                    xv0 = __ldg(reinterpret_cast<const float4*>(xp));
                    xv1 = __ldg(reinterpret_cast<const float4*>(xp + 4u));
                }
                float lm = fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w)));
                lm = fmaxf(lm, fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1u));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2u));
                const float dx = lm * (1.0f / 127.0f);
                float inv_lm = 0.0f;
                if (lm > 0.0f) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_lm) : "f"(lm));
                const float idx = 127.0f * inv_lm;
                if (xsub == 0u) dx_s[ks][xg] = dx;
                auto clamp_q = [](float x) -> u32 {
                    int q = __float2int_rn(x);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    return (u32)(signed char)q & 0xffu;
                };
                auto pack4 = [&](float4 v) -> u32 {
                    return clamp_q(v.x * idx) | (clamp_q(v.y * idx) << 8) |
                           (clamp_q(v.z * idx) << 16) | (clamp_q(v.w * idx) << 24);
                };
                *reinterpret_cast<uint2*>(&Xs_u32[ks][xg * 8u + x_swz * 4u + x_off_u32]) =
                    make_uint2(pack4(xv0), pack4(xv1));
            }
        }
        if (w_panel < total_panels) {
            const u32 lanes = (w_panel < full_panels) ? 8u : (N & 7u);
            const u64 pbase = (u64)w_panel * n_kb * 272ull;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const u32 kb = kb_base + (u32)ks;
                if (kb < n_kb) {
                    const u8* blk = W + pbase + (u64)kb * lanes * 34u;
                    if (gid < lanes) {
                        u32 vx, vy;
                        const u8* qb = blk + lanes * 2u + gid * 32u + tid4 * 8u;
                        if (lanes == 8u) {
                            const uint2 v = *reinterpret_cast<const uint2*>(qb);
                            vx = v.x;
                            vy = v.y;
                        } else {
                            vx = (u32)qb[0] | ((u32)qb[1] << 8) | ((u32)qb[2] << 16) | ((u32)qb[3] << 24);
                            vy = (u32)qb[4] | ((u32)qb[5] << 8) | ((u32)qb[6] << 16) | ((u32)qb[7] << 24);
                        }
                        Ws_u32[wid][ks][gid * 9u + tid4 * 2u]      = vx ^ 0x80808080u;
                        Ws_u32[wid][ks][gid * 9u + tid4 * 2u + 1u] = vy ^ 0x80808080u;
                        if (tid4 == 0u) {
                            const u16 d = (u16)blk[gid * 2u] | ((u16)blk[gid * 2u + 1u] << 8);
                            dw_s[wid][ks][gid] = h2f_sm80(d);
                        }
                    } else {
                        Ws_u32[wid][ks][gid * 9u + tid4 * 2u]      = 0u;
                        Ws_u32[wid][ks][gid * 9u + tid4 * 2u + 1u] = 0u;
                        if (tid4 == 0u) dw_s[wid][ks][gid] = 0.0f;
                    }
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            const u32 wp = nw * 2u;
            const u32 mr0 = mw * 32u + gid, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if (kb_base + (u32)ks >= n_kb) break;
                const u32 a00 = Xs_u32[ks][mr0 * 8u + tid4 + swz0];
                const u32 a01 = Xs_u32[ks][mr1 * 8u + tid4 + swz0];
                const u32 a02 = Xs_u32[ks][mr0 * 8u + tid4 + swz1];
                const u32 a03 = Xs_u32[ks][mr1 * 8u + tid4 + swz1];
                const u32 a10 = Xs_u32[ks][mr2 * 8u + tid4 + swz0];
                const u32 a11 = Xs_u32[ks][mr3 * 8u + tid4 + swz0];
                const u32 a12 = Xs_u32[ks][mr2 * 8u + tid4 + swz1];
                const u32 a13 = Xs_u32[ks][mr3 * 8u + tid4 + swz1];
                const float dx0 = dx_s[ks][mr0], dx1 = dx_s[ks][mr1];
                const float dx2 = dx_s[ks][mr2], dx3 = dx_s[ks][mr3];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    if (p_warp0 + (u32)p >= total_panels) continue;
                    const u32 b0 = Ws_u32[wp + p][ks][gid * 9u + tid4];
                    const u32 b1 = Ws_u32[wp + p][ks][gid * 9u + tid4 + 4u];
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                        : "=r"(d00), "=r"(d01), "=r"(d02), "=r"(d03)
                        : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                        : "=r"(d10), "=r"(d11), "=r"(d12), "=r"(d13)
                        : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                    const float dw0 = dw_s[wp + p][ks][c0];
                    const float dw1 = dw_s[wp + p][ks][c0 + 1u];
                    sum[0][p][0] = fmaf(dx0 * dw0, (float)d00, sum[0][p][0]);
                    sum[0][p][1] = fmaf(dx0 * dw1, (float)d01, sum[0][p][1]);
                    sum[0][p][2] = fmaf(dx1 * dw0, (float)d02, sum[0][p][2]);
                    sum[0][p][3] = fmaf(dx1 * dw1, (float)d03, sum[0][p][3]);
                    sum[1][p][0] = fmaf(dx2 * dw0, (float)d10, sum[1][p][0]);
                    sum[1][p][1] = fmaf(dx2 * dw1, (float)d11, sum[1][p][1]);
                    sum[1][p][2] = fmaf(dx3 * dw0, (float)d12, sum[1][p][2]);
                    sum[1][p][3] = fmaf(dx3 * dw1, (float)d13, sum[1][p][3]);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const u32 mr0 = mw * 32u + gid, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const u32 panel = p_warp0 + (u32)p;
            if (panel >= total_panels) continue;
            const u32 n0 = panel * 8u + c0;
            if (n0 >= N) continue;
            const bool has1 = (n0 + 1u < N);
            if (mr0 < mc) { Y[(u64)(m0 + mr0) * N + n0] = sum[0][p][0]; if (has1) Y[(u64)(m0 + mr0) * N + n0 + 1u] = sum[0][p][1]; }
            if (mr1 < mc) { Y[(u64)(m0 + mr1) * N + n0] = sum[0][p][2]; if (has1) Y[(u64)(m0 + mr1) * N + n0 + 1u] = sum[0][p][3]; }
            if (mr2 < mc) { Y[(u64)(m0 + mr2) * N + n0] = sum[1][p][0]; if (has1) Y[(u64)(m0 + mr2) * N + n0 + 1u] = sum[1][p][1]; }
            if (mr3 < mc) { Y[(u64)(m0 + mr3) * N + n0] = sum[1][p][2]; if (has1) Y[(u64)(m0 + mr3) * N + n0 + 1u] = sum[1][p][3]; }
        }
    }
}

// Int8 Tensor Core PQ2_0 / PTQ1_0 bit-plane GEMM (BM=64, BN=64, TK=64, 256 threads).
// Consumes pre-quantized Q8_0 (int8 qx[M, K], float qd[M, K/32]) and decodes 2-bit codes -> {-1, 0, +1} int8 via
// ((u + 0x7f7f7f7f) ^ 0x80808080) with zero cross-byte borrow for mma.sync.m16n8k32.s8.s8.s32.
extern "C" __global__ void __launch_bounds__(256, 3)
pq2_gemm_tc(const signed char* __restrict__ qx, const float* __restrict__ qd,
            const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ u32 Xs_u32[2][64 * 8];
    __shared__ u32 Ws_u32[8][2][8 * 9];
    __shared__ float dx_s[2][64];
    __shared__ float dw_s[8][8];

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 mw = wid >> 2, nw = wid & 3u;
    const u32 gid = lane >> 2, tid4 = lane & 3u;
    const u32 p0 = blockIdx.x * 8u;
    const u32 m0 = blockIdx.y * 64u;
    const u32 full_panels = N >> 3;
    const u32 total_panels = (N + 7u) >> 3;
    if (p0 >= total_panels || m0 >= M) return;

    const u32 mc = (M - m0 < 64u) ? (M - m0) : 64u;
    const u32 n_s = K >> 5;
    const u32 n_kb = K >> 7;
    const u32 p_warp0 = p0 + nw * 2u;
    const bool warp_active = (mw * 32u) < mc && (p_warp0 < total_panels);

    float sum[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int q = 0; q < 4; ++q) sum[mt][p][q] = 0.0f;

    const u32 xg = tid >> 2, xsub = tid & 3u;
    const u32 x_half = xsub >> 1, x_off_u32 = (xsub & 1u) * 2u;
    const u32 x_swz = x_half ^ ((xg >> 2) & 1u);
    const u32 swz0 = (gid >> 2) * 4u, swz1 = swz0 ^ 4u;
    const u32 c0 = tid4 * 2u;
    const u32 w_panel = p0 + wid;
    const u32 w_ks = tid4 >> 1, w_half = tid4 & 1u;

    for (u32 s_base = 0u; s_base < n_s; s_base += 2u) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const u32 s = s_base + (u32)ks;
            if (xg < mc) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(qx + (u64)(m0 + xg) * K + (u64)s * 32u + xsub * 8u));
                *reinterpret_cast<uint2*>(&Xs_u32[ks][xg * 8u + x_swz * 4u + x_off_u32]) = xv;
                if (xsub == 0u) dx_s[ks][xg] = __ldg(qd + (u64)(m0 + xg) * n_s + s);
            } else {
                *reinterpret_cast<uint2*>(&Xs_u32[ks][xg * 8u + x_swz * 4u + x_off_u32]) = make_uint2(0u, 0u);
                if (xsub == 0u) dx_s[ks][xg] = 0.0f;
            }
        }
        if (w_panel < total_panels) {
            const u32 lanes = (w_panel < full_panels) ? 8u : (N & 7u);
            const u32 kb = s_base >> 2;
            const u32 sb = (s_base & 2u) + w_ks;
            const u8* blk = W + (u64)w_panel * n_kb * 8ull * 34ull + (u64)kb * lanes * 34u;
            if (gid < lanes) {
                if (tid4 == 0u) {
                    const u16 d = (u16)blk[gid * 2u] | ((u16)blk[gid * 2u + 1u] << 8);
                    dw_s[wid][gid] = h2f_sm80(d);
                }
                if (lanes == 8u) {
                    const u32 w32 = *reinterpret_cast<const u32*>(blk + 16u + (sb * 2u + w_half) * 32u + gid * 4u);
                    Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + 0u] = ((w32 & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
                    Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + 1u] = (((w32 >> 2) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
                    Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + 2u] = (((w32 >> 4) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
                    Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + 3u] = (((w32 >> 6) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
                } else {
                    const u8* qs = blk + lanes * 2u + sb * (lanes * 8u) + gid * 8u + w_half * 4u;
#pragma unroll
                    for (u32 i = 0u; i < 4u; ++i) {
                        const u8 b = qs[i];
                        const u32 u4 = (u32)(b & 3u) | ((u32)(b & 12u) << 6) | ((u32)(b & 48u) << 12) | ((u32)(b & 192u) << 18);
                        Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + i] = (u4 + 0x7f7f7f7fu) ^ 0x80808080u;
                    }
                }
            } else {
#pragma unroll
                for (u32 i = 0u; i < 4u; ++i) Ws_u32[wid][w_ks][gid * 9u + w_half * 4u + i] = 0u;
                if (tid4 == 0u) dw_s[wid][gid] = 0.0f;
            }
        }
        __syncthreads();

        if (warp_active) {
            const u32 wp = nw * 2u;
            const u32 mr0 = mw * 32u + gid, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const u32 a00 = Xs_u32[ks][mr0 * 8u + tid4 + swz0];
                const u32 a01 = Xs_u32[ks][mr1 * 8u + tid4 + swz0];
                const u32 a02 = Xs_u32[ks][mr0 * 8u + tid4 + swz1];
                const u32 a03 = Xs_u32[ks][mr1 * 8u + tid4 + swz1];
                const u32 a10 = Xs_u32[ks][mr2 * 8u + tid4 + swz0];
                const u32 a11 = Xs_u32[ks][mr3 * 8u + tid4 + swz0];
                const u32 a12 = Xs_u32[ks][mr2 * 8u + tid4 + swz1];
                const u32 a13 = Xs_u32[ks][mr3 * 8u + tid4 + swz1];
                const float dx0 = dx_s[ks][mr0], dx1 = dx_s[ks][mr1];
                const float dx2 = dx_s[ks][mr2], dx3 = dx_s[ks][mr3];
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    if (p_warp0 + (u32)p >= total_panels) continue;
                    const u32 b0 = Ws_u32[wp + p][ks][gid * 9u + tid4];
                    const u32 b1 = Ws_u32[wp + p][ks][gid * 9u + tid4 + 4u];
                    int d00, d01, d02, d03, d10, d11, d12, d13;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                        : "=r"(d00), "=r"(d01), "=r"(d02), "=r"(d03)
                        : "r"(a00), "r"(a01), "r"(a02), "r"(a03), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                        : "=r"(d10), "=r"(d11), "=r"(d12), "=r"(d13)
                        : "r"(a10), "r"(a11), "r"(a12), "r"(a13), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                    const float dw0 = dw_s[wp + p][c0];
                    const float dw1 = dw_s[wp + p][c0 + 1u];
                    sum[0][p][0] = fmaf(dx0 * dw0, (float)d00, sum[0][p][0]);
                    sum[0][p][1] = fmaf(dx0 * dw1, (float)d01, sum[0][p][1]);
                    sum[0][p][2] = fmaf(dx1 * dw0, (float)d02, sum[0][p][2]);
                    sum[0][p][3] = fmaf(dx1 * dw1, (float)d03, sum[0][p][3]);
                    sum[1][p][0] = fmaf(dx2 * dw0, (float)d10, sum[1][p][0]);
                    sum[1][p][1] = fmaf(dx2 * dw1, (float)d11, sum[1][p][1]);
                    sum[1][p][2] = fmaf(dx3 * dw0, (float)d12, sum[1][p][2]);
                    sum[1][p][3] = fmaf(dx3 * dw1, (float)d13, sum[1][p][3]);
                }
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const u32 mr0 = mw * 32u + gid, mr1 = mr0 + 8u, mr2 = mr0 + 16u, mr3 = mr0 + 24u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const u32 panel = p_warp0 + (u32)p;
            if (panel >= total_panels) continue;
            const u32 n0 = panel * 8u + c0;
            if (n0 >= N) continue;
            const bool has1 = (n0 + 1u < N);
            if (mr0 < mc) { Y[(u64)(m0 + mr0) * N + n0] = sum[0][p][0]; if (has1) Y[(u64)(m0 + mr0) * N + n0 + 1u] = sum[0][p][1]; }
            if (mr1 < mc) { Y[(u64)(m0 + mr1) * N + n0] = sum[0][p][2]; if (has1) Y[(u64)(m0 + mr1) * N + n0 + 1u] = sum[0][p][3]; }
            if (mr2 < mc) { Y[(u64)(m0 + mr2) * N + n0] = sum[1][p][0]; if (has1) Y[(u64)(m0 + mr2) * N + n0 + 1u] = sum[1][p][1]; }
            if (mr3 < mc) { Y[(u64)(m0 + mr3) * N + n0] = sum[1][p][2]; if (has1) Y[(u64)(m0 + mr3) * N + n0 + 1u] = sum[1][p][3]; }
        }
    }
}
