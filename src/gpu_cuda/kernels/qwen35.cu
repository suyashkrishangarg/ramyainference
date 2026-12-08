// Device-resident kernels for hybrid Qwen3.5 (Gated DeltaNet + output-gated partial-RoPE Attention).
// Compiled to PTX (compute_75) by scripts/gen_cuda_ptx.py without CUDA toolkit headers.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Loop-safe block reduction across blockDim.x threads (multiple of 32, <= 1024). sh holds 32 floats.
__device__ __forceinline__ float block_sum_loop(float v, float* sh) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0u) sh[wid] = v;
    __syncthreads();
    if (wid == 0u) {
        float t = (lane < nw) ? sh[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0u) sh[0] = t;
    }
    __syncthreads();
    const float res = sh[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ u16 f2bf(float f) {
    const u32 x = __float_as_uint(f);
    if ((x & 0x7fffffffu) > 0x7f800000u) return (u16)((x >> 16) | 0x40u);
    return (u16)((x + 0x7fffu + ((x >> 16) & 1u)) >> 16);
}

// Fused causal conv1d (kernel=4, P_ROWPANEL8 weights) + SiLU + per-head L2-norm+scale for Q & K.
// Requires S == 128, (C % 8) == 0, 2 * Hk * 128 <= C.
// Grid: (2 * Hk + (C - 2 * Hk * 128 + 127) / 128, 1), block = 128.
// Uses sh[2][4] ping-pong reduction so Q/K norm costs only 1 barrier per token instead of 3.
extern "C" __global__ void __launch_bounds__(128)
ssm_conv_silu_l2norm_f32(const float* __restrict__ x_all, const float* __restrict__ w_conv,
                         float* __restrict__ conv_state, float* __restrict__ cout,
                         u32 M, u32 C, u32 Hk, u32 S, u32 x_stride, float eps) {
    (void)S;
    __shared__ float sh[2][4];
    const u32 b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 n_qk = 2u * Hk;
    const u32 c = b * 128u + tid;
    const bool active = (c < C);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
    if (active) {
        const u32 p = c >> 3, lane8 = c & 7u;
        const float* wp = w_conv + (u64)p * 32u + lane8;
        w0 = __ldg(wp + 0u);
        w1 = __ldg(wp + 8u);
        w2 = __ldg(wp + 16u);
        w3 = __ldg(wp + 24u);
        r0 = conv_state[0u * C + c];
        r1 = conv_state[1u * C + c];
        r2 = conv_state[2u * C + c];
    }

    const bool is_qk = (b < n_qk);
    const float extra_scale = (b < Hk) ? rsqrtf(128.0f) : 1.0f;

    for (u32 t = 0u; t < M; ++t) {
        float y = 0.0f;
        if (active) {
            const float x = __ldg(x_all + (u64)t * x_stride + c);
            const float sum = fmaf(x, w3, fmaf(r2, w2, fmaf(r1, w1, r0 * w0)));
            r0 = r1;
            r1 = r2;
            r2 = x;
            y = sum / (1.0f + expf(-sum));
        }
        if (is_qk) {
            const float wsum = warp_sum(y * y);
            const u32 slot = t & 1u;
            if (lane == 0u) sh[slot][wid] = wsum;
            __syncthreads();
            const float ss = (sh[slot][0] + sh[slot][2]) + (sh[slot][1] + sh[slot][3]);
            const float inv = extra_scale / fmaxf(sqrtf(ss), eps);
            y *= inv;
        }
        if (active) cout[(u64)t * C + c] = y;
    }

    if (active) {
        conv_state[0u * C + c] = r0;
        conv_state[1u * C + c] = r1;
        conv_state[2u * C + c] = r2;
    }
}

// Fused DeltaNet recurrent update for S == 128 (supports M == 1 decode and M > 1 batched prefill).
// Computes decay & beta in registers from (alpha_raw, beta_raw, dt_bias, ssm_a).
// Each block processes 16 rows of one head hv: Grid = (Hv, 8), block = 256 (8 warps, 2 rows/warp).
// For M == 1: 0 bytes shared mem (max warp occupancy). For M > 1: launch with 17536 bytes dynamic shared mem
// to tile BT = 16 tokens of (q, k, v, decay, beta) cooperatively across the 8 blocks' warps.
extern "C" __global__ void __launch_bounds__(256)
gdn_head_step_f32(const float* __restrict__ cout, const float* __restrict__ alpha, const float* __restrict__ beta,
                  const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
                  const float* __restrict__ S_in, float* __restrict__ S_out, float* __restrict__ out,
                  u32 M, u32 C, u32 Di, u32 Hk, u32 Hv, u32 ab_stride) {
    (void)Hv;
    const u32 hv = blockIdx.x, rg = blockIdx.y;
    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 kh = hv % Hk;
    const u32 r0 = rg * 16u + wid * 2u;
    const u32 r1 = r0 + 1u;

    const float dt_b = __ldg(ssm_dt + hv);
    const float a_val = __ldg(ssm_a + hv);
    const u64 h_base = (u64)hv * 128u * 128u + lane * 4u;
    float4 sr0 = *reinterpret_cast<const float4*>(S_in + h_base + (u64)r0 * 128u);
    float4 sr1 = *reinterpret_cast<const float4*>(S_in + h_base + (u64)r1 * 128u);

    if (M == 1u) {
        const float4 qv = __ldg(reinterpret_cast<const float4*>(cout + kh * 128u + lane * 4u));
        const float4 kv = __ldg(reinterpret_cast<const float4*>(cout + Hk * 128u + kh * 128u + lane * 4u));

        float decay = 0.0f, bval = 0.0f;
        if (lane == 0u) {
            const float al = __ldg(alpha + hv) + dt_b;
            const float sp = (al > 20.0f) ? al : log1pf(expf(al));
            decay = expf(sp * a_val);
            bval = 1.0f / (1.0f + expf(-__ldg(beta + hv)));
        }
        decay = __shfl_sync(0xffffffffu, decay, 0);
        bval  = __shfl_sync(0xffffffffu, bval, 0);

        const float* vt = cout + 2u * Hk * 128u + hv * 128u;
        const float v0 = vt[r0], v1 = vt[r1];

        sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
        const float sk0 = warp_sum(fmaf(sr0.x, kv.x, fmaf(sr0.y, kv.y, fmaf(sr0.z, kv.z, sr0.w * kv.w))));
        const float dr0 = bval * (v0 - sk0);
        sr0.x = fmaf(dr0, kv.x, sr0.x); sr0.y = fmaf(dr0, kv.y, sr0.y);
        sr0.z = fmaf(dr0, kv.z, sr0.z); sr0.w = fmaf(dr0, kv.w, sr0.w);
        const float oq0 = warp_sum(fmaf(sr0.x, qv.x, fmaf(sr0.y, qv.y, fmaf(sr0.z, qv.z, sr0.w * qv.w))));

        sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
        const float sk1 = warp_sum(fmaf(sr1.x, kv.x, fmaf(sr1.y, kv.y, fmaf(sr1.z, kv.z, sr1.w * kv.w))));
        const float dr1 = bval * (v1 - sk1);
        sr1.x = fmaf(dr1, kv.x, sr1.x); sr1.y = fmaf(dr1, kv.y, sr1.y);
        sr1.z = fmaf(dr1, kv.z, sr1.z); sr1.w = fmaf(dr1, kv.w, sr1.w);
        const float oq1 = warp_sum(fmaf(sr1.x, qv.x, fmaf(sr1.y, qv.y, fmaf(sr1.z, qv.z, sr1.w * qv.w))));

        if (lane == 0u) {
            float* ot = out + hv * 128u;
            ot[r0] = oq0;
            ot[r1] = oq1;
        }
    } else {
        extern __shared__ float smem[];
        float4* q_sh4 = reinterpret_cast<float4*>(smem);
        float4* k_sh4 = q_sh4 + 512u;
        float* v_sh = smem + 4096u;
        float* dec_sh = v_sh + 256u;
        float* bet_sh = dec_sh + 16u;

        const u32 sh_tt0 = tid >> 5, sh_ll = tid & 31u;
        const u32 sh_tt1 = 8u + sh_tt0;
        const u32 vt_t = tid >> 4, vt_r = tid & 15u;

        for (u32 t0 = 0u; t0 < M; t0 += 16u) {
            const u32 rem = M - t0;
            const u32 nt = (rem < 16u) ? rem : 16u;

            if (sh_tt0 < nt) {
                const float* ct0 = cout + (u64)(t0 + sh_tt0) * C;
                q_sh4[tid] = __ldg(reinterpret_cast<const float4*>(ct0 + kh * 128u + sh_ll * 4u));
                k_sh4[tid] = __ldg(reinterpret_cast<const float4*>(ct0 + Hk * 128u + kh * 128u + sh_ll * 4u));
            }
            if (sh_tt1 < nt) {
                const float* ct1 = cout + (u64)(t0 + sh_tt1) * C;
                q_sh4[tid + 256u] = __ldg(reinterpret_cast<const float4*>(ct1 + kh * 128u + sh_ll * 4u));
                k_sh4[tid + 256u] = __ldg(reinterpret_cast<const float4*>(ct1 + Hk * 128u + kh * 128u + sh_ll * 4u));
            }
            if (vt_t < nt) {
                v_sh[tid] = __ldg(cout + (u64)(t0 + vt_t) * C + 2u * Hk * 128u + hv * 128u + rg * 16u + vt_r);
            }
            if (tid < nt) {
                const float al = __ldg(alpha + (u64)(t0 + tid) * ab_stride + hv) + dt_b;
                const float sp = (al > 20.0f) ? al : log1pf(expf(al));
                dec_sh[tid] = expf(sp * a_val);
                bet_sh[tid] = 1.0f / (1.0f + expf(-__ldg(beta + (u64)(t0 + tid) * ab_stride + hv)));
            }
            __syncthreads();

            for (u32 tt = 0u; tt < nt; ++tt) {
                const float4 qv = q_sh4[tt * 32u + lane];
                const float4 kv = k_sh4[tt * 32u + lane];
                const float decay = dec_sh[tt];
                const float bval  = bet_sh[tt];
                const float v0 = v_sh[tt * 16u + wid * 2u];
                const float v1 = v_sh[tt * 16u + wid * 2u + 1u];

                sr0.x *= decay; sr0.y *= decay; sr0.z *= decay; sr0.w *= decay;
                const float sk0 = warp_sum(fmaf(sr0.x, kv.x, fmaf(sr0.y, kv.y, fmaf(sr0.z, kv.z, sr0.w * kv.w))));
                const float dr0 = bval * (v0 - sk0);
                sr0.x = fmaf(dr0, kv.x, sr0.x); sr0.y = fmaf(dr0, kv.y, sr0.y);
                sr0.z = fmaf(dr0, kv.z, sr0.z); sr0.w = fmaf(dr0, kv.w, sr0.w);
                const float oq0 = warp_sum(fmaf(sr0.x, qv.x, fmaf(sr0.y, qv.y, fmaf(sr0.z, qv.z, sr0.w * qv.w))));

                sr1.x *= decay; sr1.y *= decay; sr1.z *= decay; sr1.w *= decay;
                const float sk1 = warp_sum(fmaf(sr1.x, kv.x, fmaf(sr1.y, kv.y, fmaf(sr1.z, kv.z, sr1.w * kv.w))));
                const float dr1 = bval * (v1 - sk1);
                sr1.x = fmaf(dr1, kv.x, sr1.x); sr1.y = fmaf(dr1, kv.y, sr1.y);
                sr1.z = fmaf(dr1, kv.z, sr1.z); sr1.w = fmaf(dr1, kv.w, sr1.w);
                const float oq1 = warp_sum(fmaf(sr1.x, qv.x, fmaf(sr1.y, qv.y, fmaf(sr1.z, qv.z, sr1.w * qv.w))));

                if (lane == 0u) {
                    float* ot = out + (u64)(t0 + tt) * Di + hv * 128u;
                    ot[r0] = oq0;
                    ot[r1] = oq1;
                }
            }
            if ((t0 + 16u) < M) __syncthreads();
        }
    }

    *reinterpret_cast<float4*>(S_out + h_base + (u64)r0 * 128u) = sr0;
    *reinterpret_cast<float4*>(S_out + h_base + (u64)r1 * 128u) = sr1;
}

// Per-head GDN gated RMSNorm: head = rmsnorm(head, ssm_norm) * silu(z), S = 128. Grid: (Hv, M), block = 128.
extern "C" __global__ void __launch_bounds__(128)
gdn_gated_rmsnorm_f32(float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ ssm_norm,
                      u32 Di, u32 z_stride, float eps) {
    __shared__ float sh[32];
    const u32 hv = blockIdx.x, tok = blockIdx.y, c = threadIdx.x;
    float* head = out + (u64)tok * Di + hv * 128u;
    const float* zv = z + (u64)tok * z_stride + hv * 128u;
    const float x = head[c];
    const float ss = block_sum_loop(x * x, sh);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const float zg = zv[c];
    const float silu_z = zg / (1.0f + expf(-zg));
    head[c] = x * inv * __ldg(ssm_norm + c) * silu_z;
}

// Paired-head GDN gated RMSNorm + direct Q8_K quantization (S = 128, Di % 256 == 0). Grid: (Hv / 2, M), block = 256.
// Writes normalized+gated output into qx/qd (and optionally out_y if non-null, e.g. for tests or F16/Q8_0).
extern "C" __global__ void __launch_bounds__(256)
gdn_gated_rmsnorm_q8k(const float* __restrict__ in_out, const float* __restrict__ z, const float* __restrict__ ssm_norm,
                      float* __restrict__ out_y, signed char* __restrict__ qx, float* __restrict__ qd,
                      u32 Di, u32 z_stride, float eps) {
    __shared__ float sh_ss[8], sh_inv[2], sa[8], sm[8];
    const u32 sb = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const u32 lane = tid & 31u, wid = tid >> 5;
    const u32 half2 = tid >> 7, c = tid & 127u, hv = sb * 2u + half2;

    const u64 xoff = (u64)tok * Di + hv * 128u + c;
    const u64 zoff = (u64)tok * z_stride + hv * 128u + c;
    const float x = in_out[xoff];
    const float w_ss = warp_sum(x * x);
    if (lane == 0u) sh_ss[wid] = w_ss;
    __syncthreads();
    if ((wid & 3u) == 0u && lane == 0u) {
        const u32 base = half2 * 4u;
        const float tot = (sh_ss[base] + sh_ss[base + 1u]) + (sh_ss[base + 2u] + sh_ss[base + 3u]);
        sh_inv[half2] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    const float zg = z[zoff];
    const float v = x * sh_inv[half2] * __ldg(ssm_norm + c) * (zg / (1.0f + expf(-zg)));
    if (out_y) out_y[xoff] = v;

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

    const u32 nsb = Di >> 8;
    const float ba = sa[0], bm = sm[0];
    const u64 q_off = (u64)tok * Di + sb * 256u + tid;
    if (ba == 0.0f) {
        if (tid == 0u) qd[(u64)tok * nsb + sb] = 0.0f;
        qx[q_off] = 0;
        return;
    }
    const float iscale = -127.0f / bm;
    if (tid == 0u) qd[(u64)tok * nsb + sb] = 1.0f / iscale;
    int q = __float2int_rn(iscale * v);
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    qx[q_off] = (signed char)q;
}

// Output-gated / partial-RoPE Q/K RMSNorm + NeoX RoPE + BF16 KV cache append.
// Supports hd <= 256, even rotary_dim <= hd, and gated Q ([q_h(hd) | gate_h(hd)] per head when gated != 0).
// Grid: (n_head + 2*n_kv, m), block = hd / 2.
extern "C" __global__ void __launch_bounds__(512)
qk_norm_rope_kv_partial(const float* __restrict__ qkv, float* __restrict__ q_rot, float* __restrict__ gate_out,
                         const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                         const float* __restrict__ inv_freq, const u32* __restrict__ pos_p,
                         u16* __restrict__ k_cache, u16* __restrict__ v_cache,
                         u32 n_head, u32 n_kv, u32 hd, u32 rotary_dim, u32 max_ctx,
                         u32 qkv_stride, u32 q_rot_stride, u32 gated, float eps) {
    __shared__ float sh[32];
    __shared__ float sm[256];
    const u32 b = blockIdx.x, tok = blockIdx.y, i = threadIdx.x;
    const u32 half = hd >> 1, rhalf = rotary_dim >> 1;
    const u32 pos = *pos_p + tok;
    const float* qt = qkv + (u64)tok * qkv_stride;
    const u32 q_elems = (gated ? (2u * n_head) : n_head) * hd;

    if (b >= n_head + n_kv) {
        const u32 kh = b - n_head - n_kv;
        const float* v = qt + q_elems + n_kv * hd + kh * hd;
        u16* dst = v_cache + ((u64)kh * max_ctx + pos) * hd;
        dst[i] = f2bf(v[i]);
        dst[i + half] = f2bf(v[i + half]);
        return;
    }

    const bool is_q = (b < n_head);
    const float* src = is_q ? (qt + b * (gated ? 2u * hd : hd))
                            : (qt + q_elems + (b - n_head) * hd);
    const float* w = is_q ? q_norm : k_norm;
    if (is_q && gated && gate_out) {
        float* gd = gate_out + ((u64)tok * n_head + b) * hd;
        gd[i] = src[hd + i];
        gd[i + half] = src[hd + i + half];
    }

    const float x0 = src[i], x1 = src[i + half];
    const float ss = block_sum_loop(fmaf(x0, x0, x1 * x1), sh);
    const float inv = rsqrtf(ss / (float)hd + eps);
    sm[i] = x0 * inv * w[i];
    sm[i + half] = x1 * inv * w[i + half];
    __syncthreads();

    if (i < rhalf) {
        float s, c;
        sincosf((float)pos * inv_freq[i], &s, &c);
        const float rx0 = sm[i], rx1 = sm[i + rhalf];
        sm[i]         = rx0 * c - rx1 * s;
        sm[i + rhalf] = rx0 * s + rx1 * c;
    }
    __syncthreads();

    if (is_q) {
        float* qd = q_rot + (u64)tok * q_rot_stride + b * hd;
        qd[i] = sm[i];
        qd[i + half] = sm[i + half];
    } else {
        u16* kd = k_cache + ((u64)(b - n_head) * max_ctx + pos) * hd;
        kd[i] = f2bf(sm[i]);
        kd[i + half] = f2bf(sm[i + half]);
    }
}

// Element-wise attn_out[i] *= sigmoid(gate[i]). Grid: ((total + 255) / 256, 1), block = 256.
extern "C" __global__ void __launch_bounds__(256)
mul_sigmoid_gate_f32(float* __restrict__ attn_out, const float* __restrict__ gate, u32 total) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) attn_out[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

// Fused attn_out * sigmoid(gate) + direct Q8_K quantization (one warp per 256-col SB). Grid: (K >> 8, M), block = 32.
extern "C" __global__ void __launch_bounds__(32)
mul_sigmoid_gate_q8k(const float* __restrict__ attn_out, const float* __restrict__ gate,
                     float* __restrict__ opt_out_y, signed char* __restrict__ qx, float* __restrict__ qd, u32 K) {
    const u32 sb = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x, nsb = K >> 8;
    const u64 off = (u64)tok * K + sb * 256u + lane * 8u;
    const float4 a0 = *reinterpret_cast<const float4*>(attn_out + off);
    const float4 a1 = *reinterpret_cast<const float4*>(attn_out + off + 4u);
    const float4 g0 = *reinterpret_cast<const float4*>(gate + off);
    const float4 g1 = *reinterpret_cast<const float4*>(gate + off + 4u);
    const float vs[8] = {
        a0.x * (1.0f / (1.0f + expf(-g0.x))), a0.y * (1.0f / (1.0f + expf(-g0.y))),
        a0.z * (1.0f / (1.0f + expf(-g0.z))), a0.w * (1.0f / (1.0f + expf(-g0.w))),
        a1.x * (1.0f / (1.0f + expf(-g1.x))), a1.y * (1.0f / (1.0f + expf(-g1.y))),
        a1.z * (1.0f / (1.0f + expf(-g1.z))), a1.w * (1.0f / (1.0f + expf(-g1.w)))
    };
    if (opt_out_y) {
        *reinterpret_cast<float4*>(opt_out_y + off)      = make_float4(vs[0], vs[1], vs[2], vs[3]);
        *reinterpret_cast<float4*>(opt_out_y + off + 4u) = make_float4(vs[4], vs[5], vs[6], vs[7]);
    }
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
    signed char* qb = qx + off;
    if (amax == 0.0f) {
        if (lane == 0u) qd[(u64)tok * nsb + sb] = 0.0f;
        *reinterpret_cast<uint2*>(qb) = make_uint2(0u, 0u);
        return;
    }
    const float iscale = -127.0f / mx;
    if (lane == 0u) qd[(u64)tok * nsb + sb] = 1.0f / iscale;
    u32 p0 = 0u, p1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(iscale * vs[i]);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        p0 |= ((u32)(u8)(signed char)q) << (i * 8);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = __float2int_rn(iscale * vs[4 + i]);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        p1 |= ((u32)(u8)(signed char)q) << (i * 8);
    }
    *reinterpret_cast<uint2*>(qb) = make_uint2(p0, p1);
}

__device__ __forceinline__ int dp4a_us(u32 a, u32 b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ float h2f_q35(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ void quantize_q8_0_warp1(float v, u32 tok, u32 kb, u32 n_kb4, u32 K, u32 lane,
                                                     signed char* __restrict__ qx, float* __restrict__ qd) {
    float amax = fabsf(v);
#pragma unroll
    for (u32 o = 16u; o >= 1u; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f);
    if (lane == 0u) qd[(u64)tok * n_kb4 + kb] = d;
    int q = 0;
    if (amax > 0.0f) {
        const float inv = __fdividef(127.0f, amax);
        q = __float2int_rn(v * inv);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
    }
    qx[(u64)tok * K + (u64)kb * 32u + lane] = (signed char)q;
}

// Quantize row-major F32 [M, K] (K % 32 == 0) into SoA Q8_0 (int8 qx[M, K], float qd[M, K/32]).
// Grid: (K >> 5, M), block = 32.
extern "C" __global__ void __launch_bounds__(32)
quantize_q8_0_f32(const float* __restrict__ X, signed char* __restrict__ qx, float* __restrict__ qd, u32 K) {
    const u32 kb = blockIdx.x, tok = blockIdx.y, lane = threadIdx.x;
    const float v = __ldg(X + (u64)tok * K + (u64)kb * 32u + lane);
    quantize_q8_0_warp1(v, tok, kb, K >> 5, K, lane, qx, qd);
}

// Forward normalized 1024-point Walsh-Hadamard transform (with optional GDN V permutation + explicit signs)
// fused with Q8_0 quantization (and optional float output for tests). K % 1024 == 0.
// Grid: (K >> 10, M), block = 512 (16 warps).
extern "C" __global__ void __launch_bounds__(512)
fwht1024_q8_0(const float* __restrict__ in, const float* __restrict__ signs,
              float* __restrict__ opt_out_f32, signed char* __restrict__ qx, float* __restrict__ qd,
              u32 K, u32 perm_hd, u32 perm_nk, u32 perm_rep) {
    __shared__ float sm[1024];
    const u32 chunk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const u32 wid = tid >> 5, lane = tid & 31u;
    const u32 base = chunk * 1024u;
    const float* row = in + (u64)tok * K;

    auto load_elem = [&](u32 idx) -> float {
        float val;
        if (perm_rep > 1u) {
            const u32 d = idx % perm_hd;
            const u32 t = idx / perm_hd;
            const u32 r = t % perm_rep;
            const u32 k = t / perm_rep;
            val = __ldg(row + (u64)(r * perm_nk + k) * perm_hd + d);
        } else {
            val = __ldg(row + idx);
        }
        if (signs) val *= __ldg(signs + idx);
        return val;
    };

    sm[tid]        = load_elem(base + tid);
    sm[tid + 512u] = load_elem(base + tid + 512u);
    __syncthreads();

#pragma unroll
    for (int st = 9; st >= 5; --st) {
        const u32 half = 1u << st;
        const u32 p0 = ((tid & ~(half - 1u)) << 1) | (tid & (half - 1u));
        const float a = sm[p0];
        const float b = sm[p0 + half];
        sm[p0]        = a + b;
        sm[p0 + half] = a - b;
        __syncthreads();
    }

    const u32 s0 = wid, s1 = wid + 16u;
    float v0 = sm[s0 * 32u + lane];
    float v1 = sm[s1 * 32u + lane];
#pragma unroll
    for (u32 o = 16u; o >= 1u; o >>= 1) {
        const float o0 = __shfl_xor_sync(0xffffffffu, v0, o);
        const float o1 = __shfl_xor_sync(0xffffffffu, v1, o);
        v0 = (lane & o) ? (o0 - v0) : (v0 + o0);
        v1 = (lane & o) ? (o1 - v1) : (v1 + o1);
    }
    v0 *= 0.03125f;
    v1 *= 0.03125f;

    if (opt_out_f32) {
        opt_out_f32[(u64)tok * K + base + s0 * 32u + lane] = v0;
        opt_out_f32[(u64)tok * K + base + s1 * 32u + lane] = v1;
    }
    const u32 n_kb4 = K >> 5;
    quantize_q8_0_warp1(v0, tok, (chunk << 5) + s0, n_kb4, K, lane, qx, qd);
    quantize_q8_0_warp1(v1, tok, (chunk << 5) + s1, n_kb4, K, lane, qx, qd);
}

// PQ2_0 / PTQ1_0 bit-plane panel GEMV for M=1: 4 warps cooperate on one 8-row panel across K/128 blocks.
// Within each warp (lane = s*8 + row_r), 4 groups of 8 lanes decode all 4 sub-blocks x 8 rows via dp4a.
// Grid: ((N + 7) / 8, 1), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pq2_gemv_coop1_m1(const signed char* __restrict__ qx, const float* __restrict__ qd,
                  const u8* __restrict__ W, float* __restrict__ Y, u32 N, u32 K) {
    __shared__ float sh[4][8];
    const u32 panel = blockIdx.x;
    const u32 full = N >> 3;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 s = lane >> 3, row_r = lane & 7u;
    const u32 n_kb = K >> 7;
    const u64 pbase = (u64)panel * n_kb * 8ull * 34ull;

    float acc = 0.0f;
    for (u32 kb = wid; kb < n_kb; kb += 4u) {
        const u32 sb = (kb << 2) + s;
        const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(qx + (u64)sb * 32u));
        const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(qx + (u64)sb * 32u + 16u));
        const float dx = __ldg(qd + sb);

        int xsum = dp4a_us(0x01010101u, x_lo.x, 0);
        xsum = dp4a_us(0x01010101u, x_lo.y, xsum);
        xsum = dp4a_us(0x01010101u, x_lo.z, xsum);
        xsum = dp4a_us(0x01010101u, x_lo.w, xsum);
        xsum = dp4a_us(0x01010101u, x_hi.x, xsum);
        xsum = dp4a_us(0x01010101u, x_hi.y, xsum);
        xsum = dp4a_us(0x01010101u, x_hi.z, xsum);
        xsum = dp4a_us(0x01010101u, x_hi.w, xsum);

        const u8* blk = W + pbase + (u64)kb * lanes * 34u;
        int idot = 0;
        float dw = 0.0f;
        if (lanes == 8u) {
            const u16 dh = *reinterpret_cast<const u16*>(blk + row_r * 2u);
            dw = h2f_q35(dh);
            const u32* q_u32 = reinterpret_cast<const u32*>(blk + 16u);
            const u32 w0 = q_u32[(s * 2u) * 8u + row_r];
            const u32 w1 = q_u32[(s * 2u + 1u) * 8u + row_r];
            idot = dp4a_us(w0 & 0x03030303u, x_lo.x, idot);
            idot = dp4a_us((w0 >> 2) & 0x03030303u, x_lo.y, idot);
            idot = dp4a_us((w0 >> 4) & 0x03030303u, x_lo.z, idot);
            idot = dp4a_us((w0 >> 6) & 0x03030303u, x_lo.w, idot);
            idot = dp4a_us(w1 & 0x03030303u, x_hi.x, idot);
            idot = dp4a_us((w1 >> 2) & 0x03030303u, x_hi.y, idot);
            idot = dp4a_us((w1 >> 4) & 0x03030303u, x_hi.z, idot);
            idot = dp4a_us((w1 >> 6) & 0x03030303u, x_hi.w, idot);
        } else if (row_r < lanes) {
            const u16 dh = (u16)blk[row_r * 2u] | ((u16)blk[row_r * 2u + 1u] << 8);
            dw = h2f_q35(dh);
            const u8* qs = blk + lanes * 2u + s * (lanes * 8u) + row_r * 8u;
            auto unpack4 = [](u8 b) -> u32 {
                return (u32)(b & 3u) | ((u32)(b & 12u) << 6) | ((u32)(b & 48u) << 12) | ((u32)(b & 192u) << 18);
            };
            idot = dp4a_us(unpack4(qs[0]), x_lo.x, idot);
            idot = dp4a_us(unpack4(qs[1]), x_lo.y, idot);
            idot = dp4a_us(unpack4(qs[2]), x_lo.z, idot);
            idot = dp4a_us(unpack4(qs[3]), x_lo.w, idot);
            idot = dp4a_us(unpack4(qs[4]), x_hi.x, idot);
            idot = dp4a_us(unpack4(qs[5]), x_hi.y, idot);
            idot = dp4a_us(unpack4(qs[6]), x_hi.z, idot);
            idot = dp4a_us(unpack4(qs[7]), x_hi.w, idot);
        }
        acc = fmaf((float)(idot - xsum) * dx, dw, acc);
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 8u);
    acc += __shfl_xor_sync(0xffffffffu, acc, 16u);
    if (lane < lanes) sh[wid][lane] = acc;
    __syncthreads();
    if (wid == 0u && lane < lanes) {
        Y[panel * 8u + lane] = (sh[0][lane] + sh[1][lane]) + (sh[2][lane] + sh[3][lane]);
    }
}

// PQ2_0 / PTQ1_0 multi-token GEMV (4 tokens per Y-block; general batch fallback).
// Grid: ((N + 7) / 8, (M + 3) / 4), block = 128.
extern "C" __global__ void __launch_bounds__(128)
pq2_gemv_coop1_mb(const signed char* __restrict__ qx, const float* __restrict__ qd,
                  const u8* __restrict__ W, float* __restrict__ Y, u32 M, u32 N, u32 K) {
    __shared__ float sh[4][4][8];
    const u32 panel = blockIdx.x;
    const u32 m0 = blockIdx.y * 4u;
    if (m0 >= M) return;
    const u32 mc = ((M - m0) < 4u) ? (M - m0) : 4u;
    const u32 full = N >> 3;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 s = lane >> 3, row_r = lane & 7u;
    const u32 n_kb = K >> 7, n_kb4 = K >> 5;
    const u64 pbase = (u64)panel * n_kb * 8ull * 34ull;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (u32 kb = wid; kb < n_kb; kb += 4u) {
        const u8* blk = W + pbase + (u64)kb * lanes * 34u;
        float dw = 0.0f;
        u32 ws[8];
        if (lanes == 8u) {
            dw = h2f_q35(*reinterpret_cast<const u16*>(blk + row_r * 2u));
            const u32* q_u32 = reinterpret_cast<const u32*>(blk + 16u);
            const u32 w0 = q_u32[(s * 2u) * 8u + row_r];
            const u32 w1 = q_u32[(s * 2u + 1u) * 8u + row_r];
            ws[0] = w0 & 0x03030303u;        ws[1] = (w0 >> 2) & 0x03030303u;
            ws[2] = (w0 >> 4) & 0x03030303u; ws[3] = (w0 >> 6) & 0x03030303u;
            ws[4] = w1 & 0x03030303u;        ws[5] = (w1 >> 2) & 0x03030303u;
            ws[6] = (w1 >> 4) & 0x03030303u; ws[7] = (w1 >> 6) & 0x03030303u;
        } else if (row_r < lanes) {
            const u16 dh = (u16)blk[row_r * 2u] | ((u16)blk[row_r * 2u + 1u] << 8);
            dw = h2f_q35(dh);
            const u8* qs = blk + lanes * 2u + s * (lanes * 8u) + row_r * 8u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u8 b = qs[j];
                ws[j] = (u32)(b & 3u) | ((u32)(b & 12u) << 6) | ((u32)(b & 48u) << 12) | ((u32)(b & 192u) << 18);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) ws[j] = 0u;
        }

        const u32 sb = (kb << 2) + s;
#pragma unroll
        for (u32 mi = 0; mi < 4u; ++mi) {
            if (mi >= mc) break;
            const u32 gm = m0 + mi;
            const u64 xoff = (u64)gm * K + (u64)sb * 32u;
            const uint4 x_lo = __ldg(reinterpret_cast<const uint4*>(qx + xoff));
            const uint4 x_hi = __ldg(reinterpret_cast<const uint4*>(qx + xoff + 16u));
            const float dx = __ldg(qd + (u64)gm * n_kb4 + sb);

            int xsum = dp4a_us(0x01010101u, x_lo.x, 0);
            xsum = dp4a_us(0x01010101u, x_lo.y, xsum);
            xsum = dp4a_us(0x01010101u, x_lo.z, xsum);
            xsum = dp4a_us(0x01010101u, x_lo.w, xsum);
            xsum = dp4a_us(0x01010101u, x_hi.x, xsum);
            xsum = dp4a_us(0x01010101u, x_hi.y, xsum);
            xsum = dp4a_us(0x01010101u, x_hi.z, xsum);
            xsum = dp4a_us(0x01010101u, x_hi.w, xsum);

            int idot = dp4a_us(ws[0], x_lo.x, 0);
            idot = dp4a_us(ws[1], x_lo.y, idot);
            idot = dp4a_us(ws[2], x_lo.z, idot);
            idot = dp4a_us(ws[3], x_lo.w, idot);
            idot = dp4a_us(ws[4], x_hi.x, idot);
            idot = dp4a_us(ws[5], x_hi.y, idot);
            idot = dp4a_us(ws[6], x_hi.z, idot);
            idot = dp4a_us(ws[7], x_hi.w, idot);
            acc[mi] = fmaf((float)(idot - xsum) * dx, dw, acc[mi]);
        }
    }

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        float v = acc[mi];
        v += __shfl_xor_sync(0xffffffffu, v, 8u);
        v += __shfl_xor_sync(0xffffffffu, v, 16u);
        if (lane < lanes) sh[wid][mi][lane] = v;
    }
    __syncthreads();
    if (wid == 0u && lane < lanes) {
        const u32 n = panel * 8u + lane;
#pragma unroll
        for (u32 mi = 0; mi < 4u; ++mi) {
            if (mi < mc) {
                Y[(u64)(m0 + mi) * N + n] = (sh[0][mi][lane] + sh[1][mi][lane]) +
                                            (sh[2][mi][lane] + sh[3][mi][lane]);
            }
        }
    }
}

// F32 weight GEMV/GEMM (supports P_ROWPANEL8 and row-major P_IDENTITY; 8 tokens/Y-block).
// Grid: ((N + 7) / 8, (M + 7) / 8), block = 128 (8 rows x 16 K-groups).
extern "C" __global__ void __launch_bounds__(128)
f32_p8_gemv(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
            u32 M, u32 N, u32 K, u32 panel8) {
    __shared__ float sh[8][16][8];
    const u32 panel = blockIdx.x;
    const u32 m0 = blockIdx.y * 8u;
    if (m0 >= M) return;
    const u32 mc = ((M - m0) < 8u) ? (M - m0) : 8u;
    const u32 full = N >> 3;
    const u32 lanes = (panel < full) ? 8u : (N & 7u);
    const u32 tid = threadIdx.x, r = tid & 7u, kg = tid >> 3;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (r < lanes) {
        const float* wp = panel8 ? (W + (u64)panel * K * 8ull) : (W + (u64)(panel * 8u + r) * K);
        for (u32 k = kg; k < K; k += 16u) {
            const float w = panel8 ? __ldg(wp + (u64)k * lanes + r) : __ldg(wp + k);
#pragma unroll
            for (u32 mi = 0; mi < 8u; ++mi) {
                if (mi < mc) acc[mi] = fmaf(w, __ldg(X + (u64)(m0 + mi) * K + k), acc[mi]);
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 8; ++mi) sh[mi][kg][r] = acc[mi];
    __syncthreads();

    if (tid < 64u) {
        const u32 mi = tid >> 3, rr = tid & 7u;
        if (mi < mc && rr < lanes) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += sh[mi][i][rr];
            Y[(u64)(m0 + mi) * N + panel * 8u + rr] = s;
        }
    }
}

// hidden[tok, i] += (w ? sigmoid(dot(xn[tok], w)) : 1.0f) * y[tok, i]. Grid: (1, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
moe_shexp_gate_add_f32(const float* __restrict__ xn, const float* __restrict__ w,
                       const float* __restrict__ y, float* __restrict__ hidden, u32 n) {
    __shared__ float sh[32];
    const u32 tok = blockIdx.y, tid = threadIdx.x;
    const float* xp = xn + (u64)tok * n;
    const float* yp = y + (u64)tok * n;
    float* hp = hidden + (u64)tok * n;
    float g = 1.0f;
    if (w) {
        float dot = 0.0f;
        if ((n & 3u) == 0u) {
            const u32 n4 = n >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(xp);
            const float4* w4 = reinterpret_cast<const float4*>(w);
            for (u32 j = tid; j < n4; j += blockDim.x) {
                const float4 a = x4[j], b = w4[j];
                dot = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, dot))));
            }
        } else {
            for (u32 i = tid; i < n; i += blockDim.x) dot = fmaf(xp[i], w[i], dot);
        }
        dot = block_sum_loop(dot, sh);
        g = 1.0f / (1.0f + expf(-dot));
    }
    if ((n & 3u) == 0u) {
        const u32 n4 = n >> 2;
        float4* h4 = reinterpret_cast<float4*>(hp);
        const float4* y4 = reinterpret_cast<const float4*>(yp);
        for (u32 j = tid; j < n4; j += blockDim.x) {
            const float4 hv = h4[j], yv = y4[j];
            h4[j] = make_float4(fmaf(g, yv.x, hv.x), fmaf(g, yv.y, hv.y),
                                fmaf(g, yv.z, hv.z), fmaf(g, yv.w, hv.w));
        }
    } else {
        for (u32 i = tid; i < n; i += blockDim.x) hp[i] = fmaf(g, yp[i], hp[i]);
    }
}

// dst[slot, c] = src[tok_idx[slot], c]. Grid: ((E + 255) / 256, R), block = 256.
extern "C" __global__ void __launch_bounds__(256)
moe_gather_f32(const float* __restrict__ src, const int* __restrict__ tok_idx, float* __restrict__ dst, u32 E) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= E) return;
    const int tok = tok_idx[blockIdx.y];
    dst[(u64)blockIdx.y * E + c] = src[(u64)tok * E + c];
}

// out[tok, c] = sum_{s=0..K-1, r=tok_slots[tok*K+s]>=0} wts[r] * moe_y[r, c]. Grid: ((E + 255) / 256, M), block = 256.
extern "C" __global__ void __launch_bounds__(256)
moe_accum_slots_f32(const float* __restrict__ moe_y, const float* __restrict__ wts,
                    const int* __restrict__ tok_slots, float* __restrict__ out, u32 E, u32 K) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    if (c >= E) return;
    const int* sl = tok_slots + (u64)tok * K;
    float acc = 0.0f;
    for (u32 s = 0u; s < K; ++s) {
        const int r = sl[s];
        if (r >= 0) acc = fmaf(wts[r], moe_y[(u64)r * E + c], acc);
    }
    out[(u64)tok * E + c] = acc;
}
