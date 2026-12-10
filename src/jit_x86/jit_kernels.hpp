#pragma once

#include "core/types.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace winfer {

// Pre-quantized Q8_0 activation batch with precomputed 128*sum(qs) correction per block.
struct Q8ActBatch {
    size_t n_tokens = 0;
    size_t k = 0;
    size_t n_kb = 0;
    const float* f32 = nullptr; // the f32 source rows (no Hadamard), for BF16 weights; valid until the source changes
    std::vector<int8_t>  qs;       // [n_tokens, k], 32-byte contiguous blocks
    std::vector<float>   dx;       // [n_tokens, n_kb]
    std::vector<int32_t> xsum128;  // [n_tokens, n_kb]
    mutable std::vector<int8_t> qs_pq2; // [n_tokens, k], lazily [8j+b]-permuted for PQ2_0 kernels
    mutable bool pq2_valid = false;
    // Lazily built token-interleaved copy for the row-lane PQ2_0 kernel: tokens grouped in tiles of
    // rl_nt; per tile [blk32][t][32] qs, [blk32][t] dx and [blk32][t] -(xsum128 >> 7).
    mutable std::vector<int8_t>  qs_rl;
    mutable std::vector<float>   dx_rl;
    mutable std::vector<int32_t> xs_rl;
    mutable size_t rl_nt = 0;
    mutable bool rl_valid = false;
    // Q8_K copy for K-quant weights (filled by prepare_q8k_activations): per 256-col block one float
    // scale, int8 values, and int sums per 16 columns.
    std::vector<int8_t>  kqs;
    std::vector<float>   kd;
    std::vector<int32_t> kbs16;
    size_t k_tokens = 0;
    // Token-interleaved Q8_K copy for the JIT K-quant tiles: tiles of kq_rl_nt tokens, per tile
    // [sb][t][256] qs, [sb][t] d, [sb][t][8] bsum32, [sb][t][16] -32*bsum16.
    mutable std::vector<int8_t>  kqs_rl;
    mutable std::vector<float>   kd_rl;
    mutable std::vector<int32_t> kb32_rl;
    mutable std::vector<int32_t> kn16_rl;
    mutable size_t kq_rl_nt = 0;
    mutable bool kq_rl_valid = false;
    // Token-interleaved Q8_0 subblocks for row-lane NVFP4 tiles: [kb64][s=0..3][t][16] qs, [t] dx, [t] (-12*sum_s) xs.
    mutable std::vector<int8_t>  nv_qs_rl;
    mutable std::vector<float>   nv_dx_rl;
    mutable std::vector<int32_t> nv_xs_rl;
    mutable size_t nv_rl_nt = 0;
    mutable bool nv_rl_valid = false;

    void resize(size_t tokens, size_t cols);
};

// Function pointer signatures for Xbyak-generated kernels (Windows x64 ABI):
// K1: 8 rows x 1 token over SoA+XOR80 P_ROWPANEL8 weights
using GemvPanel8Fn = void(*)(const uint8_t* w_panel, const int8_t* x_qs, const float* x_dx,
                             const int32_t* x_sum128, float* out8, size_t n_kb);
using GemvPanel8MultiFn = void(*)(const uint8_t* w_panel_start, const int8_t* x_qs,
                                  const float* x_dx, const int32_t* x_sum128,
                                  float* out, size_t n_kb, size_t n_panels);

// K2/K3: 4 rows (half-panel) x 3 tokens in strict kb=0..n_kb-1 order (bit-identical to K1).
// half_panel_base points to start of 8-row panel (lane_offset_bytes = 0 for rows 0..3, 128 for rows 4..7,
// scale_offset_bytes = 0 for rows 0..3, 8 for rows 4..7).
using GemmPanel4x3Fn = void(*)(const uint8_t* w_panel, const int8_t* const* x_qs3,
                               const float* const* x_dx3, const int32_t* const* x_sum3,
                               float* const* out4_3, size_t n_kb, size_t half_idx);

struct GemmBatchArgs {
    const uint8_t* w_panel;
    const int8_t*  x_qs;
    const float*   x_dx;
    const int32_t* x_sum128;
    float*         out;
    size_t         n_kb;
    size_t         half_idx;
    size_t         n_triplets;
    size_t         qs_tok_bytes;
    size_t         dx_tok_bytes;
    size_t         out_tok_bytes;
};
using GemmTile4x3Fn = void(*)(const GemmBatchArgs* args);

struct GemmU8BatchArgs {
    const uint8_t* w_panel;       // +0
    const uint8_t* w_u8;          // +8
    const int8_t*  x_qs;          // +16
    const float*   x_dx;          // +24
    const int32_t* x_sum128;      // +32
    float*         out;           // +40
    size_t         cnt_kb;        // +48
    size_t         half_idx;      // +56
    size_t         n_triplets;    // +64
    size_t         qs_tok_bytes;  // +72
    size_t         dx_tok_bytes;  // +80
    size_t         out_tok_bytes; // +88
    size_t         load_acc;      // +96
};
using UnpackPq2KBlkFn = void(*)(const uint8_t* w_panel, uint8_t* out_u8_half0, uint8_t* out_u8_half1, size_t cnt_kb);
using GemmU8Tile4x3Fn = void(*)(const GemmU8BatchArgs* args);

struct GemvPairArgs {
    const uint8_t* w_panel;   // +0
    const int8_t*  x0_qs;     // +8
    const float*   x0_dx;     // +16
    const int32_t* x0_sum128; // +24
    const int8_t*  x1_qs;     // +32
    const float*   x1_dx;     // +40
    const int32_t* x1_sum128; // +48
    float*         out0;      // +56
    float*         out1;      // +64
    size_t         n_kb;      // +72
};
using GemvPairPanel8Fn = void(*)(const GemvPairArgs* args);

// NVFP4 RowPanel8 (8 rows x 36 B per 64-col K-block, Q8_0 activations)
using Nvfp4GemvPanel8Fn = void(*)(const uint8_t* w_panel, const int8_t* x_qs, const float* x_dx,
                                  const float* ue4m3_lut, float* out8, size_t n_kb);
using Nvfp4GemvPanel8MultiFn = void(*)(const uint8_t* w_panel_start, const int8_t* x_qs, const float* x_dx,
                                       const float* ue4m3_lut, float* out, size_t n_kb, size_t n_panels);
struct Nvfp4TileArgs {
    const uint8_t* w_panel;        // +0  start of 8-row panel
    const int8_t*  x_qs;           // +8  token 0 x_qs
    const float*   x_dx;           // +16 token 0 x_dx
    const float*   ue4m3_lut;      // +24 256-entry UE4M3 half-scale LUT
    float*         out;            // +32 token 0 row output
    size_t         n_kb;           // +40 cols / 64
    size_t         half_idx;       // +48 0 or 1 (rows 0..3 or 4..7)
    size_t         n_triplets;     // +56 number of 3-token triplets
    size_t         qs_tok_stride;  // +64 bytes between tokens in x_qs
    size_t         dx_tok_stride;  // +72 bytes between tokens in x_dx
    size_t         out_tok_stride; // +80 bytes between tokens in out
};
using Nvfp4GemmTile4x3Fn = void(*)(const Nvfp4TileArgs* args);

// Direct row-lane NVFP4 tile over P_ROWPANEL8_NVRL (0-bounce register unpack) x NT interleaved tokens.
struct Nvfp4RlArgs {
    const uint8_t* w;          // +0  P_ROWPANEL8_NVRL panel ptr ([n_panels][n_kb][288])
    size_t         n_kb;       // +8  cols / 64
    const float*   lut;        // +16 nvfp4_ue4m3_half_lut() (256 floats)
    const int8_t*  xq;         // +24 [n_kb][4][4][NT][4] interleaved Q8 activations
    const float*   xd;         // +32 [n_kb][4][NT] activation scales
    const int32_t* xs;         // +40 [n_kb][4][NT] -12 * sum(xq[s]) corrections
    float*         out;        // +48 first panel row 0, token 0 output
    size_t         out_stride; // +56 bytes between tokens' outputs
    size_t         n_panels;   // +64 sequential 8-row panels (1 for NT>=2, panel range for NT==1)
};
using Nvfp4RlTileFn = void(*)(const Nvfp4RlArgs* args);

// Row-lane PQ2_0 tile over one bit-plane panel (P_ROWPANEL8_PQ2PL) x NT interleaved tokens.
struct Pq2RlArgs {
    const uint8_t* w;          // +0  panel base (K-block 0)
    size_t         n_kb;       // +8  128-col K-blocks
    const int8_t*  xq;         // +16 tile base in Q8ActBatch::qs_rl
    const float*   xd;         // +24 tile base in Q8ActBatch::dx_rl
    const int32_t* xs;         // +32 tile base in Q8ActBatch::xs_rl
    float*         out;        // +40 token 0 row-lanes (8 floats)
    size_t         out_stride; // +48 bytes between tokens' outputs
};
using Pq2RlTileFn = void(*)(const Pq2RlArgs* args);

// K-quant tile: one P_ROWPANEL8_KQ panel x NT interleaved Q8_K tokens, all superblocks.
struct KqArgs {
    const uint8_t* w;          // +0  panel base
    size_t         n_sb;       // +8  256-col superblocks
    const int8_t*  xq;         // +16 tile base in kqs_rl
    const float*   xd;         // +24 tile base in kd_rl
    const int32_t* xb32;       // +32 tile base in kb32_rl
    const int32_t* xn16;       // +40 tile base in kn16_rl
    float*         out;        // +48 token 0 row-lanes
    size_t         out_stride; // +56 bytes between tokens' outputs
};
using KqTileFn = void(*)(const KqArgs* args);

struct JitKernels {
    IsaTier tier = IsaTier::Scalar;
    GemvPanel8Fn gemv_panel8 = nullptr;
    GemvPanel8MultiFn gemv_panel8_multi = nullptr;
    GemmPanel4x3Fn gemm_panel4x3 = nullptr;
    GemmTile4x3Fn gemm_tile4x3 = nullptr;

    // Q4_0 and PQ2_0 JIT kernels (bit-identical to scalar reference, AVX-VNNI + AVX2 fallback)
    GemvPanel8Fn      gemv_q4_panel8 = nullptr;
    GemvPanel8MultiFn gemv_q4_panel8_multi = nullptr;
    GemmTile4x3Fn     gemm_q4_tile4x3 = nullptr;

    KqTileFn          kq_tile[3][7] = {};  // [Q4_K, Q5_K, Q6_K][NT], NT = 1..kq_nt_max
    uint32_t          kq_nt_max = 0;
    Pq2RlTileFn       pq2_rl_tile[7] = {}; // [NT], NT = 1..pq2_rl_nt_max
    uint32_t          pq2_rl_nt_max = 0;
    GemvPanel8Fn      gemv_pq2_panel8 = nullptr;
    GemvPanel8MultiFn gemv_pq2_panel8_multi = nullptr;
    GemmTile4x3Fn     gemm_pq2_tile4x3 = nullptr;
    UnpackPq2KBlkFn   unpack_pq2_kblk = nullptr;
    GemmU8Tile4x3Fn   gemm_u8_tile4x3 = nullptr;
    GemvPairPanel8Fn      gemv_pq2_panel8_pair = nullptr;
    Nvfp4GemvPanel8Fn      gemv_nvfp4_panel8 = nullptr;
    Nvfp4GemvPanel8MultiFn gemv_nvfp4_panel8_multi = nullptr;
    Nvfp4GemmTile4x3Fn     gemm_nvfp4_tile4x3 = nullptr;
    Nvfp4RlTileFn          nvfp4_rl_tile[7] = {};
    uint32_t               nvfp4_rl_nt_max = 0;

    Result<void> init(JitCodeArena& arena, const CpuFeatures& cpu, IsaTier max_tier = IsaTier::AVX10_2);
};

void ensure_nvfp4_rl_layout(ComputePool& pool, const Q8ActBatch& act, size_t nt);

// Quantizes [n_tokens, k] floats into Q8ActBatch (matching quantize_row_q8_0_ref bit-for-bit).
// F16 RowPanel8 weights with unquantized F32 activations (including partial row panels).
void matmul_f16_rowpanel8(ComputePool& pool, const uint16_t* weights, const float* x,
                         float* out, size_t n_tokens, size_t cols, size_t rows);

void prepare_q8_activations(const float* x, size_t n_tokens, size_t k, Q8ActBatch& out, ComputePool* pool = nullptr);

// Fused RMSNorm + Q8 activation quantization (skips intermediate float buffer read/write traffic).
void rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, const float* x, const float* w, Q8ActBatch& out,
                                  size_t n_tokens, size_t k, float eps);

// Fused residual add (dst += add_src) + RMSNorm + Q8 activation quantization (skips extra L1/L2 passes).
void add_rmsnorm_quantize_q8_f32_avx2(ComputePool& pool, float* dst, const float* add_src, const float* w,
                                      Q8ActBatch& out, size_t n_tokens, size_t k, float eps);

// Fused gate + up + SwiGLU directly into Q8ActBatch for n_tokens == 1 when (rows % 32 == 0).
void ffn_swiglu_q8_0_packed_to_q8(const JitKernels& jk, ComputePool& pool,
                                  const uint8_t* packed_gate, const uint8_t* packed_up,
                                  const Q8ActBatch& act_in, Q8ActBatch& act_out,
                                  size_t cols, size_t rows);

// Dispatches batch GEMV/GEMM over P_ROWPANEL8 weights across ComputePool P-cores.
// out has shape [n_tokens, rows].
void matmul_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                        const uint8_t* packed_w, const Q8ActBatch& act,
                        float* out, size_t cols, size_t rows);

// Dispatches multiple projections (e.g. Q, K, V) sharing one Q8ActBatch in a single parallel barrier.
struct Q8MatmulTarget {
    const uint8_t* packed_w = nullptr;
    float*         out = nullptr;
    size_t         rows = 0;
};
void matmul_q8_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                              const Q8MatmulTarget* targets, size_t n_targets,
                              const Q8ActBatch& act, size_t cols);

// Fused gate + up + SwiGLU for n=1 or batched prefill (panels read sequentially in parallel).
void ffn_swiglu_q8_0_packed(const JitKernels& jk, ComputePool& pool,
                            const uint8_t* packed_gate, const uint8_t* packed_up,
                            const Q8ActBatch& act, float* out, size_t cols, size_t rows,
                            float* scratch_gate_up);

// Q4_0 and PQ2_0 packed RowPanel8 GEMV/GEMM dispatch + multi-target + FFN SwiGLU.
void matmul_q4_0_packed(const JitKernels& jk, ComputePool& pool,
                        const uint8_t* packed_w, const Q8ActBatch& act,
                        float* out, size_t cols, size_t rows);
void matmul_q4_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                              const Q8MatmulTarget* targets, size_t n_targets,
                              const Q8ActBatch& act, size_t cols);
void ffn_swiglu_q4_0_packed(const JitKernels& jk, ComputePool& pool,
                            const uint8_t* packed_gate, const uint8_t* packed_up,
                            const Q8ActBatch& act, float* out, size_t cols, size_t rows);

void matmul_pq2_0_packed(const JitKernels& jk, ComputePool& pool,
                         const uint8_t* packed_w, const Q8ActBatch& act,
                         float* out, size_t cols, size_t rows);
void matmul_pq2_0_multi_packed(const JitKernels& jk, ComputePool& pool,
                               const Q8MatmulTarget* targets, size_t n_targets,
                               const Q8ActBatch& act, size_t cols);
void ffn_swiglu_pq2_0_packed(const JitKernels& jk, ComputePool& pool,
                             const uint8_t* packed_gate, const uint8_t* packed_up,
                             const Q8ActBatch& act, float* out, size_t cols, size_t rows);

// Fast AVX2+FMA Prism Hadamard transform (block_size power-of-two, typically 1024).
// Forward: out = FWHT((signs ? signs * : 1) * (perm_rep > 1 ? gdn_v_perm(in) : in))
void hadamard_forward_f32_avx2(const float* in, float* out, size_t n, size_t block_size,
                               const float* signs = nullptr, size_t perm_hd = 0,
                               size_t perm_nk = 0, size_t perm_rep = 0);

// Fused Hadamard forward transform + direct Q8 activation quantization across [n_tokens, n].
void hadamard_prepare_q8_avx2(ComputePool& pool, const float* in, Q8ActBatch& out,
                              size_t n_tokens, size_t n, size_t block_size,
                              const float* signs = nullptr, size_t perm_hd = 0,
                              size_t perm_nk = 0, size_t perm_rep = 0);

// Inverse: out = (signs ? signs * : 1) * FWHT(in)
void hadamard_inverse_f32_avx2(const float* in, float* out, size_t n, size_t block_size,
                               const float* signs = nullptr);

// Fast AVX2 elementwise / attention kernels (strict batch/thread-invariant decode!)
void vec_silu_f32_avx2(const float* in, float* out, size_t n);
void vec_mul_silu_f32_avx2(float* dst, const float* z, size_t n);
void vec_mul_sigmoid_f32_avx2(float* dst, const float* gate, size_t n);
void vec_tanh_f32_avx2(float* x, size_t n, float in_scale = 1.0f, float out_scale = 1.0f);
void vec_situ_f32_avx2(const float* gate, const float* up, float* out, size_t n, float beta, float lb);
void rmsnorm_f32_avx2(const float* x, const float* w, float* y, size_t n, float eps);
void rmsnorm_batch_f32(ComputePool& pool, const float* x, const float* w, float* y,
                       size_t n_tokens, size_t n, float eps);
void rope_neox_f32_avx2(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim,
                        uint32_t pos, float freq_base);

// Fixed 256-token chunk GQA attention decode (bit-identical regardless of thread count).
// When q8_out != nullptr and (head_dim % 32 == 0), quantizes output directly into q8_out inside workers.
void attn_decode_chunked_avx2(ComputePool& pool, const float* q,
                              const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                              float* out, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                              size_t max_seq, size_t seq_len, float scale,
                              Q8ActBatch* q8_out = nullptr);

// Causal tiled GQA prefill attention (writes into K/V caches or reads from [n_kv, max_seq, head_dim]).
void attn_prefill_avx2(ComputePool& pool, const float* q_all,
                       const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                       float* out_all, size_t n_tokens, size_t pos0,
                       size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                       size_t max_seq, float scale);

} // namespace winfer
