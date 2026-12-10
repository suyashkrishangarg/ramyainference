#pragma once

#include "core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace winfer {

// Scalar golden reference kernels (ARCHITECTURE.md §8)

// Format-reference Q8_0 activation quantization: [-127, 127], 32 elements per block.
void quantize_row_q8_0_ref(const float* x, BlockQ8_0* y, size_t k);
void dequantize_row_q8_0_ref(const BlockQ8_0* x, float* y, size_t k);
void dequantize_row_q8_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                    size_t n_kb, float* out);

// Scalar golden dot product matching Q8_0 packed SoA+XOR80 layout in strict kb = 0..n_kb-1 order.
void gemv_q8_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                             float* out, size_t cols, size_t rows);

// Q4_0 and PQ2_0 (Slice 3A) reference dequant + packed RowPanel8 GEMV golden kernels.
void dequantize_row_q4_0_ref(const BlockQ4_0* x, float* y, size_t k);
void dequantize_row_q4_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                    size_t n_kb, float* out);
void gemv_q4_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                             float* out, size_t cols, size_t rows);

// 2-bit code u (weight = (u - 1) * d) of column c (0..127) of `lane` in a packed PQ2_0 panel K-block's code area.
uint32_t pq2_panel_code(const uint8_t* q_base, size_t lanes, size_t lane, size_t c);
void dequantize_row_ptq1_0_ref(const BlockPTQ1_0* x, float* y, size_t k);
void dequantize_row_pq2_0_ref(const BlockPQ2_0* x, float* y, size_t k);
void dequantize_row_pq2_0_panel_lane(const uint8_t* panel_ptr, size_t lanes_in_panel, size_t lane,
                                     size_t n_kb, float* out);
void gemv_pq2_0_rowpanel8_ref(const uint8_t* packed_w, const BlockQ8_0* x_q8,
                              float* out, size_t cols, size_t rows);

// Prism Hadamard + Gated DeltaNet V-head permutation golden references.
void gdn_v_perm_ref(const float* in, float* out, size_t hd, size_t nk, size_t rep);
void fwht_block_ref(const float* in, float* out, size_t n, size_t block_size);
void hadamard_forward_ref(const float* in, float* out, size_t n, size_t block_size,
                          const float* signs = nullptr, size_t perm_hd = 0,
                          size_t perm_nk = 0, size_t perm_rep = 0);
void hadamard_inverse_ref(const float* in, float* out, size_t n, size_t block_size,
                          const float* signs = nullptr);

void rmsnorm_f32_ref(const float* x, const float* w, float* y, size_t n, float eps, bool zero_centered = false);
void rope_neox_f32_ref(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim, uint32_t pos, float freq_base);
// Llama-style ("normal") RoPE: rotates adjacent pairs (2i, 2i + 1) instead of NeoX's (i, i + rotary_dim / 2).
void rope_norm_f32_ref(float* qk, size_t n_heads, size_t head_dim, size_t rotary_dim, uint32_t pos, float freq_base);
void swiglu_f32_ref(const float* gate, const float* up, float* out, size_t n);

// Fixed 256-token chunk GQA attention decode (BF16 KV cache, layer-kv-head-major: [n_kv, max_seq, head_dim])
void attn_decode_chunked_ref(const float* q, const uint16_t* k_cache_bf16, const uint16_t* v_cache_bf16,
                             float* out, size_t n_q_heads, size_t n_kv_heads, size_t head_dim,
                             size_t max_seq, size_t seq_len, float scale);

void softmax_f32_ref(float* x, size_t n);
uint32_t sample_argmax_f32(const float* logits, size_t vocab);

// Position-keyed Philox-4x32-10 PRNG -> uniform float in [0, 1) (ARCHITECTURE §12.4)
float philox4x32_uniform(uint64_t seed, uint64_t pos);

} // namespace winfer
