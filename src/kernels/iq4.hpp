#pragma once
// IQ4_XS / IQ4_NL (llama.cpp "importance" 4-bit formats): 4-bit indices into a fixed non-linear table of 16 int8
// values, with a 6-bit scale per 32 values (IQ4_XS, 256-value superblocks) or an fp16 scale per 32 (IQ4_NL).
//
// Matmul: weights stay in the packer's generic RowPanel8 layout (8 rows' blocks interleaved per superblock:
// panel p, superblock s, lane l at ((p * n_sb + s) * 8 + l) * 136 bytes). Activations are Q8_K (as for the
// K-quants), so per 32 values the dot product is exact in integers: sum_sb d_w * d_x * sum_j (ls_j - 32) * isum_j.

#include "core/thread_pool.hpp"
#include "jit_x86/jit_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace winfer {

// The IQ4 value table (llama.cpp kvalues_iq4nl).
extern const int8_t kIq4Values[16];

void dequantize_row_iq4_xs(const uint8_t* raw_row, float* y, size_t k);
void dequantize_row_iq4_nl(const uint8_t* raw_row, float* y, size_t k);

// out[t * rows + r] for every Q8_K token of act (act.k_tokens). cols must be a multiple of 256.
void matmul_iq4_xs_rowpanel8(ComputePool& pool, const uint8_t* packed_w, const Q8ActBatch& act, float* out,
                             size_t cols, size_t rows);
// One 8-row panel (full lanes) against n tokens of a Q8_K tile in the interleaved "rl" layout
// (record (sb, t) at qs + (sb * n + t) * 256, scale kd[sb * n + t]); out[t * out_stride + lane].
// Same arithmetic order as matmul_iq4_xs_rowpanel8, so results are bit-identical. Used by matmul_kq_multi.
void iq4_xs_panel8_tile(const uint8_t* pw, size_t n_sb, const int8_t* qs, const float* kd, size_t n,
                        float* out, size_t out_stride);
// Scalar reference over raw row-major IQ4_XS rows (same integer numerics).
void matmul_iq4_xs_ref(const uint8_t* raw_w, const Q8ActBatch& act, float* out, size_t cols, size_t rows);

} // namespace winfer
