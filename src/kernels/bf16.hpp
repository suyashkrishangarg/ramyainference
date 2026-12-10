#pragma once
// BF16 weights x f32 activations (full-precision BF16 models, e.g. Nanbeige4.3-3B-BF16.gguf).
//
// y[m * rows + r] = sum_k W(r, k) * x[m * K + k]
// W: BF16 in the packer's RowPanel8 layout (8 rows interleaved per k, see bf16.cpp); x: f32 [M][K]; y: f32 [M][rows].
// Activations stay f32 (llama.cpp rounds them to BF16 first), so the result is at least as exact.

#include "core/thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace winfer {

void matmul_bf16_f32(ComputePool& pool, const uint16_t* W, const float* x, size_t M, size_t K, size_t rows, float* y);

// Reference (scalar, single thread) for tests.
void matmul_bf16_f32_ref(const uint16_t* W, const float* x, size_t M, size_t K, size_t rows, float* y);

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace winfer
