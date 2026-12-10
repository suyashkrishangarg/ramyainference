#include "kernels/bf16.hpp"

#include <immintrin.h>

#include <algorithm>

namespace winfer {

// Layout (what the packer writes for 2-D BF16 weights, P_ROWPANEL8): rows are grouped in panels of 8;
// panel p holds element (k, lane) at p*8*K + k*8 + lane. A tail panel of t = rows % 8 rows holds
// element (k, lane) at full*8*K + k*t + lane.

namespace {

inline __m256 cvt8(const uint16_t* p) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

// Up to 4 tokens through one 8-row panel (decode / tiny batches): memory bound, one pass over the panel.
template <int NT>
inline void panel_small(const uint16_t* wp, const float* x, size_t K, float* y, size_t rows, size_t row0) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    const float* x0 = x;
    const float* x1 = x + (NT > 1 ? K : 0);
    const float* x2 = x + (NT > 2 ? 2 * K : 0);
    const float* x3 = x + (NT > 3 ? 3 * K : 0);
    size_t k = 0;
    for (; k + 2 <= K; k += 2) {
        const __m256 w0 = cvt8(wp + k * 8), w1 = cvt8(wp + k * 8 + 8);
        a0 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x0 + k), a0);
        b0 = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(x0 + k + 1), b0);
        if constexpr (NT > 1) { a1 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x1 + k), a1); b1 = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(x1 + k + 1), b1); }
        if constexpr (NT > 2) { a2 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x2 + k), a2); b2 = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(x2 + k + 1), b2); }
        if constexpr (NT > 3) { a3 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x3 + k), a3); b3 = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(x3 + k + 1), b3); }
    }
    for (; k < K; ++k) {
        const __m256 w0 = cvt8(wp + k * 8);
        a0 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x0 + k), a0);
        if constexpr (NT > 1) a1 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x1 + k), a1);
        if constexpr (NT > 2) a2 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x2 + k), a2);
        if constexpr (NT > 3) a3 = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(x3 + k), a3);
    }
    _mm256_storeu_ps(y + row0, _mm256_add_ps(a0, b0));
    if constexpr (NT > 1) _mm256_storeu_ps(y + rows + row0, _mm256_add_ps(a1, b1));
    if constexpr (NT > 2) _mm256_storeu_ps(y + 2 * rows + row0, _mm256_add_ps(a2, b2));
    if constexpr (NT > 3) _mm256_storeu_ps(y + 3 * rows + row0, _mm256_add_ps(a3, b3));
}

// Two 8-row panels x 6 tokens over k in [k0, k1): 12 accumulators, each an 8-row output column.
// acc: 6 tokens x 16 floats (token-major), loaded and stored so K can be blocked.
inline void tile16x6(const uint16_t* wpA, const uint16_t* wpB, const float* x, size_t K, size_t k0, size_t k1, float* acc) {
    __m256 a0 = _mm256_load_ps(acc + 0),  b0 = _mm256_load_ps(acc + 8);
    __m256 a1 = _mm256_load_ps(acc + 16), b1 = _mm256_load_ps(acc + 24);
    __m256 a2 = _mm256_load_ps(acc + 32), b2 = _mm256_load_ps(acc + 40);
    __m256 a3 = _mm256_load_ps(acc + 48), b3 = _mm256_load_ps(acc + 56);
    __m256 a4 = _mm256_load_ps(acc + 64), b4 = _mm256_load_ps(acc + 72);
    __m256 a5 = _mm256_load_ps(acc + 80), b5 = _mm256_load_ps(acc + 88);
    const float* x0 = x;
    for (size_t k = k0; k < k1; ++k) {
        const __m256 wa = cvt8(wpA + k * 8), wb = cvt8(wpB + k * 8);
        __m256 v = _mm256_broadcast_ss(x0 + k);
        a0 = _mm256_fmadd_ps(wa, v, a0); b0 = _mm256_fmadd_ps(wb, v, b0);
        v = _mm256_broadcast_ss(x0 + K + k);
        a1 = _mm256_fmadd_ps(wa, v, a1); b1 = _mm256_fmadd_ps(wb, v, b1);
        v = _mm256_broadcast_ss(x0 + 2 * K + k);
        a2 = _mm256_fmadd_ps(wa, v, a2); b2 = _mm256_fmadd_ps(wb, v, b2);
        v = _mm256_broadcast_ss(x0 + 3 * K + k);
        a3 = _mm256_fmadd_ps(wa, v, a3); b3 = _mm256_fmadd_ps(wb, v, b3);
        v = _mm256_broadcast_ss(x0 + 4 * K + k);
        a4 = _mm256_fmadd_ps(wa, v, a4); b4 = _mm256_fmadd_ps(wb, v, b4);
        v = _mm256_broadcast_ss(x0 + 5 * K + k);
        a5 = _mm256_fmadd_ps(wa, v, a5); b5 = _mm256_fmadd_ps(wb, v, b5);
    }
    _mm256_store_ps(acc + 0, a0);  _mm256_store_ps(acc + 8, b0);
    _mm256_store_ps(acc + 16, a1); _mm256_store_ps(acc + 24, b1);
    _mm256_store_ps(acc + 32, a2); _mm256_store_ps(acc + 40, b2);
    _mm256_store_ps(acc + 48, a3); _mm256_store_ps(acc + 56, b3);
    _mm256_store_ps(acc + 64, a4); _mm256_store_ps(acc + 72, b4);
    _mm256_store_ps(acc + 80, a5); _mm256_store_ps(acc + 88, b5);
}

// One 8-row panel x 1 token over [k0, k1) (leftover tokens of a tile).
inline void tile8x1(const uint16_t* wp, const float* x, size_t k0, size_t k1, float* acc8) {
    __m256 a = _mm256_load_ps(acc8), b = _mm256_setzero_ps();
    size_t k = k0;
    for (; k + 2 <= k1; k += 2) {
        a = _mm256_fmadd_ps(cvt8(wp + k * 8), _mm256_broadcast_ss(x + k), a);
        b = _mm256_fmadd_ps(cvt8(wp + k * 8 + 8), _mm256_broadcast_ss(x + k + 1), b);
    }
    for (; k < k1; ++k) a = _mm256_fmadd_ps(cvt8(wp + k * 8), _mm256_broadcast_ss(x + k), a);
    _mm256_store_ps(acc8, _mm256_add_ps(a, b));
}

void tail_rows_scalar(const uint16_t* W, const float* x, size_t M, size_t K, size_t rows, float* y) {
    const size_t full = rows / 8, t = rows % 8;
    if (t == 0) return;
    const uint16_t* tp = W + full * 8 * K;
    for (size_t m = 0; m < M; ++m)
        for (size_t lane = 0; lane < t; ++lane) {
            float s = 0.0f;
            for (size_t k = 0; k < K; ++k) s += bf16_to_f32(tp[k * t + lane]) * x[m * K + k];
            y[m * rows + full * 8 + lane] = s;
        }
}

constexpr size_t TT = 144; // tokens per task tile (multiple of 6): weights are re-read from RAM once per tile
constexpr size_t KC = 512; // K chunk kept hot while the token sub-tiles sweep it

} // namespace

void matmul_bf16_f32_ref(const uint16_t* W, const float* x, size_t M, size_t K, size_t rows, float* y) {
    const size_t full = rows / 8, t = rows % 8;
    for (size_t m = 0; m < M; ++m)
        for (size_t r = 0; r < rows; ++r) {
            const size_t p = r / 8, lane = r % 8;
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) {
                const uint16_t w = (p < full) ? W[p * 8 * K + k * 8 + lane] : W[full * 8 * K + k * t + lane];
                s += double(bf16_to_f32(w)) * x[m * K + k];
            }
            y[m * rows + r] = static_cast<float>(s);
        }
}

void matmul_bf16_f32(ComputePool& pool, const uint16_t* W, const float* x, size_t M, size_t K, size_t rows, float* y) {
    if (M == 0 || rows == 0) return;
    const size_t full = rows / 8;
    if (M <= 4) {
        pool.parallel_for_dynamic(full, 8, [&](uint64_t p0, uint64_t p1, uint32_t) {
            for (size_t p = p0; p < p1; ++p) {
                const uint16_t* wp = W + p * 8 * K;
                switch (M) {
                    case 1: panel_small<1>(wp, x, K, y, rows, p * 8); break;
                    case 2: panel_small<2>(wp, x, K, y, rows, p * 8); break;
                    case 3: panel_small<3>(wp, x, K, y, rows, p * 8); break;
                    default: panel_small<4>(wp, x, K, y, rows, p * 8); break;
                }
            }
        }, M == 1 ? pool.decode_ecores() : true);
        tail_rows_scalar(W, x, M, K, rows, y);
        return;
    }
    const size_t n_pp = (full + 1) / 2;          // panel pairs (last may be a single panel)
    const size_t n_tt = (M + TT - 1) / TT;
    pool.parallel_for_dynamic(n_pp * n_tt, 1, [&](uint64_t t0, uint64_t t1, uint32_t) {
        alignas(32) float acc[TT * 16];
        for (uint64_t task = t0; task < t1; ++task) {
            const size_t pp = task / n_tt, tt = task % n_tt;
            const size_t pA = pp * 2;
            const bool two = (pA + 1 < full);
            const uint16_t* wpA = W + pA * 8 * K;
            const uint16_t* wpB = two ? wpA + 8 * K : wpA;  // single panel: compute A twice, keep one
            const size_t m0 = tt * TT, nm = std::min(TT, M - m0);
            std::fill(acc, acc + TT * 16, 0.0f);
            for (size_t k0 = 0; k0 < K; k0 += KC) {
                const size_t k1 = std::min(K, k0 + KC);
                size_t t = 0;
                for (; t + 6 <= nm; t += 6) tile16x6(wpA, wpB, x + (m0 + t) * K, K, k0, k1, acc + t * 16);
                for (; t < nm; ++t) {
                    tile8x1(wpA, x + (m0 + t) * K, k0, k1, acc + t * 16);
                    if (two) tile8x1(wpB, x + (m0 + t) * K, k0, k1, acc + t * 16 + 8);
                }
            }
            const size_t nr = two ? 16 : 8;
            for (size_t t = 0; t < nm; ++t) std::copy(acc + t * 16, acc + t * 16 + nr, y + (m0 + t) * rows + pA * 8);
        }
    }, true);
    tail_rows_scalar(W, x, M, K, rows, y);
}

} // namespace winfer
