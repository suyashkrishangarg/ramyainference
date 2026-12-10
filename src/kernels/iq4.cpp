#include "kernels/iq4.hpp"

#include "core/types.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace winfer {

const int8_t kIq4Values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

namespace {

constexpr size_t QK = 256;
constexpr size_t kXsBytes = 136; // d fp16 | scales_h u16 | scales_l[4] | qs[128]

inline int iq4xs_scale(const uint8_t* blk, int ib) {
    uint16_t sh;
    std::memcpy(&sh, blk + 2, 2);
    const uint8_t* sl = blk + 4;
    return (((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4)) - 32;
}

inline float blk_d(const uint8_t* blk) {
    uint16_t h;
    std::memcpy(&h, blk, 2);
    return fp16_to_fp32(h);
}

// One superblock: 256 int8 values (in column order) and 8 signed scales.
inline void decode_xs(const uint8_t* blk, int8_t* v, int32_t* ls) {
    const uint8_t* qs = blk + 8;
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4Values));
    const __m128i m4 = _mm_set1_epi8(0x0F);
    for (int ib = 0; ib < 8; ++ib) {
        const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16 * ib));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v + 32 * ib), _mm_shuffle_epi8(lut, _mm_and_si128(q, m4)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(v + 32 * ib + 16),
                         _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4)));
        ls[ib] = iq4xs_scale(blk, ib);
    }
}

// Signed int8 x int8 dot of 32 values -> int32 lanes (|w| <= 127, |a| <= 127: pair sums fit int16).
inline __m256i dot32(__m256i w, __m256i a) {
    const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(a, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

inline int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// sum_j ls_j * dot(v_j, a_j) over the 8 sub-blocks of one superblock.
inline int32_t sb_dot(const int8_t* v, const int32_t* ls, const int8_t* a) {
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ++ib) {
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + 32 * ib));
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 32 * ib));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(dot32(w, x), _mm256_set1_epi32(ls[ib])));
    }
    return hsum_i32(acc);
}

} // namespace

void dequantize_row_iq4_xs(const uint8_t* raw_row, float* y, size_t k) {
    for (size_t s = 0; s < k / QK; ++s) {
        const uint8_t* blk = raw_row + s * kXsBytes;
        const float d = blk_d(blk);
        const uint8_t* qs = blk + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(iq4xs_scale(blk, ib));
            for (int j = 0; j < 16; ++j) {
                y[s * QK + 32 * ib + j]      = dl * kIq4Values[qs[16 * ib + j] & 0xF];
                y[s * QK + 32 * ib + j + 16] = dl * kIq4Values[qs[16 * ib + j] >> 4];
            }
        }
    }
}

void dequantize_row_iq4_nl(const uint8_t* raw_row, float* y, size_t k) {
    for (size_t b = 0; b < k / 32; ++b) {
        const uint8_t* blk = raw_row + b * 18;
        const float d = blk_d(blk);
        for (int j = 0; j < 16; ++j) {
            y[32 * b + j]      = d * kIq4Values[blk[2 + j] & 0xF];
            y[32 * b + j + 16] = d * kIq4Values[blk[2 + j] >> 4];
        }
    }
}

void matmul_iq4_xs_ref(const uint8_t* raw_w, const Q8ActBatch& act, float* out, size_t cols, size_t rows) {
    const size_t n_sb = cols / QK;
    for (size_t t = 0; t < act.k_tokens; ++t)
        for (size_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (size_t s = 0; s < n_sb; ++s) {
                const uint8_t* blk = raw_w + (r * n_sb + s) * kXsBytes;
                const uint8_t* qs = blk + 8;
                const int8_t* a = act.kqs.data() + t * cols + s * QK;
                int32_t isum = 0;
                for (int ib = 0; ib < 8; ++ib) {
                    int32_t d32 = 0;
                    for (int j = 0; j < 16; ++j) {
                        d32 += kIq4Values[qs[16 * ib + j] & 0xF] * a[32 * ib + j];
                        d32 += kIq4Values[qs[16 * ib + j] >> 4] * a[32 * ib + j + 16];
                    }
                    isum += iq4xs_scale(blk, ib) * d32;
                }
                sum = std::fmaf(blk_d(blk) * act.kd[t * n_sb + s], static_cast<float>(isum), sum);
            }
            out[t * rows + r] = sum;
        }
}

void iq4_xs_panel8_tile(const uint8_t* pw, size_t n_sb, const int8_t* qs, const float* kd, size_t n,
                        float* out, size_t out_stride) {
    alignas(32) int8_t v[8][QK];
    int32_t ls[8][8];
    float dw[8];
    for (size_t t0 = 0; t0 < n; t0 += 16) {
        const size_t nt = (std::min)(size_t(16), n - t0);
        float acc[16][8];
        for (size_t t = 0; t < nt; ++t) for (size_t l = 0; l < 8; ++l) acc[t][l] = 0.0f;
        for (size_t s = 0; s < n_sb; ++s) {
            const uint8_t* sbw = pw + s * 8 * kXsBytes;
            for (size_t l = 0; l < 8; ++l) {
                decode_xs(sbw + l * kXsBytes, v[l], ls[l]);
                dw[l] = blk_d(sbw + l * kXsBytes);
            }
            for (size_t t = 0; t < nt; ++t) {
                const size_t rec = s * n + t0 + t;
                const int8_t* a = qs + rec * QK;
                const float dx = kd[rec];
                for (size_t l = 0; l < 8; ++l)
                    acc[t][l] = std::fmaf(dw[l] * dx, static_cast<float>(sb_dot(v[l], ls[l], a)), acc[t][l]);
            }
        }
        for (size_t t = 0; t < nt; ++t)
            for (size_t l = 0; l < 8; ++l) out[(t0 + t) * out_stride + l] = acc[t][l];
    }
}

void matmul_iq4_xs_rowpanel8(ComputePool& pool, const uint8_t* packed_w, const Q8ActBatch& act, float* out,
                             size_t cols, size_t rows) {
    const size_t n_sb = cols / QK;
    const size_t M = act.k_tokens;
    const size_t full = rows / 8, tail = rows % 8;
    const size_t n_panels = full + (tail ? 1 : 0);
    auto run = [&](uint64_t p0, uint64_t p1, uint32_t) {
        alignas(32) int8_t v[8][QK];
        int32_t ls[8][8];
        float dw[8];
        for (size_t p = p0; p < p1; ++p) {
            const size_t lanes = (p < full) ? 8 : tail;
            const uint8_t* pw = packed_w + p * n_sb * 8 * kXsBytes; // tail panel starts right after the full ones
            // Few tokens: accumulate per (lane, token) across superblocks in registers-friendly order.
            for (size_t t0 = 0; t0 < M; t0 += 64) {
                const size_t nt = (std::min)(size_t(64), M - t0);
                float acc[64][8];
                for (size_t t = 0; t < nt; ++t) for (size_t l = 0; l < 8; ++l) acc[t][l] = 0.0f;
                for (size_t s = 0; s < n_sb; ++s) {
                    const uint8_t* sbw = pw + s * lanes * kXsBytes;
                    for (size_t l = 0; l < lanes; ++l) {
                        decode_xs(sbw + l * kXsBytes, v[l], ls[l]);
                        dw[l] = blk_d(sbw + l * kXsBytes);
                    }
                    for (size_t t = 0; t < nt; ++t) {
                        const size_t tt = t0 + t;
                        const int8_t* a = act.kqs.data() + tt * cols + s * QK;
                        const float dx = act.kd[tt * n_sb + s];
                        for (size_t l = 0; l < lanes; ++l)
                            acc[t][l] = std::fmaf(dw[l] * dx, static_cast<float>(sb_dot(v[l], ls[l], a)), acc[t][l]);
                    }
                }
                for (size_t t = 0; t < nt; ++t)
                    for (size_t l = 0; l < lanes; ++l) out[(t0 + t) * rows + p * 8 + l] = acc[t][l];
            }
        }
    };
    pool.parallel_for_dynamic(n_panels, 1, run, M == 1 ? pool.decode_ecores() : true);
}

} // namespace winfer
