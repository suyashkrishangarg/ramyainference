#include "jit_x86/kv_quant.hpp"

#include "core/thread_pool.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace winfer {

namespace {

constexpr size_t kQ8Block = 4 + 32; // float scale + 32 x int8
constexpr size_t kQ4Block = 4 + 16; // float scale + 32 x 4 bit
constexpr size_t kChunk = 128;      // cached rows dequantized at a time

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Cephes-style exp (~1 ulp); x below -88 gives 0.
inline __m256 vexp8(__m256 x) {
    const __m256 zero_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-88.0f), _CMP_LT_OQ);
    const __m256 cx = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3365447504044f)), _mm256_set1_ps(88.3762626647949f));
    const __m256 fx = _mm256_round_ps(_mm256_fmadd_ps(cx, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)),
                                      _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m256 z = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), cx);
    z = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), z);
    const __m256 z2 = _mm256_mul_ps(z, z);
    __m256 y = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), z, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z2, z), _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_andnot_ps(zero_mask, _mm256_mul_ps(y, _mm256_castsi256_ps(e)));
}

// One row of head_dim values -> floats.
inline void dequant_row(KvCacheType t, const uint8_t* src, float* out, size_t D) {
    if (t == KvCacheType::Q8_0) {
        for (size_t b = 0; b < D / 32; ++b, src += kQ8Block, out += 32) {
            float d;
            std::memcpy(&d, src, 4);
            const __m256 vd = _mm256_set1_ps(d);
            const uint8_t* q = src + 4;
            for (int i = 0; i < 4; ++i) {
                const __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8 * i));
                _mm256_storeu_ps(out + 8 * i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8)), vd));
            }
        }
    } else {
        const __m128i lo_mask = _mm_set1_epi8(0x0F), eight = _mm_set1_epi8(8);
        for (size_t b = 0; b < D / 32; ++b, src += kQ4Block, out += 32) {
            float d;
            std::memcpy(&d, src, 4);
            const __m256 vd = _mm256_set1_ps(d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4));
            const __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, lo_mask), eight);                   // values 0..15
            const __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), lo_mask), eight); // values 16..31
            const __m128i parts[4] = {lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)};
            for (int i = 0; i < 4; ++i)
                _mm256_storeu_ps(out + 8 * i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(parts[i])), vd));
        }
    }
}

inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

} // namespace

bool parse_kv_cache_type(const std::string& s, KvCacheType& out) {
    if (s == "bf16" || s == "f16" || s == "default") { out = KvCacheType::BF16; return true; }
    if (s == "q8_0" || s == "q8") { out = KvCacheType::Q8_0; return true; }
    if (s == "q4_0" || s == "q4") { out = KvCacheType::Q4_0; return true; }
    return false;
}

const char* kv_cache_type_name(KvCacheType t) {
    switch (t) {
        case KvCacheType::Q8_0: return "q8_0";
        case KvCacheType::Q4_0: return "q4_0";
        default: return "bf16";
    }
}

size_t kv_row_bytes(KvCacheType t, size_t D) {
    switch (t) {
        case KvCacheType::Q8_0: return D / 32 * kQ8Block;
        case KvCacheType::Q4_0: return D / 32 * kQ4Block;
        default: return D * 2;
    }
}

void kv_store_row(KvCacheType t, const float* x, uint8_t* dst, size_t D) {
    if (t == KvCacheType::Q8_0) {
        for (size_t b = 0; b < D / 32; ++b, x += 32, dst += kQ8Block) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = (std::max)(amax, std::fabs(x[i]));
            const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
            std::memcpy(dst, &d, 4);
            for (int i = 0; i < 32; ++i)
                dst[4 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::nearbyint(x[i] * id), -127.0f, 127.0f)));
        }
    } else if (t == KvCacheType::Q4_0) {
        for (size_t b = 0; b < D / 32; ++b, x += 32, dst += kQ4Block) {
            float amax = 0.0f, mx = 0.0f; // the value with the largest magnitude, sign kept (as GGML's Q4_0)
            for (int i = 0; i < 32; ++i)
                if (std::fabs(x[i]) > amax) { amax = std::fabs(x[i]); mx = x[i]; }
            const float d = mx / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            std::memcpy(dst, &d, 4);
            for (int i = 0; i < 16; ++i) {
                const int a = (std::min)(15, static_cast<int>(x[i] * id + 8.5f));
                const int c = (std::min)(15, static_cast<int>(x[i + 16] * id + 8.5f));
                dst[4 + i] = static_cast<uint8_t>((std::max)(0, a) | ((std::max)(0, c) << 4));
            }
        }
    } else {
        uint16_t* o = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < D; ++i) o[i] = to_bf16(x[i]);
    }
}

void kv_load_row(KvCacheType t, const uint8_t* src, float* out, size_t D) {
    if (t == KvCacheType::BF16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < D; ++i) { const uint32_t u = uint32_t(h[i]) << 16; std::memcpy(&out[i], &u, 4); }
        return;
    }
    dequant_row(t, src, out, D);
}

void kv_dequant_bf16(ComputePool& pool, KvCacheType t, const uint8_t* cache, size_t Hkv, size_t D, size_t max_seq,
                     size_t n, uint16_t* out) {
    const size_t rb = kv_row_bytes(t, D);
    pool.parallel_for_dynamic(Hkv * n, 64, [&](uint64_t b, uint64_t e, uint32_t) {
        thread_local std::vector<float> row;
        if (row.size() < D) row.resize(D);
        for (uint64_t r = b; r < e; ++r) {
            const size_t h = static_cast<size_t>(r / n), p = static_cast<size_t>(r % n);
            dequant_row(t, cache + (h * max_seq + p) * rb, row.data(), D);
            uint16_t* o = out + (h * n + p) * D;
            // Round to nearest even; the values come from int8 x scale, so no NaN handling is needed.
            const __m256i bias = _mm256_set1_epi32(0x7fff), one = _mm256_set1_epi32(1);
            for (size_t i = 0; i < D; i += 8) {
                const __m256i x = _mm256_castps_si256(_mm256_loadu_ps(&row[i]));
                const __m256i r = _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(x, bias),
                                                                     _mm256_and_si256(_mm256_srli_epi32(x, 16), one)), 16);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(o + i),
                                 _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256(r, 1)));
            }
        }
    });
}

void attn_quant_small(ComputePool& pool, KvCacheType t, const float* q, const uint8_t* k_cache, const uint8_t* v_cache,
                      float* out, size_t M, size_t pos0, size_t H, size_t Hkv, size_t D, size_t max_seq, float scale) {
    const size_t gqa = H / Hkv, nq = M * gqa, seq_end = pos0 + M, rb = kv_row_bytes(t, D);
    // Split each KV head's positions so the pool has several pieces per thread; partial results are merged after.
    const size_t want = (std::max<size_t>)(1, (4 * pool.num_threads() + Hkv - 1) / Hkv);
    const size_t n_chunks = (seq_end + kChunk - 1) / kChunk;
    const size_t nsplit = (std::min)(want, n_chunks);
    const size_t span = ((n_chunks + nsplit - 1) / nsplit) * kChunk;
    const size_t items = Hkv * nsplit;
    // Reused across calls (one per layer per token). Bound to references: a thread_local named inside the worker
    // lambda would be each worker's own copy.
    thread_local std::vector<float> tl_pm, tl_pd, tl_po;
    std::vector<float>& pm = tl_pm;
    std::vector<float>& pd = tl_pd;
    std::vector<float>& po = tl_po;
    pm.assign(items * nq, -INFINITY);
    pd.assign(items * nq, 0.0f);
    po.assign(items * nq * D, 0.0f);

    pool.parallel_for_dynamic(items, 1, [&](uint64_t ib, uint64_t ie, uint32_t) {
        thread_local std::vector<float> kf, vf, sc;
        if (kf.size() < kChunk * D) { kf.resize(kChunk * D); vf.resize(kChunk * D); }
        if (sc.size() < kChunk + 8) sc.resize(kChunk + 8);
        for (uint64_t it = ib; it < ie; ++it) {
            const size_t kvh = static_cast<size_t>(it / nsplit), sp = static_cast<size_t>(it % nsplit);
            const size_t r0 = sp * span, r1 = (std::min)(seq_end, r0 + span);
            float* m = &pm[it * nq];
            float* dsum = &pd[it * nq];
            float* o = &po[it * nq * D];
            const uint8_t* kc = k_cache + kvh * max_seq * rb;
            const uint8_t* vc = v_cache + kvh * max_seq * rb;
            for (size_t c0 = r0; c0 < r1; c0 += kChunk) {
                const size_t c1 = (std::min)(r1, c0 + kChunk);
                for (size_t p = c0; p < c1; ++p) {
                    dequant_row(t, kc + p * rb, &kf[(p - c0) * D], D);
                    dequant_row(t, vc + p * rb, &vf[(p - c0) * D], D);
                }
                for (size_t qi = 0; qi < nq; ++qi) {
                    const size_t tok = qi / gqa, g = qi % gqa;
                    const size_t lim = pos0 + tok + 1; // positions [0, lim) are visible to this query
                    if (lim <= c0) continue;
                    const size_t vis = (std::min)(c1, lim) - c0;
                    const float* qv = q + (tok * H + kvh * gqa + g) * D;
                    float cm = -INFINITY;
                    for (size_t j = 0; j < vis; ++j) {
                        const float* kr = &kf[j * D];
                        __m256 acc = _mm256_setzero_ps();
                        for (size_t d = 0; d < D; d += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kr + d), acc);
                        sc[j] = hsum8(acc) * scale;
                        cm = (std::max)(cm, sc[j]);
                    }
                    const float nm = (std::max)(m[qi], cm);
                    const float alpha = (m[qi] == -INFINITY) ? 0.0f : std::exp(m[qi] - nm);
                    float* oq = o + qi * D;
                    if (alpha != 1.0f) {
                        const __m256 va = _mm256_set1_ps(alpha);
                        for (size_t d = 0; d < D; d += 8) _mm256_storeu_ps(oq + d, _mm256_mul_ps(_mm256_loadu_ps(oq + d), va));
                    }
                    float s = dsum[qi] * alpha;
                    const __m256 vnm = _mm256_set1_ps(nm);
                    size_t j = 0;
                    for (; j + 8 <= vis; j += 8) _mm256_storeu_ps(&sc[j], vexp8(_mm256_sub_ps(_mm256_loadu_ps(&sc[j]), vnm)));
                    for (; j < vis; ++j) sc[j] = std::exp(sc[j] - nm);
                    for (j = 0; j < vis; ++j) {
                        s += sc[j];
                        const __m256 vp = _mm256_set1_ps(sc[j]);
                        const float* vr = &vf[j * D];
                        for (size_t d = 0; d < D; d += 8)
                            _mm256_storeu_ps(oq + d, _mm256_fmadd_ps(_mm256_loadu_ps(vr + d), vp, _mm256_loadu_ps(oq + d)));
                    }
                    dsum[qi] = s;
                    m[qi] = nm;
                }
            }
        }
    });

    // Merge the pieces of each KV head.
    for (size_t kvh = 0; kvh < Hkv; ++kvh)
        for (size_t qi = 0; qi < nq; ++qi) {
            float gm = -INFINITY;
            for (size_t sp = 0; sp < nsplit; ++sp) gm = (std::max)(gm, pm[(kvh * nsplit + sp) * nq + qi]);
            const size_t tok = qi / gqa, g = qi % gqa;
            float* dst = out + (tok * H + kvh * gqa + g) * D;
            std::fill(dst, dst + D, 0.0f);
            float total = 0.0f;
            for (size_t sp = 0; sp < nsplit; ++sp) {
                const size_t it = kvh * nsplit + sp;
                const float mm = pm[it * nq + qi];
                if (mm == -INFINITY) continue;
                const float w = std::exp(mm - gm);
                total += pd[it * nq + qi] * w;
                const float* src = &po[(it * nq + qi) * D];
                for (size_t d = 0; d < D; ++d) dst[d] += src[d] * w;
            }
            const float inv = total > 0.0f ? 1.0f / total : 0.0f;
            for (size_t d = 0; d < D; ++d) dst[d] *= inv;
        }
}

void attn_cells(ComputePool& pool, KvCacheType t, size_t n_tok, const float* const* q, const uint8_t* const* k_cache,
                const uint8_t* const* v_cache, const int32_t* const* cells, const uint32_t* n_cells, float* const* out,
                size_t H, size_t Hkv, size_t D, size_t max_seq, float scale) {
    if (n_tok == 0) return;
    const size_t gqa = H / Hkv, rb = kv_row_bytes(t, D);
    size_t max_cells = 0;
    for (size_t i = 0; i < n_tok; ++i) max_cells = (std::max)(max_cells, static_cast<size_t>(n_cells[i]));
    // Few tokens (decode): split each token's cells so every thread has work; many tokens: one piece each.
    const size_t want = (std::max<size_t>)(1, (4 * pool.num_threads() + n_tok * Hkv - 1) / (n_tok * Hkv));
    const size_t n_chunks = (std::max<size_t>)(1, (max_cells + kChunk - 1) / kChunk);
    const size_t nsplit = (std::min)(want, n_chunks);
    const size_t span = ((n_chunks + nsplit - 1) / nsplit) * kChunk;
    const size_t items = n_tok * Hkv * nsplit;
    thread_local std::vector<float> tl_pm, tl_pd, tl_po;
    std::vector<float>& pm = tl_pm;
    std::vector<float>& pd = tl_pd;
    std::vector<float>& po = tl_po;
    pm.assign(items * gqa, -INFINITY);
    pd.assign(items * gqa, 0.0f);
    po.assign(items * gqa * D, 0.0f);

    pool.parallel_for_dynamic(items, 1, [&](uint64_t ib, uint64_t ie, uint32_t) {
        thread_local std::vector<float> kf, vf, sc;
        if (kf.size() < kChunk * D) { kf.resize(kChunk * D); vf.resize(kChunk * D); }
        if (sc.size() < kChunk + 8) sc.resize(kChunk + 8);
        for (uint64_t it = ib; it < ie; ++it) {
            const size_t tok = static_cast<size_t>(it / (Hkv * nsplit));
            const size_t kvh = static_cast<size_t>((it / nsplit) % Hkv), sp = static_cast<size_t>(it % nsplit);
            const size_t nc = n_cells[tok];
            const size_t r0 = sp * span, r1 = (std::min)(nc, r0 + span);
            const int32_t* cl = cells[tok];
            const uint8_t* kc = k_cache[tok] + kvh * max_seq * rb;
            const uint8_t* vc = v_cache[tok] + kvh * max_seq * rb;
            for (size_t c0 = r0; c0 < r1; c0 += kChunk) {
                const size_t vis = (std::min)(r1, c0 + kChunk) - c0;
                for (size_t j = 0; j < vis; ++j) {
                    const size_t p = static_cast<size_t>(cl[c0 + j]);
                    kv_load_row(t, kc + p * rb, &kf[j * D], D);
                    kv_load_row(t, vc + p * rb, &vf[j * D], D);
                }
                for (size_t g = 0; g < gqa; ++g) {
                    const size_t qi = it * gqa + g;
                    const float* qv = q[tok] + (kvh * gqa + g) * D;
                    float cm = -INFINITY;
                    for (size_t j = 0; j < vis; ++j) {
                        const float* kr = &kf[j * D];
                        __m256 acc = _mm256_setzero_ps();
                        for (size_t d = 0; d < D; d += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_loadu_ps(kr + d), acc);
                        sc[j] = hsum8(acc) * scale;
                        cm = (std::max)(cm, sc[j]);
                    }
                    const float nm = (std::max)(pm[qi], cm);
                    const float alpha = (pm[qi] == -INFINITY) ? 0.0f : std::exp(pm[qi] - nm);
                    float* oq = &po[qi * D];
                    if (alpha != 1.0f) {
                        const __m256 va = _mm256_set1_ps(alpha);
                        for (size_t d = 0; d < D; d += 8) _mm256_storeu_ps(oq + d, _mm256_mul_ps(_mm256_loadu_ps(oq + d), va));
                    }
                    float s = pd[qi] * alpha;
                    const __m256 vnm = _mm256_set1_ps(nm);
                    size_t j = 0;
                    for (; j + 8 <= vis; j += 8) _mm256_storeu_ps(&sc[j], vexp8(_mm256_sub_ps(_mm256_loadu_ps(&sc[j]), vnm)));
                    for (; j < vis; ++j) sc[j] = std::exp(sc[j] - nm);
                    for (j = 0; j < vis; ++j) {
                        s += sc[j];
                        const __m256 vp = _mm256_set1_ps(sc[j]);
                        const float* vr = &vf[j * D];
                        for (size_t d = 0; d < D; d += 8)
                            _mm256_storeu_ps(oq + d, _mm256_fmadd_ps(_mm256_loadu_ps(vr + d), vp, _mm256_loadu_ps(oq + d)));
                    }
                    pd[qi] = s;
                    pm[qi] = nm;
                }
            }
        }
    });

    for (size_t tok = 0; tok < n_tok; ++tok)
        for (size_t kvh = 0; kvh < Hkv; ++kvh)
            for (size_t g = 0; g < gqa; ++g) {
                const size_t base = (tok * Hkv + kvh) * nsplit;
                float gm = -INFINITY;
                for (size_t sp = 0; sp < nsplit; ++sp) gm = (std::max)(gm, pm[(base + sp) * gqa + g]);
                float* dst = out[tok] + (kvh * gqa + g) * D;
                std::fill(dst, dst + D, 0.0f);
                float total = 0.0f;
                for (size_t sp = 0; sp < nsplit; ++sp) {
                    const size_t qi = (base + sp) * gqa + g;
                    const float mm = pm[qi];
                    if (mm == -INFINITY) continue;
                    const float w = std::exp(mm - gm);
                    total += pd[qi] * w;
                    const float* src = &po[qi * D];
                    for (size_t d = 0; d < D; ++d) dst[d] += src[d] * w;
                }
                const float inv = total > 0.0f ? 1.0f / total : 0.0f;
                for (size_t d = 0; d < D; ++d) dst[d] *= inv;
            }
}

} // namespace winfer
