#include "models/vision.hpp"

#include "core/gguf.hpp"
#include "core/thread_pool.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <type_traits>

#include "xxhash.h"

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_ONLY_TGA
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384 // untrusted uploads: refuse absurd sizes before allocating
#define STB_IMAGE_IMPLEMENTATION
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#endif
#include "../../third_party/stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace winfer {

namespace {

inline uint16_t f32_to_f16(float f) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
}
inline float f16_to_f32(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

constexpr size_t kPanel = 16; // output columns per weight panel

// [N][K] row-major F16 -> panels [ceil(N/16)][K][16] (zero padded), the layout gemm() reads F16 weights in.
std::vector<uint16_t> panelize(const std::vector<uint16_t>& w, size_t N, size_t K) {
    const size_t nbn = (N + kPanel - 1) / kPanel;
    std::vector<uint16_t> out(nbn * K * kPanel, 0);
    for (size_t n = 0; n < N; ++n)
        for (size_t k = 0; k < K; ++k) out[((n / kPanel) * K + k) * kPanel + n % kPanel] = w[n * K + k];
    return out;
}

inline __m256 ld8(const float* p) { return _mm256_loadu_ps(p); }
inline __m256 ld8(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }

// C[M x N] = A[M x K] * W^T + bias. F16 weights come as panels (see panelize); FP32 weights are row-major [N][K]
// and each 16-column tile is transposed to [K][16] here. Work items are 16 columns x 64 rows.
template <class WT, bool kPanels = std::is_same_v<WT, uint16_t>>
void gemm(ComputePool& pool, const float* A, size_t M, size_t K, const WT* W, const float* bias, size_t N, float* C) {
    constexpr size_t NB = kPanel, MB = 64;
    const size_t nbn = (N + NB - 1) / NB, nbm = (M + MB - 1) / MB;
    pool.parallel_for_dynamic(nbn * nbm, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        std::vector<float> wt(kPanels ? 0 : K * NB + 8);
        alignas(32) float bt[NB];
        alignas(32) float tmp[4 * NB];
        size_t packed = SIZE_MAX;
        for (uint64_t it = b; it < e; ++it) {
            const size_t bn = static_cast<size_t>(it / nbm), bm = static_cast<size_t>(it % nbm);
            const size_t n0 = bn * NB, nn = (std::min)(NB, N - n0);
            const WT* wbase;
            if constexpr (kPanels) {
                wbase = W + bn * K * NB;
            } else {
                if (packed != bn) {
                    std::fill(wt.begin(), wt.end(), 0.0f);
                    for (size_t j = 0; j < nn; ++j) {
                        const float* src = W + (n0 + j) * K;
                        for (size_t k = 0; k < K; ++k) wt[k * NB + j] = src[k];
                    }
                    packed = bn;
                }
                wbase = wt.data();
            }
            for (size_t j = 0; j < NB; ++j) bt[j] = (bias && j < nn) ? bias[n0 + j] : 0.0f;
            const size_t m0 = bm * MB, m1 = (std::min)(M, m0 + MB);
            const __m256 b0 = _mm256_load_ps(bt), b1 = _mm256_load_ps(bt + 8);
            size_t m = m0;
            for (; m + 4 <= m1; m += 4) {
                const float* a0 = A + m * K;
                const float* a1 = a0 + K;
                const float* a2 = a1 + K;
                const float* a3 = a2 + K;
                __m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
                const WT* wp = wbase;
                for (size_t k = 0; k < K; ++k, wp += NB) {
                    const __m256 w0 = ld8(wp), w1 = ld8(wp + 8);
                    __m256 x = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(x, w0, c00); c01 = _mm256_fmadd_ps(x, w1, c01);
                    x = _mm256_broadcast_ss(a1 + k);
                    c10 = _mm256_fmadd_ps(x, w0, c10); c11 = _mm256_fmadd_ps(x, w1, c11);
                    x = _mm256_broadcast_ss(a2 + k);
                    c20 = _mm256_fmadd_ps(x, w0, c20); c21 = _mm256_fmadd_ps(x, w1, c21);
                    x = _mm256_broadcast_ss(a3 + k);
                    c30 = _mm256_fmadd_ps(x, w0, c30); c31 = _mm256_fmadd_ps(x, w1, c31);
                }
                if (nn == NB) {
                    float* c = C + m * N + n0;
                    _mm256_storeu_ps(c, c00); _mm256_storeu_ps(c + 8, c01); c += N;
                    _mm256_storeu_ps(c, c10); _mm256_storeu_ps(c + 8, c11); c += N;
                    _mm256_storeu_ps(c, c20); _mm256_storeu_ps(c + 8, c21); c += N;
                    _mm256_storeu_ps(c, c30); _mm256_storeu_ps(c + 8, c31);
                } else {
                    _mm256_store_ps(tmp, c00); _mm256_store_ps(tmp + 8, c01);
                    _mm256_store_ps(tmp + 16, c10); _mm256_store_ps(tmp + 24, c11);
                    _mm256_store_ps(tmp + 32, c20); _mm256_store_ps(tmp + 40, c21);
                    _mm256_store_ps(tmp + 48, c30); _mm256_store_ps(tmp + 56, c31);
                    for (size_t r = 0; r < 4; ++r) std::memcpy(C + (m + r) * N + n0, tmp + r * NB, nn * sizeof(float));
                }
            }
            for (; m < m1; ++m) {
                const float* a0 = A + m * K;
                __m256 c00 = b0, c01 = b1;
                const WT* wp = wbase;
                for (size_t k = 0; k < K; ++k, wp += NB) {
                    const __m256 x = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(x, ld8(wp), c00);
                    c01 = _mm256_fmadd_ps(x, ld8(wp + 8), c01);
                }
                _mm256_store_ps(tmp, c00); _mm256_store_ps(tmp + 8, c01);
                std::memcpy(C + m * N + n0, tmp, nn * sizeof(float));
            }
        }
    }, true);
}

void layer_norm(ComputePool& pool, const float* x, float* y, size_t M, size_t D, const float* w, const float* b, float eps) {
    pool.parallel_for_dynamic(M, 16, [&](uint64_t rb, uint64_t re, uint32_t) {
        for (uint64_t r = rb; r < re; ++r) {
            const float* xr = x + r * D;
            float* yr = y + r * D;
            double s = 0.0, s2 = 0.0;
            for (size_t i = 0; i < D; ++i) { s += xr[i]; s2 += double(xr[i]) * xr[i]; }
            const double mean = s / double(D);
            const double var = (std::max)(0.0, s2 / double(D) - mean * mean);
            const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
            const float mf = static_cast<float>(mean);
            for (size_t i = 0; i < D; ++i) yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
        }
    }, true);
}

// Cephes-style AVX2 exp(x) (~1 ulp); x below -88 gives 0.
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

// GELU (tanh form): 0.5 v (1 + tanh(u)) = v / (1 + exp(-2u)), u = 0.79788456 (v + 0.044715 v^3).
void gelu_tanh(ComputePool& pool, float* x, size_t n) {
    pool.parallel_for_dynamic((n + 4095) / 4096, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i0 = static_cast<size_t>(b) * 4096, i1 = (std::min)(n, static_cast<size_t>(e) * 4096);
        size_t i = i0;
        const __m256 c0 = _mm256_set1_ps(-2.0f * 0.7978845608f), c1 = _mm256_set1_ps(0.044715f), one = _mm256_set1_ps(1.0f);
        for (; i + 8 <= i1; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 u = _mm256_mul_ps(c0, _mm256_fmadd_ps(_mm256_mul_ps(c1, v), _mm256_mul_ps(v, v), v));
            _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, vexp8(u))));
        }
        for (; i < i1; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        }
    }, true);
}

void add_inplace(ComputePool& pool, float* x, const float* y, size_t n) {
    pool.parallel_for_dynamic((n + 8191) / 8192, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i1 = (std::min)(n, static_cast<size_t>(e) * 8192);
        for (size_t i = static_cast<size_t>(b) * 8192; i < i1; ++i) x[i] += y[i];
    }, true);
}

void gelu_erf(ComputePool& pool, float* x, size_t n) {
    pool.parallel_for_dynamic((n + 4095) / 4096, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        for (size_t i = static_cast<size_t>(b) * 4096; i < (std::min)(n, static_cast<size_t>(e) * 4096); ++i)
            x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678f));
    }, true);
}

// Bidirectional attention over all patches of one image. qkv rows: [q | k | v], each heads x hd.
// Per head: S = Q K^T and O = P V as GEMMs (the same kernel as the linear layers), softmax in between.
void attention(ComputePool& pool, const float* qkv, float* out, size_t Np, size_t H, size_t hd) {
    const size_t hid = H * hd;
    // K and V^T are written straight into gemm's panel layout ([N/16][K][16], zero padded).
    const size_t npan = (Np + kPanel - 1) / kPanel;
    std::vector<float> Q(Np * hd), K(npan * kPanel * hd, 0.0f), Vt(hd * Np), S(Np * Np), O(Np * hd);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (size_t h = 0; h < H; ++h) {
        for (size_t i = 0; i < Np; ++i) {
            const float* r = qkv + i * 3 * hid + h * hd;
            std::memcpy(&Q[i * hd], r, hd * sizeof(float));
            float* kp = &K[(i / kPanel) * hd * kPanel + i % kPanel];
            for (size_t d = 0; d < hd; ++d) kp[d * kPanel] = r[hid + d];
            float* vp = &Vt[i * kPanel]; // hd is a multiple of 16: panel d/16 holds rows i of 16 values
            for (size_t d = 0; d < hd; ++d) vp[(d / kPanel) * Np * kPanel + d % kPanel] = r[2 * hid + d];
        }
        gemm<float, true>(pool, Q.data(), Np, hd, K.data(), nullptr, Np, S.data());
        pool.parallel_for_dynamic(Np, 8, [&](uint64_t rb, uint64_t re, uint32_t) {
            const __m256 vs = _mm256_set1_ps(scale);
            for (uint64_t r = rb; r < re; ++r) {
                float* sr = &S[r * Np];
                float mx = -INFINITY;
                for (size_t j = 0; j < Np; ++j) mx = (std::max)(mx, sr[j]);
                const __m256 vm = _mm256_set1_ps(mx * scale);
                __m256 acc = _mm256_setzero_ps();
                size_t j = 0;
                for (; j + 8 <= Np; j += 8) {
                    const __m256 e = vexp8(_mm256_fmsub_ps(_mm256_loadu_ps(sr + j), vs, vm));
                    _mm256_storeu_ps(sr + j, e);
                    acc = _mm256_add_ps(acc, e);
                }
                alignas(32) float t[8];
                _mm256_store_ps(t, acc);
                double sum = double(t[0]) + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
                for (; j < Np; ++j) { sr[j] = std::exp(sr[j] * scale - mx * scale); sum += sr[j]; }
                const float inv = static_cast<float>(1.0 / sum);
                for (j = 0; j < Np; ++j) sr[j] *= inv;
            }
        }, true);
        gemm<float, true>(pool, S.data(), Np, Np, Vt.data(), nullptr, hd, O.data());
        for (size_t i = 0; i < Np; ++i) std::memcpy(out + i * hid + h * hd, &O[i * hd], hd * sizeof(float));
    }
}

float bicubic(float x) {
    constexpr float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

struct Taps { std::vector<int> start, count; std::vector<float> w; size_t stride = 0; };

Taps make_taps(int in, int out) {
    Taps t;
    const double scale = double(in) / out, fs = (std::max)(scale, 1.0), support = 2.0 * fs;
    t.stride = static_cast<size_t>(std::ceil(support) * 2 + 1);
    t.start.resize(out); t.count.resize(out); t.w.assign(out * t.stride, 0.0f);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        const int xmin = (std::max)(static_cast<int>(center - support + 0.5), 0);
        const int xmax = (std::min)(static_cast<int>(center + support + 0.5), in);
        double total = 0.0;
        const int n = (std::min)(xmax - xmin, static_cast<int>(t.stride));
        for (int x = 0; x < n; ++x) {
            const float w = bicubic(static_cast<float>((x + xmin - center + 0.5) / fs));
            t.w[o * t.stride + x] = w;
            total += w;
        }
        if (total != 0.0) for (int x = 0; x < n; ++x) t.w[o * t.stride + x] = static_cast<float>(t.w[o * t.stride + x] / total);
        t.start[o] = xmin; t.count[o] = n;
    }
    return t;
}

// RGB8 (w x h) -> RGB float (ow x oh), values 0..255 rounded like an 8-bit image.
std::vector<float> resize_rgb(const uint8_t* src, int w, int h, int ow, int oh) {
    std::vector<float> out(static_cast<size_t>(ow) * oh * 3);
    if (ow == w && oh == h) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = src[i];
        return out;
    }
    const Taps tx = make_taps(w, ow), ty = make_taps(h, oh);
    std::vector<float> mid(static_cast<size_t>(ow) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.0f;
                for (int k = 0; k < tx.count[x]; ++k) s += tx.w[x * tx.stride + k] * src[(static_cast<size_t>(y) * w + tx.start[x] + k) * 3 + c];
                mid[(static_cast<size_t>(y) * ow + x) * 3 + c] = std::clamp(std::round(s), 0.0f, 255.0f);
            }
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.0f;
                for (int k = 0; k < ty.count[y]; ++k) s += ty.w[y * ty.stride + k] * mid[(static_cast<size_t>(ty.start[y] + k) * ow + x) * 3 + c];
                out[(static_cast<size_t>(y) * ow + x) * 3 + c] = std::clamp(std::round(s), 0.0f, 255.0f);
            }
    return out;
}

} // namespace

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

Result<void> VisionEncoder::load(const std::wstring& mmproj_path) {
    auto gf = GGUFFile::open(mmproj_path);
    if (!gf) return gf.error();
    const std::string ptype = gf->get_str("clip.projector_type").value_or("");
    if (ptype != "qwen3vl_merger")
        return fail("unsupported vision projector '" + ptype + "' (supported: qwen3vl_merger, the Qwen3.5 family)");
    hidden_ = static_cast<uint32_t>(gf->get_u64("clip.vision.embedding_length").value_or(0));
    ffn_ = static_cast<uint32_t>(gf->get_u64("clip.vision.feed_forward_length").value_or(0));
    heads_ = static_cast<uint32_t>(gf->get_u64("clip.vision.attention.head_count").value_or(0));
    patch_ = static_cast<uint32_t>(gf->get_u64("clip.vision.patch_size").value_or(16));
    merge_ = static_cast<uint32_t>(gf->get_u64("clip.vision.spatial_merge_size").value_or(2));
    out_dim_ = static_cast<uint32_t>(gf->get_u64("clip.vision.projection_dim").value_or(0));
    eps_ = static_cast<float>(gf->get_f64("clip.vision.attention.layer_norm_epsilon").value_or(1e-6));
    const uint32_t n_blocks = static_cast<uint32_t>(gf->get_u64("clip.vision.block_count").value_or(0));
    if (const GGUFValue* v = gf->find_kv("clip.vision.image_mean"); v && v->arr.size() == 3)
        for (int i = 0; i < 3; ++i) mean_[i] = static_cast<float>(v->arr[i].as_f64().value_or(0.5));
    if (const GGUFValue* v = gf->find_kv("clip.vision.image_std"); v && v->arr.size() == 3)
        for (int i = 0; i < 3; ++i) std_[i] = static_cast<float>(v->arr[i].as_f64().value_or(0.5));
    if (const GGUFValue* v = gf->find_kv("clip.vision.is_deepstack_layers"))
        for (const GGUFValue& x : v->arr)
            if (x.as_bool().value_or(false)) return fail("vision projectors with deepstack layers are not supported yet");
    if (!hidden_ || !ffn_ || !heads_ || !out_dim_ || !n_blocks || hidden_ % heads_ || (hidden_ / heads_) % 16 || merge_ != 2)
        return fail("vision projector has an unexpected shape");

    std::ifstream f(std::filesystem::path(mmproj_path), std::ios::binary);
    if (!f) return fail("cannot open the vision projector");
    std::string err;
    auto raw = [&](const std::string& name, uint64_t expect_elems, std::vector<float>* f32, std::vector<uint16_t>* f16) {
        const GGUFTensorInfo* t = gf->find_tensor(name);
        if (!t) { err = "missing tensor " + name; return false; }
        uint64_t n = 1;
        for (uint32_t d = 0; d < t->ndims; ++d) n *= t->dims[d];
        if (n != expect_elems) { err = "tensor " + name + " has an unexpected size"; return false; }
        const size_t esz = (t->type == GGMLType::F32) ? 4 : 2;
        if (t->type != GGMLType::F32 && t->type != GGMLType::F16 && t->type != GGMLType::BF16) {
            err = "tensor " + name + ": only F32 / F16 / BF16 vision projectors are supported"; return false;
        }
        std::vector<uint8_t> buf(n * esz);
        f.seekg(static_cast<std::streamoff>(t->file_offset));
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!f) { err = "the vision projector file is truncated"; return false; }
        auto at = [&](uint64_t i) -> float {
            if (t->type == GGMLType::F32) { float v; std::memcpy(&v, &buf[i * 4], 4); return v; }
            uint16_t h; std::memcpy(&h, &buf[i * 2], 2);
            if (t->type == GGMLType::F16) return f16_to_f32(h);
            const uint32_t u = static_cast<uint32_t>(h) << 16; float v; std::memcpy(&v, &u, 4); return v;
        };
        if (f32) { f32->resize(n); for (uint64_t i = 0; i < n; ++i) (*f32)[i] = at(i); }
        if (f16) {
            f16->resize(n);
            if (t->type == GGMLType::F16) std::memcpy(f16->data(), buf.data(), n * 2);
            else for (uint64_t i = 0; i < n; ++i) (*f16)[i] = f32_to_f16(at(i));
        }
        return true;
    };
    const uint64_t H = hidden_, P = 3ull * patch_ * patch_;
    std::vector<float> pw0, pw1;
    bool ok = raw("v.patch_embd.weight", H * P, &pw0, nullptr) && raw("v.patch_embd.bias", H, &patch_b_, nullptr);
    if (ok && gf->find_tensor("v.patch_embd.weight.1")) { // second temporal frame: the image is fed twice, so add them
        ok = raw("v.patch_embd.weight.1", H * P, &pw1, nullptr);
        for (size_t i = 0; ok && i < pw0.size(); ++i) pw0[i] += pw1[i];
    }
    if (ok) { patch_w_.resize(pw0.size()); for (size_t i = 0; i < pw0.size(); ++i) patch_w_[i] = f32_to_f16(pw0[i]); }
    const GGUFTensorInfo* pe = gf->find_tensor("v.position_embd.weight");
    if (ok && (!pe || pe->dims[0] != H)) { ok = false; err = "missing or odd v.position_embd.weight"; }
    if (ok) {
        grid_ = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(pe->dims[1]))));
        ok = grid_ * grid_ == pe->dims[1] && raw("v.position_embd.weight", H * grid_ * grid_, &pos_embd_, nullptr);
        if (!ok && err.empty()) err = "the position embedding is not a square grid";
    }
    ok = ok && raw("v.post_ln.weight", H, &post_ln_w_, nullptr) && raw("v.post_ln.bias", H, &post_ln_b_, nullptr);
    const uint64_t MI = H * merge_ * merge_;
    ok = ok && raw("mm.0.weight", MI * MI, nullptr, &mm0_w_) && raw("mm.0.bias", MI, &mm0_b_, nullptr);
    ok = ok && raw("mm.2.weight", MI * out_dim_, nullptr, &mm2_w_) && raw("mm.2.bias", out_dim_, &mm2_b_, nullptr);
    blocks_.resize(n_blocks);
    for (uint32_t i = 0; ok && i < n_blocks; ++i) {
        Block& b = blocks_[i];
        const std::string p = "v.blk." + std::to_string(i) + ".";
        ok = raw(p + "attn_qkv.weight", H * 3 * H, nullptr, &b.qkv_w) && raw(p + "attn_qkv.bias", 3 * H, &b.qkv_b, nullptr) &&
             raw(p + "attn_out.weight", H * H, nullptr, &b.out_w) && raw(p + "attn_out.bias", H, &b.out_b, nullptr) &&
             raw(p + "ffn_up.weight", H * ffn_, nullptr, &b.up_w) && raw(p + "ffn_up.bias", ffn_, &b.up_b, nullptr) &&
             raw(p + "ffn_down.weight", ffn_ * H, nullptr, &b.down_w) && raw(p + "ffn_down.bias", H, &b.down_b, nullptr) &&
             raw(p + "ln1.weight", H, &b.ln1_w, nullptr) && raw(p + "ln1.bias", H, &b.ln1_b, nullptr) &&
             raw(p + "ln2.weight", H, &b.ln2_w, nullptr) && raw(p + "ln2.bias", H, &b.ln2_b, nullptr);
    }
    if (!ok) { blocks_.clear(); return fail("vision projector: " + err); }
    // Weights in the panel layout gemm() reads.
    patch_w_ = panelize(patch_w_, H, P);
    mm0_w_ = panelize(mm0_w_, MI, MI);
    mm2_w_ = panelize(mm2_w_, out_dim_, MI);
    for (Block& b : blocks_) {
        b.qkv_w = panelize(b.qkv_w, 3 * H, H);
        b.out_w = panelize(b.out_w, H, H);
        b.up_w = panelize(b.up_w, ffn_, H);
        b.down_w = panelize(b.down_w, H, ffn_);
    }
    path_ = mmproj_path;
    return {};
}

Result<VisionImage> VisionEncoder::encode_file(const uint8_t* data, size_t n, ComputePool& pool) const {
    if (n == 0 || n > (1u << 30)) return fail("empty or too large image");
    int w = 0, h = 0, ch = 0;
    uint8_t* px = stbi_load_from_memory(data, static_cast<int>(n), &w, &h, &ch, 3);
    if (!px) return fail(std::string("cannot read the image (") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown format") +
                         "); PNG, JPEG, BMP, GIF and TGA are supported");
    auto r = encode_rgb(px, w, h, pool);
    stbi_image_free(px);
    if (r) r->hash = XXH3_64bits(data, n);
    return r;
}

Result<VisionImage> VisionEncoder::encode_rgb(const uint8_t* rgb, int w, int h, ComputePool& pool) const {
    if (!loaded()) return fail("no vision projector loaded");
    if (w < 1 || h < 1 || w > 16384 || h > 16384) return fail("image size out of range");
    const auto t0 = std::chrono::steady_clock::now();
    // Qwen's smart_resize: both sides a multiple of patch * merge, area within [min, max] pixels, shape kept.
    const double factor = static_cast<double>(patch_) * merge_;
    const double min_px = factor * factor * 4, max_px = (std::max)(static_cast<double>(max_pixels_), min_px);
    double hb = (std::max)(factor, std::round(h / factor) * factor), wb = (std::max)(factor, std::round(w / factor) * factor);
    if (hb * wb > max_px) {
        const double beta = std::sqrt(double(h) * w / max_px);
        hb = (std::max)(factor, std::floor(h / beta / factor) * factor);
        wb = (std::max)(factor, std::floor(w / beta / factor) * factor);
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt(min_px / (double(h) * w));
        hb = std::ceil(h * beta / factor) * factor;
        wb = std::ceil(w * beta / factor) * factor;
    }
    const int oh = static_cast<int>(hb), ow = static_cast<int>(wb);
    const std::vector<float> img = resize_rgb(rgb, w, h, ow, oh);

    const size_t ph = static_cast<size_t>(oh) / patch_, pw = static_cast<size_t>(ow) / patch_, Np = ph * pw;
    const size_t H = hidden_, P = 3ull * patch_ * patch_, hd = H / heads_;
    // Patches in merge order (each 2x2 block contiguous), flattened as [channel][y][x] to match the conv weight.
    std::vector<uint32_t> py(Np), px(Np);
    {
        size_t i = 0;
        for (size_t by = 0; by < ph / 2; ++by)
            for (size_t bx = 0; bx < pw / 2; ++bx)
                for (size_t iy = 0; iy < 2; ++iy)
                    for (size_t ix = 0; ix < 2; ++ix, ++i) { py[i] = static_cast<uint32_t>(2 * by + iy); px[i] = static_cast<uint32_t>(2 * bx + ix); }
    }
    std::vector<float> patches(Np * P);
    for (size_t i = 0; i < Np; ++i)
        for (size_t c = 0; c < 3; ++c)
            for (size_t y = 0; y < patch_; ++y)
                for (size_t x = 0; x < patch_; ++x) {
                    const float v = img[((py[i] * patch_ + y) * static_cast<size_t>(ow) + px[i] * patch_ + x) * 3 + c];
                    patches[i * P + (c * patch_ + y) * patch_ + x] = (v / 255.0f - mean_[c]) / std_[c];
                }
    std::vector<float> X(Np * H), Y(Np * H), qkv(Np * 3 * H), att(Np * H), up(Np * ffn_);
    gemm(pool, patches.data(), Np, P, patch_w_.data(), patch_b_.data(), H, X.data());

    // Learned position embedding on a grid_ x grid_ lattice, bilinearly resampled to ph x pw (align-corners).
    {
        auto axis = [&](size_t n, size_t i, size_t& lo, size_t& hi, float& f) {
            const double v = (n > 1) ? double(i) * double(grid_ - 1) / double(n - 1) : 0.0;
            lo = static_cast<size_t>(v);
            hi = (std::min)(lo + 1, static_cast<size_t>(grid_ - 1));
            f = static_cast<float>(v - double(lo));
        };
        for (size_t i = 0; i < Np; ++i) {
            size_t y0, y1, x0, x1;
            float fy, fx;
            axis(ph, py[i], y0, y1, fy);
            axis(pw, px[i], x0, x1, fx);
            const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
            const float* e00 = &pos_embd_[(y0 * grid_ + x0) * H];
            const float* e01 = &pos_embd_[(y0 * grid_ + x1) * H];
            const float* e10 = &pos_embd_[(y1 * grid_ + x0) * H];
            const float* e11 = &pos_embd_[(y1 * grid_ + x1) * H];
            float* xr = &X[i * H];
            for (size_t d = 0; d < H; ++d) xr[d] += w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
        }
    }
    // 2D rotary embedding: the first quarter of each head's pairs rotates by the patch row, the next by its column.
    const size_t half = hd / 2, quarter = hd / 4;
    std::vector<float> rc(Np * half), rs(Np * half);
    for (size_t i = 0; i < Np; ++i)
        for (size_t j = 0; j < half; ++j) {
            const size_t f = j % quarter;
            const double inv = std::pow(10000.0, -2.0 * double(f) / double(half));
            const double ang = double(j < quarter ? py[i] : px[i]) * inv;
            rc[i * half + j] = static_cast<float>(std::cos(ang));
            rs[i * half + j] = static_cast<float>(std::sin(ang));
        }

    static const bool prof = std::getenv("RI_VISION_PROF") != nullptr;
    double pt[8] = {};
    auto tp = std::chrono::steady_clock::now();
    auto lap = [&](int k) {
        if (!prof) return;
        const auto n = std::chrono::steady_clock::now();
        pt[k] += std::chrono::duration<double, std::milli>(n - tp).count();
        tp = n;
    };
    lap(7);
    for (const Block& b : blocks_) {
        layer_norm(pool, X.data(), Y.data(), Np, H, b.ln1_w.data(), b.ln1_b.data(), eps_);
        lap(0);
        gemm(pool, Y.data(), Np, H, b.qkv_w.data(), b.qkv_b.data(), 3 * H, qkv.data());
        lap(1);
        pool.parallel_for_dynamic(Np, 64, [&](uint64_t rb, uint64_t re, uint32_t) {
            for (uint64_t i = rb; i < re; ++i)
                for (size_t part = 0; part < 2; ++part) // q, k
                    for (size_t hh = 0; hh < heads_; ++hh) {
                        float* v = &qkv[i * 3 * H + part * H + hh * hd];
                        const float* c = &rc[i * half];
                        const float* s = &rs[i * half];
                        for (size_t j = 0; j < half; ++j) {
                            const float x0 = v[j], x1 = v[j + half];
                            v[j] = x0 * c[j] - x1 * s[j];
                            v[j + half] = x0 * s[j] + x1 * c[j];
                        }
                    }
        }, true);
        lap(2);
        attention(pool, qkv.data(), att.data(), Np, heads_, hd);
        lap(3);
        gemm(pool, att.data(), Np, H, b.out_w.data(), b.out_b.data(), H, Y.data());
        lap(1);
        add_inplace(pool, X.data(), Y.data(), Np * H);
        layer_norm(pool, X.data(), Y.data(), Np, H, b.ln2_w.data(), b.ln2_b.data(), eps_);
        lap(0);
        gemm(pool, Y.data(), Np, H, b.up_w.data(), b.up_b.data(), ffn_, up.data());
        lap(4);
        gelu_tanh(pool, up.data(), up.size());
        lap(5);
        gemm(pool, up.data(), Np, ffn_, b.down_w.data(), b.down_b.data(), H, Y.data());
        lap(4);
        add_inplace(pool, X.data(), Y.data(), Np * H);
        lap(0);
    }
    if (prof)
        std::fprintf(stderr, "[vision] %zu patches: prep %.0f  norm/add %.0f  qkv+out %.0f  rope %.0f  attn %.0f  ffn %.0f  gelu %.0f ms\n",
                     Np, pt[7], pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
    layer_norm(pool, X.data(), Y.data(), Np, H, post_ln_w_.data(), post_ln_b_.data(), eps_);
    // Merger: each 2x2 block (4 consecutive patches) -> one embedding.
    const size_t Nm = Np / 4, MI = 4 * H;
    std::vector<float> mid(Nm * MI);
    gemm(pool, Y.data(), Nm, MI, mm0_w_.data(), mm0_b_.data(), MI, mid.data());
    gelu_erf(pool, mid.data(), mid.size());
    VisionImage out;
    out.embd.resize(Nm * out_dim_);
    gemm(pool, mid.data(), Nm, MI, mm2_w_.data(), mm2_b_.data(), out_dim_, out.embd.data());
    out.gw = static_cast<uint32_t>(pw / 2);
    out.gh = static_cast<uint32_t>(ph / 2);
    out.hash = XXH3_64bits(rgb, static_cast<size_t>(w) * h * 3) ^ (static_cast<uint64_t>(w) << 32 | static_cast<uint32_t>(h));
    out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace winfer
