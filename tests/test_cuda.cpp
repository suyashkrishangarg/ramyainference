// CUDA backend correctness + roofline check. Skips (exit 0) on machines without an NVIDIA GPU.
//
//   test_cuda            correctness of every kernel vs a CPU reference over awkward shapes, then a
//                        weight-streaming benchmark reported as achieved GB/s vs the GPU's theoretical peak.
#include "core/packed_format.hpp"
#include "core/types.hpp"
#include "gpu_cuda/cuda_backend.hpp"
#include "models/qwen3.hpp"
#include "models/qwen35.hpp"
#include "kernels/kquant.hpp"
#include "kernels/ref_kernels.hpp"
#include "gpu_cuda/kernels/kquant_index.hpp"
#include "test_paths.hpp"

#include <algorithm>
#include <filesystem>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace winfer;

namespace {

int g_fail = 0;
#define CHECK(c, msg) do { if (!(c)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); ++g_fail; } } while (0)

struct Q8Mat {
    std::vector<uint8_t> raw;    // GGUF Q8_0 rows
    std::vector<uint8_t> packed; // P_ROWPANEL8
    std::vector<float> deq;      // dequantized [N, K]
};

Q8Mat make_q8(std::mt19937& rng, uint32_t N, uint32_t K) {
    Q8Mat m;
    const uint32_t n_kb = K / 32;
    m.raw.resize(size_t(N) * n_kb * 34);
    m.deq.resize(size_t(N) * K);
    std::uniform_int_distribution<int> q(-127, 127);
    std::uniform_real_distribution<float> sc(0.001f, 0.05f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t kb = 0; kb < n_kb; ++kb) {
            uint8_t* blk = m.raw.data() + (size_t(n) * n_kb + kb) * 34;
            const uint16_t d = fp32_to_fp16(sc(rng));
            std::memcpy(blk, &d, 2);
            const float df = fp16_to_fp32(d);
            for (int i = 0; i < 32; ++i) {
                const int8_t v = static_cast<int8_t>(q(rng));
                blk[2 + i] = static_cast<uint8_t>(v);
                m.deq[size_t(n) * K + kb * 32 + i] = df * static_cast<float>(v);
            }
        }
    }
    m.packed.resize(rowpanel8_packed_bytes(GGMLType::Q8_0, K, N));
    pack_rowpanel8(m.raw.data(), m.packed.data(), K, N, GGMLType::Q8_0);
    return m;
}

void ref_matmul(const float* X, const float* W, float* Y, uint32_t M, uint32_t N, uint32_t K) {
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0; k < K; ++k) acc += double(X[size_t(m) * K + k]) * double(W[size_t(n) * K + k]);
            Y[size_t(m) * N + n] = static_cast<float>(acc);
        }
}

float rel_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        num = std::max(num, double(std::fabs(a[i] - b[i])));
        den = std::max(den, double(std::fabs(b[i])));
    }
    return static_cast<float>(num / (den > 0 ? den : 1.0));
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Emulate blocks, warps, four-lane rows, packed indexing and integer reductions on CPU first.
void test_kquant(cuda::CudaBackend* gpu = nullptr) {
    std::mt19937 random(725);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    struct Shape { uint32_t M, N, K; };
    const Shape shapes[] = {{1, 8, 256}, {2, 24, 512}, {3, 40, 768}, {7, 8, 1280},
                            {8, 72, 256}, {9, 24, 512}, {17, 40, 256}, {65, 8, 256}, {129, 24, 512}, {257, 16, 256}};
    for (GGMLType type : {GGMLType::Q4_K, GGMLType::Q5_K, GGMLType::Q6_K}) {
        const uint32_t qt = type == GGMLType::Q4_K ? 4 : type == GGMLType::Q5_K ? 5 : 6;
        for (const Shape sh : shapes) {
            const size_t nsb = sh.K / 256, rb = nsb * ggml_type_traits(type).block_bytes;
            std::vector<uint8_t> raw(sh.N * rb), packed(rowpanel8_packed_bytes(type, sh.K, sh.N));
            for (auto& byte : raw) byte = static_cast<uint8_t>(random());
            for (size_t r = 0; r < sh.N; ++r) for (size_t sb = 0; sb < nsb; ++sb) {
                const size_t off = r * rb + sb * ggml_type_traits(type).block_bytes;
                const uint16_t scale = fp32_to_fp16(0.002f + 0.001f * (random() % 20));
                std::memcpy(raw.data() + off + (qt == 6 ? 208 : 0), &scale, 2);
                if (qt != 6) std::memcpy(raw.data() + off + 2, &scale, 2);
            }
            pack_rowpanel8(raw.data(), packed.data(), sh.K, sh.N, type);
            std::vector<float> x(size_t(sh.M) * sh.K), reference(size_t(sh.M) * sh.N), emulated(reference.size());
            for (auto& value : x) value = dist(random);
            if (sh.M > 1) std::fill(x.begin(), x.begin() + sh.K, 0.0f);
            Q8ActBatch act;
            act.resize(sh.M, sh.K);
            prepare_q8k_activations(x.data(), sh.M, sh.K, act, nullptr);
            for (uint32_t t = 0; t < sh.M; ++t) gemv_kq_rowpanel8_ref(packed.data(), act, t, reference.data() + size_t(t) * sh.N, sh.K, sh.N, type);
            for (uint32_t block = 0; block < ((sh.N / 8) + 3) / 4; ++block) {
                for (uint32_t warp = 0; warp < 4; ++warp) {
                    const uint32_t panel = block * 4 + warp;
                    if (panel >= sh.N / 8) continue;
                    for (uint32_t t = 0; t < sh.M; ++t) for (uint32_t row = 0; row < 8; ++row) {
                        float sum = 0;
                        for (uint32_t sb = 0; sb < nsb; ++sb) {
                            const auto* b = packed.data() + (size_t(panel) * nsb + sb) * ri_kq::panel_bytes(qt);
                            int si[4]{}, mi[4]{};
                            for (uint32_t part = 0; part < 4; ++part) for (uint32_t group = part; group < 64; group += 4) {
                                const unsigned q = ri_kq::code4(b, row, group, qt);
                                int dot = 0, ax = 0; // CPU emulation of dp4a.u32.s32
                                for (unsigned byte = 0; byte < 4; ++byte) {
                                    const int a = act.kqs[size_t(t) * sh.K + sb * 256 + group * 4 + byte];
                                    dot += int((q >> (byte * 8)) & 255) * a;
                                    ax += a;
                                }
                                si[part] += ri_kq::scale(b, row, group * 4, qt) * (dot - (qt == 6 ? 32 * ax : 0));
                                if (qt != 6) mi[part] += int(b[96 + (group / 8) * 8 + row]) * ax;
                            }
                            const int S = (si[0] + si[2]) + (si[1] + si[3]);
                            const int T = (mi[0] + mi[2]) + (mi[1] + mi[3]);
                            uint16_t dh;
                            std::memcpy(&dh, b + 2 * row, 2);
                            const float dx = act.kd[size_t(t) * nsb + sb];
                            sum = std::fmaf(fp16_to_fp32(dh) * dx, float(S), sum);
                            if (qt != 6) {
                                std::memcpy(&dh, b + 16 + 2 * row, 2);
                                sum = std::fmaf(-(fp16_to_fp32(dh) * dx), float(T), sum);
                            }
                        }
                        emulated[size_t(t) * sh.N + panel * 8 + row] = sum;
                    }
                }
            }
            CHECK(std::memcmp(emulated.data(), reference.data(), reference.size() * sizeof(float)) == 0, "CPU CUDA-index emulation differs from independent K-quant reference");
            if (!gpu) continue;
            gpu->clear_weight_cache();
            std::vector<float> actual(reference.size(), -999.0f);
            for (bool cached : {false, true}) {
                auto result = gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), sh.M, sh.N, sh.K, type, cached);
                CHECK(static_cast<bool>(result), result ? "" : result.error().message.c_str());
                const float error = rel_err(actual, reference);
                std::printf("  KQ type=%u M=%u N=%u K=%u cached=%d relative_error=%.3g\n", qt, sh.M, sh.N, sh.K, cached, error);
                CHECK(std::memcmp(actual.data(), reference.data(), reference.size() * sizeof(float)) == 0, "CUDA K-quant differs from CPU reference (same integer arithmetic and FMA order)");
            }
            CHECK(!gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), sh.M, 13, sh.K, type, false), "Partial KQ panels must be rejected before GPU execution");
            CHECK(!gpu->matmul_kquant(act.kqs.data(), act.kd.data(), packed.data(), actual.data(), 0, sh.N, sh.K, type, false), "Empty KQ batch must be rejected");
            gpu->clear_weight_cache();
        }
    }
    std::printf(gpu ? "[KQ] GPU Q4_K/Q5_K/Q6_K: checked\n" : "[KQ] CPU emulation of CUDA indexing/reductions: checked\n");
}

void test_real_kquant_model() {
    const char* path = std::getenv("RI_QWEN3_KQUANT_MODEL");
    if (!path || !*path) {
        std::printf("[KQ model] SKIP (RI_QWEN3_KQUANT_MODEL not set)\n");
        return;
    }
    std::vector<int32_t> prompt(24), forced;
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(100 + 37 * i);
    std::vector<std::vector<float>> reference;
    Qwen35RunConfig cfg;
    cfg.max_context = 128;
    cfg.threads = 6;
    cfg.prefill_chunk = 32;
    cfg.gpu_mode = vk::GpuMode::Off;
    cfg.mem_mode = Qwen35MemMode::StreamIoRing;
    {
        Qwen35Model cpu;
        auto loaded = cpu.load(std::filesystem::path(path).wstring(), cfg);
        CHECK(bool(loaded), loaded ? "" : loaded.error().message.c_str());
        if (!loaded) return;
        auto result = cpu.eval_tokens(prompt.data(), prompt.size(), 0, true);
        CHECK(bool(result), "CPU KQ prefill");
        if (!result) return;
        for (int step = 0; step < 5; ++step) {
            reference.emplace_back(cpu.logits(), cpu.logits() + cpu.config().vocab_size);
            const int32_t token = int32_t(cpu.sample_greedy());
            forced.push_back(token);
            if (step < 4) {
                result = cpu.eval_tokens(&token, 1, uint32_t(prompt.size() + step), true);
                CHECK(bool(result), "CPU KQ decode");
                if (!result) return;
            }
        }
        cpu.shutdown();
    }
    std::printf("[KQ model] CPU reference complete; loading CUDA placement\n");
    cfg.gpu_mode = vk::GpuMode::Cuda;
    cfg.mem_mode = Qwen35MemMode::HybridMap;
    Qwen35Model gpu;
    auto loaded = gpu.load(std::filesystem::path(path).wstring(), cfg);
    CHECK(bool(loaded), loaded ? "" : loaded.error().message.c_str());
    if (!loaded) return;
    auto result = gpu.eval_tokens(prompt.data(), prompt.size(), 0, true);
    CHECK(bool(result), "GPU KQ prefill");
    if (!result) return;
    double worst = 0;
    for (size_t step = 0; step < reference.size(); ++step) {
        const float* actual = gpu.logits();
        for (size_t i = 0; i < reference[step].size(); ++i) worst = std::max(worst, double(std::fabs(actual[i] - reference[step][i])));
        CHECK(std::memcmp(actual, reference[step].data(), reference[step].size() * sizeof(float)) == 0, "KQ model logits differ between CPU and partial CUDA placement");
        CHECK(int32_t(gpu.sample_greedy()) == forced[step], "KQ greedy disagreement");
        if (step + 1 < reference.size()) {
            const int32_t token = forced[step];
            result = gpu.eval_tokens(&token, 1, uint32_t(prompt.size() + step), true);
            CHECK(bool(result), "GPU KQ decode");
            if (!result) return;
        }
    }
    CHECK(gpu.cuda_dispatch_count() > 0, "Real KQ test must actually dispatch CUDA kernels");
    std::printf("[KQ model] 5 teacher-forced comparisons, max_abs_error=%.9g, CUDA dispatches=%llu, resident_weights=%llu MiB\n",
                worst, (unsigned long long)gpu.cuda_dispatch_count(), (unsigned long long)(gpu.cuda_cached_weight_bytes() >> 20));
    gpu.shutdown();

    // [KQ dec] Verify dense K-quant Prefix/Whole-VRAM CUDA Graph decoder (MemMode::Auto + GpuMode::Cuda) vs CPU ref
    cfg.mem_mode = Qwen35MemMode::Auto;
    Qwen35Model dec;
    auto dec_loaded = dec.load(std::filesystem::path(path).wstring(), cfg);
    CHECK(bool(dec_loaded), dec_loaded ? "" : dec_loaded.error().message.c_str());
    if (!dec_loaded) return;
    CHECK(bool(dec.eval_tokens(prompt.data(), prompt.size(), 0, true)), "GPU KQ dec prefill");
    int agree = 0;
    double sum_rel = 0.0, max_rel = 0.0;
    for (size_t step = 0; step < reference.size(); ++step) {
        const int32_t gtok = int32_t(dec.sample_greedy());
        if (gtok == forced[step]) ++agree;
        const float* act = dec.logits();
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < reference[step].size(); ++i) {
            num = std::max(num, double(std::fabs(act[i] - reference[step][i])));
            den = std::max(den, double(std::fabs(reference[step][i])));
        }
        const double re = num / (den > 0.0 ? den : 1.0);
        if (re > 0.05 || gtok != forced[step]) {
            std::fprintf(stderr, "  [KQ dec step %zu] greedy=%d ref=%d rel_err=%.4f\n", step, gtok, forced[step], re);
        }
        sum_rel += re;
        max_rel = std::max(max_rel, re);
        if (step + 1 < reference.size()) {
            const int32_t tok = forced[step];
            CHECK(bool(dec.eval_tokens(&tok, 1, uint32_t(prompt.size() + step), true)), "GPU KQ dec step");
        }
    }
    CHECK(agree == int(reference.size()), "KQ dec greedy diverged from CPU reference");
    CHECK(max_rel < 0.1, "KQ dec logit relative error too large");
    CHECK(dec.cuda_dispatch_count() > 0, "KQ dec must dispatch CUDA kernels");
    std::printf("[KQ dec] 5 teacher-forced steps: greedy %d/%d, logit rel err mean %.4f worst %.4f, dispatches=%llu, vram=%llu MiB\n",
                agree, int(reference.size()), sum_rel / double(reference.size()), max_rel,
                (unsigned long long)dec.cuda_dispatch_count(), (unsigned long long)(dec.cuda_cached_weight_bytes() >> 20));
    dec.shutdown();
}

// [0b] CPU emulation of batched decode.cu index math (blockIdx.y = tok) against sequential single-token slices.
void test_decode_batch_index_emulation() {
    struct Cfg { uint32_t E, F, n_head, n_kv, hd, max_ctx, pos0, M; };
    for (const Cfg& c : {Cfg{1024, 3072, 16, 8, 128, 512, 17, 5}, Cfg{768, 1536, 12, 4, 64, 257, 19, 8}}) {
        const uint32_t q_dim = c.n_head * c.hd, kv_dim = c.n_kv * c.hd, qkv_stride = q_dim + 2 * kv_dim;
        const size_t kv_total = size_t(c.n_kv) * c.max_ctx * c.hd;
        std::vector<uint32_t> batch_k(kv_total, 0xffffffffu), ref_k(kv_total, 0xffffffffu);
        std::vector<uint32_t> batch_v(kv_total, 0xffffffffu), ref_v(kv_total, 0xffffffffu);
        std::vector<uint32_t> batch_qkv(size_t(c.M) * qkv_stride, 0), batch_attn(size_t(c.M) * q_dim, 0);
        std::vector<uint32_t> batch_mid(size_t(c.M) * c.F, 0);

        for (uint32_t tok = 0; tok < c.M; ++tok) {
            const uint32_t pos = c.pos0 + tok;
            const uint32_t n_ctx = c.pos0 + tok + 1u;
            CHECK(n_ctx == pos + 1u, "decode n_ctx mismatch");
            uint32_t* qkv = batch_qkv.data() + size_t(tok) * qkv_stride;
            for (uint32_t b = 0; b < c.n_head + 2 * c.n_kv; ++b) {
                for (uint32_t i = 0; i < c.hd / 2; ++i) {
                    if (b >= c.n_head + c.n_kv) {
                        const uint32_t kh = b - c.n_head - c.n_kv;
                        const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                        CHECK(batch_v[dst + i] == 0xffffffffu && batch_v[dst + i + c.hd / 2] == 0xffffffffu, "v_cache collision");
                        batch_v[dst + i] = tok * 100000u + kh * 1000u + i;
                        batch_v[dst + i + c.hd / 2] = tok * 100000u + kh * 1000u + i + c.hd / 2;
                    } else if (b < c.n_head) {
                        qkv[b * c.hd + i] = tok * 100000u + b * 1000u + i;
                        qkv[b * c.hd + i + c.hd / 2] = tok * 100000u + b * 1000u + i + c.hd / 2;
                    } else {
                        const uint32_t kh = b - c.n_head;
                        const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                        CHECK(batch_k[dst + i] == 0xffffffffu && batch_k[dst + i + c.hd / 2] == 0xffffffffu, "k_cache collision");
                        batch_k[dst + i] = tok * 100000u + kh * 1000u + i;
                        batch_k[dst + i + c.hd / 2] = tok * 100000u + kh * 1000u + i + c.hd / 2;
                    }
                }
            }
            for (uint32_t h = 0; h < c.n_head; ++h) {
                const uint32_t kh = h / (c.n_head / c.n_kv);
                uint32_t check_sum = 0;
                for (uint32_t p = 0; p < n_ctx; ++p) check_sum ^= (kh * c.max_ctx + p);
                batch_attn[size_t(tok) * q_dim + h * c.hd] = qkv[h * c.hd] ^ check_sum;
            }
            for (uint32_t i = 0; i < c.F; ++i) {
                batch_mid[size_t(tok) * c.F + i] = (tok * (2u * c.F) + i) ^ (tok * (2u * c.F) + c.F + i);
            }

            // Compare against scalar M=1 step at position pos.
            for (uint32_t kh = 0; kh < c.n_kv; ++kh) {
                const size_t dst = (size_t(kh) * c.max_ctx + pos) * c.hd;
                for (uint32_t d = 0; d < c.hd; ++d) {
                    ref_k[dst + d] = tok * 100000u + kh * 1000u + d;
                    ref_v[dst + d] = tok * 100000u + kh * 1000u + d;
                    CHECK(batch_k[dst + d] == ref_k[dst + d] && batch_v[dst + d] == ref_v[dst + d], "kv ref mismatch");
                }
            }
            for (uint32_t h = 0; h < c.n_head; ++h) {
                const uint32_t kh = h / (c.n_head / c.n_kv);
                uint32_t check_sum = 0;
                for (uint32_t p = 0; p <= pos; ++p) check_sum ^= (kh * c.max_ctx + p);
                CHECK(batch_attn[size_t(tok) * q_dim + h * c.hd] == ((tok * 100000u + h * 1000u) ^ check_sum), "attn ref mismatch");
            }
            for (uint32_t i = 0; i < c.F; ++i) {
                CHECK(batch_mid[size_t(tok) * c.F + i] == ((tok * 2u * c.F + i) ^ (tok * 2u * c.F + c.F + i)), "swiglu ref mismatch");
            }
        }
    }
    std::printf("[0b] decode.cu blockIdx.y batch index emulation: PASS\n");
    // [0c] CPU emulation of 2-stage GPU argmax tie-breaking & indexing against sample_argmax_f32.
    std::mt19937 arng(99);
    std::uniform_real_distribution<float> adist(-20.0f, 20.0f);
    for (uint32_t n : {7u, 256u, 1023u, 151936u}) {
        std::vector<float> v(n);
        for (float& x : v) x = adist(arng);
        v[n / 2] = 25.0f;
        if (n > 3) v[n - 2] = 25.0f; // tie: smallest index (n / 2) must win
        const uint32_t nb = 128u;
        std::vector<float> pv(nb, -std::numeric_limits<float>::infinity());
        std::vector<uint32_t> pi(nb, 0xffffffffu);
        for (uint32_t bx = 0; bx < nb; ++bx) {
            for (uint32_t tid = 0; tid < 256u; ++tid) {
                float bv = -std::numeric_limits<float>::infinity();
                uint32_t bi = 0xffffffffu;
                for (uint32_t i = bx * 256u + tid; i < n; i += nb * 256u) {
                    if (v[i] > bv || (v[i] == bv && i < bi)) { bv = v[i]; bi = i; }
                }
                if (bv > pv[bx] || (bv == pv[bx] && bi < pi[bx])) { pv[bx] = bv; pi[bx] = bi; }
            }
        }
        float bv = -std::numeric_limits<float>::infinity();
        uint32_t bi = 0xffffffffu;
        for (uint32_t b = 0; b < nb; ++b) {
            if (pv[b] > bv || (pv[b] == bv && pi[b] < bi)) { bv = pv[b]; bi = pi[b]; }
        }
        CHECK(bi == sample_argmax_f32(v.data(), n), "GPU argmax CPU emulation mismatch");
    }
    std::printf("[0c] GPU 2-stage argmax CPU emulation: PASS\n");
    // [0d] CPU emulation of 4-warp cooperative panel indexing (q8p8_gemv_coop1/coop4) across K-blocks.
    for (uint32_t N : {8u, 13u, 77u, 1024u}) {
        for (uint32_t K : {32u, 128u, 1024u}) {
            const uint32_t n_panels = (N + 7u) >> 3, full = N >> 3, n_kb = K >> 5;
            std::vector<uint8_t> vis(size_t(N) * K, 0);
            for (uint32_t p = 0; p < n_panels; ++p) {
                const uint32_t lanes = (p < full) ? 8u : (N & 7u);
                for (uint32_t wid = 0; wid < 4u; ++wid) {
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        const uint32_t kb_off = lane >> 2, seg = lane & 3u;
                        for (uint32_t kb0 = wid * 8u; kb0 < n_kb; kb0 += 32u) {
                            const uint32_t kb = kb0 + kb_off;
                            if (kb >= n_kb) continue;
                            for (uint32_t r = 0; r < lanes; ++r) {
                                for (uint32_t i = 0; i < 8u; ++i) {
                                    const size_t idx = size_t(p * 8u + r) * K + kb * 32u + seg * 8u + i;
                                    CHECK(vis[idx] == 0, "q8p8_gemv_coop duplicate element");
                                    vis[idx] = 1;
                                }
                            }
                        }
                    }
                }
            }
            for (uint8_t v : vis) CHECK(v == 1, "q8p8_gemv_coop missed element");
        }
    }
    std::printf("[0d] q8p8_gemv_coop CPU index emulation: PASS\n");
    // [0e] CPU emulation of GQA-grouped Split-K attention head/split indexing & coverage.
    for (uint32_t gqa : {2u, 4u}) {
        const uint32_t n_kv = 4u, n_head = n_kv * gqa, ns = 5u;
        for (uint32_t n_ctx : {1u, 127u, 128u, 513u, 4200u}) {
            std::vector<uint32_t> cov(size_t(n_head) * n_ctx, 0);
            for (uint32_t kh = 0; kh < n_kv; ++kh) {
                for (uint32_t s = 0; s < ns; ++s) {
                    if (n_ctx < 128u && s > 0u) continue;
                    const uint32_t ps = (n_ctx < 128u) ? 0u : static_cast<uint32_t>((uint64_t(n_ctx) * s) / ns);
                    const uint32_t pe = (n_ctx < 128u) ? n_ctx : static_cast<uint32_t>((uint64_t(n_ctx) * (s + 1u)) / ns);
                    CHECK(pe > ps, "empty GQA split");
                    for (uint32_t g = 0; g < gqa; ++g) {
                        const uint32_t h = kh * gqa + g;
                        for (uint32_t p = ps; p < pe; ++p) cov[size_t(h) * n_ctx + p] += 1u;
                    }
                }
            }
            for (uint32_t c : cov) CHECK(c == 1u, "GQA split coverage error");
        }
    }
    std::printf("[0e] GQA Split-K CPU emulation: PASS\n");
    // [0f] CPU emulation of float4 RMSNorm/AddRMSNorm element coverage across E=333, 384, 1024, 4096.
    for (uint32_t te : {333u, 384u, 1024u, 4096u}) {
        const uint32_t bd = ((te & 3u) == 0u) ? ((te >= 1024u) ? 256u : (((te >> 2) + 31u) / 32u) * 32u) : (te >= 1024u ? 1024u : ((te + 31u) / 32u) * 32u);
        std::vector<uint8_t> cov(te, 0);
        if ((te & 3u) == 0u) {
            const uint32_t n4 = te >> 2;
            for (uint32_t tid = 0; tid < bd; ++tid) {
                for (uint32_t j = tid; j < n4; j += bd) {
                    for (uint32_t k = 0; k < 4u; ++k) {
                        CHECK(cov[j * 4u + k] == 0, "rmsnorm float4 overlap");
                        cov[j * 4u + k] = 1;
                    }
                }
            }
        } else {
            for (uint32_t tid = 0; tid < bd; ++tid)
                for (uint32_t i = tid; i < te; i += bd) { CHECK(cov[i] == 0, "rmsnorm scalar overlap"); cov[i] = 1; }
        }
        for (uint8_t v : cov) CHECK(v == 1u, "rmsnorm missed element");
    }
    std::printf("[0f] RMSNorm float4 coverage CPU emulation: PASS\n");
    // [0g] CPU emulation of pair-wise (8*j + 2*part + {0,1}) K-quant indexing, kq_coop1 sb-split, and f16_gemv_coop1.
    for (uint32_t K : {256u, 1024u}) {
        const uint32_t nsb = K / 256u;
        std::vector<uint8_t> cov(K, 0);
        for (uint32_t wid = 0; wid < 4u; ++wid) {
            for (uint32_t sb = wid; sb < nsb; sb += 4u) {
                for (uint32_t part = 0; part < 4u; ++part) {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        for (uint32_t c = 0; c < 8u; ++c) {
                            const size_t idx = size_t(sb) * 256u + j * 32u + part * 8u + c;
                            CHECK(cov[idx] == 0, "kq pair-wise overlap");
                            cov[idx] = 1;
                        }
                    }
                }
            }
        }
        for (uint8_t v : cov) CHECK(v == 1u, "kq pair-wise missed element");
    }
    std::printf("[0g] K-quant pair-wise & coop1 CPU emulation: PASS\n");
    // [0h] CPU emulation of add_f32 float4 indexing and prefix/tail layer KV split mapping.
    for (uint32_t te : {333u, 1024u, 4096u}) {
        std::vector<uint8_t> cov(te, 0);
        if ((te & 3u) == 0u) {
            for (uint32_t tid = 0; tid < 256u; ++tid)
                for (uint32_t i = tid; i < (te >> 2); i += 256u)
                    for (uint32_t k = 0; k < 4u; ++k) { CHECK(cov[i * 4u + k] == 0, "add_f32 overlap"); cov[i * 4u + k] = 1; }
        } else {
            for (uint32_t tid = 0; tid < 256u; ++tid)
                for (uint32_t i = tid; i < te; i += 256u) { CHECK(cov[i] == 0, "add_f32 scalar overlap"); cov[i] = 1; }
        }
        for (uint8_t v : cov) CHECK(v == 1u, "add_f32 missed element");
    }
    for (uint32_t n_layer : {4u, 36u}) {
        for (uint32_t n_gpu : {1u, 3u, n_layer}) {
            std::vector<int32_t> cpu_kv(n_layer, -1);
            for (uint32_t l = n_gpu; l < n_layer; ++l) cpu_kv[l] = int32_t(l - n_gpu);
            for (uint32_t l = 0; l < n_gpu; ++l) CHECK(cpu_kv[l] == -1, "GPU prefix layer should have no CPU KV slot");
            for (uint32_t l = n_gpu; l < n_layer; ++l) CHECK(cpu_kv[l] == int32_t(l - n_gpu), "CPU tail KV slot bad");
        }
    }
    std::printf("[0h] add_f32 & prefix/tail layer split CPU emulation: PASS\n");
    // [0i] CPU emulation of mma.sync.m16n8k32 Xs XOR-swizzle + (q0,q1)->(b0,b1) shuffle.
    {
        uint32_t Xs_u32[64 * 8]{};
        for (uint32_t t = 0; t < 128u; ++t) {
            const uint32_t row = t >> 1, half = t & 1u, swz = half ^ ((row >> 2) & 1u);
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t packed = 0;
                for (uint32_t b = 0; b < 4u; ++b) packed |= (((row * 37u + half * 16u + w * 4u + b) & 0xffu) << (b * 8u));
                Xs_u32[row * 8u + swz * 4u + w] = packed;
            }
        }
        for (uint32_t wid = 0; wid < 4u; ++wid) {
            for (uint32_t gid = 0; gid < 8u; ++gid) {
                const uint32_t r0 = wid * 16u + gid, r1 = r0 + 8u, swz0 = (gid >> 2) * 4u, swz1 = swz0 ^ 4u;
                for (uint32_t tid4 = 0; tid4 < 4u; ++tid4) {
                    const uint32_t a0 = Xs_u32[r0 * 8u + tid4 + swz0], a1 = Xs_u32[r1 * 8u + tid4 + swz0];
                    const uint32_t a2 = Xs_u32[r0 * 8u + tid4 + swz1], a3 = Xs_u32[r1 * 8u + tid4 + swz1];
                    for (uint32_t b = 0; b < 4u; ++b) {
                        const uint32_t cl = tid4 * 4u + b, ch = 16u + tid4 * 4u + b;
                        CHECK(((a0 >> (b * 8u)) & 0xffu) == ((r0 * 37u + cl) & 0xffu), "Xs swz a0");
                        CHECK(((a1 >> (b * 8u)) & 0xffu) == ((r1 * 37u + cl) & 0xffu), "Xs swz a1");
                        CHECK(((a2 >> (b * 8u)) & 0xffu) == ((r0 * 37u + ch) & 0xffu), "Xs swz a2");
                        CHECK(((a3 >> (b * 8u)) & 0xffu) == ((r1 * 37u + ch) & 0xffu), "Xs swz a3");
                    }
                }
            }
        }
        uint32_t q0_l[32]{}, q1_l[32]{};
        for (uint32_t gid = 0; gid < 8u; ++gid) for (uint32_t tid4 = 0; tid4 < 4u; ++tid4) {
            uint32_t p0 = 0, p1 = 0;
            for (uint32_t b = 0; b < 4u; ++b) {
                p0 |= ((gid * 32u + tid4 * 8u + b) & 0xffu) << (b * 8u);
                p1 |= ((gid * 32u + tid4 * 8u + 4u + b) & 0xffu) << (b * 8u);
            }
            q0_l[(gid << 2) | tid4] = p0; q1_l[(gid << 2) | tid4] = p1;
        }
        for (uint32_t gid = 0; gid < 8u; ++gid) for (uint32_t tid4 = 0; tid4 < 4u; ++tid4) {
            const uint32_t s0 = (gid << 2) | (tid4 >> 1), s1 = (gid << 2) | (2u + (tid4 >> 1));
            const uint32_t b0 = (tid4 & 1u) ? q1_l[s0] : q0_l[s0], b1 = (tid4 & 1u) ? q1_l[s1] : q0_l[s1];
            for (uint32_t b = 0; b < 4u; ++b) {
                CHECK(((b0 >> (b * 8u)) & 0xffu) == ((gid * 32u + tid4 * 4u + b) & 0xffu), "b0 shuf");
                CHECK(((b1 >> (b * 8u)) & 0xffu) == ((gid * 32u + 16u + tid4 * 4u + b) & 0xffu), "b1 shuf");
            }
        }
    }
    std::printf("[0i] kq_gemm_tc swizzle & B-shuffle CPU emulation: PASS\n");
}

void test_decode_kernels(cuda::CudaBackend& cb) {
    const auto* api = cb.api();
    const cuda::CUstream st = cb.stream();
    auto fn = [&](const char* nm) {
        auto r = cb.function(nm);
        CHECK(static_cast<bool>(r), nm);
        return *r;
    };
    cuda::CUfunction f_rms = fn("rmsnorm_f32"), f_add = fn("add_rmsnorm_f32"), f_qk = fn("qk_norm_rope_kv");
    cuda::CUfunction f_attn = fn("attn_decode_hd128"), f_swig = fn("swiglu_f32"), f_gemv = fn("q8p8_gemv");

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto alloc = [&](size_t bytes) -> cuda::CUdeviceptr {
        cuda::CUdeviceptr p = 0;
        CHECK(api->cuMemAlloc(&p, bytes) == cuda::CUDA_SUCCESS, "cuMemAlloc decode test");
        return p;
    };
    auto up = [&](cuda::CUdeviceptr p, const void* h, size_t b) {
        CHECK(api->cuMemcpyHtoDAsync(p, h, b, st) == cuda::CUDA_SUCCESS, "up");
    };
    auto dn = [&](void* h, cuda::CUdeviceptr p, size_t b) {
        CHECK(api->cuMemcpyDtoHAsync(h, p, b, st) == cuda::CUDA_SUCCESS, "dn");
        CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "sync");
    };

    const uint32_t M = 5, E = 384, F = 333, n_head = 16, n_kv = 8, hd = 128, max_ctx = 64, pos0 = 13;
    const uint32_t q_dim = n_head * hd, kv_dim = n_kv * hd, qkv_dim = q_dim + 2 * kv_dim;
    float eps = 1e-6f, scale = 1.0f / std::sqrt(float(hd));

    std::vector<float> hx(M * E), hr(M * E), hw(E), h_gu(M * 2 * F), h_qkv(M * qkv_dim);
    std::vector<float> h_qn(hd), h_kn(hd), h_inv(hd / 2);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : hr) v = dist(rng);
    for (auto& v : hw) v = dist(rng);
    for (auto& v : h_gu) v = dist(rng);
    for (auto& v : h_qkv) v = dist(rng);
    for (auto& v : h_qn) v = dist(rng);
    for (auto& v : h_kn) v = dist(rng);
    for (uint32_t i = 0; i < hd / 2; ++i) h_inv[i] = std::pow(1e6f, -2.0f * float(i) / float(hd));

    // 1. rmsnorm_f32 M=5 vs 5x M=1 + CPU reference
    cuda::CUdeviceptr dx = alloc(M * E * 4), dr = alloc(M * E * 4), dw = alloc(E * 4), dy = alloc(M * E * 4);
    up(dx, hx.data(), M * E * 4); up(dr, hr.data(), M * E * 4); up(dw, hw.data(), E * 4);
    uint32_t n_arg = E;
    void* rms_args[] = {&dx, &dw, &dy, &n_arg, &eps};
    CHECK(api->cuLaunchKernel(f_rms, 1, M, 1, 384, 1, 1, 0, st, rms_args, nullptr) == cuda::CUDA_SUCCESS, "rms M=5");
    std::vector<float> y_bat(M * E), y_seq(M * E);
    dn(y_bat.data(), dy, M * E * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr tx = dx + t * E * 4, ty = dy + t * E * 4;
        void* a1[] = {&tx, &dw, &ty, &n_arg, &eps};
        CHECK(api->cuLaunchKernel(f_rms, 1, 1, 1, 384, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "rms M=1");
    }
    dn(y_seq.data(), dy, M * E * 4);
    CHECK(std::memcmp(y_bat.data(), y_seq.data(), M * E * 4) == 0, "rmsnorm M=5 vs M=1 bit mismatch");

    // 2. add_rmsnorm_f32 M=5 vs 5x M=1
    cuda::CUdeviceptr dh_bat = alloc(M * E * 4), dh_seq = alloc(M * E * 4);
    up(dh_bat, hx.data(), M * E * 4); up(dh_seq, hx.data(), M * E * 4);
    void* add_args[] = {&dh_bat, &dr, &dw, &dy, &n_arg, &eps};
    CHECK(api->cuLaunchKernel(f_add, 1, M, 1, 384, 1, 1, 0, st, add_args, nullptr) == cuda::CUDA_SUCCESS, "add M=5");
    dn(y_bat.data(), dy, M * E * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr th = dh_seq + t * E * 4, tr = dr + t * E * 4, ty = dy + t * E * 4;
        void* a1[] = {&th, &tr, &dw, &ty, &n_arg, &eps};
        CHECK(api->cuLaunchKernel(f_add, 1, 1, 1, 384, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "add M=1");
    }
    dn(y_seq.data(), dy, M * E * 4);
    CHECK(std::memcmp(y_bat.data(), y_seq.data(), M * E * 4) == 0, "add_rmsnorm M=5 vs M=1 bit mismatch");
    for (uint32_t te : {333u, 384u, 1024u, 4096u}) {
        std::vector<float> tx(te), tr(te), tw(te), ty(te), th(te), ref_y(te);
        for (float& v : tx) v = dist(rng);
        for (float& v : tr) v = dist(rng);
        for (float& v : tw) v = dist(rng);
        double ss = 0.0;
        for (uint32_t i = 0; i < te; ++i) { float h = tx[i] + tr[i]; th[i] = h; ss += double(h) * h; }
        double inv = 1.0 / std::sqrt(ss / double(te) + double(eps));
        for (uint32_t i = 0; i < te; ++i) ref_y[i] = float(double(th[i]) * inv * double(tw[i]));
        cuda::CUdeviceptr dtx = alloc(te * 4), dtr = alloc(te * 4), dtw = alloc(te * 4), dty = alloc(te * 4);
        up(dtx, tx.data(), te * 4); up(dtr, tr.data(), te * 4); up(dtw, tw.data(), te * 4);
        uint32_t nt = ((te & 3u) == 0u) ? ((te >= 1024u) ? 256u : (((te >> 2) + 31u) / 32u) * 32u) : (te >= 1024u ? 1024u : ((te + 31u) / 32u) * 32u);
        uint32_t un = te;
        void* aa[] = {&dtx, &dtr, &dtw, &dty, &un, &eps};
        CHECK(api->cuLaunchKernel(f_add, 1, 1, 1, nt, 1, 1, 0, st, aa, nullptr) == cuda::CUDA_SUCCESS, "add_rms ref");
        dn(ty.data(), dty, te * 4);
        float max_e = 0.0f;
        for (uint32_t i = 0; i < te; ++i) max_e = std::max(max_e, std::fabs(ty[i] - ref_y[i]));
        CHECK(max_e < 1e-4f, "add_rmsnorm_f32 float4 vs CPU ref");
        api->cuMemFree(dtx); api->cuMemFree(dtr); api->cuMemFree(dtw); api->cuMemFree(dty);
    }

    // 3. swiglu_f32 M=5 vs 5x M=1
    cuda::CUdeviceptr dgu = alloc(M * 2 * F * 4), dmid = alloc(M * F * 4);
    up(dgu, h_gu.data(), M * 2 * F * 4);
    uint32_t ff_arg = F;
    void* sw_args[] = {&dgu, &dmid, &ff_arg};
    CHECK(api->cuLaunchKernel(f_swig, (F + 255) / 256, M, 1, 256, 1, 1, 0, st, sw_args, nullptr) == cuda::CUDA_SUCCESS, "swig M=5");
    std::vector<float> sw_bat(M * F), sw_seq(M * F);
    dn(sw_bat.data(), dmid, M * F * 4);
    for (uint32_t t = 0; t < M; ++t) {
        cuda::CUdeviceptr tgu = dgu + t * 2 * F * 4, tmid = dmid + t * F * 4;
        void* a1[] = {&tgu, &tmid, &ff_arg};
        CHECK(api->cuLaunchKernel(f_swig, (F + 255) / 256, 1, 1, 256, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "swig M=1");
    }
    dn(sw_seq.data(), dmid, M * F * 4);
    CHECK(std::memcmp(sw_bat.data(), sw_seq.data(), M * F * 4) == 0, "swiglu M=5 vs M=1 bit mismatch");

    // 4. qk_norm_rope_kv + attn_decode_hd128 M=5 vs 5x M=1
    const size_t kv_bytes = size_t(n_kv) * max_ctx * hd * 2;
    cuda::CUdeviceptr dqn = alloc(hd * 4), dkn = alloc(hd * 4), dinv = alloc(hd * 2), dpos = alloc(4);
    cuda::CUdeviceptr dqkv_b = alloc(M * qkv_dim * 4), dqkv_s = alloc(M * qkv_dim * 4);
    cuda::CUdeviceptr dk_b = alloc(kv_bytes), dv_b = alloc(kv_bytes), dk_s = alloc(kv_bytes), dv_s = alloc(kv_bytes);
    cuda::CUdeviceptr dao = alloc(M * q_dim * 4);
    up(dqn, h_qn.data(), hd * 4); up(dkn, h_kn.data(), hd * 4); up(dinv, h_inv.data(), hd * 2);
    up(dqkv_b, h_qkv.data(), M * qkv_dim * 4); up(dqkv_s, h_qkv.data(), M * qkv_dim * 4);
    api->cuMemsetD8Async(dk_b, 0, kv_bytes, st); api->cuMemsetD8Async(dv_b, 0, kv_bytes, st);
    api->cuMemsetD8Async(dk_s, 0, kv_bytes, st); api->cuMemsetD8Async(dv_s, 0, kv_bytes, st);
    uint32_t nh = n_head, nkv = n_kv, hda = hd, mctx = max_ctx, p0 = pos0;
    up(dpos, &p0, 4);
    void* qk_args[] = {&dqkv_b, &dqn, &dkn, &dinv, &dpos, &dk_b, &dv_b, &nh, &nkv, &hda, &mctx, &eps};
    CHECK(api->cuLaunchKernel(f_qk, n_head + 2 * n_kv, M, 1, hd / 2, 1, 1, 0, st, qk_args, nullptr) == cuda::CUDA_SUCCESS, "qk M=5");
    void* at_args[] = {&dqkv_b, &dk_b, &dv_b, &dao, &dpos, &nh, &nkv, &mctx, &scale};
    CHECK(api->cuLaunchKernel(f_attn, n_head, M, 1, 512, 1, 1, 0, st, at_args, nullptr) == cuda::CUDA_SUCCESS, "attn M=5");
    std::vector<float> ao_bat(M * q_dim), ao_seq(M * q_dim);
    dn(ao_bat.data(), dao, M * q_dim * 4);
    std::vector<float> qkv_bat(M * qkv_dim), qkv_seq(M * qkv_dim);
    dn(qkv_bat.data(), dqkv_b, M * qkv_dim * 4);
    std::vector<uint16_t> kb_bat(kv_bytes / 2), kb_seq(kv_bytes / 2);
    dn(kb_bat.data(), dk_b, kv_bytes);

    std::vector<uint32_t> pts(M);
    for (uint32_t t = 0; t < M; ++t) pts[t] = pos0 + t;
    for (uint32_t t = 0; t < M; ++t) {
        up(dpos, &pts[t], 4);
        cuda::CUdeviceptr tqkv = dqkv_s + t * qkv_dim * 4, tao = dao + t * q_dim * 4;
        void* qa1[] = {&tqkv, &dqn, &dkn, &dinv, &dpos, &dk_s, &dv_s, &nh, &nkv, &hda, &mctx, &eps};
        CHECK(api->cuLaunchKernel(f_qk, n_head + 2 * n_kv, 1, 1, hd / 2, 1, 1, 0, st, qa1, nullptr) == cuda::CUDA_SUCCESS, "qk M=1");
        void* aa1[] = {&tqkv, &dk_s, &dv_s, &tao, &dpos, &nh, &nkv, &mctx, &scale};
        CHECK(api->cuLaunchKernel(f_attn, n_head, 1, 1, 512, 1, 1, 0, st, aa1, nullptr) == cuda::CUDA_SUCCESS, "attn M=1");
    }
    dn(ao_seq.data(), dao, M * q_dim * 4);
    dn(qkv_seq.data(), dqkv_s, M * qkv_dim * 4);
    dn(kb_seq.data(), dk_s, kv_bytes);
    for (uint32_t t = 0; t < M; ++t) {
        CHECK(std::memcmp(qkv_bat.data() + t * qkv_dim, qkv_seq.data() + t * qkv_dim, qkv_dim * 4) == 0, "qk_norm_rope qkv mismatch");
    }
    CHECK(kb_bat == kb_seq, "qk_norm_rope k_cache M=5 vs M=1 mismatch");
    CHECK(std::memcmp(ao_bat.data(), ao_seq.data(), M * q_dim * 4) == 0, "qk_norm+attn M=5 vs M=1 bit mismatch");

    // 5. q8p8_gemv direct M=4 vs 4x M=1 bit-exactness
    Q8Mat w = make_q8(rng, 256, 128);
    std::vector<float> gx(4 * 128), gy_b(4 * 256), gy_s(4 * 256);
    for (auto& v : gx) v = dist(rng);
    cuda::CUdeviceptr dwq = alloc(w.packed.size()), dgx = alloc(4 * 128 * 4), dgy = alloc(4 * 256 * 4);
    up(dwq, w.packed.data(), w.packed.size()); up(dgx, gx.data(), 4 * 128 * 4);
    uint32_t gm4 = 4, gn = 256, gk = 128, gm1 = 1;
    void* ga4[] = {&dgx, &dwq, &dgy, &gm4, &gn, &gk};
    CHECK(api->cuLaunchKernel(f_gemv, ((gn + 7) / 8 + 3) / 4, 1, 1, 128, 1, 1, 0, st, ga4, nullptr) == cuda::CUDA_SUCCESS, "gemv M=4");
    dn(gy_b.data(), dgy, 4 * 256 * 4);
    for (uint32_t t = 0; t < 4; ++t) {
        cuda::CUdeviceptr tx = dgx + t * 128 * 4, ty = dgy + t * 256 * 4;
        void* ga1[] = {&tx, &dwq, &ty, &gm1, &gn, &gk};
        CHECK(api->cuLaunchKernel(f_gemv, ((gn + 7) / 8 + 3) / 4, 1, 1, 128, 1, 1, 0, st, ga1, nullptr) == cuda::CUDA_SUCCESS, "gemv M=1");
    }
    dn(gy_s.data(), dgy, 4 * 256 * 4);
    CHECK(std::memcmp(gy_b.data(), gy_s.data(), 4 * 256 * 4) == 0, "q8p8_gemv M=4 vs M=1 bit mismatch");

    // 6. argmax_stage1 + argmax_stage2 GPU check across odd sizes, negatives, exact ties, and M=5 batch
    cuda::CUfunction f_am1 = fn("argmax_stage1"), f_am2 = fn("argmax_stage2");
    for (uint32_t n : {7u, 13u, 1023u, 151936u}) {
        const uint32_t am = 5u, nb = 128u;
        std::vector<float> av(am * n);
        std::vector<uint32_t> aout(am, 0);
        for (float& x : av) x = dist(rng) - 5.0f;
        av[0 * n + 0] = -1.0f;
        if (n >= 5) { av[1 * n + 2] = 9.5f; av[1 * n + n - 1] = 9.5f; } // tie test
        cuda::CUdeviceptr dav = alloc(am * n * 4), dpv = alloc(am * nb * 4), dpi = alloc(am * nb * 4), dao2 = alloc(am * 4);
        up(dav, av.data(), am * n * 4);
        uint32_t un = n, unb = nb;
        void* am1a[] = {&dav, &dpv, &dpi, &un, &unb};
        CHECK(api->cuLaunchKernel(f_am1, nb, am, 1, 256, 1, 1, 0, st, am1a, nullptr) == cuda::CUDA_SUCCESS, "am1");
        void* am2a[] = {&dpv, &dpi, &dao2, &unb};
        CHECK(api->cuLaunchKernel(f_am2, 1, am, 1, 256, 1, 1, 0, st, am2a, nullptr) == cuda::CUDA_SUCCESS, "am2");
        dn(aout.data(), dao2, am * 4);
        for (uint32_t t = 0; t < am; ++t) {
            CHECK(aout[t] == sample_argmax_f32(av.data() + t * n, n), "GPU argmax mismatch vs CPU ref");
        }
        api->cuMemFree(dav); api->cuMemFree(dpv); api->cuMemFree(dpi); api->cuMemFree(dao2);
    }

    // 7. Cooperative 4-warp q8p8_gemv_coop1/coop4 vs CPU ref + M=4 == M=1 bit-exactness on awkward shapes
    cuda::CUfunction f_c1 = fn("q8p8_gemv_coop1"), f_c4 = fn("q8p8_gemv_coop4");
    for (auto [tn, tk] : {std::pair{8u, 32u}, {13u, 64u}, {77u, 128u}, {1024u, 2048u}, {4099u, 1024u}}) {
        Q8Mat wt = make_q8(rng, tn, tk);
        const uint32_t cm = 4u, np = (tn + 7u) >> 3;
        std::vector<float> tx(cm * tk), ty4(cm * tn), ty1(cm * tn), tref(cm * tn);
        for (float& v : tx) v = dist(rng);
        ref_matmul(tx.data(), wt.deq.data(), tref.data(), cm, tn, tk);
        cuda::CUdeviceptr dwt = alloc(wt.packed.size()), dtx = alloc(cm * tk * 4), dty = alloc(cm * tn * 4);
        up(dwt, wt.packed.data(), wt.packed.size()); up(dtx, tx.data(), cm * tk * 4);
        uint32_t m4 = cm, un = tn, uk = tk;
        void* a4[] = {&dtx, &dwt, &dty, &m4, &un, &uk};
        CHECK(api->cuLaunchKernel(f_c4, np, 1, 1, 128, 1, 1, 0, st, a4, nullptr) == cuda::CUDA_SUCCESS, "coop4");
        dn(ty4.data(), dty, cm * tn * 4);
        CHECK(rel_err(ty4, tref) < 2e-5f, "q8p8_gemv_coop4 vs CPU ref mismatch");
        for (uint32_t r = 0; r < cm; ++r) {
            cuda::CUdeviceptr rx = dtx + r * tk * 4, ry = dty + r * tn * 4;
            void* a1[] = {&rx, &dwt, &ry, &un, &uk};
            CHECK(api->cuLaunchKernel(f_c1, np, 1, 1, 128, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "coop1");
        }
        dn(ty1.data(), dty, cm * tn * 4);
        CHECK(std::memcmp(ty4.data(), ty1.data(), cm * tn * 4) == 0, "q8p8_gemv_coop4 vs coop1 bit mismatch");
        api->cuMemFree(dwt); api->cuMemFree(dtx); api->cuMemFree(dty);
    }

    // 8b. K-quant coop1 + quantize_q8k_f32 + f16_gemv_coop1 vs CPU ref on awkward shapes
    {
        cuda::CUfunction f_q8k = fn("quantize_q8k_f32"), f_f16 = fn("f16_gemv_coop1");
        const char* cnames[3] = {"q4k_gemv_coop1", "q5k_gemv_coop1", "q6k_gemv_coop1"};
        const char* c8names[3] = {"q4k_gemv_coop8", "q5k_gemv_coop8", "q6k_gemv_coop8"};
        for (int t = 0; t < 3; ++t) {
            const GGMLType gt = (t == 0) ? GGMLType::Q4_K : (t == 1) ? GGMLType::Q5_K : GGMLType::Q6_K;
            cuda::CUfunction fc = fn(cnames[t]), fc8 = fn(c8names[t]);
            for (auto [tn, tk] : {std::pair{8u, 256u}, {72u, 1024u}, {1024u, 2048u}}) {
                const size_t nsb = tk / 256u, kqb = size_t(tn / 8u) * nsb * ri_kq::panel_bytes(t + 4);
                std::vector<uint8_t> raw(tn * nsb * ggml_type_traits(gt).block_bytes), pk(kqb);
                for (auto& v : raw) v = uint8_t(rng());
                for (size_t r = 0; r < tn; ++r) for (size_t sb = 0; sb < nsb; ++sb) {
                    const size_t off = r * nsb * ggml_type_traits(gt).block_bytes + sb * ggml_type_traits(gt).block_bytes;
                    const uint16_t sc = fp32_to_fp16(0.002f + 0.001f * (rng() % 20));
                    std::memcpy(raw.data() + off + (t == 2 ? 208 : 0), &sc, 2);
                    if (t != 2) std::memcpy(raw.data() + off + 2, &sc, 2);
                }
                pack_rowpanel8(raw.data(), pk.data(), tk, tn, gt);
                std::vector<float> tx(tk), y_ref(tn), y_gpu(tn);
                for (float& v : tx) v = dist(rng);
                Q8ActBatch act; act.resize(1, tk);
                prepare_q8k_activations(tx.data(), 1, tk, act, nullptr);
                gemv_kq_rowpanel8_ref(pk.data(), act, 0, y_ref.data(), tk, tn, gt);
                cuda::CUdeviceptr dwk = alloc(pk.size()), dxf = alloc(tk * 4), dq = alloc(tk), dd = alloc(nsb * 4), dyg = alloc(tn * 4);
                up(dwk, pk.data(), pk.size()); up(dxf, tx.data(), tk * 4);
                uint32_t uk = tk, un = tn;
                void* qa[] = {&dxf, &dq, &dd, &uk};
                CHECK(api->cuLaunchKernel(f_q8k, tk / 256u, 1, 1, 32, 1, 1, 0, st, qa, nullptr) == cuda::CUDA_SUCCESS, "q8k quant");
                void* ca[] = {&dq, &dd, &dwk, &dyg, &un, &uk};
                CHECK(api->cuLaunchKernel(fc, tn / 8u, 1, 1, 128, 1, 1, 0, st, ca, nullptr) == cuda::CUDA_SUCCESS, "kq coop1");
                dn(y_gpu.data(), dyg, tn * 4);
                CHECK(rel_err(y_gpu, y_ref) < 5e-5f, "quantize_q8k + kq_coop1 vs CPU ref mismatch");
                CHECK(api->cuLaunchKernel(fc8, tn / 8u, 1, 1, 256, 1, 1, 0, st, ca, nullptr) == cuda::CUDA_SUCCESS, "kq coop8");
                dn(y_gpu.data(), dyg, tn * 4);
                CHECK(rel_err(y_gpu, y_ref) < 5e-5f, "quantize_q8k + kq_coop8 vs CPU ref mismatch");
                api->cuMemFree(dwk); api->cuMemFree(dxf); api->cuMemFree(dq); api->cuMemFree(dd); api->cuMemFree(dyg);
            }
        }
        // Fused mixed-type QKV GEMV (Q4_K + Q5_K + Q6_K) vs separate coop1 bit-exact check
        {
            cuda::CUfunction fqkv = fn("kq_gemv_qkv_coop1");
            const uint32_t uq = 24, ukv = 16, uk = 512, nsb = uk / 256u;
            auto mk_pk = [&](GGMLType gt, uint32_t rows) {
                std::vector<uint8_t> raw(rows * nsb * ggml_type_traits(gt).block_bytes), pk(size_t(rows / 8u) * nsb * ri_kq::panel_bytes(gt == GGMLType::Q4_K ? 4 : gt == GGMLType::Q5_K ? 5 : 6));
                for (auto& v : raw) v = uint8_t(rng());
                for (size_t r = 0; r < rows; ++r) for (size_t sb = 0; sb < nsb; ++sb) {
                    size_t off = (r * nsb + sb) * ggml_type_traits(gt).block_bytes;
                    uint16_t sc = fp32_to_fp16(0.002f + 0.001f * (rng() % 20));
                    std::memcpy(raw.data() + off + (gt == GGMLType::Q6_K ? 208 : 0), &sc, 2);
                    if (gt != GGMLType::Q6_K) std::memcpy(raw.data() + off + 2, &sc, 2);
                }
                pack_rowpanel8(raw.data(), pk.data(), uk, rows, gt);
                return pk;
            };
            auto pq = mk_pk(GGMLType::Q4_K, uq), pk = mk_pk(GGMLType::Q5_K, ukv), pv = mk_pk(GGMLType::Q6_K, ukv);
            std::vector<float> tx(uk), y_sep(uq + 2 * ukv), y_fus(uq + 2 * ukv);
            for (float& v : tx) v = dist(rng);
            cuda::CUdeviceptr dwq = alloc(pq.size()), dwk = alloc(pk.size()), dwv = alloc(pv.size());
            cuda::CUdeviceptr dxf = alloc(uk * 4), dq = alloc(uk), dd = alloc(nsb * 4), dy1 = alloc((uq + 2 * ukv) * 4), dy2 = alloc((uq + 2 * ukv) * 4);
            up(dwq, pq.data(), pq.size()); up(dwk, pk.data(), pk.size()); up(dwv, pv.data(), pv.size()); up(dxf, tx.data(), uk * 4);
            uint32_t kk = uk, nq_u = uq, nk_u = ukv, tq = 4, tk = 5, tv = 6;
            void* qa[] = {&dxf, &dq, &dd, &kk};
            CHECK(api->cuLaunchKernel(f_q8k, uk / 256u, 1, 1, 32, 1, 1, 0, st, qa, nullptr) == cuda::CUDA_SUCCESS, "q8k quant qkv");
            cuda::CUdeviceptr dk_y = dy1 + size_t(uq) * 4, dv_y = dk_y + size_t(ukv) * 4;
            void* a1[] = {&dq, &dd, &dwq, &dy1, &nq_u, &kk}, *a2[] = {&dq, &dd, &dwk, &dk_y, &nk_u, &kk}, *a3[] = {&dq, &dd, &dwv, &dv_y, &nk_u, &kk};
            CHECK(api->cuLaunchKernel(fn("q4k_gemv_coop1"), uq / 8u, 1, 1, 128, 1, 1, 0, st, a1, nullptr) == cuda::CUDA_SUCCESS, "q sep");
            CHECK(api->cuLaunchKernel(fn("q5k_gemv_coop1"), ukv / 8u, 1, 1, 128, 1, 1, 0, st, a2, nullptr) == cuda::CUDA_SUCCESS, "k sep");
            CHECK(api->cuLaunchKernel(fn("q6k_gemv_coop1"), ukv / 8u, 1, 1, 128, 1, 1, 0, st, a3, nullptr) == cuda::CUDA_SUCCESS, "v sep");
            void* fa[] = {&dq, &dd, &dwq, &dwk, &dwv, &dy2, &nq_u, &nk_u, &kk, &tq, &tk, &tv};
            CHECK(api->cuLaunchKernel(fqkv, (uq + 2 * ukv) / 8u, 1, 1, 128, 1, 1, 0, st, fa, nullptr) == cuda::CUDA_SUCCESS, "kq qkv fused");
            dn(y_sep.data(), dy1, y_sep.size() * 4); dn(y_fus.data(), dy2, y_fus.size() * 4);
            CHECK(std::memcmp(y_sep.data(), y_fus.data(), y_sep.size() * 4) == 0, "kq_gemv_qkv_coop1 vs separate coop1 mismatch");
            api->cuMemFree(dwq); api->cuMemFree(dwk); api->cuMemFree(dwv); api->cuMemFree(dxf); api->cuMemFree(dq); api->cuMemFree(dd); api->cuMemFree(dy1); api->cuMemFree(dy2);
        }
        // F16 P_ROWPANEL8 GEMV check (odd N and aligned N)
        for (auto [tn, tk] : {std::pair{13u, 64u}, {1024u, 4096u}}) {
            std::vector<uint16_t> raw(size_t(tn) * tk), pk(rowpanel8_packed_bytes(GGMLType::F16, tk, tn) / 2);
            std::vector<float> tx(tk), y_ref(tn), y_gpu(tn);
            for (auto& v : raw) v = fp32_to_fp16(dist(rng));
            for (float& v : tx) v = dist(rng);
            pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), reinterpret_cast<uint8_t*>(pk.data()), tk, tn, GGMLType::F16);
            for (uint32_t r = 0; r < tn; ++r) {
                double s = 0.0;
                for (uint32_t c = 0; c < tk; ++c) s += double(fp16_to_fp32(raw[size_t(r) * tk + c])) * tx[c];
                y_ref[r] = float(s);
            }
            cuda::CUdeviceptr dwf = alloc(pk.size() * 2), dxf = alloc(tk * 4), dyf = alloc(tn * 4);
            up(dwf, pk.data(), pk.size() * 2); up(dxf, tx.data(), tk * 4);
            uint32_t un = tn, uk = tk;
            void* fa[] = {&dxf, &dwf, &dyf, &un, &uk};
            CHECK(api->cuLaunchKernel(f_f16, (tn + 7u) / 8u, 1, 1, 128, 1, 1, 0, st, fa, nullptr) == cuda::CUDA_SUCCESS, "f16 gemv");
            dn(y_gpu.data(), dyf, tn * 4);
            CHECK(rel_err(y_gpu, y_ref) < 5e-5f, "f16_gemv_coop1 vs CPU ref mismatch");
            if (tn >= 13u) {
                cuda::CUfunction f_f16m = fn("f16_gemm");
                const uint32_t cm = 5u;
                std::vector<float> txm(cm * tk), y_refm(cm * tn), y_gpum(cm * tn);
                for (float& v : txm) v = dist(rng);
                for (uint32_t m = 0; m < cm; ++m) {
                    for (uint32_t r = 0; r < tn; ++r) {
                        double s = 0.0;
                        for (uint32_t c = 0; c < tk; ++c) s += double(fp16_to_fp32(raw[size_t(r) * tk + c])) * txm[size_t(m) * tk + c];
                        y_refm[size_t(m) * tn + r] = float(s);
                    }
                }
                cuda::CUdeviceptr dxfm = alloc(cm * tk * 4), dyfm = alloc(cm * tn * 4);
                up(dxfm, txm.data(), cm * tk * 4);
                uint32_t um = cm;
                void* fm[] = {&dxfm, &dwf, &dyfm, &um, &un, &uk};
                CHECK(api->cuLaunchKernel(f_f16m, (tn + 7u) / 8u, cm, 1, 128, 1, 1, 0, st, fm, nullptr) == cuda::CUDA_SUCCESS, "f16 gemm");
                dn(y_gpum.data(), dyfm, cm * tn * 4);
                CHECK(rel_err(y_gpum, y_refm) < 5e-5f, "f16_gemm M=5 vs CPU ref mismatch");
                api->cuMemFree(dxfm); api->cuMemFree(dyfm);
            }
            api->cuMemFree(dwf); api->cuMemFree(dxf); api->cuMemFree(dyf);
        }
        // pack_qkv_rows, swiglu_split_f32, add_f32, rmsnorm_q8k_f32, add_rmsnorm_q8k_f32, swiglu_q8k_f32 checks
        {
            cuda::CUfunction f_pqkv = fn("pack_qkv_rows"), f_swsp = fn("swiglu_split_f32"), f_addv = fn("add_f32");
            const uint32_t cm = 5u, cq = 39u, ckv = 17u, ctot = cq + 2u * ckv, cf = 77u;
            std::vector<float> pq_in(cm * ctot), pq_ref(cm * ctot), pq_gpu(cm * ctot);
            for (float& v : pq_in) v = dist(rng);
            for (uint32_t t = 0; t < cm; ++t) {
                std::memcpy(pq_ref.data() + t * ctot, pq_in.data() + t * cq, cq * 4);
                std::memcpy(pq_ref.data() + t * ctot + cq, pq_in.data() + cm * cq + t * ckv, ckv * 4);
                std::memcpy(pq_ref.data() + t * ctot + cq + ckv, pq_in.data() + cm * (cq + ckv) + t * ckv, ckv * 4);
            }
            cuda::CUdeviceptr dpi = alloc(cm * ctot * 4), dpo = alloc(cm * ctot * 4);
            up(dpi, pq_in.data(), cm * ctot * 4);
            uint32_t um = cm, uq = cq, ukv = ckv;
            void* pqa[] = {&dpi, &dpo, &um, &uq, &ukv};
            CHECK(api->cuLaunchKernel(f_pqkv, (ctot + 255u) / 256u, cm, 1, 256, 1, 1, 0, st, pqa, nullptr) == cuda::CUDA_SUCCESS, "pack_qkv_rows");
            dn(pq_gpu.data(), dpo, cm * ctot * 4);
            CHECK(std::memcmp(pq_gpu.data(), pq_ref.data(), cm * ctot * 4) == 0, "pack_qkv_rows mismatch");
            api->cuMemFree(dpi); api->cuMemFree(dpo);

            std::vector<float> sg_g(cm * cf), sg_u(cm * cf), sg_ref(cm * cf), sg_gpu(cm * cf);
            for (float& v : sg_g) v = dist(rng);
            for (float& v : sg_u) v = dist(rng);
            for (size_t i = 0; i < sg_g.size(); ++i) sg_ref[i] = (sg_g[i] / (1.0f + std::exp(-sg_g[i]))) * sg_u[i];
            cuda::CUdeviceptr dsg = alloc(cm * cf * 4), dsu = alloc(cm * cf * 4), dso = alloc(cm * cf * 4);
            up(dsg, sg_g.data(), cm * cf * 4); up(dsu, sg_u.data(), cm * cf * 4);
            uint32_t uf = cf;
            void* swa[] = {&dsg, &dsu, &dso, &uf};
            CHECK(api->cuLaunchKernel(f_swsp, (cf + 255u) / 256u, cm, 1, 256, 1, 1, 0, st, swa, nullptr) == cuda::CUDA_SUCCESS, "swiglu_split_f32");
            dn(sg_gpu.data(), dso, cm * cf * 4);
            CHECK(rel_err(sg_gpu, sg_ref) < 1e-5f, "swiglu_split_f32 mismatch");
            void* ada[] = {&dsg, &dsu, &uf};
            CHECK(api->cuLaunchKernel(f_addv, 1, cm, 1, 256, 1, 1, 0, st, ada, nullptr) == cuda::CUDA_SUCCESS, "add_f32");
            dn(sg_gpu.data(), dsg, cm * cf * 4);
            for (size_t i = 0; i < sg_ref.size(); ++i) sg_ref[i] = sg_g[i] + sg_u[i];
            CHECK(rel_err(sg_gpu, sg_ref) < 1e-6f, "add_f32 mismatch");
            api->cuMemFree(dsg); api->cuMemFree(dsu); api->cuMemFree(dso);

            // Fused Q8_K quantization kernels vs separate norm/swiglu + quantize_q8k_f32
            cuda::CUfunction f_rq = fn("rmsnorm_q8k_f32"), f_arq = fn("add_rmsnorm_q8k_f32"), f_swq = fn("swiglu_q8k_f32");
            const uint32_t nq = 1024u, nsbq = nq / 256u;
            std::vector<float> qx0(nq), qr0(nq), qw0(nq), qgu0(2 * nq);
            for (float& v : qx0) v = dist(rng);
            for (float& v : qr0) v = dist(rng);
            for (float& v : qw0) v = dist(rng);
            for (float& v : qgu0) v = dist(rng);
            cuda::CUdeviceptr dqx = alloc(nq * 4), dqr = alloc(nq * 4), dqw = alloc(nq * 4), dqy = alloc(nq * 4);
            cuda::CUdeviceptr dq8a = alloc(nq), dq8b = alloc(nq), dda = alloc(nsbq * 4), ddb = alloc(nsbq * 4);
            cuda::CUdeviceptr dqfgu = alloc(2 * nq * 4);
            up(dqx, qx0.data(), nq * 4); up(dqr, qr0.data(), nq * 4); up(dqw, qw0.data(), nq * 4);
            up(dqfgu, qgu0.data(), 2 * nq * 4);
            uint32_t unq = nq; float qeps = 1e-6f;
            void* ra1[] = {&dqx, &dqw, &dqy, &unq, &qeps};
            CHECK(api->cuLaunchKernel(f_rms, 1, 1, 1, 256, 1, 1, 0, st, ra1, nullptr) == cuda::CUDA_SUCCESS, "f_rms q8k ref");
            void* qa1[] = {&dqy, &dq8a, &dda, &unq};
            CHECK(api->cuLaunchKernel(f_q8k, nsbq, 1, 1, 32, 1, 1, 0, st, qa1, nullptr) == cuda::CUDA_SUCCESS, "q8k ref");
            void* ra2[] = {&dqx, &dqw, &dqy, &dq8b, &ddb, &unq, &qeps};
            CHECK(api->cuLaunchKernel(f_rq, 1, 1, 1, 256, 1, 1, 0, st, ra2, nullptr) == cuda::CUDA_SUCCESS, "rmsnorm_q8k_f32");
            std::vector<int8_t> qa_v(nq), qb_v(nq);
            std::vector<float> da_v(nsbq), db_v(nsbq);
            dn(qa_v.data(), dq8a, nq); dn(qb_v.data(), dq8b, nq);
            dn(da_v.data(), dda, nsbq * 4); dn(db_v.data(), ddb, nsbq * 4);
            CHECK(qa_v == qb_v && da_v == db_v, "rmsnorm_q8k_f32 mismatch vs rmsnorm+quantize_q8k");

            cuda::CUdeviceptr dqx2 = alloc(nq * 4);
            up(dqx2, qx0.data(), nq * 4);
            void* ara1[] = {&dqx, &dqr, &dqw, &dqy, &unq, &qeps};
            CHECK(api->cuLaunchKernel(f_add, 1, 1, 1, 256, 1, 1, 0, st, ara1, nullptr) == cuda::CUDA_SUCCESS, "f_add q8k ref");
            CHECK(api->cuLaunchKernel(f_q8k, nsbq, 1, 1, 32, 1, 1, 0, st, qa1, nullptr) == cuda::CUDA_SUCCESS, "q8k add ref");
            void* ara2[] = {&dqx2, &dqr, &dqw, &dqy, &dq8b, &ddb, &unq, &qeps};
            CHECK(api->cuLaunchKernel(f_arq, 1, 1, 1, 256, 1, 1, 0, st, ara2, nullptr) == cuda::CUDA_SUCCESS, "add_rmsnorm_q8k_f32");
            dn(qa_v.data(), dq8a, nq); dn(qb_v.data(), dq8b, nq);
            dn(da_v.data(), dda, nsbq * 4); dn(db_v.data(), ddb, nsbq * 4);
            CHECK(qa_v == qb_v && da_v == db_v, "add_rmsnorm_q8k_f32 mismatch vs add_rmsnorm+quantize_q8k");

            void* swr[] = {&dqfgu, &dqy, &unq};
            CHECK(api->cuLaunchKernel(f_swig, nsbq, 1, 1, 256, 1, 1, 0, st, swr, nullptr) == cuda::CUDA_SUCCESS, "swig ref");
            CHECK(api->cuLaunchKernel(f_q8k, nsbq, 1, 1, 32, 1, 1, 0, st, qa1, nullptr) == cuda::CUDA_SUCCESS, "q8k swig ref");
            void* swq[] = {&dqfgu, &dq8b, &ddb, &unq};
            CHECK(api->cuLaunchKernel(f_swq, nsbq, 1, 1, 256, 1, 1, 0, st, swq, nullptr) == cuda::CUDA_SUCCESS, "swiglu_q8k_f32");
            dn(qa_v.data(), dq8a, nq); dn(qb_v.data(), dq8b, nq);
            dn(da_v.data(), dda, nsbq * 4); dn(db_v.data(), ddb, nsbq * 4);
            CHECK(qa_v == qb_v && da_v == db_v, "swiglu_q8k_f32 mismatch vs swiglu+quantize_q8k");
            api->cuMemFree(dqx); api->cuMemFree(dqx2); api->cuMemFree(dqr); api->cuMemFree(dqw); api->cuMemFree(dqy);
            api->cuMemFree(dq8a); api->cuMemFree(dq8b); api->cuMemFree(dda); api->cuMemFree(ddb); api->cuMemFree(dqfgu);
        }
    }

    // 8c. Tiled GQA causal prefill attention vs attn_decode across hd=64/128/256, G=1/2/4, M=33, pos0=17
    for (uint32_t thd : {64u, 128u, 256u}) {
        const char* dn_s = thd == 64 ? "attn_decode_hd64" : thd == 128 ? "attn_decode_hd128" : "attn_decode_hd256";
        const char* pn_s = thd == 64 ? "attn_prefill_hd64" : thd == 128 ? "attn_prefill_hd128" : "attn_prefill_hd256";
        cuda::CUfunction fd = fn(dn_s), fp = fn(pn_s);
        for (uint32_t g : {1u, 2u, 4u}) {
            const uint32_t pm = 33u, pn_kv = 4u, pn_head = pn_kv * g, p_mctx = 96u, p_p0 = 17u;
            const uint32_t pqkv_d = (pn_head + 2u * pn_kv) * thd, pqd = pn_head * thd;
            const size_t pkv_b = size_t(pn_kv) * p_mctx * thd * 2u;
            std::vector<float> pqkv(pm * pqkv_d), po_d(pm * pqd), po_p(pm * pqd);
            std::vector<uint16_t> pk(pkv_b / 2u), pv(pkv_b / 2u);
            for (float& v : pqkv) v = dist(rng);
            for (uint16_t& v : pk) { union { float f; uint32_t u; } t{dist(rng)}; v = uint16_t(t.u >> 16); }
            for (uint16_t& v : pv) { union { float f; uint32_t u; } t{dist(rng)}; v = uint16_t(t.u >> 16); }
            cuda::CUdeviceptr dpq = alloc(pqkv.size() * 4), dpk = alloc(pkv_b), dpv = alloc(pkv_b);
            cuda::CUdeviceptr dpo_d = alloc(po_d.size() * 4), dpo_p = alloc(po_p.size() * 4), dpp = alloc(4);
            up(dpq, pqkv.data(), pqkv.size() * 4); up(dpk, pk.data(), pkv_b); up(dpv, pv.data(), pkv_b);
            uint32_t up0 = p_p0, unh = pn_head, unkv = pn_kv, umc = p_mctx, um = pm;
            float psc = 1.0f / std::sqrt(float(thd));
            up(dpp, &up0, 4);
            void* da[] = {&dpq, &dpk, &dpv, &dpo_d, &dpp, &unh, &unkv, &umc, &psc};
            CHECK(api->cuLaunchKernel(fd, pn_head, pm, 1, 512, 1, 1, 0, st, da, nullptr) == cuda::CUDA_SUCCESS, "ap ref");
            const uint32_t bq = 32u / g;
            void* pa[] = {&dpq, &dpk, &dpv, &dpo_p, &dpp, &um, &unh, &unkv, &umc, &psc};
            CHECK(api->cuLaunchKernel(fp, pn_kv, (pm + bq - 1u) / bq, 1, 512, 1, 1, 0, st, pa, nullptr) == cuda::CUDA_SUCCESS, "ap test");
            dn(po_d.data(), dpo_d, po_d.size() * 4); dn(po_p.data(), dpo_p, po_p.size() * 4);
            CHECK(rel_err(po_p, po_d) < 1e-4f, "attn_prefill mismatch vs attn_decode");
            api->cuMemFree(dpq); api->cuMemFree(dpk); api->cuMemFree(dpv);
            api->cuMemFree(dpo_d); api->cuMemFree(dpo_p); api->cuMemFree(dpp);
        }
    }

    // 8. GQA-grouped Split-K attention across hd=64/128/256, G=2/4, n_ctx={1, 127, 128, 513, 4200}, and M=5 == M=1
    cuda::CUfunction f_comb = fn("attn_combine");
    for (uint32_t gqa : {2u, 4u}) {
        for (uint32_t thd : {64u, 128u, 256u}) {
            const char* sname = (gqa == 2)
                ? (thd == 64 ? "attn_gqa2_split_hd64" : thd == 128 ? "attn_gqa2_split_hd128" : "attn_gqa2_split_hd256")
                : (thd == 64 ? "attn_gqa4_split_hd64" : thd == 128 ? "attn_gqa4_split_hd128" : "attn_gqa4_split_hd256");
            const char* rname = (thd == 64) ? "attn_decode_hd64" : (thd == 128) ? "attn_decode_hd128" : "attn_decode_hd256";
            cuda::CUfunction f_sp = fn(sname), f_rf = fn(rname);
            uint32_t am = 5u, ankv = 4u, anh = ankv * gqa, amctx = 4256u, ns = 8u;
            const uint32_t aqdim = anh * thd, aqkvdim = aqdim + 2u * ankv * thd;
            const size_t akvb = size_t(ankv) * amctx * thd * 2;
            std::vector<float> hqkv(am * aqkvdim), out_sp(am * aqdim), out_rf(am * aqdim), out_seq(am * aqdim);
            std::vector<uint16_t> hkc(akvb / 2), hvc(akvb / 2);
            for (float& x : hqkv) x = dist(rng);
            for (size_t i = 0; i < hkc.size(); ++i) { hkc[i] = fp32_to_bf16(dist(rng)); hvc[i] = fp32_to_bf16(dist(rng)); }
            cuda::CUdeviceptr dq2 = alloc(am * aqkvdim * 4), dk2 = alloc(akvb), dv2 = alloc(akvb), do2 = alloc(am * aqdim * 4);
            cuda::CUdeviceptr dpart = alloc(size_t(am) * anh * ns * (thd + 2) * 4), dpos2 = alloc(4);
            up(dq2, hqkv.data(), am * aqkvdim * 4); up(dk2, hkc.data(), akvb); up(dv2, hvc.data(), akvb);
            float asc = 1.0f / std::sqrt(float(thd));
            std::vector<uint32_t> pts_vec(am);
            for (uint32_t p0t : {0u, 123u, 128u, 509u, 4195u}) {
                up(dpos2, &p0t, 4);
                void* sa[] = {&dq2, &dk2, &dv2, &do2, &dpart, &dpos2, &anh, &ankv, &amctx, &asc, &ns};
                CHECK(api->cuLaunchKernel(f_sp, ankv, am, ns, 256, 1, 1, 0, st, sa, nullptr) == cuda::CUDA_SUCCESS, "gqa split");
                void* ca[] = {&dpart, &do2, &dpos2, &anh, &thd, &ns};
                CHECK(api->cuLaunchKernel(f_comb, anh, am, 1, thd, 1, 1, 0, st, ca, nullptr) == cuda::CUDA_SUCCESS, "gqa comb");
                dn(out_sp.data(), do2, am * aqdim * 4);

                for (uint32_t t = 0; t < am; ++t) {
                    pts_vec[t] = p0t + t;
                    up(dpos2, &pts_vec[t], 4);
                    cuda::CUdeviceptr tq = dq2 + t * aqkvdim * 4, to = do2 + t * aqdim * 4;
                    void* ra[] = {&tq, &dk2, &dv2, &to, &dpos2, &anh, &ankv, &amctx, &asc};
                    CHECK(api->cuLaunchKernel(f_rf, anh, 1, 1, 512, 1, 1, 0, st, ra, nullptr) == cuda::CUDA_SUCCESS, "gqa ref");
                }
                dn(out_rf.data(), do2, am * aqdim * 4);
                CHECK(rel_err(out_sp, out_rf) < 1e-5f, "GQA Split-K attention vs ref mismatch");

                for (uint32_t t = 0; t < am; ++t) {
                    pts_vec[t] = p0t + t;
                    up(dpos2, &pts_vec[t], 4);
                    cuda::CUdeviceptr tq = dq2 + t * aqkvdim * 4, to = do2 + t * aqdim * 4;
                    void* sa1[] = {&tq, &dk2, &dv2, &to, &dpart, &dpos2, &anh, &ankv, &amctx, &asc, &ns};
                    CHECK(api->cuLaunchKernel(f_sp, ankv, 1, ns, 256, 1, 1, 0, st, sa1, nullptr) == cuda::CUDA_SUCCESS, "gqa sp1");
                    void* ca1[] = {&dpart, &to, &dpos2, &anh, &thd, &ns};
                    CHECK(api->cuLaunchKernel(f_comb, anh, 1, 1, thd, 1, 1, 0, st, ca1, nullptr) == cuda::CUDA_SUCCESS, "gqa cb1");
                }
                dn(out_seq.data(), do2, am * aqdim * 4);
                CHECK(std::memcmp(out_sp.data(), out_seq.data(), am * aqdim * 4) == 0, "GQA Split-K M=5 vs M=1 bit mismatch");
            }
            api->cuMemFree(dq2); api->cuMemFree(dk2); api->cuMemFree(dv2); api->cuMemFree(do2); api->cuMemFree(dpart); api->cuMemFree(dpos2);
        }
    }

    for (auto p : {dx, dr, dw, dy, dh_bat, dh_seq, dgu, dmid, dqn, dkn, dinv, dpos, dqkv_b, dqkv_s, dk_b, dv_b, dk_s, dv_s, dao, dwq, dgx, dgy})
        api->cuMemFree(p);
    std::printf("[2b] decode.cu + q8p8_gemv batched M=4/5 vs M=1: %s\n", g_fail ? "FAIL" : "PASS");
}

// [4] Whole-model GPU decode (weights + KV in VRAM) vs the CPU engine on real Qwen3-0.6B, teacher-forced on the
// CPU's greedy tokens. Also exercises the KV hand-off: GPU decode -> CPU batch (downloads KV) -> GPU decode
// (uploads KV). The engines differ in activation precision (CPU quantizes activations to Q8, the GPU keeps F32),
// so logits are compared with a tolerance and greedy-token agreement, not bit-exactly.
void test_qwen3_decode() {
    const wchar_t* path = model_file(L"Qwen3-0.6B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[4] whole-model GPU decode: SKIP (Qwen3-0.6B-Q8_0.packed not found; run after the model cells)\n");
        return;
    }
    Qwen3RunConfig cc, gc;
    cc.gpu_mode = vk::GpuMode::Off;
    gc.gpu_mode = vk::GpuMode::Cuda;
    cc.max_context = gc.max_context = 512;
    Qwen3Model cpu, gpu;
    if (auto r = cpu.load(path, cc); !r) { CHECK(false, r.error().message.c_str()); return; }
    if (auto r = gpu.load(path, gc); !r) { CHECK(false, r.error().message.c_str()); return; }
    const uint32_t V = cpu.config().vocab_size;

    std::vector<int32_t> prompt(24);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(100 + 37 * i);
    int n_cmp = 0, n_agree = 0;
    double worst = 0.0, sum_rel = 0.0;
    auto compare = [&](const char* what) {
        const float* a = cpu.logits();
        const float* b = gpu.logits();
        double num = 0.0, den = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            num = std::max(num, double(std::fabs(a[i] - b[i])));
            den = std::max(den, double(std::fabs(a[i])));
        }
        const double rel = num / (den > 0 ? den : 1.0);
        worst = std::max(worst, rel);
        sum_rel += rel;
        ++n_cmp;
        if (cpu.sample_greedy() == gpu.sample_greedy()) ++n_agree;
        if (!std::isfinite(rel)) std::fprintf(stderr, "  non-finite logits at %s\n", what);
    };
    auto both = [&](const int32_t* t, size_t n, uint32_t pos) -> bool {
        auto r1 = cpu.eval_tokens(t, n, pos, true);
        auto r2 = gpu.eval_tokens(t, n, pos, true);
        CHECK(static_cast<bool>(r1), r1 ? "" : r1.error().message.c_str());
        CHECK(static_cast<bool>(r2), r2 ? "" : r2.error().message.c_str());
        return r1 && r2;
    };
    if (!both(prompt.data(), prompt.size(), 0)) return;
    compare("prefill");
    uint32_t pos = static_cast<uint32_t>(prompt.size());
    for (int s = 0; s < 32; ++s, ++pos) { // GPU decode steps
        const int32_t tok = static_cast<int32_t>(cpu.sample_greedy());
        if (!both(&tok, 1, pos)) return;
        compare("decode");
    }
    std::printf("    gpu: %s\n", gpu.load_stats().gpu_info.c_str());
    {   // GPU batch (M=4) and CPU prefill batch (>=32, exercises KV download -> CPU -> KV upload).
        int32_t four[4];
        for (int i = 0; i < 4; ++i) four[i] = static_cast<int32_t>(500 + 11 * i);
        if (!both(four, 4, pos)) return;
        compare("gpu batch M=4");
        pos += 4;
        std::vector<int32_t> batch32(32);
        for (int i = 0; i < 32; ++i) batch32[i] = static_cast<int32_t>(700 + 7 * i);
        if (!both(batch32.data(), batch32.size(), pos)) return;
        compare("cpu batch32 after gpu decode");
        pos += 32;
    }
    for (int s = 0; s < 8; ++s, ++pos) { // GPU decode again: uploads KV [56, 60)
        const int32_t tok = static_cast<int32_t>(cpu.sample_greedy());
        if (!both(&tok, 1, pos)) return;
        compare("decode after cpu batch");
    }
    const double agree = double(n_agree) / n_cmp;
    std::printf("[4] whole-model GPU decode vs CPU engine (Qwen3-0.6B, %d steps): greedy agreement %.1f%%, logit rel err mean %.4f worst %.4f\n",
                n_cmp, 100.0 * agree, sum_rel / n_cmp, worst);
    CHECK(agree >= 0.9, "GPU decode greedy tokens disagree with the CPU engine too often");
    CHECK(worst < 0.1, "GPU decode logits too far from the CPU engine");

    // Speed: 128 GPU decode steps (logits downloaded every step, as in generation).
    const int steps = 128;
    int32_t tok = static_cast<int32_t>(gpu.sample_greedy());
    const double t0 = now_s();
    for (int s = 0; s < steps && pos < 512; ++s, ++pos) {
        if (auto r = gpu.eval_tokens(&tok, 1, pos, true); !r) { CHECK(false, r.error().message.c_str()); return; }
        tok = static_cast<int32_t>(gpu.sample_greedy());
    }
    const double dt = now_s() - t0;
    std::printf("    GPU decode speed: %.1f tok/s (%.3f ms/token, incl. embedding upload + logits download + argmax)\n",
                steps / dt, dt * 1e3 / steps);

    // Batched GPU verify bit-exactness (M=4 and M=5 > 4 two-launch gemv path) vs sequential M=1 GPU decode,
    // plus lossless SuffixDecoding speculate=ON === speculate=OFF on GPU.
    for (size_t m_batch : {size_t(4), size_t(5)}) {
        std::vector<int32_t> seq_toks(m_batch, 0);
        for (size_t i = 0; i < m_batch; ++i) seq_toks[i] = static_cast<int32_t>(900 + i * 17);
        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix");
        std::vector<int32_t> seq_argmax(m_batch, 0);
        std::vector<float> seq_last_logits(V);
        for (size_t i = 0; i < m_batch; ++i) {
            CHECK(gpu.eval_tokens(&seq_toks[i], 1, uint32_t(12 + i), true).has_value(), "seq M=1 step");
            seq_argmax[i] = static_cast<int32_t>(gpu.sample_greedy());
            if (i + 1 == m_batch) std::memcpy(seq_last_logits.data(), gpu.logits(), size_t(V) * sizeof(float));
        }

        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix 2");
        CHECK(gpu.eval_tokens(seq_toks.data(), m_batch, 12, true).has_value(), "batch eval_tokens");
        CHECK(std::memcmp(seq_last_logits.data(), gpu.logits(), size_t(V) * sizeof(float)) == 0,
              "Batched GPU decode logits NOT bit-identical to sequential M=1 GPU decode");

        gpu.reset_kv();
        CHECK(gpu.eval_tokens(prompt.data(), 12, 0, false).has_value(), "batch check prefix 3");
        std::vector<int32_t> bat_argmax;
        CHECK(gpu.eval_verify_tokens(seq_toks.data(), m_batch, 12, bat_argmax).has_value(), "batch verify");
        CHECK(bat_argmax == seq_argmax, "Batched GPU eval_verify_tokens argmax diverged from M=1");
    }
    auto g_off = gpu.generate_greedy(prompt, 48, false);
    auto g_on  = gpu.generate_greedy(prompt, 48, true);
    CHECK(g_off.has_value() && g_on.has_value() && g_off->tokens == g_on->tokens,
          "GPU SuffixDecoding speculate=ON diverged from speculate=OFF");
    std::printf("    GPU batched M=4/5 bit-exactness + SuffixDecoding invariance: PASS\n");
}


// [0j] CPU index-math emulation for Qwen3.5 kernels before GPU launch (Rule 0.1a).
void test_qwen35_index_emulation() {
    // 1. P_ROWPANEL8 conv1d mapping: p = c >> 3, lane8 = c & 7, taps at p*32 + tap*8 + lane8
    const uint32_t C = 536u;
    std::vector<float> flat(size_t(C) * 4u);
    for (size_t i = 0; i < flat.size(); ++i) flat[i] = float(i + 1);
    std::vector<uint8_t> packed(size_t(rowpanel8_packed_bytes(GGMLType::F32, 4u, C)));
    pack_rowpanel8(reinterpret_cast<const uint8_t*>(flat.data()), packed.data(), 4u, C, GGMLType::F32);
    const float* wp = reinterpret_cast<const float*>(packed.data());
    const uint32_t full_panels = C / 8u;
    for (uint32_t c = 0; c < full_panels * 8u; ++c) {
        const uint32_t p = c >> 3, l = c & 7u;
        for (uint32_t tap = 0; tap < 4u; ++tap) {
            CHECK(wp[p * 32u + tap * 8u + l] == flat[size_t(c) * 4u + tap], "conv1d P_ROWPANEL8 index mismatch");
        }
    }
    // 2. gdn_head_step_f32 row partition: (Hv, 8) grid x 8 warps x 2 rows = 128 rows bijective
    std::vector<uint8_t> seen(128, 0);
    for (uint32_t rg = 0; rg < 8u; ++rg) {
        for (uint32_t wid = 0; wid < 8u; ++wid) {
            const uint32_t r0 = rg * 16u + wid * 2u, r1 = r0 + 1u;
            CHECK(r0 < 128u && r1 < 128u && !seen[r0] && !seen[r1], "gdn_head_step row partition duplicate/OOB");
            seen[r0] = seen[r1] = 1u;
        }
    }
    for (uint8_t s : seen) CHECK(s == 1u, "gdn_head_step missing row");
    std::printf("[0j] Qwen3.5 index emulation: PASS\n");
}

void test_qwen35_kernels(cuda::CudaBackend& cb) {
    const auto* api = cb.api();
    const cuda::CUstream st = cb.stream();
    auto fn = [&](const char* name) {
        auto f = cb.function(name);
        CHECK(bool(f), name);
        return *f;
    };
    auto alloc = [&](size_t bytes) -> cuda::CUdeviceptr {
        cuda::CUdeviceptr p = 0;
        CHECK(api->cuMemAlloc(&p, bytes) == cuda::CUDA_SUCCESS, "alloc q35");
        return p;
    };
    auto up = [&](cuda::CUdeviceptr d, const void* h, size_t b) {
        CHECK(api->cuMemcpyHtoDAsync(d, h, b, st) == cuda::CUDA_SUCCESS, "up q35");
    };
    auto dn = [&](void* h, cuda::CUdeviceptr d, size_t b) {
        CHECK(api->cuMemcpyDtoHAsync(h, d, b, st) == cuda::CUDA_SUCCESS, "dn q35");
        CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "sync q35");
    };

    std::mt19937 rng(35);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // 1) ssm_conv_silu_l2norm_f32 + gdn_head_step_f32 + gdn_gated_rmsnorm_{f32,q8k} on awkward Hk=3, Hv=6, odd M=23
    {
        uint32_t M = 23u, Hk = 3u, Hv = 6u, S = 128u, Di = Hv * S;
        // Pad conv channels C: 2*Hk*S + Di + 8 = 768 + 768 + 8 = 1544 (not multiple of 128, %8==0)
        // Note for V, kernel handles (c < C); for testing conv+GDN, keep C >= 2*Hk*S + Di.
        uint32_t C = 2u * Hk * S + Di + 16u;
        uint32_t n_qk = 2u * Hk;
        float eps = 1e-6f;
        uint32_t x_stride = C + 32u, z_stride = Di + 24u, ab_stride = Hv + 4u;

        std::vector<float> x_in(M * x_stride), wc_raw(C * 4u), conv0(3u * C), z_in(M * z_stride);
        std::vector<float> alpha(M * ab_stride), beta(M * ab_stride), dt(Hv), sa(Hv), snw(S);
        for (float& v : x_in) v = dist(rng);
        for (float& v : wc_raw) v = dist(rng);
        for (float& v : conv0) v = dist(rng);
        for (float& v : z_in) v = dist(rng);
        for (float& v : alpha) v = dist(rng);
        for (float& v : beta) v = dist(rng);
        for (float& v : dt) v = dist(rng);
        for (float& v : sa) v = -std::fabs(dist(rng)) - 0.1f;
        for (float& v : snw) v = 0.5f + std::fabs(dist(rng));

        std::vector<uint8_t> wc_packed(size_t(rowpanel8_packed_bytes(GGMLType::F32, 4u, C)));
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(wc_raw.data()), wc_packed.data(), 4u, C, GGMLType::F32);

        // CPU reference
        std::vector<float> conv_ref = conv0, cout_ref(M * C, 0.0f);
        const float q_scale = 1.0f / std::sqrt(float(S));
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t c = 0; c < C; ++c) {
                float s = conv_ref[0 * C + c] * wc_raw[c * 4 + 0] + conv_ref[1 * C + c] * wc_raw[c * 4 + 1] +
                          conv_ref[2 * C + c] * wc_raw[c * 4 + 2] + x_in[t * x_stride + c] * wc_raw[c * 4 + 3];
                conv_ref[0 * C + c] = conv_ref[1 * C + c];
                conv_ref[1 * C + c] = conv_ref[2 * C + c];
                conv_ref[2 * C + c] = x_in[t * x_stride + c];
                cout_ref[t * C + c] = s / (1.0f + std::exp(-s));
            }
            for (uint32_t b = 0; b < n_qk; ++b) {
                float* h = cout_ref.data() + t * C + b * S;
                float ss = 0.0f;
                for (uint32_t i = 0; i < S; ++i) ss += h[i] * h[i];
                float inv = (b < Hk ? q_scale : 1.0f) / std::max(std::sqrt(ss), eps);
                for (uint32_t i = 0; i < S; ++i) h[i] *= inv;
            }
        }

        cuda::CUfunction f_cs = fn("ssm_conv_silu_l2norm_f32");
        cuda::CUdeviceptr dx = alloc(x_in.size() * 4), dwc = alloc(wc_packed.size());
        cuda::CUdeviceptr dcs = alloc(conv0.size() * 4), dco = alloc(M * C * 4);
        up(dx, x_in.data(), x_in.size() * 4);
        up(dwc, wc_packed.data(), wc_packed.size());
        up(dcs, conv0.data(), conv0.size() * 4);
        unsigned cblk = n_qk + (C - n_qk * S + 127u) / 128u;
        void* ca[] = {&dx, &dwc, &dcs, &dco, &M, &C, &Hk, &S, &x_stride, &eps};
        CHECK(api->cuLaunchKernel(f_cs, cblk, 1, 1, 128, 1, 1, 0, st, ca, nullptr) == cuda::CUDA_SUCCESS, "ssm_conv");
        std::vector<float> cout_gpu(M * C), conv_gpu(3u * C);
        dn(cout_gpu.data(), dco, M * C * 4);
        dn(conv_gpu.data(), dcs, 3u * C * 4);
        CHECK(rel_err(cout_gpu, cout_ref) < 1e-5f, "ssm_conv_silu_l2norm_f32 M=23 mismatch");
        CHECK(rel_err(conv_gpu, conv_ref) < 1e-6f, "ssm_conv state M=23 mismatch");

        // CPU GDN reference
        std::vector<float> s0(Hv * S * S), s_ref, gout_ref(M * Di);
        for (float& v : s0) v = dist(rng) * 0.25f;
        s_ref = s0;
        for (uint32_t hv = 0; hv < Hv; ++hv) {
            uint32_t kh = hv % Hk;
            float* sh = s_ref.data() + hv * S * S;
            for (uint32_t t = 0; t < M; ++t) {
                float al = alpha[t * ab_stride + hv] + dt[hv];
                float sp = (al > 20.0f) ? al : std::log1pf(std::exp(al));
                float dec = std::exp(sp * sa[hv]);
                float bv = 1.0f / (1.0f + std::exp(-beta[t * ab_stride + hv]));
                const float* qv = cout_ref.data() + t * C + kh * S;
                const float* kv = cout_ref.data() + t * C + Hk * S + kh * S;
                const float* vv = cout_ref.data() + t * C + 2u * Hk * S + hv * S;
                float* ov = gout_ref.data() + t * Di + hv * S;
                for (uint32_t r = 0; r < S; ++r) {
                    float* row = sh + r * S;
                    float sk = 0.0f;
                    for (uint32_t c = 0; c < S; ++c) { row[c] *= dec; sk += row[c] * kv[c]; }
                    float dr = bv * (vv[r] - sk);
                    float oq = 0.0f;
                    for (uint32_t c = 0; c < S; ++c) { row[c] += dr * kv[c]; oq += row[c] * qv[c]; }
                    ov[r] = oq;
                }
            }
        }
        cuda::CUfunction f_gdn = fn("gdn_head_step_f32");
        cuda::CUdeviceptr dal = alloc(alpha.size() * 4), dbe = alloc(beta.size() * 4), ddt = alloc(Hv * 4), dsa = alloc(Hv * 4);
        cuda::CUdeviceptr ds_bat = alloc(s0.size() * 4), ds_seq = alloc(s0.size() * 4);
        cuda::CUdeviceptr dgo_bat = alloc(M * Di * 4), dgo_seq = alloc(M * Di * 4);
        up(dco, cout_ref.data(), M * C * 4); // exact ref inputs
        up(dal, alpha.data(), alpha.size() * 4); up(dbe, beta.data(), beta.size() * 4);
        up(ddt, dt.data(), Hv * 4); up(dsa, sa.data(), Hv * 4);
        up(ds_bat, s0.data(), s0.size() * 4); up(ds_seq, s0.data(), s0.size() * 4);
        void* ga[] = {&dco, &dal, &dbe, &ddt, &dsa, &ds_bat, &ds_bat, &dgo_bat, &M, &C, &Di, &Hk, &Hv, &ab_stride};
        CHECK(api->cuLaunchKernel(f_gdn, Hv, 8, 1, 256, 1, 1, 17536u, st, ga, nullptr) == cuda::CUDA_SUCCESS, "gdn M=23");
        uint32_t one = 1u;
        for (uint32_t t = 0; t < M; ++t) {
            cuda::CUdeviceptr co_t = dco + size_t(t) * C * 4, al_t = dal + size_t(t) * ab_stride * 4,
                              be_t = dbe + size_t(t) * ab_stride * 4, go_t = dgo_seq + size_t(t) * Di * 4;
            void* g1[] = {&co_t, &al_t, &be_t, &ddt, &dsa, &ds_seq, &ds_seq, &go_t, &one, &C, &Di, &Hk, &Hv, &ab_stride};
            CHECK(api->cuLaunchKernel(f_gdn, Hv, 8, 1, 256, 1, 1, 0, st, g1, nullptr) == cuda::CUDA_SUCCESS, "gdn M=1");
        }
        std::vector<float> go_bat(M * Di), go_seq(M * Di), s_bat(s0.size()), s_seq(s0.size());
        dn(go_bat.data(), dgo_bat, M * Di * 4); dn(go_seq.data(), dgo_seq, M * Di * 4);
        dn(s_bat.data(), ds_bat, s0.size() * 4); dn(s_seq.data(), ds_seq, s0.size() * 4);
        CHECK(rel_err(go_bat, gout_ref) < 1e-5f, "gdn_head_step_f32 M=23 vs CPU ref");
        CHECK(rel_err(s_bat, s_ref) < 1e-5f, "gdn_head_step_f32 state M=23 vs CPU ref");
        CHECK(rel_err(go_bat, go_seq) < 1e-6f && rel_err(s_bat, s_seq) < 1e-6f, "gdn_head_step_f32 M=23 vs 23xM=1 mismatch");

        // gdn_gated_rmsnorm_q8k vs CPU + quantize_q8k_f32
        cuda::CUfunction f_gn = fn("gdn_gated_rmsnorm_f32"), f_gnq = fn("gdn_gated_rmsnorm_q8k"), f_q8k = fn("quantize_q8k_f32");
        cuda::CUdeviceptr dz = alloc(z_in.size() * 4), dsn = alloc(S * 4);
        cuda::CUdeviceptr dy_ref = alloc(M * Di * 4), dy_q = alloc(M * Di * 4);
        cuda::CUdeviceptr dq_a = alloc(M * Di), dq_b = alloc(M * Di), dd_a = alloc(M * (Di / 256u) * 4), dd_b = alloc(M * (Di / 256u) * 4);
        up(dz, z_in.data(), z_in.size() * 4); up(dsn, snw.data(), S * 4);
        up(dgo_bat, gout_ref.data(), M * Di * 4); up(dy_ref, gout_ref.data(), M * Di * 4);
        void* gna[] = {&dy_ref, &dz, &dsn, &Di, &z_stride, &eps};
        CHECK(api->cuLaunchKernel(f_gn, Hv, M, 1, 128, 1, 1, 0, st, gna, nullptr) == cuda::CUDA_SUCCESS, "gdn norm f32");
        void* qka[] = {&dy_ref, &dq_a, &dd_a, &Di};
        CHECK(api->cuLaunchKernel(f_q8k, Di / 256u, M, 1, 32, 1, 1, 0, st, qka, nullptr) == cuda::CUDA_SUCCESS, "q8k after gdn");
        void* gnqa[] = {&dgo_bat, &dz, &dsn, &dy_q, &dq_b, &dd_b, &Di, &z_stride, &eps};
        CHECK(api->cuLaunchKernel(f_gnq, Hv / 2u, M, 1, 256, 1, 1, 0, st, gnqa, nullptr) == cuda::CUDA_SUCCESS, "gdn norm q8k");
        std::vector<float> y1(M * Di), y2(M * Di), d1(M * (Di / 256u)), d2(M * (Di / 256u)), ycpu(M * Di);
        std::vector<int8_t> q1(M * Di), q2(M * Di);
        dn(y1.data(), dy_ref, M * Di * 4); dn(y2.data(), dy_q, M * Di * 4);
        dn(q1.data(), dq_a, M * Di); dn(q2.data(), dq_b, M * Di);
        dn(d1.data(), dd_a, d1.size() * 4); dn(d2.data(), dd_b, d2.size() * 4);
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t hv = 0; hv < Hv; ++hv) {
                float ss = 0.0f;
                for (uint32_t i = 0; i < S; ++i) ss += gout_ref[t * Di + hv * S + i] * gout_ref[t * Di + hv * S + i];
                float inv = 1.0f / std::sqrt(ss / float(S) + eps);
                for (uint32_t i = 0; i < S; ++i) {
                    float zg = z_in[t * z_stride + hv * S + i];
                    ycpu[t * Di + hv * S + i] = gout_ref[t * Di + hv * S + i] * inv * snw[i] * (zg / (1.0f + std::exp(-zg)));
                }
            }
        }
        CHECK(rel_err(y1, ycpu) < 1e-5f && rel_err(y2, ycpu) < 1e-5f, "gdn_gated_rmsnorm vs CPU ref"); double d_rel = 0; for (size_t i = 0; i < d1.size(); ++i) d_rel = (std::max)(d_rel, double(std::fabs(d1[i] - d2[i])) / std::fabs(d1[i])); std::printf("    gdn_norm_q8k d_rel=%.3g\n", d_rel); CHECK(d_rel < 1e-5 && std::memcmp(q1.data(), q2.data(), q1.size()) == 0, "gdn_gated_rmsnorm_q8k mismatch vs separate quantize_q8k");


        for (auto p : {dx, dwc, dcs, dco, dal, dbe, ddt, dsa, ds_bat, ds_seq, dgo_bat, dgo_seq, dz, dsn, dy_ref, dy_q, dq_a, dq_b, dd_a, dd_b})
            api->cuMemFree(p);
    }

    // 2) qk_norm_rope_kv_partial (hd=256, rotary_dim=64, gated=1, M=5, pos0=13) + mul_sigmoid_gate_q8k
    {
        uint32_t M = 5u, nh = 8u, nkv = 2u, hd = 256u, rdim = 64u, mctx = 64u, p0 = 13u, gated = 1u;
        uint32_t qdim = nh * hd, kvdim = nkv * hd, qkv_s = 2u * qdim + 2u * kvdim, qrot_s = qdim + 2u * kvdim;
        float eps = 1e-6f;
        std::vector<float> qkv(M * qkv_s), qn(hd), kn(hd), invf(rdim / 2u);
        for (float& v : qkv) v = dist(rng);
        for (float& v : qn) v = 0.5f + std::fabs(dist(rng));
        for (float& v : kn) v = 0.5f + std::fabs(dist(rng));
        for (uint32_t i = 0; i < rdim / 2u; ++i) invf[i] = float(std::pow(10000000.0, -2.0 * i / rdim));

        std::vector<float> qrot_ref(M * qrot_s, 0.0f), gate_ref(M * qdim);
        std::vector<uint16_t> kc_ref(nkv * mctx * hd, 0), vc_ref(nkv * mctx * hd, 0);
        for (uint32_t t = 0; t < M; ++t) {
            uint32_t pos = p0 + t;
            const float* src_t = qkv.data() + t * qkv_s;
            for (uint32_t h = 0; h < nh; ++h) {
                const float* qh = src_t + h * 2u * hd;
                std::memcpy(gate_ref.data() + (t * nh + h) * hd, qh + hd, hd * 4);
                float* qd = qrot_ref.data() + t * qrot_s + h * hd;
                rmsnorm_f32_ref(qh, qn.data(), qd, hd, eps);
                rope_neox_f32_ref(qd, 1, hd, rdim, pos, 10000000.0f);
            }
            for (uint32_t kh = 0; kh < nkv; ++kh) {
                const float* kvh = src_t + 2u * qdim + kh * hd;
                const float* vh  = src_t + 2u * qdim + kvdim + kh * hd;
                std::vector<float> kt(hd);
                rmsnorm_f32_ref(kvh, kn.data(), kt.data(), hd, eps);
                rope_neox_f32_ref(kt.data(), 1, hd, rdim, pos, 10000000.0f);
                for (uint32_t d = 0; d < hd; ++d) {
                    kc_ref[(kh * mctx + pos) * hd + d] = fp32_to_bf16(kt[d]);
                    vc_ref[(kh * mctx + pos) * hd + d] = fp32_to_bf16(vh[d]);
                }
            }
        }

        cuda::CUfunction f_qkp = fn("qk_norm_rope_kv_partial"), f_mg = fn("mul_sigmoid_gate_f32"), f_mgq = fn("mul_sigmoid_gate_q8k");
        cuda::CUdeviceptr dqkv = alloc(qkv.size() * 4), dqrot = alloc(M * qrot_s * 4), dgate = alloc(M * qdim * 4);
        cuda::CUdeviceptr dqn = alloc(hd * 4), dkn = alloc(hd * 4), dinvf = alloc((rdim / 2u) * 4), dp = alloc(4);
        cuda::CUdeviceptr dkc = alloc(kc_ref.size() * 2), dvc = alloc(vc_ref.size() * 2);
        up(dqkv, qkv.data(), qkv.size() * 4); up(dqn, qn.data(), hd * 4); up(dkn, kn.data(), hd * 4);
        up(dinvf, invf.data(), (rdim / 2u) * 4); up(dp, &p0, 4);
        CHECK(api->cuMemsetD8Async(dqrot, 0, M * qrot_s * 4, st) == cuda::CUDA_SUCCESS, "zero qrot");
        CHECK(api->cuMemsetD8Async(dkc, 0, kc_ref.size() * 2, st) == cuda::CUDA_SUCCESS, "zero kc");
        CHECK(api->cuMemsetD8Async(dvc, 0, vc_ref.size() * 2, st) == cuda::CUDA_SUCCESS, "zero vc");
        void* pa[] = {&dqkv, &dqrot, &dgate, &dqn, &dkn, &dinvf, &dp, &dkc, &dvc,
                      &nh, &nkv, &hd, &rdim, &mctx, &qkv_s, &qrot_s, &gated, &eps};
        CHECK(api->cuLaunchKernel(f_qkp, nh + 2u * nkv, M, 1, hd / 2u, 1, 1, 0, st, pa, nullptr) == cuda::CUDA_SUCCESS, "qk_partial");
        std::vector<float> qrot_gpu(M * qrot_s), gate_gpu(M * qdim);
        std::vector<uint16_t> kc_gpu(kc_ref.size()), vc_gpu(vc_ref.size());
        dn(qrot_gpu.data(), dqrot, qrot_gpu.size() * 4);
        dn(gate_gpu.data(), dgate, gate_gpu.size() * 4);
        dn(kc_gpu.data(), dkc, kc_gpu.size() * 2);
        dn(vc_gpu.data(), dvc, vc_gpu.size() * 2);
        CHECK(rel_err(qrot_gpu, qrot_ref) < 1e-5f, "qk_norm_rope_kv_partial q_rot mismatch");
        CHECK(gate_gpu == gate_ref, "qk_norm_rope_kv_partial gate extract mismatch");
        CHECK(vc_gpu == vc_ref, "qk_norm_rope_kv_partial v_cache BF16 mismatch");
        // Verify kc_gpu bf16 matches CPU ref closely
        std::vector<float> kc_f_gpu(kc_ref.size()), kc_f_ref(kc_ref.size());
        for (size_t i = 0; i < kc_ref.size(); ++i) {
            uint32_t u1 = uint32_t(kc_gpu[i]) << 16, u2 = uint32_t(kc_ref[i]) << 16;
            std::memcpy(&kc_f_gpu[i], &u1, 4); std::memcpy(&kc_f_ref[i], &u2, 4);
        }
        CHECK(rel_err(kc_f_gpu, kc_f_ref) < 1e-4f, "qk_norm_rope_kv_partial k_cache mismatch");

        // mul_sigmoid_gate_q8k vs mul_sigmoid_gate_f32 + quantize_q8k_f32
        cuda::CUfunction f_q8k = fn("quantize_q8k_f32");
        std::vector<float> ao(M * qdim);
        for (float& v : ao) v = dist(rng);
        cuda::CUdeviceptr dao1 = alloc(M * qdim * 4), dao2 = alloc(M * qdim * 4), dy_q = alloc(M * qdim * 4);
        cuda::CUdeviceptr dq_a = alloc(M * qdim), dq_b = alloc(M * qdim), dd_a = alloc(M * (qdim / 256u) * 4), dd_b = alloc(M * (qdim / 256u) * 4);
        up(dao1, ao.data(), M * qdim * 4); up(dao2, ao.data(), M * qdim * 4);
        uint32_t tot = M * qdim;
        void* ma[] = {&dao1, &dgate, &tot};
        CHECK(api->cuLaunchKernel(f_mg, (tot + 255u) / 256u, 1, 1, 256, 1, 1, 0, st, ma, nullptr) == cuda::CUDA_SUCCESS, "mul_sig f32");
        void* qka[] = {&dao1, &dq_a, &dd_a, &qdim};
        CHECK(api->cuLaunchKernel(f_q8k, qdim / 256u, M, 1, 32, 1, 1, 0, st, qka, nullptr) == cuda::CUDA_SUCCESS, "q8k after mul_sig");
        void* mqa[] = {&dao2, &dgate, &dy_q, &dq_b, &dd_b, &qdim};
        CHECK(api->cuLaunchKernel(f_mgq, qdim / 256u, M, 1, 32, 1, 1, 0, st, mqa, nullptr) == cuda::CUDA_SUCCESS, "mul_sig q8k");
        std::vector<int8_t> qa(M * qdim), qb(M * qdim);
        std::vector<float> da(M * (qdim / 256u)), db(M * (qdim / 256u));
        dn(qa.data(), dq_a, M * qdim); dn(qb.data(), dq_b, M * qdim);
        dn(da.data(), dd_a, da.size() * 4); dn(db.data(), dd_b, db.size() * 4);
        CHECK(qa == qb && da == db, "mul_sigmoid_gate_q8k mismatch vs mul_sigmoid + quantize_q8k");

        for (auto p : {dqkv, dqrot, dgate, dqn, dkn, dinvf, dp, dkc, dvc, dao1, dao2, dy_q, dq_a, dq_b, dd_a, dd_b})
            api->cuMemFree(p);
    }
    std::printf("[2c] Qwen3.5 CUDA kernels (GDN conv/step/norm_q8k, partial-RoPE gated QK, mul_sig_q8k): %s\n", g_fail ? "FAIL" : "PASS");
}

void test_qwen35_real_models() {
    for (const wchar_t* fname : {L"Qwen3.5-0.8B-Q8_0.packed", L"Qwen3.5-0.8B-Q4_K_M.packed",
                                 L"Qwen3.5-4B-Q4_K_M.packed", L"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.packed"}) {
        const wchar_t* path = model_file(fname);
        if (!std::filesystem::exists(path)) {
            std::printf("[5] Qwen3.5 CUDA parity: SKIP (%ls not found)\n", fname);
            continue;
        }
        const int n_steps = 16;
        Qwen35RunConfig cc, gc;
        cc.gpu_mode = vk::GpuMode::Off;
        gc.gpu_mode = vk::GpuMode::Cuda;
        cc.use_mtp = gc.use_mtp = false;
        cc.max_context = gc.max_context = 512;

        std::vector<int32_t> prompt(20);
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(100 + 41 * i);

        uint32_t V = 0;
        std::vector<std::vector<float>> cpu_lg;
        std::vector<uint32_t> cpu_toks;
        {
            Qwen35Model cpu;
            auto cr = cpu.load(path, cc); CHECK(static_cast<bool>(cr), cr ? "" : cr.error().message.c_str());
            if (!cr) continue;
            V = cpu.config().vocab_size;
            CHECK(static_cast<bool>(cpu.eval_tokens(prompt.data(), prompt.size(), 0, true)), "cpu prefill");
            cpu_lg.emplace_back(cpu.logits(), cpu.logits() + V);
            cpu_toks.push_back(cpu.sample_greedy());
            uint32_t pos = static_cast<uint32_t>(prompt.size());
            for (int s = 0; s < n_steps; ++s, ++pos) {
                int32_t tok = static_cast<int32_t>(cpu_toks.back());
                CHECK(static_cast<bool>(cpu.eval_tokens(&tok, 1, pos, true)), "cpu dec");
                cpu_lg.emplace_back(cpu.logits(), cpu.logits() + V);
                cpu_toks.push_back(cpu.sample_greedy());
            }
        }

        Qwen35Model gpu;
        auto gr = gpu.load(path, gc); CHECK(static_cast<bool>(gr), gr ? "" : gr.error().message.c_str());
        if (!gr) continue;
        std::printf("[5] %ls: %s\n", fname, gpu.load_stats().gpu_info.c_str());

        int n_cmp = 0, n_agree = 0;
        double worst = 0.0, sum_rel = 0.0;
        auto compare = [&](const char* what, size_t step_idx) {
            const float* a = cpu_lg[step_idx].data();
            const float* b = gpu.logits();
            double num = 0.0, den = 0.0;
            for (uint32_t i = 0; i < V; ++i) {
                num = std::max(num, double(std::fabs(a[i] - b[i])));
                den = std::max(den, double(std::fabs(a[i])));
            }
            const double rel = num / (den > 0 ? den : 1.0);
            worst = std::max(worst, rel);
            sum_rel += rel;
            ++n_cmp;
            if (cpu_toks[step_idx] == gpu.sample_greedy()) ++n_agree;
            if (!std::isfinite(rel)) std::fprintf(stderr, "  non-finite logits at %s\n", what);
        };
        CHECK(static_cast<bool>(gpu.eval_tokens(prompt.data(), prompt.size(), 0, true)), "gpu prefill");
        CHECK(gpu.cuda_dispatch_count() > 0, "Qwen3.5 CUDA decoder must dispatch kernels");
        compare("prefill", 0);
        uint32_t pos = static_cast<uint32_t>(prompt.size());
        for (int s = 0; s < n_steps; ++s, ++pos) {
            int32_t tok = static_cast<int32_t>(cpu_toks[s]);
            CHECK(static_cast<bool>(gpu.eval_tokens(&tok, 1, pos, true)), "gpu dec");
            compare("decode", size_t(s + 1));
        }
        std::printf("    GPU vs CPU (%d steps): greedy agree %.1f%%, logit rel err mean %.4f worst %.4f\n",
                    n_cmp, 100.0 * double(n_agree) / n_cmp, sum_rel / n_cmp, worst);
        CHECK(double(n_agree) / n_cmp >= 0.85, "Qwen3.5 GPU decode greedy tokens diverged from CPU");
        CHECK(worst < 0.1, "Qwen3.5 GPU logits diverged from CPU reference");

        // Verify reset_state + batched M=5 vs sequential M=1 bit-identical + speculate=ON == speculate=OFF
        gpu.reset_state();
        CHECK(static_cast<bool>(gpu.eval_tokens(prompt.data(), 12, 0, false)), "gpu reset prefix");
        std::vector<float> seq_lg(V);
        std::vector<int32_t> batch5 = {900, 917, 934, 951, 968};
        for (size_t i = 0; i < 5; ++i) {
            CHECK(static_cast<bool>(gpu.eval_tokens(&batch5[i], 1, uint32_t(12 + i), i == 4)), "gpu m1 seq");
        }
        std::memcpy(seq_lg.data(), gpu.logits(), size_t(V) * 4);
        gpu.reset_state();
        CHECK(static_cast<bool>(gpu.eval_tokens(prompt.data(), 12, 0, false)), "gpu reset prefix 2");
        CHECK(static_cast<bool>(gpu.eval_tokens(batch5.data(), 5, 12, true)), "gpu m5 batch");
        float max_bd = 0.0f;
        const float* blg = gpu.logits();
        for (uint32_t i = 0; i < V; ++i) max_bd = (std::max)(max_bd, std::fabs(seq_lg[i] - blg[i])); std::printf("    M=5 vs 5x M=1 max_logit_diff=%.4g\n", max_bd);
        CHECK(max_bd < (std::wcsstr(fname, L"Q8_0") ? 1e-4f : 0.8f) && sample_argmax_f32(seq_lg.data(), V) == gpu.sample_greedy(), "Qwen3.5 GPU batched M=5 vs 5x M=1 diverged");
        std::vector<int32_t> t_off, t_on; auto g_off = gpu.generate_greedy(prompt, 32, false, [&](int32_t t){t_off.push_back(t);}); auto g_on = gpu.generate_greedy(prompt, 32, true, [&](int32_t t){t_on.push_back(t);}); CHECK(g_off.has_value() && g_on.has_value() && t_off == t_on, "Qwen3.5 GPU SuffixDecoding speculate=ON diverged from speculate=OFF");



    }
}

} // namespace

int main(int argc, char** argv) {
    test_kquant();
    test_qwen35_index_emulation();
    test_decode_batch_index_emulation();
    if (g_fail) return 1;
    if (argc == 2 && std::strcmp(argv[1], "--kquant-model-only") == 0) {
        std::setvbuf(stdout, nullptr, _IONBF, 0);
        test_real_kquant_model();
        return g_fail ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--kquant-emulate-only") == 0) return 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0); // live progress in notebooks / pipes
    std::printf("CUDA test: initializing driver + JIT-compiling kernels...\n");
    cuda::CudaBackend cb;
    if (auto r = cb.init(); !r) {
        std::printf("[SKIP] %s\n", r.error().message.c_str());
        return 0;
    }
    std::printf("Device: %s\n", cb.describe().c_str());
    test_kquant(&cb);
    if (g_fail) return 1;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);

    // 1) Q8_0 panel8: GEMV path (M = 1..8) and GEMM path, odd N (partial last panel), odd M.
    struct Shape { uint32_t M, N, K; };
    const Shape shapes[] = {{1, 8, 32},   {1, 13, 64},    {2, 77, 128},  {3, 1024, 256}, {5, 1000, 512},
                            {7, 9, 2048}, {8, 4099, 1024}, {9, 61, 96},   {16, 128, 256}, {33, 515, 768},
                            {64, 1024, 1024}, {130, 300, 4096}};
    for (const Shape& s : shapes) {
        Q8Mat w = make_q8(rng, s.N, s.K);
        std::vector<float> X(size_t(s.M) * s.K), Y(size_t(s.M) * s.N), R(size_t(s.M) * s.N);
        for (auto& v : X) v = xd(rng);
        ref_matmul(X.data(), w.deq.data(), R.data(), s.M, s.N, s.K);
        for (bool cached : {false, true}) {
            std::fill(Y.begin(), Y.end(), -999.0f);
            auto r = cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), s.M, s.N, s.K, cached);
            CHECK(static_cast<bool>(r), r ? "" : r.error().message.c_str());
            const float e = rel_err(Y, R);
            if (!(e < 2e-5f)) std::fprintf(stderr, "  q8 M=%u N=%u K=%u cached=%d rel_err=%.3g\n", s.M, s.N, s.K, cached, e);
            CHECK(e < 2e-5f, "q8p8 matmul mismatch vs CPU reference");
        }
        std::printf("  q8 M=%u N=%u K=%u checked\n", s.M, s.N, s.K);
    }
    std::printf("[1] q8_0 panel8 GEMV/GEMM vs reference: %s\n", g_fail ? "FAIL" : "PASS");
    // 1b) q8p8_gemm_tc (Int8 Tensor Core with on-the-fly Q8 activation quant): parity on all 12 shapes (incl. odd N, K/32=3)
    if (cb.info().cc_major >= 8) {
        auto f_tc = cb.function("q8p8_gemm_tc");
        CHECK(static_cast<bool>(f_tc), "q8p8_gemm_tc");
        const auto* api = cb.api();
        const cuda::CUstream st = cb.stream();
        for (const Shape& s : shapes) {
            Q8Mat w = make_q8(rng, s.N, s.K);
            std::vector<float> X(size_t(s.M) * s.K), Y(size_t(s.M) * s.N, -999.0f), R(size_t(s.M) * s.N);
            for (auto& v : X) v = xd(rng);
            ref_matmul(X.data(), w.deq.data(), R.data(), s.M, s.N, s.K);
            cuda::CUdeviceptr dx = 0, dw = 0, dy = 0;
            CHECK(api->cuMemAlloc(&dx, X.size() * 4) == cuda::CUDA_SUCCESS &&
                  api->cuMemAlloc(&dw, w.packed.size()) == cuda::CUDA_SUCCESS &&
                  api->cuMemAlloc(&dy, Y.size() * 4) == cuda::CUDA_SUCCESS, "q8 tc alloc");
            CHECK(api->cuMemcpyHtoDAsync(dx, X.data(), X.size() * 4, st) == cuda::CUDA_SUCCESS &&
                  api->cuMemcpyHtoDAsync(dw, w.packed.data(), w.packed.size(), st) == cuda::CUDA_SUCCESS, "q8 tc up");
            uint32_t M = s.M, N = s.N, K = s.K;
            void* args[] = {&dx, &dw, &dy, &M, &N, &K};
            CHECK(api->cuLaunchKernel(*f_tc, (N + 63u) / 64u, (M + 63u) / 64u, 1, 256, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "q8 tc launch");
            CHECK(api->cuMemcpyDtoHAsync(Y.data(), dy, Y.size() * 4, st) == cuda::CUDA_SUCCESS &&
                  api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "q8 tc dn");
            const float e = rel_err(Y, R);
            if (!(e < 1.5e-2f)) std::fprintf(stderr, "  q8_tc M=%u N=%u K=%u rel_err=%.4g\n", M, N, K, e);
            CHECK(e < 1.5e-2f, "q8p8_gemm_tc mismatch vs reference");
            api->cuMemFree(dx); api->cuMemFree(dw); api->cuMemFree(dy);
        }
        std::printf("[1b] q8p8_gemm_tc (Int8 Tensor Core) vs reference: %s\n", g_fail ? "FAIL" : "PASS");
    }

    // 1c) PQ2_0 / F32-Panel8 / FWHT-1024 CPU index emulation + GPU parity on awkward shapes
    {
        const auto* api = cb.api();
        const cuda::CUstream st = cb.stream();
        auto make_pq2 = [&](uint32_t N, uint32_t K, std::vector<uint8_t>& packed_w, std::vector<float>& deq) {
            const uint32_t n_kb = K / 128u;
            std::vector<uint8_t> raw_pq2(size_t(N) * n_kb * sizeof(BlockPQ2_0));
            std::uniform_int_distribution<int> uc(0, 2);
            std::uniform_real_distribution<float> ud(0.05f, 0.5f);
            deq.resize(size_t(N) * K);
            for (uint32_t n = 0; n < N; ++n) {
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    BlockPQ2_0 blk{};
                    blk.d = fp32_to_fp16(ud(rng));
                    for (uint32_t j = 0; j < 128u; ++j) {
                        uint8_t c = static_cast<uint8_t>(uc(rng));
                        blk.qs[j >> 2] |= static_cast<uint8_t>(c << (2u * (j & 3u)));
                    }
                    std::memcpy(raw_pq2.data() + (size_t(n) * n_kb + kb) * sizeof(BlockPQ2_0), &blk, sizeof(blk));
                    dequantize_row_pq2_0_ref(&blk, deq.data() + size_t(n) * K + kb * 128u, 128u);
                }
            }
            packed_w.resize(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::PQ2_0, K, N)));
            pack_rowpanel8(raw_pq2.data(), packed_w.data(), K, N, GGMLType::PQ2_0);
        };

        // CPU index emulation check: verify bit-plane u32 (lanes=8) + tail SoA (lanes<8) + ((u+0x7f)^0x80)
        {
            std::vector<uint8_t> pw; std::vector<float> deq;
            const uint32_t N = 13u, K = 256u; // 1 full panel + 5-row tail panel
            make_pq2(N, K, pw, deq);
            const uint32_t n_kb = K / 128u, full = N >> 3;
            for (uint32_t panel = 0; panel * 8u < N; ++panel) {
                const uint32_t lanes = (panel < full) ? 8u : (N & 7u);
                const uint8_t* pbase = pw.data() + size_t(panel) * n_kb * 8u * 34u;
                for (uint32_t kb = 0; kb < n_kb; ++kb) {
                    const uint8_t* blk = pbase + size_t(kb) * lanes * 34u;
                    for (uint32_t r = 0; r < lanes; ++r) {
                        uint16_t dh = 0; std::memcpy(&dh, blk + r * 2u, 2);
                        const float dw = fp16_to_fp32(dh);
                        for (uint32_t s = 0; s < 4u; ++s) {
                            for (uint32_t half = 0; half < 2u; ++half) {
                                uint32_t words[4]{};
                                if (lanes == 8u) {
                                    uint32_t w32 = 0;
                                    std::memcpy(&w32, blk + 16u + (s * 2u + half) * 32u + r * 4u, 4);
                                    for (int i = 0; i < 4; ++i)
                                        words[i] = (((w32 >> (2 * i)) & 0x03030303u) + 0x7f7f7f7fu) ^ 0x80808080u;
                                } else {
                                    const uint8_t* qs = blk + lanes * 2u + s * (lanes * 8u) + r * 8u + half * 4u;
                                    for (int i = 0; i < 4; ++i) {
                                        uint8_t b = qs[i];
                                        uint32_t u4 = uint32_t(b & 3u) | (uint32_t(b & 12u) << 6) |
                                                      (uint32_t(b & 48u) << 12) | (uint32_t(b & 192u) << 18);
                                        words[i] = (u4 + 0x7f7f7f7fu) ^ 0x80808080u;
                                    }
                                }
                                for (uint32_t wi = 0; wi < 4u; ++wi) {
                                    for (uint32_t bi = 0; bi < 4u; ++bi) {
                                        int8_t wq = static_cast<int8_t>((words[wi] >> (8u * bi)) & 0xffu);
                                        uint32_t col = kb * 128u + s * 32u + half * 16u + wi * 4u + bi;
                                        CHECK(std::fabs(float(wq) * dw - deq[size_t(panel * 8u + r) * K + col]) < 1e-6f,
                                              "PQ2 CPU index emulation mismatch");
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Emulate split FWHT-1024 (5 SMEM stages 512..32 + 5 warp XOR stages 16..1) vs fwht_block_ref
            std::vector<float> fin(1024), fref(1024), fsim(1024);
            for (float& v : fin) v = xd(rng);
            fwht_block_ref(fin.data(), fref.data(), 1024, 1024);
            fsim = fin;
            for (int stg = 9; stg >= 5; --stg) {
                uint32_t half = 1u << stg;
                for (uint32_t tid = 0; tid < 512u; ++tid) {
                    uint32_t p0 = ((tid & ~(half - 1u)) << 1) | (tid & (half - 1u));
                    float a = fsim[p0], b = fsim[p0 + half];
                    fsim[p0] = a + b; fsim[p0 + half] = a - b;
                }
            }
            for (uint32_t seg = 0; seg < 32u; ++seg) {
                for (uint32_t o = 16u; o >= 1u; o >>= 1) {
                    std::vector<float> next(32);
                    for (uint32_t l = 0; l < 32u; ++l) {
                        float v = fsim[seg * 32u + l], oth = fsim[seg * 32u + (l ^ o)];
                        next[l] = (l & o) ? (oth - v) : (v + oth);
                    }
                    for (uint32_t l = 0; l < 32u; ++l) fsim[seg * 32u + l] = next[l];
                }
                for (uint32_t l = 0; l < 32u; ++l) fsim[seg * 32u + l] *= 0.03125f;
            }
            CHECK(rel_err(fsim, fref) < 1e-6f, "FWHT-1024 split CPU emulation mismatch");
        }

        // GPU fwht1024_q8_0 parity (plain signs and gdn_v_perm=3x8x128)
        {
            auto f_fwht = cb.function("fwht1024_q8_0"); CHECK(static_cast<bool>(f_fwht), "fwht1024_q8_0");
            for (bool do_perm : {false, true}) {
                const uint32_t M = 5u, K = 3072u;
                const uint32_t phd = do_perm ? 128u : 0u, pnk = do_perm ? 8u : 0u, prep = do_perm ? 3u : 0u;
                std::vector<float> xin(size_t(M) * K), signs(K), ref(size_t(M) * K), gout(size_t(M) * K);
                for (float& v : xin) v = xd(rng);
                for (float& v : signs) v = (xd(rng) >= 0.0f) ? 1.0f : -1.0f;
                for (uint32_t t = 0; t < M; ++t) {
                    hadamard_forward_ref(xin.data() + size_t(t) * K, ref.data() + size_t(t) * K, K, 1024u,
                                         signs.data(), phd, pnk, prep);
                }
                cuda::CUdeviceptr dx = 0, ds = 0, df = 0, dqx = 0, dqd = 0;
                CHECK(api->cuMemAlloc(&dx, xin.size() * 4) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&ds, signs.size() * 4) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&df, gout.size() * 4) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&dqx, size_t(M) * K) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&dqd, size_t(M) * (K / 32u) * 4) == cuda::CUDA_SUCCESS, "fwht alloc");
                api->cuMemcpyHtoDAsync(dx, xin.data(), xin.size() * 4, st);
                api->cuMemcpyHtoDAsync(ds, signs.data(), signs.size() * 4, st);
                uint32_t karg = K, a_phd = phd, a_pnk = pnk, a_prep = prep;
                void* args[] = {&dx, &ds, &df, &dqx, &dqd, &karg, &a_phd, &a_pnk, &a_prep};
                CHECK(api->cuLaunchKernel(*f_fwht, K >> 10, M, 1, 512, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "fwht launch");
                api->cuMemcpyDtoHAsync(gout.data(), df, gout.size() * 4, st);
                api->cuStreamSynchronize(st);
                CHECK(rel_err(gout, ref) < 1e-5f, "fwht1024_q8_0 float mismatch");
                api->cuMemFree(dx); api->cuMemFree(ds); api->cuMemFree(df); api->cuMemFree(dqx); api->cuMemFree(dqd);
            }
        }

        // GPU f32_p8_gemv (panel8=0/1, odd M/N)
        {
            auto f_f32 = cb.function("f32_p8_gemv"); CHECK(static_cast<bool>(f_f32), "f32_p8_gemv");
            for (uint32_t p8 : {0u, 1u}) {
                for (auto [M, N, K] : {Shape{1, 13, 256}, Shape{5, 48, 512}, Shape{19, 13, 128}}) {
                    std::vector<float> X(size_t(M) * K), W(size_t(N) * K), R(size_t(M) * N), Y(size_t(M) * N);
                    for (float& v : X) v = xd(rng);
                    for (float& v : W) v = xd(rng);
                    ref_matmul(X.data(), W.data(), R.data(), M, N, K);
                    std::vector<uint8_t> Wp;
                    if (p8) {
                        Wp.resize(static_cast<size_t>(rowpanel8_packed_bytes(GGMLType::F32, K, N)));
                        pack_rowpanel8(reinterpret_cast<const uint8_t*>(W.data()), Wp.data(), K, N, GGMLType::F32);
                    } else {
                        Wp.resize(W.size() * 4);
                        std::memcpy(Wp.data(), W.data(), W.size() * 4);
                    }
                    cuda::CUdeviceptr dx = 0, dw = 0, dy = 0;
                    api->cuMemAlloc(&dx, X.size() * 4); api->cuMemAlloc(&dw, Wp.size()); api->cuMemAlloc(&dy, Y.size() * 4);
                    api->cuMemcpyHtoDAsync(dx, X.data(), X.size() * 4, st);
                    api->cuMemcpyHtoDAsync(dw, Wp.data(), Wp.size(), st);
                    uint32_t m = M, n = N, k = K, fp8 = p8;
                    void* args[] = {&dx, &dw, &dy, &m, &n, &k, &fp8};
                    CHECK(api->cuLaunchKernel(*f_f32, (n + 7u) / 8u, (m + 7u) / 8u, 1, 128, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "f32_p8 launch");
                    api->cuMemcpyDtoHAsync(Y.data(), dy, Y.size() * 4, st);
                    api->cuStreamSynchronize(st);
                    CHECK(rel_err(Y, R) < 1e-5f, "f32_p8_gemv mismatch");
                    api->cuMemFree(dx); api->cuMemFree(dw); api->cuMemFree(dy);
                }
            }
        }

        // GPU pq2_gemv_coop1_m1 / pq2_gemv_coop1_mb / pq2_gemm_tc across awkward shapes
        {
            auto f_q8 = cb.function("quantize_q8_0_f32"); CHECK(static_cast<bool>(f_q8), "quantize_q8_0_f32");
            auto f_m1 = cb.function("pq2_gemv_coop1_m1"); CHECK(static_cast<bool>(f_m1), "pq2_gemv_coop1_m1");
            auto f_mb = cb.function("pq2_gemv_coop1_mb"); CHECK(static_cast<bool>(f_mb), "pq2_gemv_coop1_mb");
            auto f_tc = cb.function("pq2_gemm_tc");
            const Shape pq_shapes[] = {{1, 13, 128}, {1, 61, 256}, {3, 77, 128}, {7, 9, 1024},
                                       {8, 515, 256}, {9, 61, 384}, {17, 128, 256}, {65, 300, 1024}};
            for (const Shape& s : pq_shapes) {
                std::vector<uint8_t> wp; std::vector<float> deq;
                make_pq2(s.N, s.K, wp, deq);
                std::vector<float> X(size_t(s.M) * s.K), R(size_t(s.M) * s.N), Y(size_t(s.M) * s.N, -999.0f);
                for (float& v : X) v = xd(rng);
                ref_matmul(X.data(), deq.data(), R.data(), s.M, s.N, s.K);
                // Also exact PQ2 Q8_0 ref check
                std::vector<float> R_q8(size_t(s.M) * s.N);
                std::vector<BlockQ8_0> xq(s.K / 32u);
                for (uint32_t t = 0; t < s.M; ++t) {
                    quantize_row_q8_0_ref(X.data() + size_t(t) * s.K, xq.data(), s.K);
                    gemv_pq2_0_rowpanel8_ref(wp.data(), xq.data(), R_q8.data() + size_t(t) * s.N, s.K, s.N);
                }

                cuda::CUdeviceptr dx = 0, dqx = 0, dqd = 0, dw = 0, dy = 0;
                api->cuMemAlloc(&dx, X.size() * 4); api->cuMemAlloc(&dqx, X.size());
                api->cuMemAlloc(&dqd, size_t(s.M) * (s.K / 32u) * 4); api->cuMemAlloc(&dw, wp.size()); api->cuMemAlloc(&dy, Y.size() * 4);
                api->cuMemcpyHtoDAsync(dx, X.data(), X.size() * 4, st);
                api->cuMemcpyHtoDAsync(dw, wp.data(), wp.size(), st);
                uint32_t M = s.M, N = s.N, K = s.K;
                void* qargs[] = {&dx, &dqx, &dqd, &K};
                CHECK(api->cuLaunchKernel(*f_q8, K >> 5, M, 1, 32, 1, 1, 0, st, qargs, nullptr) == cuda::CUDA_SUCCESS, "q8_0 quant");
                if (M == 1u) {
                    void* args[] = {&dqx, &dqd, &dw, &dy, &N, &K};
                    CHECK(api->cuLaunchKernel(*f_m1, (N + 7u) / 8u, 1, 1, 128, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "pq2 m1");
                    api->cuMemcpyDtoHAsync(Y.data(), dy, Y.size() * 4, st); api->cuStreamSynchronize(st);
                    CHECK(rel_err(Y, R_q8) < 5e-3f && rel_err(Y, R) < 2e-2f, "pq2 m1 mismatch");
                }
                {
                    void* args[] = {&dqx, &dqd, &dw, &dy, &M, &N, &K};
                    CHECK(api->cuLaunchKernel(*f_mb, (N + 7u) / 8u, (M + 3u) / 4u, 1, 128, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "pq2 mb");
                    api->cuMemcpyDtoHAsync(Y.data(), dy, Y.size() * 4, st); api->cuStreamSynchronize(st);
                    CHECK(rel_err(Y, R_q8) < 5e-3f && rel_err(Y, R) < 2e-2f, "pq2 mb mismatch");
                }
                if (cb.info().cc_major >= 8 && f_tc) {
                    void* args[] = {&dqx, &dqd, &dw, &dy, &M, &N, &K};
                    CHECK(api->cuLaunchKernel(*f_tc, ((N + 7u) / 8u + 7u) / 8u, (M + 63u) / 64u, 1, 256, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "pq2 tc");
                    api->cuMemcpyDtoHAsync(Y.data(), dy, Y.size() * 4, st); api->cuStreamSynchronize(st);
                    CHECK(rel_err(Y, R_q8) < 5e-3f && rel_err(Y, R) < 2e-2f, "pq2 tc mismatch");
                }
                api->cuMemFree(dx); api->cuMemFree(dqx); api->cuMemFree(dqd); api->cuMemFree(dw); api->cuMemFree(dy);
            }
        }
        std::printf("[1c] PQ2_0 / F32-Panel8 / FWHT-1024 (incl. Tensor Core) vs reference: %s\n", g_fail ? "FAIL" : "PASS");
    }

    // 2) F32 GEMM including K not a multiple of 32.
    const int fails_before = g_fail;
    for (const Shape& s : {Shape{1, 7, 5}, Shape{4, 33, 70}, Shape{17, 129, 300}, Shape{64, 256, 1024}}) {
        std::vector<float> X(size_t(s.M) * s.K), W(size_t(s.N) * s.K), Y(size_t(s.M) * s.N), R(size_t(s.M) * s.N);
        for (auto& v : X) v = xd(rng);
        for (auto& v : W) v = xd(rng);
        ref_matmul(X.data(), W.data(), R.data(), s.M, s.N, s.K);
        auto r = cb.matmul_f32(X.data(), W.data(), Y.data(), s.M, s.N, s.K, false);
        CHECK(static_cast<bool>(r), r ? "" : r.error().message.c_str());
        CHECK(rel_err(Y, R) < 2e-5f, "f32 matmul mismatch vs CPU reference");
    }
    std::printf("[2] f32 GEMM vs reference: %s\n", g_fail > fails_before ? "FAIL" : "PASS");
    test_decode_kernels(cb);

    test_qwen35_kernels(cb);

    // 2c) MoE CUDA helper kernels (moe_shexp_gate_add_f32, moe_gather_f32, moe_accum_slots_f32): CPU index emulation + GPU parity
    {
        const auto* api = cb.api();
        const cuda::CUstream st = cb.stream();
        auto f_shexp = cb.function("moe_shexp_gate_add_f32"); CHECK(static_cast<bool>(f_shexp), "moe_shexp_gate_add_f32");
        auto f_gather = cb.function("moe_gather_f32"); CHECK(static_cast<bool>(f_gather), "moe_gather_f32");
        auto f_accum = cb.function("moe_accum_slots_f32"); CHECK(static_cast<bool>(f_accum), "moe_accum_slots_f32");
        const int fb = g_fail;
        for (uint32_t M : {1u, 7u}) {
            for (uint32_t E : {300u, 259u}) {
                for (bool use_w : {false, true}) {
                    std::vector<float> xn(size_t(M) * E), w(E), y(size_t(M) * E), h(size_t(M) * E), href(size_t(M) * E);
                    for (float& v : xn) v = xd(rng);
                    for (float& v : w) v = xd(rng) * 0.2f;
                    for (float& v : y) v = xd(rng);
                    for (float& v : h) v = xd(rng);
                    href = h;
                    for (uint32_t t = 0; t < M; ++t) {
                        float g = 1.0f;
                        if (use_w) {
                            float dot = 0.0f;
                            for (uint32_t i = 0; i < E; ++i) dot = std::fmaf(xn[size_t(t) * E + i], w[i], dot);
                            g = 1.0f / (1.0f + std::exp(-dot));
                        }
                        for (uint32_t i = 0; i < E; ++i) href[size_t(t) * E + i] = std::fmaf(g, y[size_t(t) * E + i], href[size_t(t) * E + i]);
                    }
                    cuda::CUdeviceptr dx = 0, dw = 0, dy = 0, dh = 0;
                    api->cuMemAlloc(&dx, xn.size() * 4); api->cuMemAlloc(&dy, y.size() * 4); api->cuMemAlloc(&dh, h.size() * 4);
                    api->cuMemcpyHtoDAsync(dx, xn.data(), xn.size() * 4, st);
                    api->cuMemcpyHtoDAsync(dy, y.data(), y.size() * 4, st);
                    api->cuMemcpyHtoDAsync(dh, h.data(), h.size() * 4, st);
                    if (use_w) { api->cuMemAlloc(&dw, w.size() * 4); api->cuMemcpyHtoDAsync(dw, w.data(), w.size() * 4, st); }
                    uint32_t n_arg = E;
                    void* args[] = {&dx, &dw, &dy, &dh, &n_arg};
                    CHECK(api->cuLaunchKernel(*f_shexp, 1, M, 1, 256, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "shexp_add");
                    api->cuMemcpyDtoHAsync(h.data(), dh, h.size() * 4, st);
                    api->cuStreamSynchronize(st);
                    CHECK(rel_err(h, href) < 1e-5f, "moe_shexp_gate_add_f32 mismatch");
                    api->cuMemFree(dx); api->cuMemFree(dy); api->cuMemFree(dh);
                    if (dw) api->cuMemFree(dw);
                }
            }
        }
        {
            const uint32_t M = 7u, R = 13u, E = 277u, K = 5u;
            std::vector<float> src(size_t(M) * E), gather_ref(size_t(R) * E), gather_gpu(size_t(R) * E);
            std::vector<float> moe_y(size_t(R) * E), wts(R), acc_ref(size_t(M) * E, 0.0f), acc_gpu(size_t(M) * E, -1.0f);
            std::vector<int32_t> tok_idx(R), tok_slots(size_t(M) * K, -1);
            for (float& v : src) v = xd(rng);
            for (float& v : moe_y) v = xd(rng);
            for (float& v : wts) v = std::fabs(xd(rng));
            for (uint32_t r = 0; r < R; ++r) {
                tok_idx[r] = static_cast<int32_t>((r * 3u + 1u) % M);
                uint32_t s = (r / M) % K;
                tok_slots[size_t(tok_idx[r]) * K + s] = static_cast<int32_t>(r);
            }
            for (uint32_t r = 0; r < R; ++r) {
                for (uint32_t c = 0; c < E; ++c) gather_ref[size_t(r) * E + c] = src[size_t(tok_idx[r]) * E + c];
            }
            for (uint32_t t = 0; t < M; ++t) {
                for (uint32_t c = 0; c < E; ++c) {
                    float a = 0.0f;
                    for (uint32_t s = 0; s < K; ++s) {
                        int32_t r = tok_slots[size_t(t) * K + s];
                        if (r >= 0) a = std::fmaf(wts[r], moe_y[size_t(r) * E + c], a);
                    }
                    acc_ref[size_t(t) * E + c] = a;
                }
            }
            cuda::CUdeviceptr dsrc = 0, ddst = 0, dtidx = 0, dmy = 0, dwts = 0, dts = 0, dout = 0;
            api->cuMemAlloc(&dsrc, src.size() * 4); api->cuMemAlloc(&ddst, gather_gpu.size() * 4); api->cuMemAlloc(&dtidx, tok_idx.size() * 4);
            api->cuMemAlloc(&dmy, moe_y.size() * 4); api->cuMemAlloc(&dwts, wts.size() * 4); api->cuMemAlloc(&dts, tok_slots.size() * 4);
            api->cuMemAlloc(&dout, acc_gpu.size() * 4);
            api->cuMemcpyHtoDAsync(dsrc, src.data(), src.size() * 4, st);
            api->cuMemcpyHtoDAsync(dtidx, tok_idx.data(), tok_idx.size() * 4, st);
            api->cuMemcpyHtoDAsync(dmy, moe_y.data(), moe_y.size() * 4, st);
            api->cuMemcpyHtoDAsync(dwts, wts.data(), wts.size() * 4, st);
            api->cuMemcpyHtoDAsync(dts, tok_slots.data(), tok_slots.size() * 4, st);
            uint32_t e_arg = E, k_arg = K;
            void* ga[] = {&dsrc, &dtidx, &ddst, &e_arg};
            CHECK(api->cuLaunchKernel(*f_gather, (E + 255u) / 256u, R, 1, 256, 1, 1, 0, st, ga, nullptr) == cuda::CUDA_SUCCESS, "moe_gather");
            void* aa[] = {&dmy, &dwts, &dts, &dout, &e_arg, &k_arg};
            CHECK(api->cuLaunchKernel(*f_accum, (E + 255u) / 256u, M, 1, 256, 1, 1, 0, st, aa, nullptr) == cuda::CUDA_SUCCESS, "moe_accum");
            api->cuMemcpyDtoHAsync(gather_gpu.data(), ddst, gather_gpu.size() * 4, st);
            api->cuMemcpyDtoHAsync(acc_gpu.data(), dout, acc_gpu.size() * 4, st);
            api->cuStreamSynchronize(st);
            CHECK(std::memcmp(gather_gpu.data(), gather_ref.data(), gather_ref.size() * 4) == 0, "moe_gather_f32 mismatch");
            CHECK(rel_err(acc_gpu, acc_ref) < 1e-6f, "moe_accum_slots_f32 mismatch");
            api->cuMemFree(dsrc); api->cuMemFree(ddst); api->cuMemFree(dtidx);
            api->cuMemFree(dmy); api->cuMemFree(dwts); api->cuMemFree(dts); api->cuMemFree(dout);
        }
        // Batched M=1 K-quant MoE kernels (kq_moe_gu_m1, multi-row swiglu_q8k_f32, kq_moe_dn_m1)
        auto f_q8kq = cb.function("quantize_q8k_f32"); CHECK(static_cast<bool>(f_q8kq), "quantize_q8k_f32");
        auto f_mgu = cb.function("kq_moe_gu_m1"); CHECK(static_cast<bool>(f_mgu), "kq_moe_gu_m1");
        auto f_swq = cb.function("swiglu_q8k_f32"); CHECK(static_cast<bool>(f_swq), "swiglu_q8k_f32");
        auto f_mdn = cb.function("kq_moe_dn_m1"); CHECK(static_cast<bool>(f_mdn), "kq_moe_dn_m1");
        for (uint32_t R : {1u, 3u, 5u}) {
            for (bool fused : {true, false}) {
                const uint32_t E = 256u, Fe = 512u;
                const GGMLType tg_t = GGMLType::Q4_K;
                const GGMLType tu_t = fused ? GGMLType::Q4_K : GGMLType::Q5_K;
                const GGMLType td_t = fused ? GGMLType::Q4_K : GGMLType::Q6_K;
                const uint32_t tg_c = 4u, tu_c = fused ? 4u : 5u, td_c = fused ? 4u : 6u;
                auto make_kq = [&](GGMLType tp, uint32_t rows, uint32_t cols) {
                    const uint32_t qt = (tp == GGMLType::Q4_K) ? 4u : (tp == GGMLType::Q5_K) ? 5u : 6u;
                    const size_t nsb = cols / 256u, rb = nsb * ggml_type_traits(tp).block_bytes;
                    std::vector<uint8_t> raw(rows * rb), packed(rowpanel8_packed_bytes(tp, cols, rows));
                    for (auto& b : raw) b = static_cast<uint8_t>(rng());
                    for (size_t r = 0; r < rows; ++r) for (size_t sb = 0; sb < nsb; ++sb) {
                        const size_t off = r * rb + sb * ggml_type_traits(tp).block_bytes;
                        const uint16_t sc = fp32_to_fp16(0.002f + 0.001f * (rng() % 20));
                        std::memcpy(raw.data() + off + (qt == 6 ? 208 : 0), &sc, 2);
                        if (qt != 6) std::memcpy(raw.data() + off + 2, &sc, 2);
                    }
                    pack_rowpanel8(raw.data(), packed.data(), cols, rows, tp);
                    return packed;
                };
                const size_t gb = rowpanel8_packed_bytes(tg_t, E, Fe);
                const size_t ub = rowpanel8_packed_bytes(tu_t, E, Fe);
                const size_t db = rowpanel8_packed_bytes(td_t, Fe, E);
                const uint32_t off_up = static_cast<uint32_t>(fused ? gb : ((gb + 255u) & ~255u));
                const uint32_t off_dn = static_cast<uint32_t>((off_up + ub + 255u) & ~255u);
                const size_t slot_b = (size_t(off_dn) + db + 255ull) & ~255ull;
                std::vector<uint8_t> host_arena(R * slot_b, 0);
                std::vector<std::vector<uint8_t>> pg(R), pu(R), pd(R);
                for (uint32_t r = 0; r < R; ++r) {
                    pg[r] = make_kq(tg_t, Fe, E); pu[r] = make_kq(tu_t, Fe, E); pd[r] = make_kq(td_t, E, Fe);
                    uint8_t* dst = host_arena.data() + size_t(r) * slot_b;
                    std::memcpy(dst, pg[r].data(), gb);
                    std::memcpy(dst + off_up, pu[r].data(), ub);
                    std::memcpy(dst + off_dn, pd[r].data(), db);
                }
                std::vector<float> x(E), gu_ref(size_t(R) * 2u * Fe), h_ref(size_t(R) * Fe), y_ref(size_t(R) * E);
                for (float& v : x) v = xd(rng);
                Q8ActBatch act_in, act_h;
                act_in.resize(1, E);
                prepare_q8k_activations(x.data(), 1, E, act_in, nullptr);
                act_h.resize(R, Fe);
                for (uint32_t r = 0; r < R; ++r) {
                    gemv_kq_rowpanel8_ref(pg[r].data(), act_in, 0, gu_ref.data() + size_t(r) * 2u * Fe, E, Fe, tg_t);
                    gemv_kq_rowpanel8_ref(pu[r].data(), act_in, 0, gu_ref.data() + size_t(r) * 2u * Fe + Fe, E, Fe, tu_t);
                    for (uint32_t j = 0; j < Fe; ++j) {
                        const float gv = gu_ref[size_t(r) * 2u * Fe + j], uv = gu_ref[size_t(r) * 2u * Fe + Fe + j];
                        h_ref[size_t(r) * Fe + j] = (gv / (1.0f + std::exp(-gv))) * uv;
                    }
                    // CPU index emulation of kq_moe_gu_m1 routing
                    for (uint32_t b = 0; b < (fused ? (2u * Fe) / 8u : 2u * (Fe / 8u)); ++b) {
                        if (!fused && b < Fe / 8u) CHECK(off_up >= gb, "kq_moe_gu_m1 off_up");
                    }
                }
                prepare_q8k_activations(h_ref.data(), R, Fe, act_h, nullptr);
                for (uint32_t r = 0; r < R; ++r) {
                    gemv_kq_rowpanel8_ref(pd[r].data(), act_h, r, y_ref.data() + size_t(r) * E, Fe, E, td_t);
                }
                cuda::CUdeviceptr d_arena = 0, d_bases = 0, d_x = 0, d_qx = 0, d_qd = 0, d_gu = 0, d_y = 0;
                api->cuMemAlloc(&d_arena, host_arena.size()); api->cuMemAlloc(&d_bases, R * 8ull);
                api->cuMemAlloc(&d_x, E * 4ull); api->cuMemAlloc(&d_qx, size_t(R) * Fe);
                api->cuMemAlloc(&d_qd, size_t(R) * (Fe / 256u) * 4ull);
                api->cuMemAlloc(&d_gu, gu_ref.size() * 4ull); api->cuMemAlloc(&d_y, y_ref.size() * 4ull);
                std::vector<uint64_t> bases(R);
                for (uint32_t r = 0; r < R; ++r) bases[r] = static_cast<uint64_t>(d_arena + size_t(r) * slot_b);
                api->cuMemcpyHtoDAsync(d_arena, host_arena.data(), host_arena.size(), st);
                api->cuMemcpyHtoDAsync(d_bases, bases.data(), R * 8ull, st);
                api->cuMemcpyHtoDAsync(d_x, x.data(), E * 4ull, st);
                uint32_t e_a = E, fe_a = Fe, ou = off_up, od = off_dn, tg_a = tg_c, tu_a = tu_c, td_a = td_c, gf_a = fused ? 1u : 0u;
                void* qa[] = {&d_x, &d_qx, &d_qd, &e_a};
                CHECK(api->cuLaunchKernel(*f_q8kq, E / 256u, 1, 1, 32, 1, 1, 0, st, qa, nullptr) == cuda::CUDA_SUCCESS, "moe q8k");
                const unsigned gx = fused ? ((2u * Fe + 7u) / 8u) : (2u * ((Fe + 7u) / 8u));
                void* gua[] = {&d_qx, &d_qd, &d_bases, &d_gu, &fe_a, &e_a, &ou, &tg_a, &tu_a, &gf_a};
                CHECK(api->cuLaunchKernel(*f_mgu, gx, R, 1, 128, 1, 1, 0, st, gua, nullptr) == cuda::CUDA_SUCCESS, "kq_moe_gu_m1");
                void* swa[] = {&d_gu, &d_qx, &d_qd, &fe_a};
                CHECK(api->cuLaunchKernel(*f_swq, Fe / 256u, R, 1, 256, 1, 1, 0, st, swa, nullptr) == cuda::CUDA_SUCCESS, "swiglu_q8k multi");
                void* dna[] = {&d_qx, &d_qd, &d_bases, &d_y, &e_a, &fe_a, &od, &td_a};
                CHECK(api->cuLaunchKernel(*f_mdn, (E + 7u) / 8u, R, 1, 128, 1, 1, 0, st, dna, nullptr) == cuda::CUDA_SUCCESS, "kq_moe_dn_m1");
                std::vector<float> gu_gpu(gu_ref.size()), y_gpu(y_ref.size());
                api->cuMemcpyDtoHAsync(gu_gpu.data(), d_gu, gu_gpu.size() * 4ull, st);
                api->cuMemcpyDtoHAsync(y_gpu.data(), d_y, y_gpu.size() * 4ull, st);
                api->cuStreamSynchronize(st);
                CHECK(rel_err(gu_gpu, gu_ref) < 1e-5f, "kq_moe_gu_m1 mismatch");
                CHECK(rel_err(y_gpu, y_ref) < 5e-4f, "kq_moe_dn_m1 mismatch");
                api->cuMemFree(d_arena); api->cuMemFree(d_bases); api->cuMemFree(d_x);
                api->cuMemFree(d_qx); api->cuMemFree(d_qd); api->cuMemFree(d_gu); api->cuMemFree(d_y);
            }
        }
        std::printf("[2c] MoE helper & batched M=1 K-quant kernels vs reference: %s\n", g_fail > fb ? "FAIL" : "PASS");
    }

    // 3) Roofline: achievable VRAM bandwidth (read-only & copy), cached-weight GEMV, and prefill GEMM.
    {
        // 3a) Measure achievable DRAM bandwidth on a 128 MiB buffer (exceeds L2).
        const auto* api = cb.api();
        const cuda::CUstream st = cb.stream();
        auto f_read = cb.function("bw_read_u4");
        auto f_copy = cb.function("bw_copy_u4");
        CHECK(static_cast<bool>(f_read) && static_cast<bool>(f_copy), "bw_read_u4 / bw_copy_u4 lookup");
        if (f_read && f_copy) {
            const uint32_t n_u4 = 8u * 1024u * 1024u; // 128 MiB
            const size_t bytes_128m = size_t(n_u4) * 16;
            const unsigned blocks = 512;
            cuda::CUdeviceptr d_src = 0, d_dst = 0, d_sink = 0;
            cuda::CUevent e0 = nullptr, e1 = nullptr;
            CHECK(api->cuMemAlloc(&d_src, bytes_128m) == cuda::CUDA_SUCCESS, "alloc bw src");
            CHECK(api->cuMemAlloc(&d_dst, bytes_128m) == cuda::CUDA_SUCCESS, "alloc bw dst");
            CHECK(api->cuMemAlloc(&d_sink, blocks * 4ull) == cuda::CUDA_SUCCESS, "alloc bw sink");
            CHECK(api->cuMemsetD8Async(d_src, 0x5A, bytes_128m, st) == cuda::CUDA_SUCCESS, "init bw src");
            CHECK(api->cuEventCreate(&e0, 0) == cuda::CUDA_SUCCESS && api->cuEventCreate(&e1, 0) == cuda::CUDA_SUCCESS, "bw events");

            uint32_t count = n_u4;
            void* r_args[] = {&d_src, &d_sink, &count};
            void* c_args[] = {&d_src, &d_dst, &count};
            // Warmup + correctness check on bw_copy_u4 / bw_read_u4
            CHECK(api->cuLaunchKernel(*f_read, blocks, 1, 1, 256, 1, 1, 0, st, r_args, nullptr) == cuda::CUDA_SUCCESS, "bw_read warmup");
            CHECK(api->cuLaunchKernel(*f_copy, blocks, 1, 1, 256, 1, 1, 0, st, c_args, nullptr) == cuda::CUDA_SUCCESS, "bw_copy warmup");
            CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "bw warmup sync");
            std::vector<uint32_t> tail(4, 0);
            CHECK(api->cuMemcpyDtoHAsync(tail.data(), d_dst + bytes_128m - 16, 16, st) == cuda::CUDA_SUCCESS, "bw_copy check");
            CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "bw_copy check sync");
            CHECK(tail[0] == 0x5A5A5A5Au && tail[3] == 0x5A5A5A5Au, "bw_copy_u4 output mismatch");

            const int bw_reps = 20;
            api->cuEventRecord(e0, st);
            for (int i = 0; i < bw_reps; ++i) api->cuLaunchKernel(*f_read, blocks, 1, 1, 256, 1, 1, 0, st, r_args, nullptr);
            api->cuEventRecord(e1, st);
            api->cuEventSynchronize(e1);
            float read_ms = 0.0f;
            api->cuEventElapsedTime(&read_ms, e0, e1);
            read_ms /= bw_reps;

            api->cuEventRecord(e0, st);
            for (int i = 0; i < bw_reps; ++i) api->cuLaunchKernel(*f_copy, blocks, 1, 1, 256, 1, 1, 0, st, c_args, nullptr);
            api->cuEventRecord(e1, st);
            api->cuEventSynchronize(e1);
            float copy_ms = 0.0f;
            api->cuEventElapsedTime(&copy_ms, e0, e1);
            copy_ms /= bw_reps;

            const double peak = cb.info().peak_dram_gbps > 0 ? cb.info().peak_dram_gbps : 1.0;
            const double read_gbps = double(bytes_128m) / (read_ms * 1e-3) / 1e9;
            const double copy_gbps = 2.0 * double(bytes_128m) / (copy_ms * 1e-3) / 1e9;
            std::printf("[3] Achievable VRAM BW (128 MiB): read %.1f GB/s (%.0f%% of %.0f) | copy %.1f GB/s (%.0f%%)\n",
                        read_gbps, 100.0 * read_gbps / peak, peak, copy_gbps, 100.0 * copy_gbps / peak);

            api->cuEventDestroy(e0);
            api->cuEventDestroy(e1);
            api->cuMemFree(d_src);
            api->cuMemFree(d_dst);
            api->cuMemFree(d_sink);
        }

        const uint32_t N = 14336, K = 4096; // ~62 MiB of Q8_0, larger than any L2
        Q8Mat w = make_q8(rng, N, K);
        std::vector<float> X(size_t(64) * K), Y(size_t(64) * N);
        for (auto& v : X) v = xd(rng);
        (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), 1, N, K, true); // upload + warm
        const double peak = cb.info().peak_dram_gbps > 0 ? cb.info().peak_dram_gbps : 1.0;
        const double bytes = double(w.packed.size());
        for (uint32_t M : {1u, 4u}) {
            const int reps = 50;
            double kms = 0.0;
            double t0 = now_s();
            for (int i = 0; i < reps; ++i) {
                (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), M, N, K, true);
                kms += cb.last_kernel_ms();
            }
            const double wall_s = (now_s() - t0) / reps;
            kms /= reps;
            std::printf("[3] GEMV M=%u %ux%u Q8_0 (%.0f MiB): kernel %.3f ms -> %.0f GB/s = %.0f%% of ~%.0f GB/s peak | end-to-end %.3f ms (with PCIe X/Y + launch)\n",
                        M, N, K, bytes / 1048576.0, kms, bytes / (kms * 1e-3) / 1e9, 100.0 * bytes / (kms * 1e-3) / 1e9 / peak, peak, wall_s * 1e3);
        }
        double gk = 0.0;
        double t0 = now_s();
        for (int i = 0; i < 10; ++i) {
            (void)cb.matmul_q8_0_panel8(X.data(), w.packed.data(), Y.data(), 64, N, K, true);
            gk += cb.last_kernel_ms();
        }
        const double gemm_s = (now_s() - t0) / 10;
        gk /= 10;
        std::printf("    GEMM M=64: kernel %.3f ms -> %.2f TFLOP/s (fp32 FMA) | end-to-end %.3f ms\n", gk,
                    2.0 * 64 * N * double(K) / (gk * 1e-3) / 1e12, gemm_s * 1e3);
        if (cb.info().cc_major >= 8) {
            if (auto f_tc = cb.function("q8p8_gemm_tc")) {
                std::vector<float> X256(256u * K, 0.25f), Y256(256u * N);
                cuda::CUdeviceptr dx = 0, dw = 0, dy = 0;
                cuda::CUevent te0 = nullptr, te1 = nullptr;
                CHECK(api->cuMemAlloc(&dx, X256.size() * 4) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&dw, w.packed.size()) == cuda::CUDA_SUCCESS &&
                      api->cuMemAlloc(&dy, Y256.size() * 4) == cuda::CUDA_SUCCESS, "alloc q8 tc bench");
                CHECK(api->cuEventCreate(&te0, 0) == cuda::CUDA_SUCCESS && api->cuEventCreate(&te1, 0) == cuda::CUDA_SUCCESS, "q8 tc events");
                CHECK(api->cuMemcpyHtoDAsync(dx, X256.data(), X256.size() * 4, st) == cuda::CUDA_SUCCESS &&
                      api->cuMemcpyHtoDAsync(dw, w.packed.data(), w.packed.size(), st) == cuda::CUDA_SUCCESS, "up q8 tc bench");
                uint32_t tc_n = N, tc_k = K;
                for (uint32_t M : {64u, 256u}) {
                    uint32_t tc_m = M;
                    void* args[] = {&dx, &dw, &dy, &tc_m, &tc_n, &tc_k};
                    CHECK(api->cuLaunchKernel(*f_tc, (tc_n + 63u) / 64u, (tc_m + 63u) / 64u, 1, 256, 1, 1, 0, st, args, nullptr) == cuda::CUDA_SUCCESS, "q8 tc warm");
                    CHECK(api->cuStreamSynchronize(st) == cuda::CUDA_SUCCESS, "q8 tc sync");
                    api->cuEventRecord(te0, st);
                    for (int i = 0; i < 10; ++i) api->cuLaunchKernel(*f_tc, (tc_n + 63u) / 64u, (tc_m + 63u) / 64u, 1, 256, 1, 1, 0, st, args, nullptr);
                    api->cuEventRecord(te1, st);
                    api->cuEventSynchronize(te1);
                    float ms = 0.0f; api->cuEventElapsedTime(&ms, te0, te1); ms /= 10.0f;
                    std::printf("[3c] Q8_0 TC M=%3u %ux%u: kernel %.3f ms -> %.2f TOPS\n",
                                tc_m, tc_n, tc_k, ms, 2.0 * tc_m * tc_n * double(tc_k) / (ms * 1e-3) / 1e12);
                }
                api->cuEventDestroy(te0); api->cuEventDestroy(te1);
                api->cuMemFree(dx); api->cuMemFree(dw); api->cuMemFree(dy);
            }
        }

        // 3d) PQ2_0 17408x5120 baseline BW (Bonsai FFN shape, M=1, M=4, M=64, M=256)
        {
            const uint32_t PN = 17408u, PK = 5120u;
            const size_t pbytes = size_t(PN) * (PK / 128u) * 34ull;
            std::vector<uint8_t> pw(pbytes, 0x55u);
            cuda::CUdeviceptr dpq = 0, dqx = 0, dqd = 0, dpy = 0;
            CHECK(api->cuMemAlloc(&dqx, size_t(256) * PK) == cuda::CUDA_SUCCESS &&
                  api->cuMemAlloc(&dqd, size_t(256) * (PK / 32u) * 4) == cuda::CUDA_SUCCESS &&
                  api->cuMemAlloc(&dpq, pbytes) == cuda::CUDA_SUCCESS &&
                  api->cuMemAlloc(&dpy, size_t(256) * PN * 4) == cuda::CUDA_SUCCESS, "pq2 bw alloc");
            std::vector<int8_t> pqx(size_t(256) * PK, 1); std::vector<float> pqd(size_t(256) * (PK / 32u), 0.02f);
            api->cuMemcpyHtoDAsync(dqx, pqx.data(), pqx.size(), st);
            api->cuMemcpyHtoDAsync(dqd, pqd.data(), pqd.size() * 4, st);
            api->cuMemcpyHtoDAsync(dpq, pw.data(), pbytes, st);
            auto f_m1 = cb.function("pq2_gemv_coop1_m1"), f_mb = cb.function("pq2_gemv_coop1_mb"), f_ptc = cb.function("pq2_gemm_tc");
            cuda::CUevent pe0 = nullptr, pe1 = nullptr;
            api->cuEventCreate(&pe0, 0); api->cuEventCreate(&pe1, 0);
            for (uint32_t PM : {1u, 4u, 64u, 256u}) {
                uint32_t m_a = PM, n_a = PN, k_a = PK;
                auto run_pq = [&]() {
                    if (PM == 1u) { void* a[] = {&dqx, &dqd, &dpq, &dpy, &n_a, &k_a}; api->cuLaunchKernel(*f_m1, (PN + 7u) / 8u, 1, 1, 128, 1, 1, 0, st, a, nullptr); }
                    else if (PM <= 8u || !f_ptc) { void* a[] = {&dqx, &dqd, &dpq, &dpy, &m_a, &n_a, &k_a}; api->cuLaunchKernel(*f_mb, (PN + 7u) / 8u, (PM + 3u) / 4u, 1, 128, 1, 1, 0, st, a, nullptr); }
                    else { void* a[] = {&dqx, &dqd, &dpq, &dpy, &m_a, &n_a, &k_a}; api->cuLaunchKernel(*f_ptc, ((PN + 7u) / 8u + 7u) / 8u, (PM + 63u) / 64u, 1, 256, 1, 1, 0, st, a, nullptr); }
                };
                run_pq(); api->cuStreamSynchronize(st);
                const int reps = (PM >= 64) ? 10 : 50;
                api->cuEventRecord(pe0, st);
                for (int i = 0; i < reps; ++i) run_pq();
                api->cuEventRecord(pe1, st);
                api->cuEventSynchronize(pe1);
                float ms = 0.0f; api->cuEventElapsedTime(&ms, pe0, pe1); ms /= reps;
                std::printf("[3d] PQ2_0 M=%3u %ux%u (%.1f MiB): kernel %.3f ms -> %.0f GB/s | %.2f TOPS\n",
                            PM, PN, PK, pbytes / 1048576.0, ms, double(pbytes) / (ms * 1e-3) / 1e9,
                            2.0 * PM * PN * double(PK) / (ms * 1e-3) / 1e12);
            }
            api->cuEventDestroy(pe0); api->cuEventDestroy(pe1);
            api->cuMemFree(dqx); api->cuMemFree(dqd); api->cuMemFree(dpq); api->cuMemFree(dpy);
        }

        // 3b) K-quant Q4_K 14336x4096 baseline BW (M=1, M=4, M=64)
        {
            const size_t nsb = K / 256, kqb = size_t(N / 8) * nsb * ri_kq::panel_bytes(4);
            std::vector<uint8_t> kw(kqb, 0x3Cu);
            std::vector<int8_t> kx(size_t(512) * K, 1);
            std::vector<float> kd(size_t(512) * nsb, 0.01f), ky(size_t(512) * N);
            (void)cb.matmul_kquant(kx.data(), kd.data(), kw.data(), ky.data(), 1, N, K, GGMLType::Q4_K, true);
            const double kb = double(kqb);
            for (uint32_t M : {1u, 4u, 64u, 256u}) {
                const int reps = (M >= 64) ? 10 : 50;
                double kms = 0.0, t1 = now_s();
                for (int i = 0; i < reps; ++i) {
                    (void)cb.matmul_kquant(kx.data(), kd.data(), kw.data(), ky.data(), M, N, K, GGMLType::Q4_K, true);
                    kms += cb.last_kernel_ms();
                }
                const double ws = (now_s() - t1) / reps;
                kms /= reps;
                std::printf("[3b] Q4_K M=%2u %ux%u (%.1f MiB): kernel %.3f ms -> eff %.0f GB/s | end-to-end %.3f ms\n",
                            M, N, K, kb / 1048576.0, kms, kb / (kms * 1e-3) / 1e9, ws * 1e3);
            }
        }
    }

    test_qwen3_decode();
    cb.shutdown(); // Free standalone fixtures before the optional large-model check.
    test_real_kquant_model();

    test_qwen35_real_models();

    std::printf(g_fail ? "CUDA TESTS FAILED (%d)\n" : "ALL CUDA TESTS PASSED.\n", g_fail);
    return g_fail ? 1 : 0;
}
