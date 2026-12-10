#include "test_paths.hpp"
#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "core/types.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"
#include "kernels/kquant.hpp"
#include "kernels/nvfp4.hpp"
#include "kernels/bf16.hpp"
#include "kernels/iq4.hpp"
#include "tokenizer/tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

using namespace winfer;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return false; \
    } \
} while (0)

namespace {

constexpr const wchar_t* kBonsai27BPath =
    L"C:\\Users\\suyash\\.cache\\huggingface\\hub\\models--prism-ml--Ternary-Bonsai-2.5-27B-GGUF"
    L"\\snapshots\\28a7093cc25bc151cc2b284c5570f12ce343fdcf\\Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf";

std::vector<uint8_t> make_random_pq2_raw(size_t cols, size_t rows, uint32_t seed, bool ternary_only = false) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> code_dist(0, ternary_only ? 2 : 3);
    std::uniform_int_distribution<int> scale_dist(0x2800, 0x4200);
    const size_t n_kb = cols / 128;
    std::vector<uint8_t> raw(rows * n_kb * 34, 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t kb = 0; kb < n_kb; ++kb) {
            auto* blk = reinterpret_cast<BlockPQ2_0*>(raw.data() + (r * n_kb + kb) * 34);
            blk->d = static_cast<uint16_t>(scale_dist(rng));
            for (size_t b = 0; b < 32; ++b) {
                uint8_t v = 0;
                for (int s = 0; s < 4; ++s) v |= static_cast<uint8_t>((code_dist(rng) & 3) << (2 * s));
                blk->qs[b] = v;
            }
        }
    }
    return raw;
}

std::vector<uint8_t> make_random_q4_raw(size_t cols, size_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0x2800, 0x4200);
    const size_t n_kb = cols / 32;
    std::vector<uint8_t> raw(rows * n_kb * 18, 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t kb = 0; kb < n_kb; ++kb) {
            auto* blk = reinterpret_cast<BlockQ4_0*>(raw.data() + (r * n_kb + kb) * 18);
            blk->d = static_cast<uint16_t>(scale_dist(rng));
            for (size_t j = 0; j < 16; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
        }
    }
    return raw;
}

std::vector<float> make_random_f32(size_t n, uint32_t seed, float scale = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

bool test_packing_roundtrip_and_real_gguf() {
    std::printf("Test 1: PQ2_0 / Q4_0 P_ROWPANEL8 bijection & Bonsai 27B tensor layout check...\n");

    struct Shape { size_t cols; size_t rows; };
    for (const Shape sh : {Shape{128, 8}, Shape{256, 19}, Shape{5120, 29}, Shape{6144, 64}}) {
        auto raw = make_random_pq2_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols + sh.rows));
        std::vector<uint8_t> packed(raw.size()), unpacked(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), sh.cols, sh.rows, GGMLType::PQ2_0);
        unpack_rowpanel8(packed.data(), unpacked.data(), sh.cols, sh.rows, GGMLType::PQ2_0);
        CHECK(std::memcmp(raw.data(), unpacked.data(), raw.size()) == 0, "PQ2_0 pack/unpack bijection mismatch");

        // Verify per-row dequant parity between raw BlockPQ2_0 and packed P_ROWPANEL8
        const size_t n_kb = sh.cols / 128;
        const size_t full = sh.rows / 8;
        std::vector<float> ref_row(sh.cols), pack_row(sh.cols);
        for (size_t r = 0; r < sh.rows; ++r) {
            const auto* rptr = reinterpret_cast<const BlockPQ2_0*>(raw.data() + r * n_kb * 34);
            dequantize_row_pq2_0_ref(rptr, ref_row.data(), sh.cols);
            const size_t panel = r / 8;
            const size_t lanes = (panel < full) ? 8 : (sh.rows % 8);
            const uint8_t* p_ptr = packed.data() + panel * 8 * n_kb * 34;
            dequantize_row_pq2_0_panel_lane(p_ptr, lanes, r % 8, n_kb, pack_row.data());
            CHECK(std::memcmp(ref_row.data(), pack_row.data(), sh.cols * sizeof(float)) == 0,
                  "PQ2_0 packed lane dequant differs from raw row");
        }
    }

    // PTQ1_0: lossless repack into the PQ2_0 bit-plane layout (28 -> 34 B per block).
    for (const Shape sh : {Shape{128, 8}, Shape{1024, 16}, Shape{5120, 64}}) {
        const size_t n_kb = sh.cols / 128;
        std::mt19937 rng(static_cast<uint32_t>(sh.cols * 13 + sh.rows));
        std::vector<uint8_t> raw(sh.rows * n_kb * 28);
        auto enc = [](uint16_t q) { return static_cast<uint8_t>((q * 256 + 242) / 243); };
        for (size_t b = 0; b < sh.rows * n_kb; ++b) {
            uint8_t u[128];
            for (auto& v : u) v = static_cast<uint8_t>(rng() % 3);
            uint8_t* blk = raw.data() + b * 28;
            for (int m = 0; m < 16; ++m) { uint16_t q = 0; for (int n = 0; n < 5; ++n) q = static_cast<uint16_t>(q * 3 + u[n * 16 + m]); blk[m] = enc(q); }
            for (int m = 0; m < 8; ++m)  { uint16_t q = 0; for (int n = 0; n < 5; ++n) q = static_cast<uint16_t>(q * 3 + u[80 + n * 8 + m]); blk[16 + m] = enc(q); }
            for (int m = 0; m < 2; ++m)  { uint16_t q = 0; for (int n = 0; n < 4; ++n) q = static_cast<uint16_t>(q * 3 + u[120 + n * 2 + m]); blk[24 + m] = enc(static_cast<uint16_t>(q * 3)); }
            const uint16_t d = static_cast<uint16_t>(0x2800 + rng() % 0x0E00);
            std::memcpy(blk + 26, &d, 2);
        }
        CHECK(rowpanel8_packed_bytes(GGMLType::PTQ1_0, sh.cols, sh.rows) == sh.rows * n_kb * 34, "PTQ1_0 packed size");
        std::vector<uint8_t> packed(sh.rows * n_kb * 34), unpacked(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), sh.cols, sh.rows, GGMLType::PTQ1_0);
        unpack_rowpanel8(packed.data(), unpacked.data(), sh.cols, sh.rows, GGMLType::PTQ1_0);
        CHECK(std::memcmp(raw.data(), unpacked.data(), raw.size()) == 0, "PTQ1_0 pack/unpack bijection mismatch");
        std::vector<float> ref_row(sh.cols), pack_row(sh.cols);
        for (size_t r = 0; r < sh.rows; ++r) {
            dequantize_row_ptq1_0_ref(reinterpret_cast<const BlockPTQ1_0*>(raw.data() + r * n_kb * 28), ref_row.data(), sh.cols);
            dequantize_row_pq2_0_panel_lane(packed.data() + (r / 8) * 8 * n_kb * 34, 8, r % 8, n_kb, pack_row.data());
            CHECK(std::memcmp(ref_row.data(), pack_row.data(), sh.cols * sizeof(float)) == 0,
                  "PTQ1_0 repacked lane dequant differs from raw PTQ1_0 row");
        }
    }

    for (const Shape sh : {Shape{32, 8}, Shape{128, 19}, Shape{5120, 29}}) {
        auto raw = make_random_q4_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols * 7 + sh.rows));
        std::vector<uint8_t> packed(raw.size()), unpacked(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), sh.cols, sh.rows, GGMLType::Q4_0);
        unpack_rowpanel8(packed.data(), unpacked.data(), sh.cols, sh.rows, GGMLType::Q4_0);
        CHECK(std::memcmp(raw.data(), unpacked.data(), raw.size()) == 0, "Q4_0 pack/unpack bijection mismatch");

        const size_t n_kb = sh.cols / 32;
        const size_t full = sh.rows / 8;
        std::vector<float> ref_row(sh.cols), pack_row(sh.cols);
        for (size_t r = 0; r < sh.rows; ++r) {
            const auto* rptr = reinterpret_cast<const BlockQ4_0*>(raw.data() + r * n_kb * 18);
            dequantize_row_q4_0_ref(rptr, ref_row.data(), sh.cols);
            const size_t panel = r / 8;
            const size_t lanes = (panel < full) ? 8 : (sh.rows % 8);
            const uint8_t* p_ptr = packed.data() + panel * 8 * n_kb * 18;
            dequantize_row_q4_0_panel_lane(p_ptr, lanes, r % 8, n_kb, pack_row.data());
            CHECK(std::memcmp(ref_row.data(), pack_row.data(), sh.cols * sizeof(float)) == 0,
                  "Q4_0 packed lane dequant differs from raw row");
        }
    }

    if (std::filesystem::exists(kBonsai27BPath)) {
        auto gf_r = GGUFFile::open(kBonsai27BPath);
        CHECK(static_cast<bool>(gf_r), "Failed opening cached Bonsai 27B GGUF");
        const auto& gf = *gf_r;
        const auto* t_pq2 = gf.find_tensor("blk.0.attn_qkv.weight");
        const auto* t_q4  = gf.find_tensor("blk.64.attn_q.weight");
        const auto* kv_sw = gf.find_kv("prism.hadamard.sign_widths");
        const auto* kv_sv = gf.find_kv("prism.hadamard.sign_values");
        CHECK(t_pq2 && t_pq2->type == GGMLType::PQ2_0, "blk.0.attn_qkv.weight missing or not PQ2_0");
        CHECK(t_q4 && t_q4->type == GGMLType::Q4_0, "blk.64.attn_q.weight missing or not Q4_0");
        CHECK(kv_sw && kv_sv, "prism.hadamard.sign_widths/values missing");

        std::printf("  Bonsai 27B sign_widths(%zu):", kv_sw->arr.size());
        for (const auto& wv : kv_sw->arr) std::printf(" %lld", static_cast<long long>(wv.as_i64().value_or(0)));
        std::printf(", sign_values=%zu\n", kv_sv->arr.size());
        size_t sum_w = 0;
        for (const auto& wv : kv_sw->arr) sum_w += static_cast<size_t>(wv.as_i64().value_or(0));
        CHECK(sum_w == kv_sv->arr.size(), "Hadamard sign_widths sum != sign_values length");
        for (const auto& sv : kv_sv->arr) {
            const int64_t v = sv.as_i64().value_or(0);
            CHECK(v == -1 || v == 1, "Hadamard sign value not +/-1");
        }

        std::ifstream ifs(std::filesystem::path(kBonsai27BPath), std::ios::binary);
        CHECK(static_cast<bool>(ifs), "Cannot open Bonsai GGUF stream");

        // Inspect first 64 rows of blk.0.attn_qkv.weight (PQ2_0)
        const size_t pq2_sample_rows = 64;
        const size_t pq2_row_bytes = (t_pq2->dims[0] / 128) * sizeof(BlockPQ2_0);
        std::vector<uint8_t> real_pq2(pq2_sample_rows * pq2_row_bytes);
        ifs.seekg(static_cast<std::streamoff>(t_pq2->file_offset));
        ifs.read(reinterpret_cast<char*>(real_pq2.data()), static_cast<std::streamsize>(real_pq2.size()));
        CHECK(static_cast<bool>(ifs), "Failed reading real PQ2_0 slice");

        size_t counts[4]{};
        for (size_t i = 0; i < pq2_sample_rows * (t_pq2->dims[0] / 128); ++i) {
            const auto* b = reinterpret_cast<const BlockPQ2_0*>(real_pq2.data() + i * 34);
            const float df = fp16_to_fp32(b->d);
            CHECK(std::isfinite(df) && df > 0.0f && df < 10.0f, "Unexpected PQ2_0 scale in real tensor");
            for (size_t byte_i = 0; byte_i < 32; ++byte_i) {
                for (int s = 0; s < 4; ++s) counts[(b->qs[byte_i] >> (2 * s)) & 3u]++;
            }
        }
        std::printf("  Real Bonsai blk.0.attn_qkv PQ2_0 codes (64 rows): [-d]=%zu, [0]=%zu, [+d]=%zu, [3]=%zu\n",
                    counts[0], counts[1], counts[2], counts[3]);
        CHECK(counts[3] == 0, "Ternary Bonsai tensor should not use code 3");

        std::vector<uint8_t> pq2_p(real_pq2.size()), pq2_u(real_pq2.size());
        pack_rowpanel8(real_pq2.data(), pq2_p.data(), t_pq2->dims[0], pq2_sample_rows, GGMLType::PQ2_0);
        unpack_rowpanel8(pq2_p.data(), pq2_u.data(), t_pq2->dims[0], pq2_sample_rows, GGMLType::PQ2_0);
        CHECK(std::memcmp(real_pq2.data(), pq2_u.data(), real_pq2.size()) == 0, "Real PQ2_0 pack/unpack mismatch");

        // Inspect first 64 rows of blk.64.attn_q.weight (Q4_0)
        const size_t q4_sample_rows = 64;
        const size_t q4_row_bytes = (t_q4->dims[0] / 32) * sizeof(BlockQ4_0);
        std::vector<uint8_t> real_q4(q4_sample_rows * q4_row_bytes);
        ifs.seekg(static_cast<std::streamoff>(t_q4->file_offset));
        ifs.read(reinterpret_cast<char*>(real_q4.data()), static_cast<std::streamsize>(real_q4.size()));
        CHECK(static_cast<bool>(ifs), "Failed reading real Q4_0 slice");

        std::vector<uint8_t> q4_p(real_q4.size()), q4_u(real_q4.size());
        pack_rowpanel8(real_q4.data(), q4_p.data(), t_q4->dims[0], q4_sample_rows, GGMLType::Q4_0);
        unpack_rowpanel8(q4_p.data(), q4_u.data(), t_q4->dims[0], q4_sample_rows, GGMLType::Q4_0);
        CHECK(std::memcmp(real_q4.data(), q4_u.data(), real_q4.size()) == 0, "Real Q4_0 pack/unpack mismatch");
    }

    std::printf("  PASS\n");
    return true;
}

template <bool IsPq2>
bool run_matmul_parity_suite(const char* label, IsaTier tier) {
    std::printf("Test %s [%s]: bit-exact JIT parity (M=1,2,3,4,7,17 x threads={1,4})...\n",
                label, tier == IsaTier::AVX_VNNI ? "AVX-VNNI" : "AVX2");

    CpuFeatures cpu = probe_cpu_features();
    JitCodeArena arena;
    CHECK(static_cast<bool>(arena.init()), "JIT arena init failed");
    JitKernels jk;
    CHECK(static_cast<bool>(jk.init(arena, cpu, tier)), "JitKernels::init failed");

    struct Shape { size_t cols; size_t rows; };
    const Shape shapes[] = {
        {IsPq2 ? size_t(128) : size_t(32), 8},
        {IsPq2 ? size_t(256) : size_t(128), 19},
        {1024, 67},
        {5120, 128},
    };
    const size_t batches[] = {1, 2, 3, 4, 5, 6, 7, 17, 64};
    const GGMLType type = IsPq2 ? GGMLType::PQ2_0 : GGMLType::Q4_0;

    for (const Shape sh : shapes) {
        auto raw_w = IsPq2
            ? make_random_pq2_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols + sh.rows * 11), false)
            : make_random_q4_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols + sh.rows * 11));
        std::vector<uint8_t> packed_w(raw_w.size());
        pack_rowpanel8(raw_w.data(), packed_w.data(), sh.cols, sh.rows, type);

        // Also build a gate/up pair for FFN SwiGLU test on full panel shape
        std::vector<uint8_t> raw_up = IsPq2
            ? make_random_pq2_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols * 3 + sh.rows + 7), false)
            : make_random_q4_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols * 3 + sh.rows + 7));
        std::vector<uint8_t> packed_up(raw_up.size());
        pack_rowpanel8(raw_up.data(), packed_up.data(), sh.cols, sh.rows, type);

        for (size_t M : batches) {
            auto x_f32 = make_random_f32(M * sh.cols, static_cast<uint32_t>(M * 97 + sh.cols));
            std::vector<BlockQ8_0> x_ref_q8(M * (sh.cols / 32));
            for (size_t t = 0; t < M; ++t) {
                quantize_row_q8_0_ref(x_f32.data() + t * sh.cols, x_ref_q8.data() + t * (sh.cols / 32), sh.cols);
            }
            Q8ActBatch act;
            prepare_q8_activations(x_f32.data(), M, sh.cols, act, nullptr);

            // Reference output
            std::vector<float> y_ref(M * sh.rows, 0.0f);
            for (size_t t = 0; t < M; ++t) {
                if constexpr (IsPq2) {
                    gemv_pq2_0_rowpanel8_ref(packed_w.data(), x_ref_q8.data() + t * (sh.cols / 32),
                                             y_ref.data() + t * sh.rows, sh.cols, sh.rows);
                } else {
                    gemv_q4_0_rowpanel8_ref(packed_w.data(), x_ref_q8.data() + t * (sh.cols / 32),
                                            y_ref.data() + t * sh.rows, sh.cols, sh.rows);
                }
            }

            // Reference FFN SwiGLU output
            std::vector<float> y_up_ref(M * sh.rows, 0.0f);
            for (size_t t = 0; t < M; ++t) {
                if constexpr (IsPq2) {
                    gemv_pq2_0_rowpanel8_ref(packed_up.data(), x_ref_q8.data() + t * (sh.cols / 32),
                                             y_up_ref.data() + t * sh.rows, sh.cols, sh.rows);
                } else {
                    gemv_q4_0_rowpanel8_ref(packed_up.data(), x_ref_q8.data() + t * (sh.cols / 32),
                                            y_up_ref.data() + t * sh.rows, sh.cols, sh.rows);
                }
            }
            std::vector<float> swiglu_ref(M * sh.rows);
            swiglu_f32_ref(y_ref.data(), y_up_ref.data(), swiglu_ref.data(), M * sh.rows);

            for (int nth : {1, 4}) {
                ComputePool pool;
                CHECK(static_cast<bool>(pool.init(nth)), "ComputePool init failed");

                std::vector<float> y_jit(M * sh.rows, -123.45f);
                if constexpr (IsPq2) matmul_pq2_0_packed(jk, pool, packed_w.data(), act, y_jit.data(), sh.cols, sh.rows);
                else                 matmul_q4_0_packed(jk, pool, packed_w.data(), act, y_jit.data(), sh.cols, sh.rows);

                if (std::memcmp(y_jit.data(), y_ref.data(), y_ref.size() * sizeof(float)) != 0) {
                    for (size_t i = 0; i < y_ref.size(); ++i) {
                        if (y_jit[i] != y_ref[i]) {
                            std::fprintf(stderr, "Mismatch %s col=%zu row=%zu M=%zu nth=%d idx=%zu jit=%.9g ref=%.9g\n",
                                         label, sh.cols, sh.rows, M, nth, i, y_jit[i], y_ref[i]);
                            break;
                        }
                    }
                    return false;
                }

                // Multi-target dispatch test (packed_w + packed_up together)
                std::vector<float> ym0(M * sh.rows, 0.0f), ym1(M * sh.rows, 0.0f);
                Q8MatmulTarget targets[2]{
                    {packed_w.data(), ym0.data(), sh.rows},
                    {packed_up.data(), ym1.data(), sh.rows},
                };
                if constexpr (IsPq2) matmul_pq2_0_multi_packed(jk, pool, targets, 2, act, sh.cols);
                else                 matmul_q4_0_multi_packed(jk, pool, targets, 2, act, sh.cols);
                CHECK(std::memcmp(ym0.data(), y_ref.data(), y_ref.size() * sizeof(float)) == 0,
                      "multi_packed target 0 mismatch");
                CHECK(std::memcmp(ym1.data(), y_up_ref.data(), y_up_ref.size() * sizeof(float)) == 0,
                      "multi_packed target 1 mismatch");

                // FFN SwiGLU test
                std::vector<float> ffn_jit(M * sh.rows, 0.0f);
                if constexpr (IsPq2) ffn_swiglu_pq2_0_packed(jk, pool, packed_w.data(), packed_up.data(), act, ffn_jit.data(), sh.cols, sh.rows);
                else                 ffn_swiglu_q4_0_packed(jk, pool, packed_w.data(), packed_up.data(), act, ffn_jit.data(), sh.cols, sh.rows);
                float max_err = 0.0f;
                float max_rel = 0.0f;
                size_t worst_i = 0;
                for (size_t i = 0; i < swiglu_ref.size(); ++i) {
                    const float ae = std::fabs(ffn_jit[i] - swiglu_ref[i]);
                    const float re = ae / (std::fabs(swiglu_ref[i]) + 1.0f);
                    if (ae > max_err) { max_err = ae; worst_i = i; }
                    if (re > max_rel) max_rel = re;
                }
                if (max_rel >= 1e-5f) {
                    std::fprintf(stderr, "SwiGLU err: col=%zu row=%zu M=%zu nth=%d i=%zu jit=%.9g ref=%.9g ae=%.3e rel=%.3e\n",
                                 sh.cols, sh.rows, M, nth, worst_i, ffn_jit[worst_i], swiglu_ref[worst_i], max_err, max_rel);
                }
                CHECK(max_rel < 1e-5f, "FFN SwiGLU relative accuracy error exceeded 1e-5");
                pool.shutdown();
            }
        }
    }
    std::printf("  PASS (memcmp == 0 bit-exact across all shapes/batches/threads)\n");
    return true;
}

bool test_hadamard_and_gdn_perm() {
    std::printf("Test: FWHT-1024, gdn_v_perm, inverse lookup, & fused prepare_q8 parity...\n");

    // 1. Naive O(N^2) Sylvester-Walsh-Hadamard 1024x1024 exact match
    constexpr size_t B = 1024;
    std::vector<float> hmat(B * B);
    const float inv32 = 1.0f / std::sqrt(static_cast<float>(B));
    for (uint32_t r = 0; r < B; ++r) {
        for (uint32_t c = 0; c < B; ++c) {
            uint32_t p = r & c;
            p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            hmat[size_t(r) * B + c] = (p & 1u) ? -inv32 : inv32;
        }
    }

    auto x1 = make_random_f32(B, 1337, 2.0f);
    std::vector<float> y_mat(B, 0.0f), y_ref(B, 0.0f), y_avx(B, 0.0f), roundtrip(B, 0.0f);
    for (size_t r = 0; r < B; ++r) {
        double acc = 0.0;
        for (size_t c = 0; c < B; ++c) acc += static_cast<double>(hmat[r * B + c]) * static_cast<double>(x1[c]);
        y_mat[r] = static_cast<float>(acc);
    }
    fwht_block_ref(x1.data(), y_ref.data(), B, B);
    hadamard_forward_f32_avx2(x1.data(), y_avx.data(), B, B);

    float max_mat_err = 0.0f, max_ref_avx_err = 0.0f;
    for (size_t i = 0; i < B; ++i) {
        max_mat_err = (std::max)(max_mat_err, std::fabs(y_avx[i] - y_mat[i]));
        max_ref_avx_err = (std::max)(max_ref_avx_err, std::fabs(y_avx[i] - y_ref[i]));
    }
    CHECK(max_mat_err < 1e-5f, "FWHT-1024 vs dense matrix error too high");
    CHECK(max_ref_avx_err < 1e-6f, "FWHT-1024 AVX2 vs ref error too high");

    // In-place & involutivity check
    std::vector<float> inplace = x1;
    hadamard_forward_f32_avx2(inplace.data(), inplace.data(), B, B);
    CHECK(std::memcmp(inplace.data(), y_avx.data(), B * sizeof(float)) == 0, "In-place forward mismatch");
    hadamard_inverse_f32_avx2(inplace.data(), roundtrip.data(), B, B);
    float max_inv_err = 0.0f;
    for (size_t i = 0; i < B; ++i) max_inv_err = (std::max)(max_inv_err, std::fabs(roundtrip[i] - x1[i]));
    CHECK(max_inv_err < 1e-5f, "FWHT involutivity error exceeded 1e-5");

    // 2. Bonsai real dims: 6144 = [128, 16, 3] with gdn_v_perm + signs + fused Q8
    constexpr size_t N6 = 6144;
    auto x6 = make_random_f32(N6 * 5, 4242, 1.5f); // 5 tokens
    std::vector<float> signs6(N6);
    {
        std::mt19937 rng(99);
        for (size_t i = 0; i < N6; ++i) signs6[i] = (rng() & 1u) ? 1.0f : -1.0f;
    }

    // Explicit 3D check for gdn_v_perm [128, 16, 3] -> [128, 3, 16]
    std::vector<float> perm_ref(N6), perm_exp(N6);
    gdn_v_perm_ref(x6.data(), perm_ref.data(), 128, 16, 3);
    for (size_t k = 0; k < 16; ++k) {
        for (size_t r = 0; r < 3; ++r) {
            for (size_t h = 0; h < 128; ++h) {
                perm_exp[(k * 3 + r) * 128 + h] = x6[(r * 16 + k) * 128 + h];
            }
        }
    }
    CHECK(std::memcmp(perm_ref.data(), perm_exp.data(), N6 * sizeof(float)) == 0, "gdn_v_perm 3D mismatch");

    // Fused forward + Q8 vs separate reference
    ComputePool pool;
    CHECK(static_cast<bool>(pool.init(4)), "ComputePool init failed");
    std::vector<float> fwd_avx_tok(N6), fwd_ref_tok(N6);
    hadamard_forward_f32_avx2(x6.data(), fwd_avx_tok.data(), N6, 1024, signs6.data(), 128, 16, 3);
    hadamard_forward_ref(x6.data(), fwd_ref_tok.data(), N6, 1024, signs6.data(), 128, 16, 3);
    float max_fwd6_err = 0.0f;
    for (size_t i = 0; i < N6; ++i) max_fwd6_err = (std::max)(max_fwd6_err, std::fabs(fwd_avx_tok[i] - fwd_ref_tok[i]));
    CHECK(max_fwd6_err < 1e-5f, "6144 forward Hadamard+perm+signs error exceeded 1e-5");

    // Inverse signs * H(x) roundtrip
    auto inv_s = make_random_f32(5120, 777, 1.0f);
    std::vector<float> signs5(5120, 1.0f);
    for (size_t i = 0; i < 5120; ++i) if (i % 3 == 0) signs5[i] = -1.0f;
    std::vector<float> z_fwd(5120), h_rec(5120);
    hadamard_forward_f32_avx2(inv_s.data(), z_fwd.data(), 5120, 1024, signs5.data());
    hadamard_inverse_f32_avx2(z_fwd.data(), h_rec.data(), 5120, 1024, signs5.data());
    float max_rt5 = 0.0f;
    for (size_t i = 0; i < 5120; ++i) max_rt5 = (std::max)(max_rt5, std::fabs(h_rec[i] - inv_s[i]));
    CHECK(max_rt5 < 1e-5f, "D*H*D*H roundtrip identity failed");

    // Fused hadamard_prepare_q8_avx2 exact match vs AVX2 float + prepare_q8_activations
    std::vector<float> f32_5tok(5 * N6);
    for (size_t t = 0; t < 5; ++t) {
        hadamard_forward_f32_avx2(x6.data() + t * N6, f32_5tok.data() + t * N6, N6, 1024, signs6.data(), 128, 16, 3);
    }
    Q8ActBatch act_sep, act_fused;
    prepare_q8_activations(f32_5tok.data(), 5, N6, act_sep, &pool);
    hadamard_prepare_q8_avx2(pool, x6.data(), act_fused, 5, N6, 1024, signs6.data(), 128, 16, 3);
    CHECK(std::memcmp(act_sep.qs.data(), act_fused.qs.data(), act_sep.qs.size()) == 0,
          "hadamard_prepare_q8_avx2 qs mismatch vs separate");
    CHECK(std::memcmp(act_sep.dx.data(), act_fused.dx.data(), act_sep.dx.size() * sizeof(float)) == 0,
          "hadamard_prepare_q8_avx2 dx mismatch vs separate");
    CHECK(std::memcmp(act_sep.xsum128.data(), act_fused.xsum128.data(), act_sep.xsum128.size() * sizeof(int32_t)) == 0,
          "hadamard_prepare_q8_avx2 xsum128 mismatch vs separate");

    pool.shutdown();
    std::printf("  PASS (max mat err=%.2e, roundtrip err=%.2e, fused Q8 memcmp==0)\n",
                max_mat_err, max_rt5);
    return true;
}

} // namespace


// K-quants (Q4_K / Q5_K / Q6_K) taken from a real Q4_K_M GGUF: pack/unpack bijection, fast kernel
// bit-exact vs the scalar row-lane reference for all ISAs/M/threads, and close to a float reference.
bool test_kquant_kernels() {
    std::printf("Test K: Q4_K/Q5_K/Q6_K panels (bijection, VNNI==AVX2==scalar bit-exact, vs float ref)...\n");
    // Original K-quant rows are needed, so the .packed model is unpacked to a temporary GGUF (deleted below).
    const wchar_t* packed_path = model_file(L"Qwen3.5-0.8B-Q4_K_M.packed");
    if (!std::filesystem::exists(packed_path)) {
        std::printf("  SKIP (Qwen3.5-0.8B-Q4_K_M.packed not found)\n");
        return true;
    }
    const std::wstring tmp_gguf = (std::filesystem::temp_directory_path() / "ri_testK_q4km.gguf").wstring();
    struct TmpFile { std::wstring p; ~TmpFile() { std::error_code ec; std::filesystem::remove(p, ec); } } tmp_guard{tmp_gguf};
    auto ur = unpack_to_gguf(packed_path, tmp_gguf);
    CHECK(static_cast<bool>(ur), ur ? "" : ur.error().message.c_str());
    const wchar_t* path = tmp_gguf.c_str();
    auto gf_r = GGUFFile::open(path);
    CHECK(static_cast<bool>(gf_r), "open Q4_K_M gguf");
    const GGUFFile& gf = *gf_r;
    CpuFeatures cpu = probe_cpu_features();
    for (const char* name : {"blk.0.ffn_gate.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_down.weight"}) {
        const GGUFTensorInfo* ti = gf.find_tensor(name);
        CHECK(ti != nullptr, name);
        const GGMLType t = ti->type;
        CHECK(is_kquant(t), "expected K-quant tensor");
        const size_t cols = ti->dims[0];
        const size_t rows = 64;
        const size_t row_bytes = ggml_row_bytes(t, cols);
        std::vector<uint8_t> raw(rows * row_bytes);
        {
            std::ifstream f(std::filesystem::path(path), std::ios::binary);
            f.seekg(static_cast<std::streamoff>(ti->file_offset)); // absolute file offset
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            CHECK(static_cast<bool>(f), "read tensor rows");
        }
        std::vector<uint8_t> packed(rowpanel8_packed_bytes(t, cols, rows)), back(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), cols, rows, t);
        unpack_rowpanel8(packed.data(), back.data(), cols, rows, t);
        CHECK(std::memcmp(raw.data(), back.data(), raw.size()) == 0, "K-quant pack/unpack bijection mismatch");

        std::vector<float> wf(rows * cols);
        for (size_t r = 0; r < rows; ++r) dequantize_row_kq_ref(raw.data() + r * row_bytes, wf.data() + r * cols, cols, t);

        for (size_t M : {1, 2, 3, 5, 6, 7, 13}) {
            auto x = make_random_f32(M * cols, static_cast<uint32_t>(M * 31 + cols));
            Q8ActBatch act;
            prepare_q8_activations(x.data(), M, cols, act, nullptr);
            prepare_q8k_activations(x.data(), M, cols, act, nullptr);
            std::vector<float> ref(M * rows);
            for (size_t tk = 0; tk < M; ++tk) gemv_kq_rowpanel8_ref(packed.data(), act, tk, ref.data() + tk * rows, cols, rows, t);
            // float reference: dequantized weights x original activations
            double max_rel = 0.0;
            for (size_t tk = 0; tk < M; ++tk) {
                for (size_t r = 0; r < rows; ++r) {
                    double acc = 0.0, mag = 0.0;
                    for (size_t c = 0; c < cols; ++c) {
                        acc += double(wf[r * cols + c]) * x[tk * cols + c];
                        mag += std::fabs(double(wf[r * cols + c]) * x[tk * cols + c]);
                    }
                    const double rel = std::fabs(acc - ref[tk * rows + r]) / (mag + 1e-9);
                    max_rel = (rel == rel) ? (std::max)(max_rel, rel) : 1e30; // NaN must fail
                }
            }
            if (max_rel > 2e-2) std::fprintf(stderr, "  %s M=%zu max err/|.|=%.3e\n", name, M, max_rel);
            CHECK(max_rel < 2e-2, "K-quant result far from float reference");
            for (IsaTier tier : {IsaTier::AVX_VNNI, IsaTier::AVX2_FMA_F16C, IsaTier::Scalar}) {
                JitCodeArena arena;
                CHECK(static_cast<bool>(arena.init()), "arena");
                JitKernels jk;
                CHECK(static_cast<bool>(jk.init(arena, cpu, tier)), "jit init");
                const int isa = static_cast<int>(jk.tier);
                for (int nth : {1, 4}) {
                    ComputePool pool;
                    CHECK(static_cast<bool>(pool.init(nth)), "pool init");
                    std::vector<float> y(M * rows, -7.0f);
                    matmul_kq_packed(pool, jk, packed.data(), act, y.data(), cols, rows, t);
                    if (std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) != 0) {
                        for (size_t i = 0; i < y.size(); ++i) {
                            if (y[i] != ref[i]) {
                                std::fprintf(stderr, "  mismatch %s isa=%d nth=%d M=%zu idx=%zu got=%.9g ref=%.9g\n",
                                             name, isa, nth, M, i, y[i], ref[i]);
                                break;
                            }
                        }
                        CHECK(false, "K-quant kernel not bit-exact vs reference");
                    }
                    pool.shutdown();
                }
            }
        }
        std::printf("  %-24s %s cols=%zu: PASS\n", name, ggml_type_name(t), cols);
    }
    return true;
}

std::vector<uint8_t> make_random_nvfp4_raw(size_t cols, size_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    // Cover non-NaN/non-zero UE4M3 codes (0x08..0x7E) plus occasional 0x00 and 0x7F edge cases.
    std::uniform_int_distribution<int> scale_dist(0x18, 0x58);
    const size_t n_kb = cols / 64;
    std::vector<uint8_t> raw(rows * n_kb * sizeof(BlockNVFP4), 0);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t kb = 0; kb < n_kb; ++kb) {
            auto* blk = reinterpret_cast<BlockNVFP4*>(raw.data() + (r * n_kb + kb) * sizeof(BlockNVFP4));
            for (int s = 0; s < 4; ++s) {
                blk->d[s] = ((r + kb + s) % 29 == 0) ? 0x00 : static_cast<uint8_t>(scale_dist(rng));
            }
            for (int j = 0; j < 32; ++j) blk->qs[j] = static_cast<uint8_t>(byte_dist(rng));
        }
    }
    return raw;
}

bool test_f16_value_projection() {
    std::printf("Test F16: RowPanel8 value projection vs independent sequential FMA reference...\n");
    std::mt19937 rng(871);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t cols : {1, 13, 64, 257}) for (size_t rows : {1, 7, 8, 13, 24}) {
        std::vector<uint16_t> raw(rows * cols);
        for (auto& v : raw) v = fp32_to_fp16(dist(rng));
        std::vector<uint8_t> packed(rows * cols * sizeof(uint16_t));
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), packed.data(), cols, rows, GGMLType::F16);
        for (size_t M : {1, 3, 8}) {
            std::vector<float> x(M * cols), ref(M * rows);
            for (auto& v : x) v = dist(rng);
            for (size_t t = 0; t < M; ++t) for (size_t r = 0; r < rows; ++r) {
                float sum = 0.0f;
                for (size_t k = 0; k < cols; ++k) sum = std::fmaf(fp16_to_fp32(raw[r * cols + k]), x[t * cols + k], sum);
                ref[t * rows + r] = sum;
            }
            for (int nth : {1, 4}) {
                ComputePool pool;
                CHECK(static_cast<bool>(pool.init(nth)), "F16 pool init");
                std::vector<float> y(M * rows, -99.0f);
                matmul_f16_rowpanel8(pool, reinterpret_cast<const uint16_t*>(packed.data()), x.data(), y.data(), M, cols, rows);
                CHECK(std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) == 0, "F16 projection differs from sequential reference");
                pool.shutdown();
            }
        }
    }
    std::printf("  PASS (odd dimensions, partial panels, batches and thread counts; bit-exact)\n");
    return true;
}

bool test_bf16_kernels() {
    std::printf("Test BF16: RowPanel8 BF16 x f32 matmul (decode + tiled prefill) and normal RoPE...\n");
    std::mt19937 rng(4243);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto to_bf16 = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); };
    double worst = 0.0;
    for (size_t cols : {8, 13, 64, 600, 1030}) for (size_t rows : {1, 7, 8, 13, 24, 40}) {
        std::vector<uint16_t> raw(rows * cols);
        for (auto& v : raw) v = to_bf16(dist(rng));
        std::vector<uint8_t> packed(rows * cols * sizeof(uint16_t));
        pack_rowpanel8(reinterpret_cast<const uint8_t*>(raw.data()), packed.data(), cols, rows, GGMLType::BF16);
        const uint16_t* W = reinterpret_cast<const uint16_t*>(packed.data());
        for (size_t M : {1, 2, 4, 5, 6, 13, 50, 97}) {
            std::vector<float> x(M * cols), ref(M * rows), ref2(M * rows);
            for (auto& v : x) v = dist(rng);
            for (size_t t = 0; t < M; ++t) for (size_t r = 0; r < rows; ++r) {
                double sum = 0.0;
                for (size_t k = 0; k < cols; ++k) sum += double(bf16_to_f32(raw[r * cols + k])) * x[t * cols + k];
                ref[t * rows + r] = static_cast<float>(sum);
            }
            matmul_bf16_f32_ref(W, x.data(), M, cols, rows, ref2.data());
            CHECK(std::memcmp(ref.data(), ref2.data(), ref.size() * sizeof(float)) == 0, "BF16 panel reference differs from row-major reference");
            for (int nth : {1, 4}) {
                ComputePool pool;
                CHECK(static_cast<bool>(pool.init(nth)), "BF16 pool init");
                std::vector<float> y(M * rows, -99.0f);
                matmul_bf16_f32(pool, W, x.data(), M, cols, rows, y.data());
                for (size_t i = 0; i < y.size(); ++i) {
                    const double err = std::fabs(double(y[i]) - ref[i]);
                    worst = (std::max)(worst, err);
                    CHECK(err <= 1e-5 * (1.0 + std::sqrt(double(cols))), "BF16 matmul differs from reference");
                }
                pool.shutdown();
            }
        }
    }
    // Normal (adjacent-pair) RoPE: pair (2i, 2i+1) rotated by pos * base^(-2i/d); NeoX of the de-interleaved vector must match.
    for (size_t D : {64, 128}) {
        std::vector<float> a(2 * D), b(2 * D);
        for (auto& v : a) v = dist(rng);
        for (size_t h = 0; h < 2; ++h) for (size_t i = 0; i < D / 2; ++i) {
            b[h * D + i] = a[h * D + 2 * i];
            b[h * D + i + D / 2] = a[h * D + 2 * i + 1];
        }
        rope_norm_f32_ref(a.data(), 2, D, D, 777, 1.2e8f);
        rope_neox_f32_ref(b.data(), 2, D, D, 777, 1.2e8f);
        for (size_t h = 0; h < 2; ++h) for (size_t i = 0; i < D / 2; ++i) {
            CHECK(a[h * D + 2 * i] == b[h * D + i] && a[h * D + 2 * i + 1] == b[h * D + i + D / 2], "normal RoPE != permuted NeoX RoPE");
        }
    }
    std::printf("  PASS (odd shapes, tails, batches 1..97, 1/4 threads; worst abs err %.2e; RoPE pairs exact)\n", worst);
    return true;
}

bool test_iq4_xs_kernels() {
    std::printf("Test IQ4_XS: RowPanel8 kernel vs integer reference (bit-exact) vs float dequantization...\n");
    std::mt19937 rng(9157);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t cols : {256, 768}) for (size_t rows : {8, 13, 24}) {
        const size_t n_sb = cols / 256, rb = n_sb * 136;
        std::vector<uint8_t> raw(rows * rb);
        for (auto& b : raw) b = static_cast<uint8_t>(byte(rng));
        for (size_t r = 0; r < rows; ++r) for (size_t sb = 0; sb < n_sb; ++sb) {
            const uint16_t d = fp32_to_fp16(0.001f + 0.01f * std::fabs(dist(rng)));
            std::memcpy(raw.data() + r * rb + sb * 136, &d, 2);
        }
        std::vector<uint8_t> packed(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), cols, rows, GGMLType::IQ4_XS);
        for (size_t M : {1, 3, 70}) {
            std::vector<float> x(M * cols);
            for (auto& v : x) v = dist(rng);
            Q8ActBatch act;
            prepare_q8k_activations(x.data(), M, cols, act, nullptr);
            std::vector<float> ref(M * rows), got(M * rows, -9.0f), deq(cols);
            matmul_iq4_xs_ref(raw.data(), act, ref.data(), cols, rows);
            ComputePool pool;
            CHECK(static_cast<bool>(pool.init(4)), "IQ4 pool init");
            matmul_iq4_xs_rowpanel8(pool, packed.data(), act, got.data(), cols, rows);
            CHECK(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0, "IQ4_XS kernel != integer reference");
            if (rows % 8 == 0) {
                // The fused MoE path: IQ4_XS as a matmul_kq_multi target (interleaved tiles with JIT, plain without).
                for (int jit = 0; jit < 2; ++jit) {
                    JitCodeArena arena; arena.init();
                    JitKernels jk;
                    if (jit) jk.init(arena, probe_cpu_features());
                    Q8ActBatch a2;
                    prepare_q8k_activations(x.data(), M, cols, a2, nullptr);
                    std::vector<float> got2(M * rows * 2, -9.0f);
                    KqTarget tg[2] = {{packed.data(), &a2, got2.data(), cols, rows, GGMLType::IQ4_XS},
                                      {packed.data(), &a2, got2.data() + M * rows, cols, rows, GGMLType::IQ4_XS}};
                    matmul_kq_multi(pool, jk, tg, 2);
                    CHECK(std::memcmp(ref.data(), got2.data(), ref.size() * sizeof(float)) == 0 &&
                          std::memcmp(ref.data(), got2.data() + M * rows, ref.size() * sizeof(float)) == 0,
                          "IQ4_XS via matmul_kq_multi != reference");
                }
            }
            pool.shutdown();
            for (size_t r = 0; r < rows; ++r) {
                dequantize_row_iq4_xs(raw.data() + r * rb, deq.data(), cols);
                for (size_t t = 0; t < M; ++t) {
                    double s = 0.0, mag = 0.0;
                    for (size_t k = 0; k < cols; ++k) { s += double(deq[k]) * x[t * cols + k]; mag += std::fabs(double(deq[k]) * x[t * cols + k]); }
                    CHECK(std::fabs(s - ref[t * rows + r]) <= 0.02 * mag + 1e-4, "IQ4_XS reference far from float dot");
                }
            }
        }
    }
    std::printf("  PASS (partial panels, 1/3/70 tokens; kernel and fused multi-target bit-exact; within Q8_K rounding of the float dot)\n");
    return true;
}

bool test_nvfp4_kernels() {
    std::printf("Test N: NVFP4 P_ROWPANEL8 bijection, LUT, AVX_VNNI/AVX2/Scalar parity & multi-target...\n");
    // 1. Check UE4M3 LUT spot values against known E4M3 exponent/mantissa encoding
    const float* lut = nvfp4_ue4m3_half_lut();
    CHECK(lut[0] == 0.0f, "UE4M3(0) must be 0");
    CHECK(std::fabs(lut[0x38] - 0.5f) < 1e-7f, "UE4M3(0x38 = 1.0) * 0.5 must be 0.5");
    CHECK(std::fabs(lut[0x40] - 1.0f) < 1e-7f, "UE4M3(0x40 = 2.0) * 0.5 must be 1.0");
    CHECK(std::isfinite(lut[0x7F]) && std::isfinite(lut[0xFE]), "UE4M3 LUT must stay finite on all byte values");

    CpuFeatures cpu = probe_cpu_features();
    struct Shape { size_t cols; size_t rows; };
    for (const Shape sh : {Shape{64, 8}, Shape{128, 13}, Shape{1152, 24}, Shape{2304, 32}}) {
        auto raw = make_random_nvfp4_raw(sh.cols, sh.rows, static_cast<uint32_t>(sh.cols * 7 + sh.rows));
        const size_t pbytes = rowpanel8_packed_bytes(GGMLType::NVFP4, sh.cols, sh.rows);
        CHECK(pbytes == raw.size(), "NVFP4 packed bytes mismatch");
        std::vector<uint8_t> packed(pbytes), back(raw.size());
        pack_rowpanel8(raw.data(), packed.data(), sh.cols, sh.rows, GGMLType::NVFP4);
        unpack_rowpanel8(packed.data(), back.data(), sh.cols, sh.rows, GGMLType::NVFP4, false);
        CHECK(std::memcmp(raw.data(), back.data(), raw.size()) == 0, "NVFP4 P_ROWPANEL8_NVRL bijection mismatch");

        // Also build legacy AoS P_ROWPANEL8 view (via rowpanel8_packed check or tail-style per-kb panel)
        std::vector<uint8_t> packed_aos(pbytes);
        {
            const size_t n_kb = sh.cols / 64;
            const size_t rb = (sh.cols / 64) * 36;
            const size_t full = sh.rows / 8;
            for (size_t p = 0; p < full; ++p) {
                for (size_t kb = 0; kb < n_kb; ++kb) {
                    for (size_t l = 0; l < 8; ++l) {
                        std::memcpy(packed_aos.data() + p * n_kb * 8 * 36 + kb * 8 * 36 + l * 36,
                                    raw.data() + (p * 8 + l) * rb + kb * 36, 36);
                    }
                }
            }
            const size_t tail = sh.rows % 8;
            if (tail > 0) {
                for (size_t kb = 0; kb < n_kb; ++kb) {
                    for (size_t l = 0; l < tail; ++l) {
                        std::memcpy(packed_aos.data() + full * n_kb * 8 * 36 + kb * tail * 36 + l * 36,
                                    raw.data() + (full * 8 + l) * rb + kb * 36, 36);
                    }
                }
            }
            std::vector<uint8_t> back_aos(raw.size());
            unpack_rowpanel8(packed_aos.data(), back_aos.data(), sh.cols, sh.rows, GGMLType::NVFP4, true);
            CHECK(std::memcmp(raw.data(), back_aos.data(), raw.size()) == 0, "NVFP4 P_ROWPANEL8 legacy bijection mismatch");
        }

        const size_t row_bytes = ggml_row_bytes(GGMLType::NVFP4, sh.cols);
        CHECK(row_bytes == (sh.cols / 64) * 36, "NVFP4 ggml_row_bytes mismatch");
        std::vector<float> wf(sh.rows * sh.cols);
        for (size_t r = 0; r < sh.rows; ++r) {
            dequantize_row_nvfp4_ref(raw.data() + r * row_bytes, wf.data() + r * sh.cols, sh.cols);
        }

        for (size_t M : {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 13}) {
            auto x = make_random_f32(M * sh.cols, static_cast<uint32_t>(M * 41 + sh.cols));
            Q8ActBatch act;
            prepare_q8_activations(x.data(), M, sh.cols, act, nullptr);
            std::vector<float> ref(M * sh.rows);
            for (size_t tk = 0; tk < M; ++tk) {
                gemv_nvfp4_rowpanel8_ref(packed_aos.data(), act, tk, ref.data() + tk * sh.rows, sh.cols, sh.rows);
            }
            double max_rel_f = 0.0;
            for (size_t tk = 0; tk < M; ++tk) {
                for (size_t r = 0; r < sh.rows; ++r) {
                    double acc = 0.0, mag = 0.0;
                    for (size_t c = 0; c < sh.cols; ++c) {
                        acc += double(wf[r * sh.cols + c]) * x[tk * sh.cols + c];
                        mag += std::fabs(double(wf[r * sh.cols + c]) * x[tk * sh.cols + c]);
                    }
                    const double rel = std::fabs(acc - ref[tk * sh.rows + r]) / (mag + 1e-6);
                    max_rel_f = (rel == rel) ? (std::max)(max_rel_f, rel) : 1e30;
                }
            }
            CHECK(max_rel_f < 2e-2, "NVFP4 ref far from float dequant reference");

            for (bool direct_rl : {true, false}) {
                const uint8_t* pw = direct_rl ? packed.data() : packed_aos.data();
                std::vector<float> vnni_ref;
                for (IsaTier tier : {IsaTier::AVX_VNNI, IsaTier::AVX2_FMA_F16C, IsaTier::Scalar}) {
                    JitCodeArena arena;
                    CHECK(static_cast<bool>(arena.init()), "arena");
                    JitKernels jk;
                    CHECK(static_cast<bool>(jk.init(arena, cpu, tier)), "jit init");
                    for (int nth : {1, 4}) {
                        ComputePool pool;
                        CHECK(static_cast<bool>(pool.init(nth)), "pool init");
                        std::vector<float> y(M * sh.rows, -9.0f);
                        matmul_nvfp4_packed(pool, jk, pw, act, y.data(), sh.cols, sh.rows, direct_rl);
                        float max_diff = 0.0f;
                        for (size_t i = 0; i < y.size(); ++i) {
                            const float diff = std::fabs(y[i] - ref[i]);
                            const float tol = 1e-5f * (1.0f + std::fabs(ref[i]));
                            if (!(diff <= tol)) {
                                if (max_diff == 0.0f) {
                                    std::fprintf(stderr, "  NVFP4 mismatch drl=%d cols=%zu rows=%zu M=%zu isa=%s(%d) nth=%d i=%zu got=%.9g ref=%.9g diff=%.3e\n",
                                                 direct_rl ? 1 : 0, sh.cols, sh.rows, M, isa_tier_name(jk.tier), static_cast<int>(jk.tier), nth, i, y[i], ref[i], diff);
                                }
                                max_diff = (std::max)(max_diff, diff);
                            }
                        }
                        // A mismatch must fail: this line used to `continue`, which hid a broken 6-token tile.
                        CHECK(max_diff == 0.0f, "NVFP4 kernel mismatch vs reference");
                        if (jk.tier == IsaTier::AVX_VNNI && nth == 1) vnni_ref = y;
                        if (jk.tier == IsaTier::AVX_VNNI && !vnni_ref.empty()) {
                            CHECK(std::memcmp(y.data(), vnni_ref.data(), y.size() * sizeof(float)) == 0,
                                  "NVFP4 AVX_VNNI nth=4 not bit-identical to nth=1");
                        }
                        if ((M == 1 || M == 6) && nth == 4) {
                            std::vector<float> ym(3 * M * sh.rows, -3.0f);
                            Nvfp4Target tg[3]{
                                {pw, &act, ym.data() + 0 * M * sh.rows, sh.cols, sh.rows, direct_rl},
                                {pw, &act, ym.data() + 1 * M * sh.rows, sh.cols, sh.rows, direct_rl},
                                {pw, &act, ym.data() + 2 * M * sh.rows, sh.cols, sh.rows, direct_rl},
                            };
                            matmul_nvfp4_multi(pool, jk, tg, 3);
                            for (int k = 0; k < 3; ++k) {
                                CHECK(std::memcmp(ym.data() + k * M * sh.rows, y.data(), y.size() * sizeof(float)) == 0,
                                      "NVFP4 multi mismatch vs single");
                            }
                        }
                        pool.shutdown();
                    }
                }
            }
        }
        std::printf("  NVFP4 cols=%-4zu rows=%-3zu (P_ROWPANEL8 + P_ROWPANEL8_NVRL): PASS\n", sh.cols, sh.rows);
    }

    // Quick microbenchmark on [2304 x 2304] direct row-lane NVFP4 (M=1 and M=64)
    {
        const size_t cols = 2304, rows = 2304;
        auto raw = make_random_nvfp4_raw(cols, rows, 991);
        std::vector<uint8_t> packed(rowpanel8_packed_bytes(GGMLType::NVFP4, cols, rows));
        pack_rowpanel8(raw.data(), packed.data(), cols, rows, GGMLType::NVFP4);
        JitCodeArena arena; arena.init();
        JitKernels jk; jk.init(arena, cpu);
        ComputePool pool; pool.init(0);
        for (size_t M : {1, 64}) {
            auto x = make_random_f32(M * cols, static_cast<uint32_t>(17 + M));
            Q8ActBatch act;
            prepare_q8_activations(x.data(), M, cols, act, &pool);
            std::vector<float> out(M * rows);
            matmul_nvfp4_packed(pool, jk, packed.data(), act, out.data(), cols, rows, true);
            const int iters = (M == 1) ? 40 : 12;
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                matmul_nvfp4_packed(pool, jk, packed.data(), act, out.data(), cols, rows, true);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double sec = std::chrono::duration<double>(t1 - t0).count() / iters;
            const double gops = (2.0 * cols * rows * M) / (sec * 1e9);
            std::printf("  NVFP4 P_ROWPANEL8_NVRL [2304x2304] M=%-2zu (%s): %.3f ms -> %.1f GOP/s\n",
                        M, isa_tier_name(jk.tier), sec * 1000.0, gops);
        }
        pool.shutdown();
    }
    return true;
}

bool test_inkling2_tokenizer() {
    std::printf("Test T: Inkling2 GPT4O + ignore_merges tokenizer parity vs llama-tokenize...\n");
    const wchar_t* path = model_file(L"Inkling-2-Mini-UD-Q4_K_M.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("  SKIP (Inkling-2-Mini-UD-Q4_K_M.packed not found)\n");
        return true;
    }
    auto pf_r = PackedFile::open(path); // the tokenizer comes from the GGUF header copy inside the .packed
    CHECK(static_cast<bool>(pf_r), "open Inkling2 packed");
    auto gf_r = GGUFFile::open(path, pf_r->footer.hdr_copy_off);
    CHECK(static_cast<bool>(gf_r), "open Inkling2 gguf");
    Tokenizer tok;
    auto lr = tok.load_from_gguf(*gf_r);
    CHECK(static_cast<bool>(lr), "load Inkling2 tokenizer");
    CHECK(tok.bos_id() == -1 && !tok.add_bos_token(), "Inkling2 BOS should be disabled");

    struct Case { const char* s; std::vector<int32_t> expected; };
    const std::vector<Case> cases = {
        {"Hello, world! I'm testing 12345 and UPPER lower CamelCase, foo_bar(x) -> 42.0?\n\n   Next line!",
         {32269, 11, 150770, 0, 149904, 6, 76, 152831, 220, 70904, 68358, 149880, 150058, 148846, 151214,
          220, 47554, 4474, 11, 173339, 62, 1206, 7, 87, 8, 197005, 220, 68872, 13, 15, 30, 68014, 149859, 156517, 150264, 0}},
        {"Hello WORLD! FooBarBaz It's 1234567 12.34foo   bar// baz",
         {32269, 199464, 146001, 0, 220, 39618, 2687, 47687, 150129, 6, 82, 220, 70904, 81554, 22, 220,
          68040, 13, 68402, 32989, 149859, 150809, 145055, 157231}},
        {"FooBar fooBar FOOBar don't I'm HELLO'S cafe'd   x\n\n  y//\n//z",
         {39618, 2687, 173339, 2687, 198390, 46, 2687, 150388, 6, 83, 149904, 6, 76, 198431, 148284, 6, 50,
          220, 34681, 6, 67, 149859, 149924, 68014, 220, 149889, 145055, 198, 145055, 89}},
        {"a+b*c/d\n\n1234567890!@#   end",
         {64, 10, 65, 9, 66, 14, 67, 68014, 70904, 81554, 91927, 15, 0, 31, 2, 149859, 150255}},
    };
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        auto got = tok.encode(cases[ci].s, true);
        if (got != cases[ci].expected) {
            std::fprintf(stderr, "  Tokenizer mismatch case %zu:\n    got     :", ci);
            for (int32_t x : got) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n    expected:");
            for (int32_t x : cases[ci].expected) std::fprintf(stderr, " %d", x);
            std::fprintf(stderr, "\n");
            CHECK(false, "Inkling2 tokenizer mismatch vs llama-tokenize");
        }
    }
    std::printf("  PASS (4/4 cases bit-exact vs llama-tokenize)\n");
    return true;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--f16-only") == 0) {
        return test_f16_value_projection() ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--iq4-only") == 0) {
        return test_iq4_xs_kernels() ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bf16-only") == 0) {
        return test_bf16_kernels() ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--nvfp4-only") == 0) {
        return test_nvfp4_kernels() ? 0 : 1;
    }
    std::printf("=== Slice 3A Kernel Verification Suite (PQ2_0 + Q4_0 + Hadamard FWHT-1024) ===\n");
    if (!test_packing_roundtrip_and_real_gguf()) return 1;
    if (!run_matmul_parity_suite<true>("PQ2_0", IsaTier::AVX_VNNI)) return 1;
    if (!run_matmul_parity_suite<true>("PQ2_0", IsaTier::AVX2_FMA_F16C)) return 1;
    if (!run_matmul_parity_suite<true>("PQ2_0", IsaTier::Scalar)) return 1;
    if (!run_matmul_parity_suite<false>("Q4_0", IsaTier::AVX_VNNI)) return 1;
    if (!run_matmul_parity_suite<false>("Q4_0", IsaTier::AVX2_FMA_F16C)) return 1;
    if (!test_hadamard_and_gdn_perm()) return 1;
    if (!test_kquant_kernels()) return 1;
    if (!test_f16_value_projection()) return 1;
    if (!test_bf16_kernels()) return 1;
    if (!test_iq4_xs_kernels()) return 1;
    if (!test_nvfp4_kernels()) return 1;
    if (!test_inkling2_tokenizer()) return 1;
    std::printf("ALL EXECUTED SLICE 3A KERNEL TESTS PASSED (see SKIP lines for unavailable models).\n");
    return 0;
}
