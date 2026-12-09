#include "core/types.hpp"
#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "jit_x86/jit_arena.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "kernels/ref_kernels.hpp"
#include "tokenizer/tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

using namespace winfer;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static void pack_synthetic_q8(const std::vector<BlockQ8_0>& src_rows_kb,
                              size_t rows, size_t cols, std::vector<uint8_t>& out) {
    const size_t n_kb = cols / 32;
    const size_t full = rows / 8;
    const size_t tail = rows % 8;
    out.resize((full * 8 + tail) * n_kb * 34);

    auto pack_grp = [&](size_t r0, size_t lanes, uint8_t* dst) {
        const size_t stride = lanes * 34;
        for (size_t kb = 0; kb < n_kb; ++kb) {
            uint8_t* kp = dst + kb * stride;
            uint16_t* ds = reinterpret_cast<uint16_t*>(kp);
            uint8_t* wq = kp + lanes * 2;
            for (size_t l = 0; l < lanes; ++l) {
                const BlockQ8_0& blk = src_rows_kb[(r0 + l) * n_kb + kb];
                ds[l] = blk.d;
                for (size_t j = 0; j < 32; ++j) {
                    wq[l * 32 + j] = static_cast<uint8_t>(static_cast<uint8_t>(blk.qs[j]) ^ 0x80u);
                }
            }
        }
    };

    size_t off = 0;
    for (size_t p = 0; p < full; ++p) {
        pack_grp(p * 8, 8, out.data() + off);
        off += n_kb * 8 * 34;
    }
    if (tail > 0) {
        pack_grp(full * 8, tail, out.data() + off);
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    try {
    std::printf("=== winfer Slice 2 Kernel & Tokenizer Verification ===\n");

    // 1. Tokenizer check on Qwen3.5-0.8B-Q8_0.packed (its embedded GGUF header) vs llama.cpp's llama-tokenize
    {
        const std::string prompt =
            "<|im_start|>user\nExplain how a CPU cache works in 2 sentences.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        // llama-tokenize b12669 --ids --no-bos on the same text:
        const std::vector<int32_t> expected{
            248045, 846, 198, 814, 20139, 1204, 264, 13540, 6297, 4138, 303, 220,
            17, 22157, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
        };
        auto pf = PackedFile::open(L"models/Qwen3.5-0.8B-Q8_0.packed");
        CHECK(pf.has_value(), "open Qwen3.5-0.8B-Q8_0.packed");
        auto gf_p = GGUFFile::open(L"models/Qwen3.5-0.8B-Q8_0.packed", pf->footer.hdr_copy_off);
        CHECK(gf_p.has_value(), "open embedded GGUF header in .packed");
        Tokenizer tok;
        auto tr = tok.load_from_gguf(*gf_p);
        CHECK(tr.has_value(), tr ? "ok" : tr.error().message.c_str());
        auto ids = tok.encode(prompt, true);
        if (ids != expected) {
            std::fprintf(stderr, "Tokenizer mismatch! got %zu tokens vs expected %zu:\n", ids.size(), expected.size());
            for (size_t i = 0; i < ids.size(); ++i) std::fprintf(stderr, " %d", ids[i]);
            std::fprintf(stderr, "\n");
            return 1;
        }
        CHECK(tok.decode(ids) == prompt, "tokenizer decode roundtrip mismatch");
        std::printf("[1] PASS: Tokenizer exact 24-token parity with llama.cpp (.packed) & roundtrip decode\n");
    }

    // 2. Q8 activation quantization bit-exactness vs scalar ref
    {
        std::mt19937 rng(12345);
        std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
        const size_t M = 16;
        const size_t K = 1024;
        std::vector<float> x(M * K);
        for (float& v : x) v = dist(rng);
        // Inject exact zeros and exact half ties on block 0..3
        for (size_t j = 0; j < 32; ++j) x[j] = 0.0f;
        x[32 + 0] = 254.0f;
        x[32 + 1] = 1.0f;   // 1 * 127/254 = +0.5 -> +1
        x[32 + 2] = -1.0f;  // -1 * 127/254 = -0.5 -> -1
        x[32 + 3] = 253.0f; // 253 * 0.5 = 126.5 -> 127

        Q8ActBatch batch;
        prepare_q8_activations(x.data(), M, K, batch, nullptr);
        std::vector<BlockQ8_0> ref_blk(K / 32);
        for (size_t t = 0; t < M; ++t) {
            quantize_row_q8_0_ref(x.data() + t * K, ref_blk.data(), K);
            for (size_t kb = 0; kb < K / 32; ++kb) {
                const uint16_t ref_d = ref_blk[kb].d;
                const uint16_t got_d = fp32_to_fp16(batch.dx[t * (K / 32) + kb]);
                CHECK(ref_d == got_d, "Q8 dx fp16 mismatch");
                int32_t sum = 0;
                for (size_t j = 0; j < 32; ++j) {
                    CHECK(batch.qs[t * K + kb * 32 + j] == ref_blk[kb].qs[j], "Q8 qs mismatch vs roundf");
                    sum += static_cast<int32_t>(ref_blk[kb].qs[j]);
                }
                CHECK(batch.xsum128[t * (K / 32) + kb] == sum * 128, "Q8 xsum128 mismatch");
            }
        }
        std::printf("[2] PASS: prepare_q8_activations bit-exact with quantize_row_q8_0_ref (%zu tokens)\n", M);
    }

    // 3. JIT GEMV / GEMM 4x3 bit-exact invariance across M and threads
    auto cpu = probe_cpu_features();
    JitCodeArena arena;
    CHECK(arena.init(4 * 1024 * 1024).has_value(), "arena init");
    JitKernels jk, jk_avx2;
    CHECK(jk.init(arena, cpu).has_value(), "jk init");
    CHECK(jk_avx2.init(arena, cpu, IsaTier::AVX2_FMA_F16C).has_value(), "jk_avx2 init");
    CHECK(jk.gemv_panel8 != nullptr && jk.gemm_tile4x3 != nullptr, "expected AVX-VNNI JIT kernels");
    CHECK(jk_avx2.gemv_panel8 != nullptr && jk_avx2.gemv_panel8_multi != nullptr && jk_avx2.gemm_tile4x3 != nullptr,
          "expected non-VNNI AVX2 multi+tile JIT kernels");

    {
        struct Shape { size_t rows, cols; };
        const Shape shapes[]{{1024, 1024}, {3072, 1024}, {29, 256}, {13, 1024}};
        const size_t batches[]{1, 2, 3, 4, 7, 8, 24, 64};
        const uint32_t thread_counts[]{1, 2, 4};

        std::mt19937 rng(777);
        std::uniform_real_distribution<float> wdist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

        for (auto sh : shapes) {
            const size_t n_kb = sh.cols / 32;
            std::vector<float> wf(sh.rows * sh.cols);
            for (float& v : wf) v = wdist(rng);
            std::vector<BlockQ8_0> w_q8(sh.rows * n_kb);
            for (size_t r = 0; r < sh.rows; ++r) {
                quantize_row_q8_0_ref(wf.data() + r * sh.cols, w_q8.data() + r * n_kb, sh.cols);
            }
            std::vector<uint8_t> packed_w;
            pack_synthetic_q8(w_q8, sh.rows, sh.cols, packed_w);

            std::vector<float> x_max(64 * sh.cols);
            for (float& v : x_max) v = xdist(rng);

            std::vector<float> golden(64 * sh.rows);
            for (size_t t = 0; t < 64; ++t) {
                std::vector<BlockQ8_0> xq(n_kb);
                quantize_row_q8_0_ref(x_max.data() + t * sh.cols, xq.data(), sh.cols);
                gemv_q8_0_rowpanel8_ref(packed_w.data(), xq.data(), golden.data() + t * sh.rows, sh.cols, sh.rows);
            }

            for (uint32_t tc : thread_counts) {
                ComputePool pool;
                CHECK(pool.init(tc, PowerProfile::Performance, true).has_value(), "pool init");
                for (size_t M : batches) {
                    Q8ActBatch act;
                    prepare_q8_activations(x_max.data(), M, sh.cols, act, &pool);
                    for (int pass = 0; pass < 2; ++pass) {
                        const JitKernels& cur_jk = (pass == 0) ? jk : jk_avx2;
                        std::vector<float> got(M * sh.rows, 0.0f);
                        matmul_q8_0_packed(cur_jk, pool, packed_w.data(), act, got.data(), sh.cols, sh.rows);
                        if (std::memcmp(got.data(), golden.data(), M * sh.rows * sizeof(float)) != 0) {
                            float max_d = 0.0f;
                            size_t bad_idx = 0, n_bad = 0;
                            for (size_t i = 0; i < M * sh.rows; ++i) {
                                float d = std::fabs(got[i] - golden[i]);
                                if (d > 0.0f) {
                                    if (n_bad == 0) bad_idx = i;
                                    ++n_bad;
                                    max_d = (std::max)(max_d, d);
                                }
                            }
                            std::fprintf(stderr,
                                "Mismatch isa=%s rows=%zu cols=%zu tc=%u M=%zu: n_bad=%zu/%zu max_diff=%.6g "
                                "first[%zu] got=%.8f golden=%.8f\n",
                                (pass == 0 ? "AVX-VNNI" : "AVX2"), sh.rows, sh.cols, tc, M, n_bad,
                                M * sh.rows, max_d, bad_idx, got[bad_idx], golden[bad_idx]);
                            CHECK(false, "matmul_q8_0_packed NOT bit-exact vs scalar ref!");
                        }
                    }
                }
            }
        }
        std::printf("[3] PASS: matmul_q8_0_packed bit-exact vs ref (AVX-VNNI AND non-VNNI AVX2) across 4 shapes x 8 batches x {1,2,4} threads\n");
    }

    // 4. Chunked GQA attention bit-exactness across thread counts & chunk boundaries, plus prefill vs decode
    {
        ComputePool p1, p4;
        CHECK(p1.init(1, PowerProfile::Performance, true).has_value(), "p1");
        CHECK(p4.init(4, PowerProfile::Performance, true).has_value(), "p4");

        const size_t n_q = 16, n_kv = 8, hd = 128, max_seq = 600;
        const size_t test_seq = 520; // crosses 256 and 512 chunk boundaries!
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::mt19937 rng(999);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> kc(n_kv * max_seq * hd);
        std::vector<uint16_t> vc(n_kv * max_seq * hd);
        for (size_t kvh = 0; kvh < n_kv; ++kvh) {
            for (size_t t = 0; t < test_seq; ++t) {
                for (size_t d = 0; d < hd; ++d) {
                    kc[(kvh * max_seq + t) * hd + d] = fp32_to_bf16(dist(rng));
                    vc[(kvh * max_seq + t) * hd + d] = fp32_to_bf16(dist(rng));
                }
            }
        }
        std::vector<float> q(n_q * hd);
        for (float& v : q) v = dist(rng);

        std::vector<float> out_ref(n_q * hd), out_1(n_q * hd), out_4(n_q * hd);
        attn_decode_chunked_ref(q.data(), kc.data(), vc.data(), out_ref.data(), n_q, n_kv, hd, max_seq, test_seq, scale);
        attn_decode_chunked_avx2(p1, q.data(), kc.data(), vc.data(), out_1.data(), n_q, n_kv, hd, max_seq, test_seq, scale);
        attn_decode_chunked_avx2(p4, q.data(), kc.data(), vc.data(), out_4.data(), n_q, n_kv, hd, max_seq, test_seq, scale);

        CHECK(std::memcmp(out_1.data(), out_4.data(), out_1.size() * sizeof(float)) == 0,
              "attn_decode_chunked_avx2 not bit-identical across 1 vs 4 threads");
        float max_diff = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_diff = (std::max)(max_diff, std::fabs(out_ref[i] - out_1[i]));
        }
        CHECK(max_diff < 1e-5f, "attn_decode_chunked_avx2 drift vs ref");

        // Prefill vs step-by-step decode over 32 tokens
        const size_t n_tok = 32;
        std::vector<float> q_all(n_tok * n_q * hd);
        for (float& v : q_all) v = dist(rng);
        std::vector<float> pre_out(n_tok * n_q * hd);
        attn_prefill_avx2(p4, q_all.data(), kc.data(), vc.data(), pre_out.data(),
                          n_tok, 0, n_q, n_kv, hd, max_seq, scale);
        float max_pd = 0.0f;
        for (size_t t = 0; t < n_tok; ++t) {
            std::vector<float> dec_t(n_q * hd);
            attn_decode_chunked_avx2(p4, q_all.data() + t * n_q * hd, kc.data(), vc.data(),
                                     dec_t.data(), n_q, n_kv, hd, max_seq, t + 1, scale);
            for (size_t i = 0; i < n_q * hd; ++i) {
                max_pd = (std::max)(max_pd, std::fabs(dec_t[i] - pre_out[t * n_q * hd + i]));
            }
        }
        CHECK(max_pd < 1e-5f, "attn_prefill_avx2 mismatch vs decode");

        // Also verify zero-alloc generic GQA path (gqa=4, e.g. Qwen3-4B/8B) + direct Q8 out
        {
            const size_t g4_q = 16, g4_kv = 4;
            std::vector<float> g4_ref(g4_q * hd), g4_avx(g4_q * hd);
            attn_decode_chunked_ref(q.data(), kc.data(), vc.data(), g4_ref.data(), g4_q, g4_kv, hd, max_seq, test_seq, scale);
            attn_decode_chunked_avx2(p4, q.data(), kc.data(), vc.data(), g4_avx.data(), g4_q, g4_kv, hd, max_seq, test_seq, scale);
            float g4_diff = 0.0f;
            for (size_t i = 0; i < g4_ref.size(); ++i) g4_diff = (std::max)(g4_diff, std::fabs(g4_ref[i] - g4_avx[i]));
            CHECK(g4_diff < 1e-5f, "generic gqa=4 attention drift vs ref");

            Q8ActBatch q8_dir, q8_sep;
            q8_dir.resize(1, n_q * hd);
            std::vector<float> out_tmp(n_q * hd);
            attn_decode_chunked_avx2(p4, q.data(), kc.data(), vc.data(), out_tmp.data(), n_q, n_kv, hd, max_seq, test_seq, scale, &q8_dir);
            prepare_q8_activations(out_4.data(), 1, n_q * hd, q8_sep, &p4);
            CHECK(q8_dir.qs == q8_sep.qs && q8_dir.dx == q8_sep.dx && q8_dir.xsum128 == q8_sep.xsum128,
                  "direct q8_out attention mismatch vs separate prepare_q8_activations");
        }
        // Prefill vs scalar decode reference across GQA 2/4/8, unaligned start positions (pos0 % 4 != 0,
        // i.e. continued multi-turn context) and query blocks straddling the 256-key chunk boundary.
        float max_pg = 0.0f;
        {
            struct Cfg { size_t nq, nkv, hd; };
            const Cfg cfgs[] = {{16, 8, 128}, {16, 4, 128}, {16, 2, 256}, {8, 2, 256}};
            const size_t pos0s[] = {0, 1, 3, 250};
            const size_t ntoks[] = {9, 300};
            const size_t ms = 640;
            for (const Cfg& c : cfgs) {
                std::vector<uint16_t> kc2(c.nkv * ms * c.hd), vc2(c.nkv * ms * c.hd);
                for (auto& v : kc2) v = fp32_to_bf16(dist(rng));
                for (auto& v : vc2) v = fp32_to_bf16(dist(rng));
                const float sc2 = 1.0f / std::sqrt(static_cast<float>(c.hd));
                for (size_t p0 : pos0s) {
                    for (size_t nt : ntoks) {
                        std::vector<float> qa(nt * c.nq * c.hd), po(nt * c.nq * c.hd), ref(c.nq * c.hd);
                        for (float& v : qa) v = dist(rng);
                        attn_prefill_avx2(p4, qa.data(), kc2.data(), vc2.data(), po.data(),
                                          nt, p0, c.nq, c.nkv, c.hd, ms, sc2);
                        float worst = 0.0f;
                        for (size_t t = 0; t < nt; ++t) {
                            attn_decode_chunked_ref(qa.data() + t * c.nq * c.hd, kc2.data(), vc2.data(), ref.data(),
                                                    c.nq, c.nkv, c.hd, ms, p0 + t + 1, sc2);
                            for (size_t i = 0; i < c.nq * c.hd; ++i) {
                                worst = (std::max)(worst, std::fabs(ref[i] - po[t * c.nq * c.hd + i]));
                            }
                        }
                        if (!(worst < 1e-5f)) {
                            std::fprintf(stderr, "prefill mismatch: nq=%zu nkv=%zu hd=%zu pos0=%zu n_tok=%zu max_diff=%.3g\n",
                                         c.nq, c.nkv, c.hd, p0, nt, worst);
                        }
                        CHECK(worst < 1e-5f, "attn_prefill_avx2 mismatch vs scalar reference (GQA / unaligned pos0 / chunk straddle)");
                        max_pg = (std::max)(max_pg, worst);
                    }
                }
            }
        }
        std::printf("[4] PASS: Attention decode (1==4 threads, gqa=2 & gqa=4, direct-q8, diff=%.2e) & prefill (diff=%.2e; gqa 2/4/8 unaligned diff=%.2e)\n",
                    max_diff, max_pd, max_pg);
    }

    // 5. RMSNorm, RoPE NeoX, and fused FFN SwiGLU checks
    {
        ComputePool pool;
        CHECK(pool.init(4, PowerProfile::Performance, true).has_value(), "pool");
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

        std::vector<float> x(1024), w(1024), y_ref(1024), y_avx(1024);
        for (size_t i = 0; i < 1024; ++i) { x[i] = dist(rng); w[i] = dist(rng); }
        rmsnorm_f32_ref(x.data(), w.data(), y_ref.data(), 1024, 1e-6f);
        rmsnorm_f32_avx2(x.data(), w.data(), y_avx.data(), 1024, 1e-6f);
        float rms_diff = 0.0f;
        for (size_t i = 0; i < 1024; ++i) rms_diff = (std::max)(rms_diff, std::fabs(y_ref[i] - y_avx[i]));
        CHECK(rms_diff < 1e-5f, "rmsnorm diff");

        std::vector<float> qk_ref(16 * 128), qk_avx(16 * 128);
        for (float& v : qk_ref) v = dist(rng);
        qk_avx = qk_ref;
        rope_neox_f32_ref(qk_ref.data(), 16, 128, 128, 17, 1000000.0f);
        rope_neox_f32_avx2(qk_avx.data(), 16, 128, 128, 17, 1000000.0f);
        float rope_diff = 0.0f;
        for (size_t i = 0; i < qk_ref.size(); ++i) rope_diff = (std::max)(rope_diff, std::fabs(qk_ref[i] - qk_avx[i]));
        CHECK(rope_diff < 1e-5f, "rope diff");

        // Fused FFN M=1 vs M=3 bit-exact check
        const size_t cols = 1024, rows = 3072, n_kb = cols / 32;
        std::vector<BlockQ8_0> w_g(rows * n_kb), w_u(rows * n_kb);
        for (auto& b : w_g) {
            b.d = fp32_to_fp16(0.01f);
            for (int j = 0; j < 32; ++j) b.qs[j] = static_cast<int8_t>((rng() % 201) - 100);
        }
        for (auto& b : w_u) {
            b.d = fp32_to_fp16(0.01f);
            for (int j = 0; j < 32; ++j) b.qs[j] = static_cast<int8_t>((rng() % 201) - 100);
        }
        std::vector<uint8_t> pg, pu;
        pack_synthetic_q8(w_g, rows, cols, pg);
        pack_synthetic_q8(w_u, rows, cols, pu);

        std::vector<float> xin(3 * cols);
        for (float& v : xin) v = dist(rng);
        Q8ActBatch a1, a3;
        prepare_q8_activations(xin.data(), 1, cols, a1, &pool);
        prepare_q8_activations(xin.data(), 3, cols, a3, &pool);
        std::vector<float> o1(rows), o3(3 * rows), scratch(2 * 3 * rows);
        ffn_swiglu_q8_0_packed(jk, pool, pg.data(), pu.data(), a1, o1.data(), cols, rows, nullptr);
        ffn_swiglu_q8_0_packed(jk, pool, pg.data(), pu.data(), a3, o3.data(), cols, rows, scratch.data());
        CHECK(std::memcmp(o1.data(), o3.data(), rows * sizeof(float)) == 0,
              "ffn_swiglu_q8_0_packed M=1 vs M=3 token 0 not bit-exact!");

        std::printf("[5] PASS: RMSNorm (diff=%.2e), RoPE (diff=%.2e), FFN SwiGLU M=1==M=3 bit-exact\n",
                    rms_diff, rope_diff);
    }

    std::printf("=== ALL SLICE 2 KERNEL & TOKENIZER TESTS PASSED ===\n");
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
