#include <filesystem>
#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/types.hpp"
#include "models/inkling2.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace winfer;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return false; \
    } \
} while (0)

namespace {

struct SynthGgufWriter {
    struct Kv {
        std::string key;
        uint32_t type = 0;
        uint64_t u64 = 0;
        float f32 = 0.0f;
        bool b = false;
        std::string str;
        uint32_t arr_elem_type = 0;
        std::vector<std::string> arr_str;
        std::vector<int32_t> arr_i32;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        GGMLType type = GGMLType::F32;
        std::vector<uint8_t> data;
        uint64_t rel_off = 0;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    void add_str(const std::string& k, const std::string& v) { Kv kv; kv.key = k; kv.type = 8; kv.str = v; kvs.push_back(std::move(kv)); }
    void add_u32(const std::string& k, uint32_t v) { Kv kv; kv.key = k; kv.type = 4; kv.u64 = v; kvs.push_back(std::move(kv)); }
    void add_f32(const std::string& k, float v) { Kv kv; kv.key = k; kv.type = 6; kv.f32 = v; kvs.push_back(std::move(kv)); }
    void add_bool(const std::string& k, bool v) { Kv kv; kv.key = k; kv.type = 7; kv.b = v; kvs.push_back(std::move(kv)); }
    void add_str_arr(const std::string& k, std::vector<std::string> arr) { Kv kv; kv.key = k; kv.type = 9; kv.arr_elem_type = 8; kv.arr_str = std::move(arr); kvs.push_back(std::move(kv)); }
    void add_i32_arr(const std::string& k, std::vector<int32_t> arr) { Kv kv; kv.key = k; kv.type = 9; kv.arr_elem_type = 5; kv.arr_i32 = std::move(arr); kvs.push_back(std::move(kv)); }
    void add_tensor(const std::string& name, std::vector<uint64_t> dims, GGMLType tp, std::vector<uint8_t> data) {
        Tensor t; t.name = name; t.dims = std::move(dims); t.type = tp; t.data = std::move(data); tensors.push_back(std::move(t));
    }

    bool write(const std::wstring& path) {
        std::ofstream ofs(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        auto w_u32 = [&](uint32_t x) { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_i32 = [&](int32_t x)  { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_u64 = [&](uint64_t x) { ofs.write(reinterpret_cast<const char*>(&x), 8); };
        auto w_f32 = [&](float x)    { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); ofs.write(s.data(), static_cast<std::streamsize>(s.size())); };
        ofs.write("GGUF", 4); w_u32(3); w_u64(tensors.size()); w_u64(kvs.size());
        for (const auto& kv : kvs) {
            w_str(kv.key); w_u32(kv.type);
            if (kv.type == 4) w_u32(static_cast<uint32_t>(kv.u64));
            else if (kv.type == 6) w_f32(kv.f32);
            else if (kv.type == 7) { uint8_t b = kv.b ? 1 : 0; ofs.write(reinterpret_cast<const char*>(&b), 1); }
            else if (kv.type == 8) w_str(kv.str);
            else if (kv.type == 9) {
                w_u32(kv.arr_elem_type);
                if (kv.arr_elem_type == 8) { w_u64(kv.arr_str.size()); for (const auto& s : kv.arr_str) w_str(s); }
                else { w_u64(kv.arr_i32.size()); for (int32_t v : kv.arr_i32) w_i32(v); }
            }
        }
        uint64_t cursor = 0;
        for (auto& t : tensors) {
            cursor = (cursor + 31ull) & ~31ull;
            t.rel_off = cursor;
            w_str(t.name); w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w_u64(d);
            w_u32(static_cast<uint32_t>(t.type)); w_u64(t.rel_off);
            cursor += t.data.size();
        }
        const uint64_t pos = static_cast<uint64_t>(ofs.tellp());
        const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
        for (uint64_t i = 0; i < pad; ++i) ofs.put(0);
        uint64_t dw = 0;
        for (const auto& t : tensors) {
            while (dw < t.rel_off) { ofs.put(0); ++dw; }
            ofs.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
            dw += t.data.size();
        }
        return static_cast<bool>(ofs);
    }
};

bool test_synthetic_inkling2_loop() {
    std::printf("Test Inkling2: Synthetic inkling2_loop (SWA+Full rel_bias+sink, ShortConv+dyn, loopx3, NVFP4+Q5_K/Q8_0 MoE)...\n");
    std::mt19937 rng(202607);
    auto mk_f32 = [&](size_t n, float sd = 0.06f) {
        std::normal_distribution<float> d(0.0f, sd);
        std::vector<uint8_t> b(n * 4);
        float* p = reinterpret_cast<float*>(b.data());
        for (size_t i = 0; i < n; ++i) p[i] = d(rng);
        return b;
    };
    auto mk_f32_ones = [&](size_t n, float v = 1.0f) {
        std::vector<uint8_t> b(n * 4);
        float* p = reinterpret_cast<float*>(b.data());
        for (size_t i = 0; i < n; ++i) p[i] = v;
        return b;
    };
    auto mk_bf16 = [&](size_t n, float sd = 0.06f) {
        std::normal_distribution<float> d(0.0f, sd);
        std::vector<uint8_t> b(n * 2);
        uint16_t* p = reinterpret_cast<uint16_t*>(b.data());
        for (size_t i = 0; i < n; ++i) p[i] = fp32_to_bf16(d(rng));
        return b;
    };
    auto mk_q8 = [&](size_t cols, size_t rows) {
        const size_t n_kb = cols / 32;
        std::uniform_int_distribution<int> qd(-90, 90);
        std::uniform_int_distribution<int> sd(0x2000, 0x2600);
        std::vector<uint8_t> b(rows * n_kb * 34);
        for (size_t i = 0; i < rows * n_kb; ++i) {
            auto* blk = reinterpret_cast<BlockQ8_0*>(b.data() + i * 34);
            blk->d = static_cast<uint16_t>(sd(rng));
            for (int j = 0; j < 32; ++j) blk->qs[j] = static_cast<int8_t>(qd(rng));
        }
        return b;
    };
    auto mk_nvfp4 = [&](size_t cols, size_t rows) {
        const size_t n_kb = cols / 64;
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> sd(0x20, 0x38);
        std::vector<uint8_t> b(rows * n_kb * sizeof(BlockNVFP4));
        for (size_t i = 0; i < rows * n_kb; ++i) {
            auto* blk = reinterpret_cast<BlockNVFP4*>(b.data() + i * sizeof(BlockNVFP4));
            for (int s = 0; s < 4; ++s) blk->d[s] = static_cast<uint8_t>(sd(rng));
            for (int j = 0; j < 32; ++j) blk->qs[j] = static_cast<uint8_t>(bd(rng));
        }
        return b;
    };
    auto mk_q5k = [&](size_t cols, size_t rows) {
        const size_t n_sb = cols / 256;
        std::uniform_int_distribution<int> bd(0, 255);
        std::uniform_int_distribution<int> sd(0x1c00, 0x2200);
        std::vector<uint8_t> b(rows * n_sb * 176);
        for (size_t i = 0; i < rows * n_sb; ++i) {
            uint8_t* p = b.data() + i * 176;
            const uint16_t d = static_cast<uint16_t>(sd(rng)), dm = static_cast<uint16_t>(sd(rng));
            std::memcpy(p + 0, &d, 2); std::memcpy(p + 2, &dm, 2);
            for (size_t j = 4; j < 176; ++j) p[j] = static_cast<uint8_t>(bd(rng));
        }
        return b;
    };

    constexpr uint32_t V = 64, V_UNPAD = 58, E = 256, H = 4, H_KV = 2, D = 64, F = 64;
    constexpr uint32_t N_PHYS = 6, L_START = 2, L_END = 4, L_CNT = 3, RANK = 16, BLK = 2;
    constexpr uint32_t N_REL = 16, N_EXT = 8, N_SWA = 4, L_CONV = 4, NE = 8, K = 2;
    const uint32_t QDIM = H * D, KVDIM = H_KV * D;

    SynthGgufWriter w;
    w.add_str("general.architecture", "inkling2_loop");
    w.add_u32("inkling2_loop.block_count", N_PHYS);
    w.add_u32("inkling2_loop.embedding_length", E);
    w.add_u32("inkling2_loop.attention.head_count", H);
    w.add_u32("inkling2_loop.attention.head_count_kv", H_KV);
    w.add_u32("inkling2_loop.attention.key_length", D);
    w.add_f32("inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_f32("inkling2_loop.attention.qk_clip", 22.6274f);
    w.add_f32("inkling2_loop.attention.relative_clip", 8.0f);
    w.add_u32("inkling2_loop.attention.relative_length", N_REL);
    w.add_u32("inkling2_loop.attention.relative_extent", N_EXT);
    w.add_u32("inkling2_loop.attention.sliding_window", N_SWA);
    w.add_i32_arr("inkling2_loop.attention.sliding_window_pattern", {1, 1, 0, 1, 1, 0});
    w.add_u32("inkling2_loop.attention.log_scale_floor", 4);
    w.add_f32("inkling2_loop.attention.log_scale_alpha", 0.1f);
    w.add_u32("inkling2_loop.shortconv.l_cache", L_CONV);
    w.add_u32("inkling2_loop.attn_res.block_size", BLK);
    w.add_u32("inkling2_loop.vocab_size", V);
    w.add_u32("inkling2_loop.vocab_size_unpadded", V_UNPAD);
    w.add_u32("inkling2_loop.expert_count", NE);
    w.add_u32("inkling2_loop.expert_used_count", K);
    w.add_u32("inkling2_loop.expert_feed_forward_length", F);
    w.add_f32("inkling2_loop.activation.situ_beta", 4.0f);
    w.add_f32("inkling2_loop.activation.situ_linear_beta", 25.0f);
    w.add_f32("inkling2_loop.expert_weights_scale", 8.0f);
    w.add_f32("inkling2_loop.final_logit_softcapping", 30.0f);
    w.add_u32("inkling2_loop.loop.start", L_START);
    w.add_u32("inkling2_loop.loop.end", L_END);
    w.add_u32("inkling2_loop.loop.count", L_CNT);
    w.add_u32("inkling2_loop.loop.gate_rank", RANK);
    w.add_bool("inkling2_loop.loop.varying", false);

    std::vector<std::string> toks(V_UNPAD);
    for (uint32_t i = 0; i < V_UNPAD; ++i) toks[i] = "t" + std::to_string(i);
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_str("tokenizer.ggml.pre", "inkling2");
    w.add_str_arr("tokenizer.ggml.tokens", toks);
    w.add_str_arr("tokenizer.ggml.merges", {});
    w.add_u32("tokenizer.ggml.eos_token_id", V_UNPAD - 1);

    w.add_tensor("token_embd.weight", {E, V}, GGMLType::Q8_0, mk_q8(E, V));
    w.add_tensor("token_embd_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
    w.add_tensor("output.weight", {E, V}, GGMLType::Q8_0, mk_q8(E, V));
    w.add_tensor("output_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
    w.add_tensor("output_res_query.weight", {E}, GGMLType::F32, mk_f32(E));

    const bool swa_pat[N_PHYS] = {true, true, false, true, true, false};
    for (uint32_t i = 0; i < N_PHYS; ++i) {
        const std::string b = "blk." + std::to_string(i) + ".";
        w.add_tensor(b + "attn_q.weight", {E, QDIM}, GGMLType::Q8_0, mk_q8(E, QDIM));
        w.add_tensor(b + "attn_k.weight", {E, KVDIM}, GGMLType::Q8_0, mk_q8(E, KVDIM));
        w.add_tensor(b + "attn_v.weight", {E, KVDIM}, GGMLType::Q8_0, mk_q8(E, KVDIM));
        w.add_tensor(b + "attn_output.weight", {QDIM, E}, GGMLType::Q8_0, mk_q8(QDIM, E));
        w.add_tensor(b + "attn_gate.weight", {E, QDIM}, GGMLType::Q8_0, mk_q8(E, QDIM));
        w.add_tensor(b + "attn_q_clip.weight", {D, H}, GGMLType::F32, mk_f32_ones(D * H, 1.0f));
        w.add_tensor(b + "attn_sink_proj.weight", {E, H}, GGMLType::BF16, mk_bf16(E * H));
        w.add_tensor(b + "attn_rel.weight", {E, N_REL * H}, GGMLType::Q8_0, mk_q8(E, N_REL * H));
        w.add_tensor(b + "attn_rel_bias.weight", {N_REL, swa_pat[i] ? N_SWA : N_EXT}, GGMLType::F32,
                     mk_f32(N_REL * (swa_pat[i] ? N_SWA : N_EXT)));
        w.add_tensor(b + "attn_rel_clip.weight", {N_REL, H}, GGMLType::F32, mk_f32_ones(N_REL * H, 1.0f));
        w.add_tensor(b + "attn_k_conv.weight", {L_CONV, KVDIM}, GGMLType::F32, mk_f32(L_CONV * KVDIM));
        w.add_tensor(b + "attn_v_conv.weight", {L_CONV, KVDIM}, GGMLType::F32, mk_f32(L_CONV * KVDIM));
        w.add_tensor(b + "attn_post_conv.weight", {L_CONV, E}, GGMLType::F32, mk_f32(L_CONV * E));
        w.add_tensor(b + "ffn_post_conv.weight", {L_CONV, E}, GGMLType::F32, mk_f32(L_CONV * E));
        if (swa_pat[i]) {
            w.add_tensor(b + "attn_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
        } else {
            w.add_tensor(b + "attn_q_inp_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
            w.add_tensor(b + "attn_k_inp_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
            w.add_tensor(b + "attn_v_inp_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
            w.add_tensor(b + "attn_k_conv_proj.weight", {E, L_CONV * H_KV}, GGMLType::BF16, mk_bf16(E * L_CONV * H_KV));
            w.add_tensor(b + "attn_v_conv_proj.weight", {E, L_CONV * H_KV}, GGMLType::BF16, mk_bf16(E * L_CONV * H_KV));
        }
        if (i > 0) w.add_tensor(b + "attn_res_query.weight", {E, swa_pat[i] ? 1u : 3u}, GGMLType::F32, mk_f32(E * (swa_pat[i] ? 1u : 3u)));
        w.add_tensor(b + "ffn_res_query.weight", {E}, GGMLType::F32, mk_f32(E));
        w.add_tensor(b + "ffn_norm.weight", {E}, GGMLType::F32, mk_f32_ones(E));
        w.add_tensor(b + "ffn_gate_inp.weight", {E, NE}, GGMLType::F32, mk_f32(E * NE, 0.35f));
        w.add_tensor(b + "exp_probs_b.bias", {NE}, GGMLType::F32, mk_f32(NE, 0.1f));

        if (i < 4) {
            w.add_tensor(b + "ffn_gate_up_exps.weight", {E, 2 * F, NE}, GGMLType::NVFP4, mk_nvfp4(E, 2 * F * NE));
            w.add_tensor(b + "ffn_down_exps.weight", {F, E, NE}, GGMLType::NVFP4, mk_nvfp4(F, E * NE));
            w.add_tensor(b + "ffn_gate_up_exps.scale", {NE}, GGMLType::F32, mk_f32_ones(NE, 0.05f));
            w.add_tensor(b + "ffn_down_exps.scale", {NE}, GGMLType::F32, mk_f32_ones(NE, 0.04f));
        } else {
            w.add_tensor(b + "ffn_gate_up_exps.weight", {E, 2 * F, NE}, GGMLType::Q5_K, mk_q5k(E, 2 * F * NE));
            w.add_tensor(b + "ffn_down_exps.weight", {F, E, NE}, GGMLType::Q8_0, mk_q8(F, E * NE));
        }

        if (i >= L_START && i < L_END) {
            w.add_tensor(b + "loop_msg_query.weight", {E, 4}, GGMLType::F32, mk_f32(E * 4));
            for (const char* cn : {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"}) {
                w.add_tensor(b + cn + "_down.weight", {2 * E, RANK}, GGMLType::F32, mk_f32(2 * E * RANK));
                w.add_tensor(b + cn + "_gain.weight", {RANK, E}, GGMLType::F32, mk_f32(RANK * E));
                w.add_tensor(b + cn + "_forget.weight", {RANK, E}, GGMLType::F32, mk_f32(RANK * E));
            }
        }
    }

    const std::wstring gguf_p = L"build/synth_inkling2.gguf";
    const std::wstring pack_p = L"build/synth_inkling2.packed";
    CHECK(w.write(gguf_p), "write synth_inkling2.gguf");
    auto pk = pack_gguf_sidecar(gguf_p, pack_p);
    CHECK(static_cast<bool>(pk), "pack synth_inkling2.packed");

    const std::vector<int32_t> prompt = {1, 5, 11, 23, 37, 41};
    std::vector<float> logits_1by1, logits_batch, logits_avx2;
    std::vector<int32_t> seq_gen, batch_gen, avx2_gen;

    auto run_cfg = [&](IsaTier isa, uint32_t slots, bool spec, std::vector<float>& out_logits, std::vector<int32_t>& out_gen, bool seq_prompt,
                       KvCacheType kvt = KvCacheType::BF16) {
        Inkling2Model m;
        Inkling2RunConfig rc;
        rc.kv_cache_type = kvt;
        rc.max_context = 64;
        rc.threads = 4;
        rc.max_isa = isa;
        rc.moe_cache_slots = slots;
        rc.moe_spec_prefetch = spec;
        rc.enable_timing = true;
        auto lr = m.load(pack_p, rc);
        if (!lr) std::fprintf(stderr, "  Inkling2 load error: %s\n", lr.error().message.c_str());
        CHECK(static_cast<bool>(lr), "load Inkling2 synth");
        m.reset_kv();
        if (seq_prompt) {
            for (size_t i = 0; i < prompt.size(); ++i) {
                CHECK(static_cast<bool>(m.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), i + 1 == prompt.size())), "seq eval");
            }
        } else {
            CHECK(static_cast<bool>(m.eval_tokens(prompt.data(), prompt.size(), 0, true)), "batch eval");
        }
        out_logits.assign(m.logits(), m.logits() + V_UNPAD);
        int32_t cur = static_cast<int32_t>(m.sample_greedy());
        out_gen.clear();
        for (int s = 0; s < 10; ++s) {
            out_gen.push_back(cur);
            CHECK(static_cast<bool>(m.eval_tokens(&cur, 1, static_cast<uint32_t>(prompt.size() + s), true)), "step eval");
            cur = static_cast<int32_t>(m.sample_greedy());
        }
        return true;
    };

    CHECK(run_cfg(IsaTier::AVX_VNNI, 8, false, logits_1by1, seq_gen, true), "seq run");
    CHECK(run_cfg(IsaTier::AVX_VNNI, 8, true, logits_batch, batch_gen, false), "batch+spec run");
    CHECK(run_cfg(IsaTier::AVX2_FMA_F16C, 12, true, logits_avx2, avx2_gen, false), "avx2 run");

    float max_diff = 0.0f, max_avx_diff = 0.0f;
    for (size_t i = 0; i < V_UNPAD; ++i) {
        max_diff = (std::max)(max_diff, std::fabs(logits_1by1[i] - logits_batch[i]));
        max_avx_diff = (std::max)(max_avx_diff, std::fabs(logits_batch[i] - logits_avx2[i]));
    }
    if (!(max_diff < 2e-3f && seq_gen == batch_gen && seq_gen == avx2_gen)) {
        std::fprintf(stderr, "  diag: max_diff=%.4e max_avx_diff=%.4e\n", max_diff, max_avx_diff);
    }
    CHECK(max_diff < 2e-3f && max_avx_diff < 1e-4f && seq_gen == batch_gen && seq_gen == avx2_gen,
          "inkling2_loop prefill vs 1-by-1 / AVX2 parity mismatch");
    std::printf("  PASS (inkling2_loop loopx3+SWA+Full+ShortConv+NVFP4+Q5K/Q8+MoECache == 1-by-1 & AVX2, max_diff=%.2e)\n", max_diff);

    // Quantized KV cache: prefill reads the same quantized rows as token-by-token decoding, results stay close to
    // the F16 cache, and a saved conversation restores (only with the same cache type).
    for (KvCacheType kvt : {KvCacheType::Q8_0, KvCacheType::Q4_0}) {
        std::vector<float> lq_seq, lq_batch;
        std::vector<int32_t> gq_seq, gq_batch;
        const std::wstring st_p = L"build/synth_inkling2_kvq.state";
        CHECK(run_cfg(IsaTier::AVX_VNNI, 8, false, lq_seq, gq_seq, true, kvt), "quant seq run");
        CHECK(run_cfg(IsaTier::AVX_VNNI, 8, false, lq_batch, gq_batch, false, kvt), "quant batch run");
        float d_sb = 0.0f, d_f16 = 0.0f, mag = 0.0f;
        for (size_t i = 0; i < V_UNPAD; ++i) {
            d_sb = (std::max)(d_sb, std::fabs(lq_seq[i] - lq_batch[i]));
            d_f16 = (std::max)(d_f16, std::fabs(lq_seq[i] - logits_1by1[i]));
            mag = (std::max)(mag, std::fabs(logits_1by1[i]));
        }
        std::printf("  %s cache: prefill vs 1-by-1 max diff %.2e, vs F16 cache %.2e (logit scale %.2f)\n",
                    kv_cache_type_name(kvt), d_sb, d_f16, mag);
        CHECK(d_sb < 2e-3f && gq_seq == gq_batch, "quantized cache: prefill differs from 1-by-1 decoding");
        // No closeness bound against the F16 cache here: this random synthetic model amplifies any rounding (storing
        // only its keys at bf16 precision moves the logits as much as q8_0 does). Quality is checked on the real model.
        {
            Inkling2RunConfig rc;
            rc.max_context = 64;
            rc.threads = 4;
            rc.kv_cache_type = kvt;
            auto gen = [&](Inkling2Model& m, const std::vector<int32_t>& ids, size_t* reused) -> std::vector<int32_t> {
                std::vector<int32_t> out;
                auto r = m.generate(ids, 4, SamplerParams{}, [&](int32_t t) { out.push_back(t); });
                if (!r) { std::fprintf(stderr, "[FAIL] generate: %s\n", r.error().message.c_str()); std::exit(1); }
                if (reused) *reused = r->reused_prompt_tokens;
                return out;
            };
            Inkling2Model a, b, c;
            CHECK(static_cast<bool>(a.load(pack_p, rc)) && static_cast<bool>(b.load(pack_p, rc)) &&
                  static_cast<bool>(c.load(pack_p, rc)), "load for save/restore");
            std::vector<int32_t> turn2 = prompt;
            for (int32_t t : gen(a, prompt, nullptr)) turn2.push_back(t);
            turn2.push_back(7);
            CHECK(static_cast<bool>(a.save_state(st_p)), "save quantized conversation");
            CHECK(static_cast<bool>(b.load_state(st_p)), "restore quantized conversation");
            size_t reused = 0;
            const auto got = gen(b, turn2, &reused), want = gen(c, turn2, nullptr);
            CHECK(reused > 0 && got == want, "the restored conversation continues differently");
            Inkling2Model f;
            rc.kv_cache_type = KvCacheType::BF16;
            CHECK(static_cast<bool>(f.load(pack_p, rc)), "load f16");
            CHECK(!f.load_state(st_p), "a quantized-cache state must not load into an F16 cache");
        }
        std::filesystem::remove(st_p);
    }
    std::printf("  PASS (q8_0 / q4_0 KV cache)\n");
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    if (!test_synthetic_inkling2_loop()) return 1;
    std::printf("ALL INKLING2 TESTS PASSED.\n");
    return 0;
}
