#include "test_paths.hpp"
#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/types.hpp"
#include "kernels/ref_kernels.hpp"
#include "models/qwen3.hpp"
#include "models/qwen35.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

const wchar_t* const kBonsaiPackedPath =
    model_file(L"Ternary-Bonsai-2.5-27B-PQ2_0-mtp.packed");
const wchar_t* const kBonsai27BPath =
    L"C:\\Users\\suyash\\.cache\\huggingface\\hub\\models--prism-ml--Ternary-Bonsai-2.5-27B-GGUF"
    L"\\snapshots\\28a7093cc25bc151cc2b284c5570f12ce343fdcf\\Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf";

// Minimal GGUF v3 binary builder for synthetic Qwen3.5 + Hadamard + DeltaNet + MTP tests
struct SynthGgufWriter {
    struct Kv {
        std::string key;
        uint32_t type = 0; // GGUFValType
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

    void add_str(const std::string& k, const std::string& v) {
        Kv kv; kv.key = k; kv.type = 8; kv.str = v; kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv; kv.key = k; kv.type = 4; kv.u64 = v; kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv; kv.key = k; kv.type = 6; kv.f32 = v; kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv; kv.key = k; kv.type = 7; kv.b = v; kvs.push_back(std::move(kv));
    }
    void add_str_arr(const std::string& k, std::vector<std::string> arr) {
        Kv kv; kv.key = k; kv.type = 9; kv.arr_elem_type = 8; kv.arr_str = std::move(arr); kvs.push_back(std::move(kv));
    }
    void add_i32_arr(const std::string& k, std::vector<int32_t> arr) {
        Kv kv; kv.key = k; kv.type = 9; kv.arr_elem_type = 5; kv.arr_i32 = std::move(arr); kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, std::vector<uint64_t> dims, GGMLType tp, std::vector<uint8_t> data) {
        Tensor t; t.name = name; t.dims = std::move(dims); t.type = tp; t.data = std::move(data);
        tensors.push_back(std::move(t));
    }

    bool write(const std::wstring& path) {
        std::ofstream ofs(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        auto w_u32 = [&](uint32_t x) { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_i32 = [&](int32_t x)  { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_u64 = [&](uint64_t x) { ofs.write(reinterpret_cast<const char*>(&x), 8); };
        auto w_f32 = [&](float x)    { ofs.write(reinterpret_cast<const char*>(&x), 4); };
        auto w_str = [&](const std::string& s) {
            w_u64(s.size());
            ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
        };

        ofs.write("GGUF", 4);
        w_u32(3);
        w_u64(tensors.size());
        w_u64(kvs.size());

        for (const auto& kv : kvs) {
            w_str(kv.key);
            w_u32(kv.type);
            if (kv.type == 4) w_u32(static_cast<uint32_t>(kv.u64));
            else if (kv.type == 6) w_f32(kv.f32);
            else if (kv.type == 7) { uint8_t b = kv.b ? 1 : 0; ofs.write(reinterpret_cast<const char*>(&b), 1); }
            else if (kv.type == 8) w_str(kv.str);
            else if (kv.type == 9) {
                w_u32(kv.arr_elem_type);
                if (kv.arr_elem_type == 8) {
                    w_u64(kv.arr_str.size());
                    for (const auto& s : kv.arr_str) w_str(s);
                } else {
                    w_u64(kv.arr_i32.size());
                    for (int32_t v : kv.arr_i32) w_i32(v);
                }
            }
        }

        uint64_t cursor = 0;
        for (auto& t : tensors) {
            cursor = (cursor + 31ull) & ~31ull;
            t.rel_off = cursor;
            w_str(t.name);
            w_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) w_u64(d);
            w_u32(static_cast<uint32_t>(t.type));
            w_u64(t.rel_off);
            cursor += t.data.size();
        }
        const uint64_t pos = static_cast<uint64_t>(ofs.tellp());
        const uint64_t pad = ((pos + 31ull) & ~31ull) - pos;
        for (uint64_t i = 0; i < pad; ++i) ofs.put(0);

        uint64_t data_written = 0;
        for (const auto& t : tensors) {
            while (data_written < t.rel_off) { ofs.put(0); ++data_written; }
            ofs.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
            data_written += t.data.size();
        }
        return static_cast<bool>(ofs);
    }
};

std::vector<uint8_t> gen_f32(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<uint8_t> buf(n * sizeof(float));
    float* p = reinterpret_cast<float*>(buf.data());
    for (size_t i = 0; i < n; ++i) p[i] = d(rng);
    return buf;
}

std::vector<uint8_t> gen_pq2(size_t cols, size_t rows, std::mt19937& rng) {
    std::uniform_int_distribution<int> c_dist(0, 2);
    std::uniform_int_distribution<int> s_dist(0x2800, 0x3600);
    const size_t n_kb = cols / 128;
    std::vector<uint8_t> buf(rows * n_kb * 34);
    for (size_t i = 0; i < rows * n_kb; ++i) {
        auto* b = reinterpret_cast<BlockPQ2_0*>(buf.data() + i * 34);
        b->d = static_cast<uint16_t>(s_dist(rng));
        for (size_t k = 0; k < 32; ++k) {
            uint8_t v = 0;
            for (int s = 0; s < 4; ++s) v |= static_cast<uint8_t>((c_dist(rng) & 3) << (2 * s));
            b->qs[k] = v;
        }
    }
    return buf;
}

std::vector<uint8_t> gen_q4(size_t cols, size_t rows, std::mt19937& rng) {
    std::uniform_int_distribution<int> b_dist(0, 255);
    std::uniform_int_distribution<int> s_dist(0x2800, 0x3600);
    const size_t n_kb = cols / 32;
    std::vector<uint8_t> buf(rows * n_kb * 18);
    for (size_t i = 0; i < rows * n_kb; ++i) {
        auto* b = reinterpret_cast<BlockQ4_0*>(buf.data() + i * 18);
        b->d = static_cast<uint16_t>(s_dist(rng));
        for (size_t k = 0; k < 16; ++k) b->qs[k] = static_cast<uint8_t>(b_dist(rng));
    }
    return buf;
}

bool test_synthetic_qwen35_end_to_end() {
    std::printf("Test 1: Synthetic Qwen3.5 (DeltaNet + FullAttn + Hadamard-1024 + MTP + Deferred Replay)...\n");

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "winfer_slice3_test";
    std::filesystem::create_directories(tmp_dir);
    const std::wstring gguf_path = (tmp_dir / "synth_qwen35.gguf").wstring();
    const std::wstring pack_path = (tmp_dir / "synth_qwen35.packed").wstring();
    std::filesystem::remove(gguf_path);
    std::filesystem::remove(pack_path);

    constexpr uint32_t V = 64, E = 1024, FF = 2048, H = 8, Hkv = 2, D = 128;
    constexpr uint32_t S_d = 128, Hk_s = 4, Hv_s = 8, Di_s = 1024, ConvC = 2048;

    SynthGgufWriter w;
    w.add_str("general.architecture", "qwen35");
    w.add_u32("qwen35.block_count", 5);
    w.add_u32("qwen35.nextn_predict_layers", 1);
    w.add_u32("qwen35.embedding_length", E);
    w.add_u32("qwen35.feed_forward_length", FF);
    w.add_u32("qwen35.attention.head_count", H);
    w.add_u32("qwen35.attention.head_count_kv", Hkv);
    w.add_u32("qwen35.attention.key_length", D);
    w.add_u32("qwen35.attention.value_length", D);
    w.add_u32("qwen35.rope.dimension_count", 64);
    w.add_u32("qwen35.full_attention_interval", 4);
    w.add_u32("qwen35.context_length", 512);
    w.add_f32("qwen35.rope.freq_base", 10000000.0f);
    w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen35.ssm.conv_kernel", 4);
    w.add_u32("qwen35.ssm.state_size", S_d);
    w.add_u32("qwen35.ssm.group_count", Hk_s);
    w.add_u32("qwen35.ssm.time_step_rank", Hv_s);
    w.add_u32("qwen35.ssm.inner_size", Di_s);

    w.add_str("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> vocab;
    for (uint32_t i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    vocab[60] = "<|endoftext|>";
    vocab[61] = "<|im_start|>";
    vocab[62] = "<|im_end|>";
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 62);
    w.add_u32("tokenizer.ggml.bos_token_id", 60);

    std::mt19937 rng(202612);
    w.add_u32("prism.hadamard.version", 1);
    w.add_u32("prism.hadamard.block_size", 1024);
    w.add_bool("prism.hadamard.gdn_v_grouped", true);
    w.add_str_arr("prism.hadamard.inverse_weight_names", {"token_embd.weight"});
    w.add_i32_arr("prism.hadamard.sign_widths", {1024, 2048});
    std::vector<int32_t> sv(1024 + 2048);
    for (size_t i = 0; i < sv.size(); ++i) sv[i] = (rng() & 1u) ? 1 : -1;
    w.add_i32_arr("prism.hadamard.sign_values", sv);

    std::vector<std::string> hnames{"output.weight"};
    w.add_tensor("output.weight", {E, V}, GGMLType::PQ2_0, gen_pq2(E, V, rng));
    w.add_tensor("output_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
    w.add_tensor("token_embd.weight", {E, V}, GGMLType::PQ2_0, gen_pq2(E, V, rng));

    for (uint32_t l = 0; l < 5; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_mtp = (l == 4);
        const bool is_recr = (l < 4 && ((l + 1) % 4) != 0);
        auto wt = is_mtp ? GGMLType::Q4_0 : GGMLType::PQ2_0;
        auto mk_w = [&](const std::string& nm, size_t c, size_t r) {
            if (!is_mtp) hnames.push_back(p + nm);
            w.add_tensor(p + nm, {c, r}, wt, is_mtp ? gen_q4(c, r, rng) : gen_pq2(c, r, rng));
        };

        w.add_tensor(p + "attn_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        w.add_tensor(p + "post_attention_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        if (is_recr) {
            mk_w("attn_qkv.weight", E, ConvC);
            mk_w("attn_gate.weight", E, Di_s);
            w.add_tensor(p + "ssm_a", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng, -0.08f, -0.01f));
            w.add_tensor(p + "ssm_dt.bias", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng, -1.0f, 1.5f));
            w.add_tensor(p + "ssm_alpha.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng, -0.05f, 0.05f));
            w.add_tensor(p + "ssm_beta.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng, -0.05f, 0.05f));
            w.add_tensor(p + "ssm_conv1d.weight", {4, ConvC}, GGMLType::F32, gen_f32(4 * ConvC, rng, -0.3f, 0.3f));
            w.add_tensor(p + "ssm_norm.weight", {S_d}, GGMLType::F32, gen_f32(S_d, rng, 0.8f, 1.2f));
            mk_w("ssm_out.weight", Di_s, E);
        } else {
            mk_w("attn_q.weight", E, E * 2);
            mk_w("attn_k.weight", E, Hkv * D);
            mk_w("attn_v.weight", E, Hkv * D);
            mk_w("attn_output.weight", E, E);
            w.add_tensor(p + "attn_q_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
            w.add_tensor(p + "attn_k_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
        }
        mk_w("ffn_gate.weight", E, FF);
        mk_w("ffn_up.weight", E, FF);
        mk_w("ffn_down.weight", FF, E);
        if (is_mtp) {
            w.add_tensor(p + "nextn.enorm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
            w.add_tensor(p + "nextn.hnorm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
            w.add_tensor(p + "nextn.eh_proj.weight", {2 * E, E}, GGMLType::Q4_0, gen_q4(2 * E, E, rng));
            w.add_tensor(p + "nextn.shared_head_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        }
    }
    w.add_str_arr("prism.hadamard.weight_names", hnames);
    CHECK(w.write(gguf_path), "Failed writing synthetic GGUF");

    // 1. Strict 1-by-1 vs Prefill + Deferred-Commit Replay + AVX-VNNI vs AVX2
    Qwen35RunConfig cfg;
    cfg.max_context = 128;
    cfg.use_mtp = true;
    cfg.prefill_chunk = 4; // 6-token prompt -> two prefill chunks, checked against 1-by-1 decoding

    Qwen35Model m_vnni;
    auto lres = m_vnni.load(gguf_path, cfg);
    CHECK(static_cast<bool>(lres), lres ? "" : lres.error().message.c_str());
    const std::vector<int32_t> prompt{1, 5, 9, 13, 17, 21};

    // Strict 1-by-1 reference run (14 tokens)
    std::vector<int32_t> seq_ref;
    {
        m_vnni.reset_state();
        for (size_t i = 0; i < prompt.size(); ++i) {
            CHECK(static_cast<bool>(m_vnni.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), (i + 1 == prompt.size()))),
                  "eval 1-by-1 failed");
        }
        int32_t cur = static_cast<int32_t>(m_vnni.sample_greedy());
        seq_ref.push_back(cur);
        for (int step = 0; step < 12; ++step) {
            CHECK(static_cast<bool>(m_vnni.eval_tokens(&cur, 1, static_cast<uint32_t>(prompt.size() + step), true)),
                  "decode step failed");
            cur = static_cast<int32_t>(m_vnni.sample_greedy());
            seq_ref.push_back(cur);
        }
    }

    // Generate non-speculative (prefill batch + decode) vs Speculative (MTP + Suffix)
    auto gr_off = m_vnni.generate_greedy(prompt, 13, false);
    CHECK(static_cast<bool>(gr_off), "generate_greedy(spec=false) failed");

    auto gr_on = m_vnni.generate_greedy(prompt, 13, true);
    CHECK(static_cast<bool>(gr_on), "generate_greedy(spec=true) failed");
    CHECK(gr_on->generated_tokens == gr_off->generated_tokens, "Speculative token count diverged");

    // Capture exact tokens of off vs on
    std::vector<int32_t> toks_off, toks_on;
    CHECK(static_cast<bool>(m_vnni.generate_greedy(prompt, 13, false, [&](int32_t t){ toks_off.push_back(t); })), "");
    CHECK(static_cast<bool>(m_vnni.generate_greedy(prompt, 13, true,  [&](int32_t t){ toks_on.push_back(t);  })), "");
    CHECK(toks_off == toks_on, "Lossless speculative vs non-speculative token mismatch!");
    // Batch invariance: batched prefill + decode must reproduce the strict 1-by-1 reference run.
    CHECK(!toks_off.empty() && toks_off.size() <= seq_ref.size() &&
          std::equal(toks_off.begin(), toks_off.end(), seq_ref.begin()),
          "Batched prefill diverged from 1-by-1 token evaluation!");

    // Explicit forced-mismatch verify replay check
    m_vnni.reset_state();
    CHECK(static_cast<bool>(m_vnni.eval_tokens(prompt.data(), prompt.size(), 0, true)), "prefill failed");
    int32_t anchor = static_cast<int32_t>(m_vnni.sample_greedy());
    std::vector<int32_t> bad_batch{anchor, (anchor + 1) % 50, (anchor + 2) % 50, (anchor + 3) % 50};
    size_t accepted = 0;
    std::vector<int32_t> preds;
    CHECK(static_cast<bool>(m_vnni.verify_draft_tokens(bad_batch.data(), bad_batch.size(),
                                                       static_cast<uint32_t>(prompt.size()), accepted, preds)),
          "verify_draft_tokens failed");
    CHECK(accepted >= 1 && accepted <= bad_batch.size(), "Unexpected accepted count");
    // Now continue straight eval and compare against clean non-speculative continuation!
    std::vector<int32_t> replay_cont = preds;
    int32_t next_t = preds.back();
    uint32_t pos_c = static_cast<uint32_t>(prompt.size() + accepted);
    while (replay_cont.size() + 1 < toks_off.size()) {
        CHECK(static_cast<bool>(m_vnni.eval_tokens(&next_t, 1, pos_c++, true)), "post-replay eval failed");
        next_t = static_cast<int32_t>(m_vnni.sample_greedy());
        replay_cont.push_back(next_t);
    }
    for (size_t i = 0; i < replay_cont.size(); ++i) {
        CHECK(replay_cont[i] == toks_off[i + 1], "Post-replay token mismatch vs sequential decode!");
    }

    // Forced AVX2 ISA parity check
    m_vnni.shutdown();
    cfg.max_isa = IsaTier::AVX2_FMA_F16C;
    Qwen35Model m_avx2;
    CHECK(static_cast<bool>(m_avx2.load(pack_path, cfg)), "Failed loading synthetic qwen35 (AVX2)");
    std::vector<int32_t> toks_avx2;
    CHECK(static_cast<bool>(m_avx2.generate_greedy(prompt, 13, false, [&](int32_t t){ toks_avx2.push_back(t); })), "");
    CHECK(toks_avx2 == toks_off, "AVX2 vs AVX-VNNI token divergence!");
    m_avx2.shutdown();

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("  PASS (Prefill, MTP spec, Deferred Replay, AVX-VNNI==AVX2 100%% exact!)\n");
    return true;
}


// Minimal F32 safetensors writer for synthetic loop adapters.
struct SynthSafetensors {
    struct T { std::string name; std::vector<uint64_t> shape; std::vector<float> data; };
    std::vector<T> ts;
    void add(const std::string& n, std::vector<uint64_t> shape, std::vector<float> d) { ts.push_back({n, std::move(shape), std::move(d)}); }
    bool write(const std::filesystem::path& p) const {
        std::string hdr = "{";
        uint64_t off = 0;
        for (size_t i = 0; i < ts.size(); ++i) {
            const uint64_t bytes = ts[i].data.size() * 4;
            hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
            for (size_t k = 0; k < ts[i].shape.size(); ++k) hdr += (k ? "," : "") + std::to_string(ts[i].shape[k]);
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
            off += bytes;
        }
        hdr += "}";
        while (hdr.size() % 8) hdr += ' ';
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint64_t hl = hdr.size();
        f.write(reinterpret_cast<const char*>(&hl), 8);
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size() * 4));
        return static_cast<bool>(f);
    }
};

// Looped-depth adapter on a 12-layer synthetic Bonsai-style model (PQ2_0 + Hadamard + grouped GDN V heads):
// core blk.4..7 looped, coda LoRA on blk.8..9.
// stock = llama.cpp-style Qwen3.5/3.8 GGUF (Q4_0, no Hadamard, quantized+fused alpha/beta, tiled V heads);
// otherwise Bonsai-style (PQ2_0 + Hadamard-1024 + grouped V heads with the ssm_out permutation).
bool test_looped_variant(bool stock) {
    std::printf("Test 1g: looped-depth adapter, %s synthetic 12-layer hybrid (core 4..7 x T, coda LoRA)...\n",
                stock ? "stock-style (Q4_0, no Hadamard)" : "Bonsai-style (PQ2_0 + Hadamard)");
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / (stock ? "winfer_loop_test_stock" : "winfer_loop_test");
    std::filesystem::create_directories(tmp_dir);
    const std::wstring gguf_path = (tmp_dir / "synth_loop.gguf").wstring();
    std::filesystem::remove(gguf_path);
    std::filesystem::remove(tmp_dir / "synth_loop.packed");

    constexpr uint32_t V = 64, E = 1024, FF = 2048, H = 8, Hkv = 2, D = 128, NL = 12;
    constexpr uint32_t S_d = 128, Hk_s = 4, Hv_s = 8, Di_s = 1024, ConvC = 2048;
    SynthGgufWriter w;
    w.add_str("general.architecture", "qwen35");
    w.add_u32("qwen35.block_count", NL + 1); // + MTP (NextN) layer
    w.add_u32("qwen35.nextn_predict_layers", 1);
    w.add_u32("qwen35.embedding_length", E);
    w.add_u32("qwen35.feed_forward_length", FF);
    w.add_u32("qwen35.attention.head_count", H);
    w.add_u32("qwen35.attention.head_count_kv", Hkv);
    w.add_u32("qwen35.attention.key_length", D);
    w.add_u32("qwen35.attention.value_length", D);
    w.add_u32("qwen35.rope.dimension_count", 64);
    w.add_u32("qwen35.full_attention_interval", 4);
    w.add_u32("qwen35.context_length", 512);
    w.add_f32("qwen35.rope.freq_base", 10000000.0f);
    w.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen35.ssm.conv_kernel", 4);
    w.add_u32("qwen35.ssm.state_size", S_d);
    w.add_u32("qwen35.ssm.group_count", Hk_s);
    w.add_u32("qwen35.ssm.time_step_rank", Hv_s);
    w.add_u32("qwen35.ssm.inner_size", Di_s);
    w.add_str("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> vocab;
    for (uint32_t i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    vocab[60] = "<|endoftext|>"; vocab[61] = "<|im_start|>"; vocab[62] = "<|im_end|>";
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 62);
    w.add_u32("tokenizer.ggml.bos_token_id", 60);
    std::mt19937 rng(77);
    const GGMLType wt = stock ? GGMLType::Q4_0 : GGMLType::PQ2_0;
    auto gen_w = [&](size_t c, size_t r) { return stock ? gen_q4(c, r, rng) : gen_pq2(c, r, rng); };
    if (!stock) {
        w.add_u32("prism.hadamard.version", 1);
        w.add_u32("prism.hadamard.block_size", 1024);
        w.add_bool("prism.hadamard.gdn_v_grouped", true);
        w.add_str_arr("prism.hadamard.inverse_weight_names", {"token_embd.weight"});
        w.add_i32_arr("prism.hadamard.sign_widths", {1024, 2048});
        std::vector<int32_t> sv(1024 + 2048);
        for (auto& v : sv) v = (rng() & 1u) ? 1 : -1;
        w.add_i32_arr("prism.hadamard.sign_values", sv);
    }
    std::vector<std::string> hnames{"output.weight"};
    w.add_tensor("output.weight", {E, V}, wt, gen_w(E, V));
    w.add_tensor("output_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
    w.add_tensor("token_embd.weight", {E, V}, wt, gen_w(E, V));
    for (uint32_t l = 0; l <= NL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_mtp = (l == NL);
        const bool is_recr = !is_mtp && ((l + 1) % 4) != 0;
        auto mk_w = [&](const std::string& nm, size_t c, size_t r) {
            if (is_mtp) { w.add_tensor(p + nm, {c, r}, GGMLType::Q4_0, gen_q4(c, r, rng)); return; }
            hnames.push_back(p + nm);
            w.add_tensor(p + nm, {c, r}, wt, gen_w(c, r));
        };
        w.add_tensor(p + "attn_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        w.add_tensor(p + "post_attention_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        if (is_recr) {
            mk_w("attn_qkv.weight", E, ConvC);
            mk_w("attn_gate.weight", E, Di_s);
            w.add_tensor(p + "ssm_a", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng, -0.08f, -0.01f));
            w.add_tensor(p + "ssm_dt.bias", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng, -1.0f, 1.5f));
            if (stock) { // llama.cpp GGUFs quantize alpha/beta like the other projections (fused path)
                mk_w("ssm_alpha.weight", E, Hv_s);
                mk_w("ssm_beta.weight", E, Hv_s);
            } else {
                w.add_tensor(p + "ssm_alpha.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng, -0.05f, 0.05f));
                w.add_tensor(p + "ssm_beta.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng, -0.05f, 0.05f));
            }
            w.add_tensor(p + "ssm_conv1d.weight", {4, ConvC}, GGMLType::F32, gen_f32(4 * ConvC, rng, -0.3f, 0.3f));
            w.add_tensor(p + "ssm_norm.weight", {S_d}, GGMLType::F32, gen_f32(S_d, rng, 0.8f, 1.2f));
            mk_w("ssm_out.weight", Di_s, E);
        } else {
            mk_w("attn_q.weight", E, E * 2);
            mk_w("attn_k.weight", E, Hkv * D);
            mk_w("attn_v.weight", E, Hkv * D);
            mk_w("attn_output.weight", E, E);
            w.add_tensor(p + "attn_q_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
            w.add_tensor(p + "attn_k_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
        }
        mk_w("ffn_gate.weight", E, FF);
        mk_w("ffn_up.weight", E, FF);
        mk_w("ffn_down.weight", FF, E);
        if (is_mtp) {
            w.add_tensor(p + "nextn.enorm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
            w.add_tensor(p + "nextn.hnorm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
            w.add_tensor(p + "nextn.eh_proj.weight", {2 * E, E}, GGMLType::Q4_0, gen_q4(2 * E, E, rng));
            w.add_tensor(p + "nextn.shared_head_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        }
    }
    if (!stock) w.add_str_arr("prism.hadamard.weight_names", hnames);
    CHECK(w.write(gguf_path), "Failed writing synthetic looped GGUF");

    // Adapter: rank 4, mixer/entry rank 8, 7 pass slots. zero=true -> every gate and LoRA B is zero.
    constexpr uint32_t R = 4, MR = 8, SL = 7;
    auto write_adapter = [&](const std::filesystem::path& path, bool zero) -> bool {
        SynthSafetensors st;
        std::mt19937 ar(zero ? 5 : 6);
        auto rnd = [&](size_t n, float s) { std::vector<float> v(n); std::uniform_real_distribution<float> d(-s, s); for (auto& x : v) x = d(ar); return v; };
        auto zz = [&](size_t n, float s) { return zero ? std::vector<float>(n, 0.0f) : rnd(n, s); };
        auto ones = [&](size_t n) { std::vector<float> v(n); std::uniform_real_distribution<float> d(0.8f, 1.2f); for (auto& x : v) x = d(ar); return v; };
        auto lora = [&](const std::string& pfx, uint64_t in, uint64_t out, bool gated) {
            st.add(pfx + ".lora_a", {R, in}, rnd(R * in, 0.05f));
            st.add(pfx + ".lora_b", {out, R}, zz(out * R, 0.05f));
            if (gated) { st.add(pfx + ".pass_delta", {SL, R}, zz(SL * R, 0.3f)); st.add(pfx + ".rem_delta", {SL, R}, zz(SL * R, 0.3f)); }
        };
        auto layer = [&](const std::string& pfx, uint32_t il, bool gated) {
            if (((il + 1) % 4) != 0) {
                lora(pfx + ".linear_attn.in_proj_qkv", E, ConvC, gated);
                lora(pfx + ".linear_attn.in_proj_a", E, Hv_s, gated);
                lora(pfx + ".linear_attn.in_proj_b", E, Hv_s, gated);
                lora(pfx + ".linear_attn.out_proj", Di_s, E, gated);
            } else {
                lora(pfx + ".self_attn.q_proj", E, 2 * E, gated);
                lora(pfx + ".self_attn.k_proj", E, Hkv * D, gated);
                lora(pfx + ".self_attn.v_proj", E, Hkv * D, gated);
                lora(pfx + ".self_attn.o_proj", E, E, gated);
            }
            lora(pfx + ".mlp.up_proj", E, FF, gated);
            lora(pfx + ".mlp.down_proj", FF, E, gated);
        };
        for (uint32_t i = 0; i < 4; ++i) {
            layer("core_steps." + std::to_string(i) + ".layer", 4 + i, true);
            const std::string mp = "core_steps." + std::to_string(i) + ".mixer";
            st.add(mp + ".norm.weight", {E}, ones(E));
            st.add(mp + ".mix_a", {MR, E}, rnd(MR * E, 0.05f));
            st.add(mp + ".mix_b", {E, MR}, rnd(E * MR, 0.05f));
            for (const char* g : {".gamma", ".delta_kappa"}) st.add(mp + g, {E}, zz(E, 0.2f));
            for (const char* g : {".gamma_pass", ".gamma_rem", ".dkappa_pass", ".dkappa_rem"}) st.add(mp + g, {SL, E}, zz(SL * E, 0.1f));
        }
        for (uint32_t i = 0; i < 2; ++i) layer("coda." + std::to_string(i), 8 + i, false);
        st.add("workspace_entry.norm_s.weight", {E}, ones(E));
        st.add("workspace_entry.norm_a.weight", {E}, ones(E));
        st.add("workspace_entry.entry_a", {MR, 2 * E}, rnd(MR * 2 * E, 0.05f));
        st.add("workspace_entry.entry_b", {E, MR}, rnd(E * MR, 0.05f));
        for (const char* g : {"workspace_entry.g_state_base", "workspace_entry.g_mix_base"}) st.add(g, {E}, zz(E, 0.4f));
        for (const char* g : {"workspace_entry.g_state_pass", "workspace_entry.g_state_rem", "workspace_entry.g_mix_pass", "workspace_entry.g_mix_rem"}) {
            st.add(g, {SL, E}, zz(SL * E, 0.2f));
        }
        if (!st.write(path)) return false;
        std::ofstream jf(std::filesystem::path(path).replace_extension(".json"), std::ios::trunc);
        jf << "{\"version\":2,\"loop_config\":{\"core_start\":4,\"core_end\":8,\"num_passes\":2,\"mode\":\"gated_workspace\","
              "\"mixer_rank\":8,\"entry_rank\":8,\"lora_rank\":4,\"lora_alpha\":8.0,\"lora_targets\":\"routing_and_out\","
              "\"coda_lora_rank\":4,\"coda_lora_layers\":2,\"per_pass_conditioning\":true,\"max_passes\":8}}";
        return static_cast<bool>(jf);
    };
    const auto zero_path = tmp_dir / "loop_zero.safetensors";
    const auto rand_path = tmp_dir / "loop_rand.safetensors";
    CHECK(write_adapter(zero_path, true), "write zero adapter");
    CHECK(write_adapter(rand_path, false), "write random adapter");

    const std::vector<int32_t> prompt{1, 5, 9, 13, 17, 21, 3};
    struct Run { std::vector<int32_t> toks; std::vector<float> first_logits; };
    auto run = [&](const std::filesystem::path* adapter, uint32_t T, bool one_by_one) -> Run {
        Qwen35RunConfig cfg;
        cfg.max_context = 128;
        cfg.use_mtp = false;
        cfg.gpu_mode = vk::GpuMode::Off;
        cfg.prefill_chunk = 3; // multi-chunk prefill: per-pass state must carry across chunks
        if (adapter) { cfg.loop_adapter = adapter->wstring(); cfg.loop_passes = T; }
        Qwen35Model m;
        auto lr = m.load(gguf_path, cfg);
        Run out;
        if (!lr) { std::fprintf(stderr, "load: %s\n", lr.error().message.c_str()); return out; }
        m.reset_state();
        if (one_by_one) {
            for (size_t i = 0; i < prompt.size(); ++i) {
                if (!m.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), i + 1 == prompt.size())) return out;
            }
        } else if (!m.eval_tokens(prompt.data(), prompt.size(), 0, true)) {
            return out;
        }
        out.first_logits.assign(m.logits(), m.logits() + V);
        int32_t cur = static_cast<int32_t>(m.sample_greedy());
        out.toks.push_back(cur);
        for (int s = 0; s < 10; ++s) {
            if (!m.eval_tokens(&cur, 1, static_cast<uint32_t>(prompt.size() + s), true)) return out;
            cur = static_cast<int32_t>(m.sample_greedy());
            out.toks.push_back(cur);
        }
        return out;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        float d = 0.0f;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = (std::max)(d, std::fabs(a[i] - b[i]));
        return d;
    };

    const Run base = run(nullptr, 1, false);
    CHECK(base.toks.size() == 11, "stock run failed");
    for (uint32_t T : {2u, 3u}) {
        const Run z = run(&zero_path, T, false);
        CHECK(z.toks.size() == 11, "zero-adapter run failed");
        const float d = max_diff(z.first_logits, base.first_logits);
        if (z.toks != base.toks || !(d < 1e-3f)) {
            std::fprintf(stderr, "zero adapter T=%u: token match=%d, max logit diff=%.3g\n", T, z.toks == base.toks ? 1 : 0, d);
        }
        CHECK(z.toks == base.toks && d < 1e-3f, "zero adapter must reproduce the stock model at any T");
    }
    for (uint32_t T : {2u, 3u}) {
        const Run batched = run(&rand_path, T, false);
        const Run single = run(&rand_path, T, true);
        CHECK(batched.toks.size() == 11 && single.toks.size() == 11, "random-adapter run failed");
        CHECK(batched.toks == single.toks, "looped: chunked prefill + decode != 1-by-1 (per-pass state slots)");
        CHECK(max_diff(batched.first_logits, single.first_logits) < 1e-3f, "looped: prefill vs 1-by-1 logits diverge");
        CHECK(max_diff(batched.first_logits, base.first_logits) > 1e-3f, "random adapter had no effect");

        // Speculative decoding (MTP + suffix drafts, batched verify with deferred DeltaNet commit/replay) must be
        // lossless under the loop: identical tokens to non-speculative and to strict 1-by-1 decoding.
        Qwen35RunConfig cfg;
        cfg.max_context = 128;
        cfg.use_mtp = true;
        cfg.prefill_chunk = 3;
        cfg.loop_adapter = rand_path.wstring();
        cfg.loop_passes = T;
        Qwen35Model m;
        CHECK(static_cast<bool>(m.load(gguf_path, cfg)), "load looped model with MTP");
        std::vector<int32_t> off, on;
        CHECK(static_cast<bool>(m.generate_greedy(prompt, 11, false, [&](int32_t t) { off.push_back(t); })), "generate spec=off");
        CHECK(static_cast<bool>(m.generate_greedy(prompt, 11, true, [&](int32_t t) { on.push_back(t); })), "generate spec=on");
        if (off != on || off != single.toks) {
            std::fprintf(stderr, "looped T=%u: spec off/on/1-by-1 sizes %zu/%zu/%zu\n", T, off.size(), on.size(), single.toks.size());
        }
        CHECK(off == on, "looped: speculative decoding is not lossless");
        CHECK(off == single.toks, "looped: generate() != strict 1-by-1 decoding");

        // Replacement MTP head (HF layout, F32; zero-centered norms in the stock variant to exercise +1 folding),
        // seeded pre-norm and post-norm: drafting changes, output must not.
        const auto head_path = tmp_dir / "mtp_head.safetensors";
        {
            SynthSafetensors hs;
            std::mt19937 hr(9);
            auto rnd = [&](size_t n, float sc) { std::vector<float> v(n); std::uniform_real_distribution<float> d(-sc, sc); for (auto& x : v) x = d(hr); return v; };
            auto nrm = [&](size_t n) { std::vector<float> v(n); std::uniform_real_distribution<float> d(stock ? -0.2f : 0.8f, stock ? 0.2f : 1.2f); for (auto& x : v) x = d(hr); return v; };
            hs.add("mtp.fc.weight", {E, 2 * E}, rnd(size_t(E) * 2 * E, 0.03f));
            hs.add("mtp.pre_fc_norm_embedding.weight", {E}, nrm(E));
            hs.add("mtp.pre_fc_norm_hidden.weight", {E}, nrm(E));
            hs.add("mtp.norm.weight", {E}, nrm(E));
            hs.add("mtp.layers.0.input_layernorm.weight", {E}, nrm(E));
            hs.add("mtp.layers.0.post_attention_layernorm.weight", {E}, nrm(E));
            hs.add("mtp.layers.0.self_attn.q_norm.weight", {D}, nrm(D));
            hs.add("mtp.layers.0.self_attn.k_norm.weight", {D}, nrm(D));
            hs.add("mtp.layers.0.self_attn.q_proj.weight", {2 * H * D, E}, rnd(size_t(2 * H * D) * E, 0.03f));
            hs.add("mtp.layers.0.self_attn.k_proj.weight", {Hkv * D, E}, rnd(size_t(Hkv * D) * E, 0.03f));
            hs.add("mtp.layers.0.self_attn.v_proj.weight", {Hkv * D, E}, rnd(size_t(Hkv * D) * E, 0.03f));
            hs.add("mtp.layers.0.self_attn.o_proj.weight", {E, H * D}, rnd(size_t(E) * H * D, 0.03f));
            hs.add("mtp.layers.0.mlp.gate_proj.weight", {FF, E}, rnd(size_t(FF) * E, 0.03f));
            hs.add("mtp.layers.0.mlp.up_proj.weight", {FF, E}, rnd(size_t(FF) * E, 0.03f));
            hs.add("mtp.layers.0.mlp.down_proj.weight", {E, FF}, rnd(size_t(E) * FF, 0.03f));
            CHECK(hs.write(head_path), "write synthetic MTP head");
        }
        for (bool prenorm : {true, false}) {
            Qwen35RunConfig hc = cfg;
            hc.mtp_head = head_path.wstring();
            hc.mtp_head_prenorm = prenorm;
            Qwen35Model hm;
            auto hl = hm.load(gguf_path, hc);
            CHECK(static_cast<bool>(hl), hl ? "" : hl.error().message.c_str());
            std::vector<int32_t> h_on;
            auto hg = hm.generate_greedy(prompt, 11, true, [&](int32_t t) { h_on.push_back(t); });
            CHECK(static_cast<bool>(hg), "generate with replacement MTP head failed");
            CHECK(hg->spec_mtp_drafted > 0, "replacement MTP head produced no drafts");
            CHECK(h_on == off, "replacement MTP head: speculative output != non-speculative");
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("  PASS (zero adapter == stock at T=2,3; random adapter: chunked prefill == 1-by-1 == MTP/suffix speculative at T=2,3, incl. replacement MTP head pre/post-norm)\n");
    return true;
}

bool test_synthetic_looped_adapter() {
    return test_looped_variant(false) && test_looped_variant(true);
}

// Golden greedy outputs captured from the PrismML llama.cpp fork CPU build (tools/prism_cpu, b12232 f70247610):
//   llama-completion.exe -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf -p <prompt> -n <N> --temp 0 -t 4 -dev none -no-cnv
// (text after "</think>\n\n", ANSI colour codes stripped). ramyainfer must reproduce them exactly, spec OFF and ON.
struct BonsaiGolden { const char* question; size_t n; const char* text; };
const BonsaiGolden kBonsaiGolden[] = {
    {"Explain in three sentences why the sky is blue.", 64, R"GOLD(Sunlight contains all colors of the visible spectrum, but when it enters Earth's atmosphere, it interacts with gas molecules. These molecules scatter shorter wavelengths of light, such as blue and violet, much more effectively than longer wavelengths like red and orange. Although violet light is scattered even more, our eyes are more sensitive to blue)GOLD"},
    {"Write a C function that reverses a singly linked list in place.", 96, R"GOLD(```c
#include <stdio.h>

typedef struct Node {
    int data;
    struct Node* next;
} Node;

Node* reverseLinkedList(Node* head) {
    Node* prev = NULL;
    Node* current = head;
    Node* next = NULL;

    while (current != NULL) {
        next = current->next;
        current->next = prev;
        prev = current;
       )GOLD"},
};

bool test_bonsai_golden_parity(Qwen35Model& model) {
    for (const auto& g : kBonsaiGolden) {
        const std::string prompt = std::string("<|im_start|>user\n") + g.question +
                                   "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto ids = model.tokenizer().encode(prompt, true);
        for (bool spec : {false, true}) {
            std::string out;
            auto gr = model.generate_greedy(ids, g.n, spec, [&](int32_t t) { out += model.tokenizer().decode_token(t); });
            CHECK(static_cast<bool>(gr), "golden generate failed");
            if (out != g.text) {
                std::fprintf(stderr, "Golden mismatch (spec=%d) for '%s':\n--- got ---\n%s\n--- want ---\n%s\n",
                             spec ? 1 : 0, g.question, out.c_str(), g.text);
                return false;
            }
        }
    }
    std::printf("  PASS: %zu prompts byte-identical to PrismML llama.cpp CPU greedy output (spec OFF and ON)\n",
                std::size(kBonsaiGolden));
    return true;
}


// Stock (non-ternary) Qwen3.5: tied embeddings, Q8_0 ssm_alpha/beta, no Hadamard, no MTP.
// Golden = upstream llama.cpp b12669 (30ec35ae2) CPU:
//   llama-completion -m Qwen3.5-0.8B-Q8_0.gguf -p <prompt> -n 64 --temp 0 -t 4 -dev none -no-cnv
const wchar_t* const kQwen35SmallPath =
    model_file(L"Qwen3.5-0.8B-Q8_0.packed");
constexpr const char* kQwen35SmallGolden = R"GOLD(The sky appears blue because sunlight is scattered by the Earth's atmosphere, with shorter wavelengths of blue light being scattered more effectively than longer ones. This scattering effect is most pronounced at the upper levels of the atmosphere, where the path length for light is greatest, giving us the classic blue hue we see.

Furthermore, the)GOLD";

bool test_qwen35_small_golden() {
    if (!std::filesystem::exists(kQwen35SmallPath)) {
        std::printf("Test 1b [SKIP]: Qwen3.5-0.8B-Q8_0.packed not found\n");
        return true;
    }
    std::printf("Test 1b: Qwen3.5-0.8B-Q8_0 greedy parity vs upstream llama.cpp...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 256;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model model;
    auto lr = model.load(kQwen35SmallPath, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
    const std::string prompt = "<|im_start|>user\nExplain in three sentences why the sky is blue.<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    auto ids = model.tokenizer().encode(prompt, true);
#ifndef _WIN32
    // This 0.8B model sits on near-ties that flip with the compiler/libm: llama.cpp b12669 itself prints different
    // text on Linux (GCC + glibc) than on Windows (MSVC), so a byte-exact golden is platform specific. On Linux the
    // check is teacher-forced against llama.cpp's own Linux output: at every step llama's token must be our argmax
    // or within a near-tie margin of it (a real numerics bug moves logits by far more than that).
    {
        const char* kLinuxGolden =
            "The sky appears blue because sunlight hits the Earth's atmosphere, where the shorter wavelengths of blue "
            "light scatter more than the longer wavelengths of red light. This scattering effect is most intense at the "
            "top of the atmosphere, where the path length for blue light is shortest, giving us the familiar blue hue."
            "\n\nAs the sun sets";
        const auto forced = model.tokenizer().encode(kLinuxGolden, false);
        const size_t V = model.config().vocab_size;
        model.reset_state();
        CHECK(static_cast<bool>(model.eval_tokens(ids.data(), ids.size(), 0, true)), "Qwen3.5-0.8B prompt eval failed");
        float worst_gap = 0.0f;
        size_t n_not_top = 0;
        for (size_t i = 0; i < forced.size(); ++i) {
            const float* lg = model.logits();
            float mx = lg[0];
            for (size_t v = 1; v < V; ++v) mx = (std::max)(mx, lg[v]);
            const float gap = mx - lg[forced[i]];
            if (gap > 0.0f) ++n_not_top;
            worst_gap = (std::max)(worst_gap, gap);
            int32_t t = forced[i];
            CHECK(static_cast<bool>(model.eval_tokens(&t, 1, static_cast<uint32_t>(ids.size() + i), true)), "forced eval failed");
        }
        std::printf("  Linux: teacher-forced %zu llama.cpp tokens: %zu not our argmax, worst logit gap %.4f\n",
                    forced.size(), n_not_top, worst_gap);
        CHECK(worst_gap < 0.25f, "Qwen3.5-0.8B: a llama.cpp (Linux) token is far below our argmax: numerics diverge");
        std::printf("  PASS (every llama.cpp Linux token is our argmax or a near-tie)\n");
        return true;
    }
#endif
    for (bool spec : {false, true}) {
        std::string out;
        auto gr = model.generate_greedy(ids, 64, spec, [&](int32_t t) { out += model.tokenizer().decode_token(t); });
        CHECK(static_cast<bool>(gr), "Qwen3.5-0.8B generate failed");
        if (out != kQwen35SmallGolden) {
            std::fprintf(stderr, "Qwen3.5-0.8B mismatch (spec=%d):\n--- got ---\n%s\n--- want ---\n%s\n",
                         spec ? 1 : 0, out.c_str(), kQwen35SmallGolden);
            return false;
        }
    }
    std::printf("  PASS (CPU: 64 tokens byte-identical to llama.cpp CPU, spec OFF and ON)\n");

    // Also verify GPU CUDA path matches upstream llama.cpp GPU (-ngl 99) byte-identically when CUDA is available.
    model.shutdown();
    cfg.gpu_mode = vk::GpuMode::Auto;
    Qwen35Model gpu_model;
    auto glr = gpu_model.load(kQwen35SmallPath, cfg);
    CHECK(static_cast<bool>(glr), glr ? "" : glr.error().message.c_str());
    if (gpu_model.cuda_dispatch_count() == 0 && !gpu_model.load_stats().gpu_info.empty() &&
        gpu_model.load_stats().gpu_info.find("cuda q35 decode") != std::string::npos) {
        constexpr const char* kQwen35SmallGpuGolden =
            "The sky appears blue because sunlight hits the Earth's atmosphere, where the shorter wavelengths of blue light scatter more efficiently than longer wavelengths like red and orange. This scattering effect is most pronounced at the upper levels of the atmosphere, where the path length for light is greatest, giving us the classic blue hue we see.<|im_end|>";
        for (bool spec : {false, true}) {
            std::string out;
            auto gr = gpu_model.generate_greedy(ids, 64, spec, [&](int32_t t) { out += gpu_model.tokenizer().decode_token(t); });
            CHECK(static_cast<bool>(gr), "Qwen3.5-0.8B GPU generate failed");
            if (out != kQwen35SmallGpuGolden) {
                std::fprintf(stderr, "Qwen3.5-0.8B GPU mismatch (spec=%d):\n--- got ---\n%s\n--- want ---\n%s\n",
                             spec ? 1 : 0, out.c_str(), kQwen35SmallGpuGolden);
                return false;
            }
        }
        std::printf("  PASS (GPU: byte-identical to llama.cpp -ngl 99, spec OFF and ON)\n");
    }
    return true;
}


// PTQ1_0 (base-3, 1.75 bpw) holds the same ternary weights as PQ2_0, losslessly repacked to bit-plane
// panels at pack time; its greedy output must match the same PrismML goldens.
const wchar_t* const kBonsaiPtq1Path =
    model_file(L"Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.packed");

bool test_real_bonsai_ptq1() {
    if (!std::filesystem::exists(kBonsaiPtq1Path)) {
        std::printf("Test 3 [SKIP]: Bonsai 27B PTQ1_0 .packed not found\n");
        return true;
    }
    std::printf("Test 3: Real Ternary-Bonsai-2.5-27B-PTQ1_0-mtp golden parity...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 512;
    cfg.use_mtp = true;
    Qwen35Model model;
    auto lr = model.load(kBonsaiPtq1Path, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
    return test_bonsai_golden_parity(model);
}


// Dense qwen3 through the general Qwen35Model must reproduce the Q8_0-specialised Qwen3Model exactly
// (Qwen3Model itself is gated against llama.cpp in test_slice2).
// Optional real mixed-Q4_K_M regression (set RI_QWEN3_F16_MODEL to its sidecar).
bool test_dense_qwen3_f16_values() {
    const char* path = std::getenv("RI_QWEN3_F16_MODEL");
    if (!path || !*path) {
        std::printf("Test F16 model [SKIP]: RI_QWEN3_F16_MODEL not set\n");
        return true;
    }
    std::printf("Test F16 model: Qwen3-8B mixed F16 value projections, bounded streaming smoke...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 256;
    cfg.threads = 6;
    cfg.mem_mode = Qwen35MemMode::StreamIoRing;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model model;
    auto loaded = model.load(std::filesystem::path(path).wstring(), cfg);
    CHECK(static_cast<bool>(loaded), loaded ? "" : loaded.error().message.c_str());
    const std::string prompt = "<|im_start|>user\nWhat is 2+2? Answer in one short sentence. /no_think<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const auto ids = model.tokenizer().encode(prompt, true);
    std::string text;
    auto generated = model.generate_greedy(ids, 16, false, [&](int32_t token) {
        text += model.tokenizer().decode_token(token);
    });
    CHECK(static_cast<bool>(generated), "Mixed-F16 generation failed");
    CHECK(text.find("2 + 2 equals 4.") != std::string::npos, "Mixed-F16 answer differs from llama.cpp reference smoke");
    std::printf("  PASS (same short arithmetic answer as llama.cpp; not a general quality evaluation)\n");
    model.shutdown();
    return true;
}

bool test_dense_qwen3_generic() {
    const wchar_t* path = model_file(L"Qwen3-0.6B-Q8_0.gguf");
    if (!std::filesystem::exists(path)) {
        std::printf("Test 1c [SKIP]: Qwen3-0.6B-Q8_0.gguf not found\n");
        return true;
    }
    std::printf("Test 1c: dense Qwen3-0.6B on Qwen35Model == Qwen3Model...\n");
    const std::string prompt = "<|im_start|>user\nExplain in three sentences why the sky is blue.<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<int32_t> ded;
    {
        Qwen3RunConfig c3;
        c3.max_context = 256;
        Qwen3Model m3;
        auto lr = m3.load(path, c3);
        CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
        auto ids = m3.tokenizer().encode(prompt, true);
        auto gr = m3.generate_greedy(ids, 48, false, [&](int32_t t) { ded.push_back(t); });
        CHECK(static_cast<bool>(gr), "Qwen3Model generate failed");
    }
    Qwen35RunConfig cfg;
    cfg.max_context = 256;
    Qwen35Model m;
    auto lr = m.load(path, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
    auto ids = m.tokenizer().encode(prompt, true);
    for (bool spec : {false, true}) {
        std::vector<int32_t> gen;
        auto gr = m.generate_greedy(ids, 48, spec, [&](int32_t t) { gen.push_back(t); });
        CHECK(static_cast<bool>(gr), "Qwen35Model (dense) generate failed");
        CHECK(gen == ded, "dense qwen3 on Qwen35Model differs from Qwen3Model");
    }
    std::printf("  PASS (%zu tokens identical, spec OFF and ON)\n", ded.size());
    return true;
}


std::vector<uint8_t> gen_q8(size_t cols, size_t rows, std::mt19937& rng) {
    std::uniform_int_distribution<int> q_dist(-127, 127);
    std::uniform_int_distribution<int> s_dist(0x1C00, 0x2400);
    const size_t n_kb = cols / 32;
    std::vector<uint8_t> buf(rows * n_kb * 34);
    for (size_t i = 0; i < rows * n_kb; ++i) {
        auto* b = reinterpret_cast<BlockQ8_0*>(buf.data() + i * 34);
        b->d = static_cast<uint16_t>(s_dist(rng));
        for (auto& q : b->qs) q = static_cast<int8_t>(q_dist(rng));
    }
    return buf;
}

std::vector<uint8_t> gen_q4k(size_t cols, size_t rows, std::mt19937& rng) {
    std::vector<uint8_t> buf(rows * (cols / 256) * 144);
    for (auto& b : buf) b = static_cast<uint8_t>(rng());
    for (size_t i = 0; i < buf.size() / 144; ++i) { // d, dmin = small positive fp16
        buf[i * 144 + 0] = static_cast<uint8_t>(rng()); buf[i * 144 + 1] = 0x1C;
        buf[i * 144 + 2] = static_cast<uint8_t>(rng()); buf[i * 144 + 3] = 0x18;
    }
    return buf;
}

// Synthetic qwen3moe: 3-D expert tensors (Q8_0, or Q4_K for the batched K-quant expert path) packed per
// expert, F32 router, top-2 of 8 experts. Batched prefill / speculative verify must reproduce strict
// token-by-token decoding exactly.
bool test_synthetic_moe(GGMLType expert_type) {
    std::printf("Test 1d: Synthetic qwen3moe, %s experts (3-D packing, router top-k, grouped batches)...\n",
                ggml_type_name(expert_type));
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "winfer_slice3_moe";
    std::filesystem::create_directories(tmp_dir);
    const std::wstring gguf_path = (tmp_dir / "synth_moe.gguf").wstring();
    std::filesystem::remove(gguf_path);
    std::filesystem::remove((tmp_dir / "synth_moe.packed").wstring());

    constexpr uint32_t V = 64, E = 256, H = 4, Hkv = 2, D = 64, NE = 8, KU = 2, FF = 256;
    SynthGgufWriter w;
    w.add_str("general.architecture", "qwen3moe");
    w.add_u32("qwen3moe.block_count", 2);
    w.add_u32("qwen3moe.embedding_length", E);
    w.add_u32("qwen3moe.feed_forward_length", 512);
    w.add_u32("qwen3moe.attention.head_count", H);
    w.add_u32("qwen3moe.attention.head_count_kv", Hkv);
    w.add_u32("qwen3moe.attention.key_length", D);
    w.add_u32("qwen3moe.attention.value_length", D);
    w.add_u32("qwen3moe.context_length", 512);
    w.add_f32("qwen3moe.rope.freq_base", 1000000.0f);
    w.add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w.add_u32("qwen3moe.expert_count", NE);
    w.add_u32("qwen3moe.expert_used_count", KU);
    w.add_u32("qwen3moe.expert_feed_forward_length", FF);
    w.add_str("tokenizer.ggml.model", "gpt2");
    std::vector<std::string> vocab;
    for (uint32_t i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    vocab[60] = "<|endoftext|>"; vocab[61] = "<|im_start|>"; vocab[62] = "<|im_end|>";
    w.add_str_arr("tokenizer.ggml.tokens", vocab);
    w.add_u32("tokenizer.ggml.eos_token_id", 62);
    w.add_u32("tokenizer.ggml.bos_token_id", 60);

    std::mt19937 rng(77);
    w.add_tensor("token_embd.weight", {E, V}, GGMLType::Q8_0, gen_q8(E, V, rng));
    w.add_tensor("output.weight", {E, V}, GGMLType::Q8_0, gen_q8(E, V, rng));
    w.add_tensor("output_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        w.add_tensor(p + "attn_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        w.add_tensor(p + "ffn_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng, 0.8f, 1.2f));
        w.add_tensor(p + "attn_q.weight", {E, H * D}, GGMLType::Q8_0, gen_q8(E, H * D, rng));
        w.add_tensor(p + "attn_k.weight", {E, Hkv * D}, GGMLType::Q8_0, gen_q8(E, Hkv * D, rng));
        w.add_tensor(p + "attn_v.weight", {E, Hkv * D}, GGMLType::Q8_0, gen_q8(E, Hkv * D, rng));
        w.add_tensor(p + "attn_output.weight", {H * D, E}, GGMLType::Q8_0, gen_q8(H * D, E, rng));
        w.add_tensor(p + "attn_q_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
        w.add_tensor(p + "attn_k_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng, 0.8f, 1.2f));
        w.add_tensor(p + "ffn_gate_inp.weight", {E, NE}, GGMLType::F32, gen_f32(E * NE, rng, -0.2f, 0.2f));
        auto gx = [&](size_t c, size_t r) { return expert_type == GGMLType::Q4_K ? gen_q4k(c, r, rng) : gen_q8(c, r, rng); };
        w.add_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, expert_type, gx(E, FF * NE));
        w.add_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, expert_type, gx(E, FF * NE));
        w.add_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, expert_type, gx(FF, E * NE));
    }
    CHECK(w.write(gguf_path), "Failed writing synthetic MoE GGUF");

    Qwen35RunConfig cfg;
    cfg.max_context = 128;
    cfg.prefill_chunk = 4; // chunked prefill (7-token prompt)
    Qwen35Model m;
    auto lr = m.load(gguf_path, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
    CHECK(m.config().moe && m.config().n_expert == NE, "MoE config not detected");
    const std::vector<int32_t> prompt{1, 5, 9, 13, 17, 21, 25};

    std::vector<int32_t> seq_ref;
    m.reset_state();
    for (size_t i = 0; i < prompt.size(); ++i) {
        CHECK(static_cast<bool>(m.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), i + 1 == prompt.size())), "eval 1-by-1");
    }
    int32_t cur = static_cast<int32_t>(m.sample_greedy());
    seq_ref.push_back(cur);
    for (int step = 0; step < 15; ++step) {
        CHECK(static_cast<bool>(m.eval_tokens(&cur, 1, static_cast<uint32_t>(prompt.size() + step), true)), "decode");
        cur = static_cast<int32_t>(m.sample_greedy());
        seq_ref.push_back(cur);
    }
    for (bool spec : {false, true}) {
        std::vector<int32_t> toks;
        CHECK(static_cast<bool>(m.generate_greedy(prompt, 16, spec, [&](int32_t t) { toks.push_back(t); })), "generate");
        CHECK(!toks.empty() && toks.size() <= seq_ref.size() && std::equal(toks.begin(), toks.end(), seq_ref.begin()),
              "MoE batched prefill / speculation diverged from 1-by-1 decoding");
    }
    m.shutdown();

    // Force Strata++ MoEExpertCache into heavy eviction (4 slots < 16 total experts) + staging prefill waves
    // and verify 100% bit-exact token parity against the all-pinned baseline.
    {
        Qwen35RunConfig ccfg = cfg;
        ccfg.mem_mode = Qwen35MemMode::HybridMap;
        ccfg.moe_cache_slots = 4;
        ccfg.moe_spec_prefetch = true; // keep covering the (opt-in) look-ahead prefetch path
        ccfg.profile = true;
        Qwen35Model mc;
        auto clr = mc.load(gguf_path, ccfg);
        CHECK(static_cast<bool>(clr), clr ? "" : clr.error().message.c_str());
        CHECK(mc.load_stats().moe_cache_slots == 4, "Forced MoE cache slots mismatch");
        mc.reset_state();
        std::vector<int32_t> toks_cached;
        CHECK(static_cast<bool>(mc.generate_greedy(prompt, 16, false, [&](int32_t t) { toks_cached.push_back(t); })),
              "MoE cached generate failed");
        CHECK(toks_cached == seq_ref, "MoEExpertCache diverged from all-pinned baseline");
        const auto& tm = mc.timing();
        std::printf("    [MoE cache type=%s] slots=%u hits=%llu misses=%llu spec_issued=%llu spec_hits=%llu\n",
                    ggml_type_name(expert_type), mc.load_stats().moe_cache_slots,
                    static_cast<unsigned long long>(tm.moe_hits),
                    static_cast<unsigned long long>(tm.moe_misses),
                    static_cast<unsigned long long>(tm.moe_spec_issued),
                    static_cast<unsigned long long>(tm.moe_spec_hits));
        CHECK(tm.moe_misses > 0, "Expected MoE cache misses under forced eviction");
        mc.shutdown();
    }

    // Elastic cache: shrink the expert cache to its minimum in the middle of 1-by-1 decoding (as the
    // low-memory hook does between tokens); tokens must not change.
    {
        Qwen35RunConfig ccfg = cfg;
        ccfg.mem_mode = Qwen35MemMode::HybridMap;
        ccfg.moe_cache_slots = 16; // every expert resident before the shrink
        Qwen35Model mc;
        auto clr = mc.load(gguf_path, ccfg);
        CHECK(static_cast<bool>(clr), clr ? "" : clr.error().message.c_str());
        mc.reset_state();
        for (size_t i = 0; i < prompt.size(); ++i) {
            CHECK(static_cast<bool>(mc.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), i + 1 == prompt.size())), "shrink eval");
        }
        std::vector<int32_t> toks_shrunk;
        int32_t cur2 = static_cast<int32_t>(mc.sample_greedy());
        toks_shrunk.push_back(cur2);
        const uint64_t before = mc.moe_cache_bytes();
        uint64_t released = 0;
        for (int step = 0; step < 15; ++step) {
            if (step == 4) released = mc.release_moe_cache(~0ull);
            CHECK(static_cast<bool>(mc.eval_tokens(&cur2, 1, static_cast<uint32_t>(prompt.size() + step), true)), "shrink decode");
            cur2 = static_cast<int32_t>(mc.sample_greedy());
            toks_shrunk.push_back(cur2);
        }
        CHECK(released > 0 && mc.moe_cache_bytes() < before, "MoE cache did not shrink");
        CHECK(toks_shrunk == seq_ref, "Shrinking the MoE cache changed the generated tokens");
        std::printf("    [MoE cache shrink type=%s] %.2f -> %.2f MiB mid-decode, tokens unchanged\n",
                    ggml_type_name(expert_type), before / 1048576.0, mc.moe_cache_bytes() / 1048576.0);
        mc.shutdown();
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("  PASS (prefill + spec ON/OFF + MoEExpertCache forced-evict == 1-by-1, %zu tokens)\n", seq_ref.size());
    return true;
}


// Multi-turn prompt-prefix reuse: a second turn that extends the first conversation must reuse the
// cached KV / DeltaNet state and still generate exactly what a fresh (uncached) run generates.
bool test_prefix_reuse() {
    std::printf("Test 1e: multi-turn prompt-prefix reuse (hybrid + dense) == fresh run...\n");
    for (const wchar_t* path : {model_file(L"Qwen3.5-0.8B-Q8_0.packed"),
                                model_file(L"Qwen3-0.6B-Q8_0.gguf")}) {
        if (!std::filesystem::exists(path)) continue;
        Qwen35RunConfig cfg;
        cfg.max_context = 512;
        Qwen35Model m;
        auto lr = m.load(path, cfg);
        CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
        const std::string turn1 = "<|im_start|>user\nName a prime number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        auto ids1 = m.tokenizer().encode(turn1, true);
        std::vector<int32_t> out1;
        CHECK(static_cast<bool>(m.generate_greedy(ids1, 16, false, [&](int32_t t) { out1.push_back(t); })), "turn 1");
        std::vector<int32_t> ids2 = ids1;
        ids2.insert(ids2.end(), out1.begin(), out1.end());
        auto tail = m.tokenizer().encode("<|im_end|>\n<|im_start|>user\nAnd another one?<|im_end|>\n<|im_start|>assistant\n", true);
        ids2.insert(ids2.end(), tail.begin(), tail.end());
        for (bool spec : {false, true}) {
            std::vector<int32_t> cached, fresh;
            // re-establish turn-1 state, then run turn 2 on top of it
            CHECK(static_cast<bool>(m.generate_greedy(ids1, 16, spec)), "turn 1 again");
            auto g2 = m.generate_greedy(ids2, 24, spec, [&](int32_t t) { cached.push_back(t); });
            CHECK(static_cast<bool>(g2), "turn 2 cached");
            CHECK(g2->reused_prompt_tokens > ids1.size() / 2, "turn 2 did not reuse the cached prefix");
            m.reset_state();
            CHECK(static_cast<bool>(m.generate_greedy(ids2, 24, spec, [&](int32_t t) { fresh.push_back(t); })), "turn 2 fresh");
            CHECK(cached == fresh, "prefix-reused generation differs from a fresh run");
            std::printf("  %s spec=%d: reused %zu/%zu prompt tokens, %zu tokens identical\n",
                        m.config().n_layer == m.config().n_layer && m.config().full_attn_interval == 1 ? "dense " : "hybrid",
                        spec ? 1 : 0, g2->reused_prompt_tokens, ids2.size(), cached.size());
        }
    }
    std::printf("  PASS\n");
    return true;
}

// Synthetic qwen35moe (Qwen3.6-35B-A3B layout): Gated DeltaNet + FullAttn + Routed MoE +
// Gated Shared Expert + MTP NextN MoE block. Verifies prefill, MTP spec ON/OFF, and forced eviction.
bool test_synthetic_qwen35moe() {
    std::printf("Test 1f: Synthetic qwen35moe (DeltaNet + FullAttn + MoE + Gated Shared Expert + MTP)...\n");
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "winfer_slice3_qwen35moe";
    std::filesystem::create_directories(tmp_dir);
    const std::wstring gguf_path = (tmp_dir / "synth_q35moe.gguf").wstring();
    std::filesystem::remove(gguf_path);
    std::filesystem::remove((tmp_dir / "synth_q35moe.packed").wstring());

    constexpr uint32_t V = 64, E = 256, H = 4, Hkv = 2, D = 64, NE = 8, KU = 2, FF = 256, Fsh = 256;
    constexpr uint32_t S_d = 64, Hk_s = 4, Hv_s = 4, Di_s = Hv_s * S_d, ConvC = Di_s + 2 * Hk_s * S_d;
    std::vector<std::string> vocab;
    for (uint32_t i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    vocab[60] = "<|endoftext|>"; vocab[61] = "<|im_start|>"; vocab[62] = "<|im_end|>";

    SynthGgufWriter w2;
    w2.add_str("general.architecture", "qwen35moe");
    w2.add_u32("qwen35moe.block_count", 5);
    w2.add_u32("qwen35moe.nextn_predict_layers", 1);
    w2.add_u32("qwen35moe.embedding_length", E);
    w2.add_u32("qwen35moe.feed_forward_length", FF);
    w2.add_u32("qwen35moe.expert_count", NE);
    w2.add_u32("qwen35moe.expert_used_count", KU);
    w2.add_u32("qwen35moe.expert_feed_forward_length", FF);
    w2.add_u32("qwen35moe.expert_shared_feed_forward_length", Fsh);
    w2.add_u32("qwen35moe.attention.head_count", H);
    w2.add_u32("qwen35moe.attention.head_count_kv", Hkv);
    w2.add_u32("qwen35moe.attention.key_length", D);
    w2.add_u32("qwen35moe.attention.value_length", D);
    w2.add_u32("qwen35moe.rope.dimension_count", 32);
    w2.add_u32("qwen35moe.full_attention_interval", 4);
    w2.add_u32("qwen35moe.context_length", 512);
    w2.add_f32("qwen35moe.rope.freq_base", 10000000.0f);
    w2.add_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f);
    w2.add_u32("qwen35moe.ssm.conv_kernel", 4);
    w2.add_u32("qwen35moe.ssm.state_size", S_d);
    w2.add_u32("qwen35moe.ssm.group_count", Hk_s);
    w2.add_u32("qwen35moe.ssm.time_step_rank", Hv_s);
    w2.add_u32("qwen35moe.ssm.inner_size", Di_s);
    w2.add_str("tokenizer.ggml.model", "gpt2");
    w2.add_str_arr("tokenizer.ggml.tokens", vocab);
    w2.add_u32("tokenizer.ggml.eos_token_id", 62);
    w2.add_u32("tokenizer.ggml.bos_token_id", 60);

    std::mt19937 rng2(35001);
    w2.add_tensor("token_embd.weight", {E, V}, GGMLType::Q8_0, gen_q8(E, V, rng2));
    w2.add_tensor("output.weight", {E, V}, GGMLType::Q4_K, gen_q4k(E, V, rng2));
    w2.add_tensor("output_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
    for (uint32_t l = 0; l < 5; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_mtp = (l == 4);
        const bool is_recr = (l < 4 && ((l + 1) % 4) != 0);
        w2.add_tensor(p + "attn_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
        w2.add_tensor(p + "post_attention_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
        if (is_recr) {
            w2.add_tensor(p + "attn_qkv.weight", {E, ConvC}, GGMLType::Q4_K, gen_q4k(E, ConvC, rng2));
            w2.add_tensor(p + "attn_gate.weight", {E, Di_s}, GGMLType::Q4_K, gen_q4k(E, Di_s, rng2));
            w2.add_tensor(p + "ssm_a", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng2, -0.08f, -0.01f));
            w2.add_tensor(p + "ssm_dt.bias", {Hv_s}, GGMLType::F32, gen_f32(Hv_s, rng2, -1.0f, 1.5f));
            w2.add_tensor(p + "ssm_alpha.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng2, -0.05f, 0.05f));
            w2.add_tensor(p + "ssm_beta.weight", {E, Hv_s}, GGMLType::F32, gen_f32(E * Hv_s, rng2, -0.05f, 0.05f));
            w2.add_tensor(p + "ssm_conv1d.weight", {4, ConvC}, GGMLType::F32, gen_f32(4 * ConvC, rng2, -0.3f, 0.3f));
            w2.add_tensor(p + "ssm_norm.weight", {S_d}, GGMLType::F32, gen_f32(S_d, rng2, 0.8f, 1.2f));
            w2.add_tensor(p + "ssm_out.weight", {Di_s, E}, GGMLType::Q4_K, gen_q4k(Di_s, E, rng2));
        } else {
            w2.add_tensor(p + "attn_q.weight", {E, E * 2}, GGMLType::Q4_K, gen_q4k(E, E * 2, rng2));
            w2.add_tensor(p + "attn_k.weight", {E, Hkv * D}, GGMLType::Q4_K, gen_q4k(E, Hkv * D, rng2));
            w2.add_tensor(p + "attn_v.weight", {E, Hkv * D}, GGMLType::Q4_K, gen_q4k(E, Hkv * D, rng2));
            w2.add_tensor(p + "attn_output.weight", {E, E}, GGMLType::Q4_K, gen_q4k(E, E, rng2));
            w2.add_tensor(p + "attn_q_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng2, 0.8f, 1.2f));
            w2.add_tensor(p + "attn_k_norm.weight", {D}, GGMLType::F32, gen_f32(D, rng2, 0.8f, 1.2f));
        }
        w2.add_tensor(p + "ffn_gate_inp.weight", {E, NE}, GGMLType::F32, gen_f32(E * NE, rng2, -0.2f, 0.2f));
        w2.add_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, GGMLType::Q4_K, gen_q4k(E, FF * NE, rng2));
        w2.add_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, GGMLType::Q4_K, gen_q4k(E, FF * NE, rng2));
        w2.add_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, GGMLType::Q4_K, gen_q4k(FF, E * NE, rng2));
        w2.add_tensor(p + "ffn_gate_inp_shexp.weight", {E}, GGMLType::F32, gen_f32(E, rng2, -0.2f, 0.2f));
        w2.add_tensor(p + "ffn_gate_shexp.weight", {E, Fsh}, GGMLType::Q4_K, gen_q4k(E, Fsh, rng2));
        w2.add_tensor(p + "ffn_up_shexp.weight", {E, Fsh}, GGMLType::Q4_K, gen_q4k(E, Fsh, rng2));
        w2.add_tensor(p + "ffn_down_shexp.weight", {Fsh, E}, GGMLType::Q4_K, gen_q4k(Fsh, E, rng2));
        if (is_mtp) {
            w2.add_tensor(p + "nextn.enorm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
            w2.add_tensor(p + "nextn.hnorm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
            w2.add_tensor(p + "nextn.eh_proj.weight", {2 * E, E}, GGMLType::Q4_K, gen_q4k(2 * E, E, rng2));
            w2.add_tensor(p + "nextn.shared_head_norm.weight", {E}, GGMLType::F32, gen_f32(E, rng2, 0.8f, 1.2f));
        }
    }
    CHECK(w2.write(gguf_path), "Failed writing synthetic qwen35moe GGUF");

    Qwen35RunConfig cfg;
    cfg.max_context = 128;
    cfg.prefill_chunk = 4;
    cfg.use_mtp = true;
    Qwen35Model m;
    auto lr = m.load(gguf_path, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());
    CHECK(m.config().arch == "qwen35moe" && m.config().moe && m.config().n_ff_shexp == Fsh, "qwen35moe metadata mismatch");

    const std::vector<int32_t> prompt{1, 5, 9, 13, 17, 21, 25};
    std::vector<int32_t> seq_ref;
    m.reset_state();
    for (size_t i = 0; i < prompt.size(); ++i) {
        CHECK(static_cast<bool>(m.eval_tokens(&prompt[i], 1, static_cast<uint32_t>(i), i + 1 == prompt.size())), "1-by-1 eval");
    }
    int32_t cur = static_cast<int32_t>(m.sample_greedy());
    seq_ref.push_back(cur);
    for (int step = 0; step < 15; ++step) {
        CHECK(static_cast<bool>(m.eval_tokens(&cur, 1, static_cast<uint32_t>(prompt.size() + step), true)), "decode");
        cur = static_cast<int32_t>(m.sample_greedy());
        seq_ref.push_back(cur);
    }
    for (bool spec : {false, true}) {
        std::vector<int32_t> toks;
        CHECK(static_cast<bool>(m.generate_greedy(prompt, 16, spec, [&](int32_t t) { toks.push_back(t); })), "generate");
        CHECK(!toks.empty() && toks.size() <= seq_ref.size() && std::equal(toks.begin(), toks.end(), seq_ref.begin()),
              "qwen35moe prefill / MTP spec diverged from 1-by-1 decoding");
    }
    m.shutdown();

    {
        Qwen35RunConfig ccfg = cfg;
        ccfg.mem_mode = Qwen35MemMode::HybridMap;
        ccfg.moe_cache_slots = 4;
        ccfg.moe_spec_prefetch = true; // keep covering the (opt-in) look-ahead prefetch path
        ccfg.profile = true;
        Qwen35Model mc;
        CHECK(static_cast<bool>(mc.load(gguf_path, ccfg)), "qwen35moe cached load");
        for (bool spec : {false, true}) {
            std::vector<int32_t> toks_cached;
            CHECK(static_cast<bool>(mc.generate_greedy(prompt, 16, spec, [&](int32_t t) { toks_cached.push_back(t); })),
                  "qwen35moe cached generate");
            CHECK(toks_cached == seq_ref, "qwen35moe MoEExpertCache + shared expert diverged from baseline");
        }
        mc.shutdown();
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("  PASS (qwen35moe DeltaNet+FullAttn+MoE+SharedExpert+MTP+Cache == 1-by-1, %zu tokens)\n", seq_ref.size());
    return true;
}

bool test_real_bonsai_27b() {
    const wchar_t* target = std::filesystem::exists(kBonsaiPackedPath) ? kBonsaiPackedPath : kBonsai27BPath;
    if (!std::filesystem::exists(target)) {
        std::printf("Test 2 [SKIP]: Bonsai 27B GGUF not found\n");
        return true;
    }
    std::printf("Test 2: Real Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf end-to-end verification...\n");

    Qwen35RunConfig cfg;
    cfg.max_context = 512;
    cfg.mem_mode = Qwen35MemMode::Auto;
    cfg.use_mtp = true;
    cfg.mtp_draft_steps = 3;

    Qwen35Model model;
    auto lr = model.load(target, cfg);
    CHECK(static_cast<bool>(lr), lr ? "" : lr.error().message.c_str());

    const auto& ls = model.load_stats();
    std::printf("  Loaded Bonsai 27B: mode=%s pin=%u/%u hot=%.1f MiB map=%.1f MiB stream=%.1f MiB load=%.1f ms\n",
                ls.active_mem_mode.c_str(), ls.pinned_layers, model.config().n_layer,
                ls.hot_bytes / (1024.0 * 1024.0), ls.mapped_bytes / (1024.0 * 1024.0),
                ls.streamed_bytes / (1024.0 * 1024.0), ls.load_ms);

    const std::string prompt =
        "<|im_start|>user\nWhat is 2 + 2? Answer in one short sentence.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    auto ids = model.tokenizer().encode(prompt, true);
    CHECK(!ids.empty(), "Empty Bonsai prompt ids");
    std::printf("  Prompt tokens=%zu\n  Baseline (spec=OFF): ", ids.size());

    std::vector<int32_t> base_toks, spec_toks;
    std::string base_text;
    auto gr_off = model.generate_greedy(ids, 24, false, [&](int32_t t) {
        base_toks.push_back(t);
        std::string p = model.tokenizer().decode_token(t);
        base_text += p;
        std::fwrite(p.data(), 1, p.size(), stdout);
        std::fflush(stdout);
    });
    CHECK(static_cast<bool>(gr_off), "Bonsai baseline generate failed");
    std::printf("\n  [Base] pp=%.2f t/s | tg=%.2f t/s\n  Speculative (MTP):   ",
                gr_off->prefill_tps, gr_off->decode_tps);

    auto gr_on = model.generate_greedy(ids, 24, true, [&](int32_t t) {
        spec_toks.push_back(t);
        std::string p = model.tokenizer().decode_token(t);
        std::fwrite(p.data(), 1, p.size(), stdout);
        std::fflush(stdout);
    });
    CHECK(static_cast<bool>(gr_on), "Bonsai speculative generate failed");
    std::printf("\n  [Spec] pp=%.2f t/s | tg=%.2f t/s | acc=%llu/%llu\n",
                gr_on->prefill_tps, gr_on->decode_tps,
                static_cast<unsigned long long>(gr_on->spec_accepted),
                static_cast<unsigned long long>(gr_on->spec_drafted));

    CHECK(base_toks == spec_toks, "Bonsai 27B speculative output differed from greedy baseline!");
    CHECK(base_text.find('4') != std::string::npos || base_text.find("four") != std::string::npos,
          "Bonsai 27B response did not answer 2+2=4 cleanly!");
    if (!test_bonsai_golden_parity(model)) return false;
    std::printf("  PASS (Real 27B coherent + lossless MTP verified!)\n");
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    if (argc == 2 && std::string_view(argv[1]) == "--f16-model-only") {
        return test_dense_qwen3_f16_values() ? 0 : 1;
    }
    bool run_real = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--real") run_real = true;
    }
    if (!test_synthetic_qwen35_end_to_end()) return 1;
    if (!test_synthetic_looped_adapter()) return 1;
    if (!test_qwen35_small_golden()) return 1;
    if (!test_dense_qwen3_generic()) return 1;
    if (!test_dense_qwen3_f16_values()) return 1;
    if (!test_synthetic_moe(GGMLType::Q8_0)) return 1;
    if (!test_synthetic_moe(GGMLType::Q4_K)) return 1;
    if (!test_synthetic_qwen35moe()) return 1;
    if (!test_prefix_reuse()) return 1;
    if (run_real) {
        if (!test_real_bonsai_27b()) return 1;
        if (!test_real_bonsai_ptq1()) return 1;
    }
    std::printf("ALL SLICE 3 MODEL TESTS PASSED.\n");
    return 0;
}
