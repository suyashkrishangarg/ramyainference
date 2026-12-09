#include "models/qwen35.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace winfer;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

// End-to-end gate on the smallest current model, Qwen3.5-0.8B-Q8_0 (hybrid Gated DeltaNet + attention).
static const wchar_t* kModel = L"models/Qwen3.5-0.8B-Q8_0.packed";

static Qwen35RunConfig make_cfg(uint32_t ctx, uint32_t threads) {
    Qwen35RunConfig cfg;
    cfg.max_context = ctx;
    cfg.threads = threads;
    cfg.gpu_mode = vk::GpuMode::Off; // CPU reference path; GPU parity lives in test_cuda
    return cfg;
}

static float max_abs_diff(const std::vector<float>& a, const float* b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) d = (std::max)(d, std::fabs(a[i] - b[i]));
    return d;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== winfer Slice 2 End-to-End Gate Suite (Qwen3.5-0.8B-Q8_0) ===\n");

    const std::string prompt =
        "<|im_start|>user\nExplain how a CPU cache works in 2 sentences.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";

    // Golden text from llama.cpp b12669: llama-completion -m Qwen3.5-0.8B-Q8_0.gguf -f prompt --temp 0 --seed 42 -n 64
    // (CPU, -dev none). It stops at end-of-text after this sentence.
    const std::string expected =
        "A CPU cache acts as a small, fast memory subsystem that stores frequently accessed data to reduce the time "
        "it takes to retrieve information from the main memory.";

    std::vector<int32_t> prompt_ids;
    // [1] Greedy text vs llama.cpp
    {
        Qwen35Model m;
        auto lr = m.load(kModel, make_cfg(1024, 4));
        CHECK(lr.has_value(), lr ? "ok" : lr.error().message.c_str());
        prompt_ids = m.tokenizer().encode(prompt, true);
        CHECK(prompt_ids.size() == 24, "expected 24 prompt tokens");
        std::vector<int32_t> gen;
        auto r = m.generate_greedy(prompt_ids, 64, false, [&](int32_t t) { gen.push_back(t); });
        CHECK(r.has_value(), "generate_greedy");
        std::printf("[1] Generated (%zu tok): %s\n", gen.size(), m.tokenizer().decode(gen).c_str());
        // This 0.8B model has near-ties, so the check is teacher-forced: at every step llama.cpp's token must be our
        // argmax or within a small logit gap of it (test_slice3 Test 1b has an exact-text golden on Windows).
        // At step 16 llama.cpp disagrees with itself: decoding token by token it picks " to", but llama-server
        // evaluating the same text as one prompt ranks " and" first (logprob -1.748 vs -1.948 for " to", n_probs).
        // We pick " and" with " to" 0.43 below, hence the 0.5 margin; a real numerics bug moves logits far more.
        const auto forced = m.tokenizer().encode(expected, false);
        const size_t V = m.config().vocab_size;
        m.reset_state();
        CHECK(m.eval_tokens(prompt_ids.data(), prompt_ids.size(), 0, true).has_value(), "prompt eval");
        float worst_gap = 0.0f;
        size_t n_not_top = 0;
        for (size_t i = 0; i < forced.size(); ++i) {
            const float* lg = m.logits();
            float mx = lg[0];
            for (size_t v = 1; v < V; ++v) mx = (std::max)(mx, lg[v]);
            const float gap = mx - lg[forced[i]];
            if (gap > 0.0f) {
                ++n_not_top;
                size_t am = 0;
                for (size_t v = 1; v < V; ++v) if (lg[v] > lg[am]) am = v;
                std::printf("    step %zu: llama.cpp '%s' is %.4f below our argmax '%s'\n", i,
                            m.tokenizer().decode_token(forced[i]).c_str(), gap,
                            m.tokenizer().decode_token(int32_t(am)).c_str());
            }
            worst_gap = (std::max)(worst_gap, gap);
            int32_t t = forced[i];
            CHECK(m.eval_tokens(&t, 1, uint32_t(prompt_ids.size() + i), true).has_value(), "forced eval");
        }
        std::printf("    teacher-forced %zu llama.cpp tokens: %zu not our argmax, worst logit gap %.4f\n",
                    forced.size(), n_not_top, worst_gap);
        CHECK(worst_gap < 0.5f, "a llama.cpp token is far below our argmax: numerics diverge");
        std::printf("    PASS: every llama.cpp token is our argmax or a near-tie\n");
    }

    // [2] Bit-exact invariance: threads 1 vs 4, one-at-a-time decode vs 4-token batches; prefill close to decode
    {
        std::vector<float> dec_t4, dec_t1, ver4;
        {
            Qwen35Model m;
            CHECK(m.load(kModel, make_cfg(512, 4)).has_value(), "load t4");
            for (size_t i = 0; i < 16; ++i)
                CHECK(m.eval_tokens(&prompt_ids[i], 1, uint32_t(i), i == 15).has_value(), "dec4");
            dec_t4.assign(m.logits(), m.logits() + m.config().vocab_size);
            m.reset_state();
            for (size_t i = 0; i < 16; i += 4)
                CHECK(m.eval_tokens(&prompt_ids[i], 4, uint32_t(i), i == 12).has_value(), "ver4");
            ver4.assign(m.logits(), m.logits() + m.config().vocab_size);

            m.reset_state();
            CHECK(m.eval_tokens(prompt_ids.data(), 16, 0, true).has_value(), "pre16");
            const float d16 = max_abs_diff(dec_t4, m.logits());
            std::printf("    Prefill(16) vs decode max_diff=%.3e\n", d16);
            CHECK(d16 < 1e-2f, "prefill vs decode logit diff too large");
        }
        {
            Qwen35Model m;
            CHECK(m.load(kModel, make_cfg(512, 1)).has_value(), "load t1");
            for (size_t i = 0; i < 16; ++i)
                CHECK(m.eval_tokens(&prompt_ids[i], 1, uint32_t(i), i == 15).has_value(), "dec1");
            dec_t1.assign(m.logits(), m.logits() + m.config().vocab_size);
        }
        CHECK(std::memcmp(dec_t4.data(), dec_t1.data(), dec_t4.size() * 4) == 0,
              "decode logits NOT bit-identical between 1 and 4 threads");
        const float dv = max_abs_diff(dec_t4, ver4.data());
        std::printf("    decode n=1 vs batches of 4: max_diff=%.3e\n", dv);
        CHECK(dv < 1e-2f, "decode n=1 vs n=4 logit diff too large");
        std::printf("[2] PASS: logits bit-identical t=1 vs t=4; batches and prefill match decode\n");
    }

    // [3] Lossless speculation: speculate=ON produces exactly the speculate=OFF tokens
    {
        Qwen35Model m;
        CHECK(m.load(kModel, make_cfg(2048, 4)).has_value(), "load spec");
        const std::string code_edit_prompt =
            "<|im_start|>user\nRewrite the following C++ struct keeping every field name and exact types, adding a double timestamp field at the end:\n"
            "```cpp\n"
            "struct TelemetryPacket {\n"
            "    uint64_t packet_sequence_id;\n"
            "    uint32_t source_device_handle;\n"
            "    uint32_t destination_endpoint_mask;\n"
            "    float    temperature_celsius;\n"
            "    float    voltage_millivolts;\n"
            "};\n"
            "```<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const std::vector<int32_t> ce_ids = m.tokenizer().encode(code_edit_prompt, true);
        std::vector<int32_t> off_t, on_t;
        auto off = m.generate_greedy(ce_ids, 128, false, [&](int32_t t) { off_t.push_back(t); });
        CHECK(off.has_value(), "spec OFF");
        m.reset_state();
        auto on = m.generate_greedy(ce_ids, 128, true, [&](int32_t t) { on_t.push_back(t); });
        CHECK(on.has_value(), "spec ON");
        CHECK(off_t == on_t, "speculate=ON diverged from speculate=OFF");
        std::printf("[3] PASS: lossless speculation, %zu identical tokens; OFF %.1f t/s -> ON %.1f t/s (%llu/%llu accepted)\n",
                    on_t.size(), off->decode_tps, on->decode_tps, (unsigned long long)on->spec_accepted,
                    (unsigned long long)on->spec_drafted);
    }

    // [4] Longer context: 1024-token prefill then a decode step at position 1024
    {
        Qwen35Model m;
        CHECK(m.load(kModel, make_cfg(2048, 0)).has_value(), "load 2k");
        std::vector<int32_t> long_prompt(1024);
        for (size_t i = 0; i < 1024; ++i) long_prompt[i] = prompt_ids[i % prompt_ids.size()];
        CHECK(m.eval_tokens(long_prompt.data(), long_prompt.size(), 0, true).has_value(), "1024 prefill");
        int32_t nxt = static_cast<int32_t>(m.sample_greedy());
        CHECK(m.eval_tokens(&nxt, 1, 1024, true).has_value(), "decode at pos 1024");
        std::printf("[4] PASS: 1024-token prefill + pos=1024 decode\n");
    }

    std::printf("=== ALL SLICE 2 END-TO-END TESTS PASSED ===\n");
    return 0;
}
