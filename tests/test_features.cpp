// Tests for the user-facing features: repetition penalties + DRY sampling (and their losslessness under
// speculative decoding on a real model when one is present).
#include "test_paths.hpp"
#include "core/grammar.hpp"
#include "core/json_min.hpp"
#include "core/sampling.hpp"
#include "models/qwen35.hpp"
#include "models/vision.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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

namespace {

uint32_t pick(const SamplerParams& p, const std::vector<int32_t>& hist, const std::vector<float>& logits) {
    Sampler s(p);
    s.set_history(hist.data(), hist.size());
    return s.sample(logits.data(), logits.size(), hist.size());
}

void test_penalties() {
    std::printf("[1] repetition / presence / frequency penalties...\n");
    SamplerParams p; // greedy
    CHECK(pick(p, {0}, {2.0f, 1.9f}) == 0, "no penalty picks the top logit");
    p.repeat_penalty = 1.1f; // 2.0 / 1.1 = 1.818 < 1.9
    CHECK(pick(p, {0}, {2.0f, 1.9f}) == 1, "repeat_penalty divides a positive logit");
    CHECK(pick(p, {1}, {-1.0f, -1.05f}) == 0, "repeat_penalty multiplies a negative logit (-1.155 < -1.0)");
    p.repeat_last_n = 2; // token 0 is outside the window
    CHECK(pick(p, {0, 1, 1}, {2.0f, 1.9f}) == 0, "repeat_last_n limits the window");
    p.repeat_last_n = 0;
    CHECK(pick(p, {0}, {2.0f, 1.9f}) == 0, "repeat_last_n = 0 disables penalties");

    SamplerParams f;
    f.frequency_penalty = 0.2f; // 1.0 - 3 * 0.2 = 0.4 < 0.5
    CHECK(pick(f, {0, 0, 0}, {1.0f, 0.5f}) == 1, "frequency penalty counts occurrences");
    f.frequency_penalty = 0.1f; // 0.7 > 0.5
    CHECK(pick(f, {0, 0, 0}, {1.0f, 0.5f}) == 0, "small frequency penalty keeps the token");
    SamplerParams pr;
    pr.presence_penalty = 0.6f; // once: 1.0 - 0.6 = 0.4 < 0.5, regardless of count
    CHECK(pick(pr, {0, 0, 0}, {1.0f, 0.5f}) == 1, "presence penalty");
    pr.presence_penalty = 0.4f;
    CHECK(pick(pr, {0, 0, 0}, {1.0f, 0.5f}) == 0, "presence penalty applies once, not per occurrence");
    std::printf("    PASS\n");
}

void test_dry() {
    std::printf("[2] DRY (don't repeat yourself)...\n");
    // Vocabulary: 0..9. History "1 2 3 4 1 2": continuing with 3 would repeat "1 2 3" (match length 2).
    const std::vector<int32_t> h{1, 2, 3, 4, 1, 2};
    std::vector<float> lg(10, 0.0f);
    lg[3] = 1.0f;
    lg[7] = 0.5f;
    SamplerParams p;
    CHECK(pick(p, h, lg) == 3, "without DRY the repeat wins");
    p.dry_multiplier = 0.8f; // allowed_length 2, L = 2: penalty 0.8 * 1.75^0 = 0.8 -> 0.2 < 0.5
    p.dry_breaker_tokens.assign(10, 0);
    CHECK(pick(p, h, lg) == 7, "DRY penalizes continuing a repeated sequence");
    p.dry_allowed_length = 3; // L = 2 < 3: no penalty
    CHECK(pick(p, h, lg) == 3, "repeats shorter than dry_allowed_length are allowed");
    p.dry_allowed_length = 2;
    p.dry_breaker_tokens[2] = 1; // the last token is a breaker: nothing to match
    CHECK(pick(p, h, lg) == 3, "a sequence breaker ends the repeat");
    p.dry_breaker_tokens[2] = 0;
    // Longer repeat grows the penalty: "1 2 3 4 5 1 2 3 4" -> next 5 has L = 4: 0.8 * 1.75^2 = 2.45
    const std::vector<int32_t> h2{1, 2, 3, 4, 5, 1, 2, 3, 4};
    std::vector<float> lg2(10, 0.0f);
    lg2[5] = 3.0f;
    lg2[7] = 0.5f;
    CHECK(pick(p, h2, lg2) == 5, "3.0 - 2.45 = 0.55 still beats 0.5");
    lg2[7] = 0.56f;
    CHECK(pick(p, h2, lg2) == 7, "exponential DRY penalty for a length-4 repeat");
    p.dry_penalty_last_n = 4; // window holds "1 2 3 4" only: no earlier occurrence of 4
    CHECK(pick(p, h2, lg2) == 5, "dry_penalty_last_n limits the window");

    SamplerParams q;
    q.dry_multiplier = 1.0f;
    std::vector<std::string> texts{"a", "b\n", "c:", "d"};
    prepare_dry_breakers(q, texts.size(), [&](int32_t t) { return texts[size_t(t)]; });
    CHECK(q.dry_breaker_tokens == std::vector<uint8_t>({0, 1, 1, 0}), "default breakers: newline and colon");
    std::printf("    PASS\n");
}

void test_flags() {
    std::printf("[3] command-line flags...\n");
    SamplerParams p;
    CHECK(apply_sampling_flag("--repeat-penalty", "1.15", p) && p.repeat_penalty == 1.15f, "--repeat-penalty");
    CHECK(apply_sampling_flag("--dry-multiplier", "0.8", p) && p.dry_multiplier == 0.8f, "--dry-multiplier");
    CHECK(apply_sampling_flag("--dry-sequence-breaker", "none", p) && p.dry_sequence_breakers.size() == 1, "none");
    CHECK(apply_sampling_flag("--dry-sequence-breaker", "##", p) && p.dry_sequence_breakers.size() == 1 &&
              p.dry_sequence_breakers[0] == "##", "breaker after none replaces it");
    CHECK(!apply_sampling_flag("--temp", "1", p), "unrelated flag not consumed");
    std::printf("    PASS\n");
}

void test_model_lossless() {
    const wchar_t* path = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[4] SKIP: Qwen3.5-0.8B-Q8_0.packed not found\n");
        return;
    }
    std::printf("[4] penalties on a real model: speculation stays lossless, repeats go away...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 1024;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model m;
    auto lr = m.load(path, cfg);
    CHECK(lr.has_value(), lr ? "" : lr.error().message.c_str());
    const std::string prompt = "<|im_start|>user\nWrite the word 'apple' twenty times, separated by spaces.<|im_end|>\n"
                               "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const auto ids = m.tokenizer().encode(prompt, true);
    auto run = [&](const SamplerParams& sp, bool spec, std::vector<int32_t>& out) {
        out.clear();
        m.reset_state();
        auto r = m.generate(ids, 48, spec, sp, [&](int32_t t) { out.push_back(t); });
        CHECK(r.has_value(), "generate");
    };
    for (int variant = 0; variant < 3; ++variant) {
        SamplerParams sp;
        if (variant == 0) { sp.repeat_penalty = 1.3f; sp.frequency_penalty = 0.2f; }
        if (variant == 1) { sp.dry_multiplier = 0.8f; }
        if (variant == 2) { sp.repeat_penalty = 1.2f; sp.dry_multiplier = 0.8f; sp.temperature = 0.8f; sp.seed = 7; }
        std::vector<int32_t> off, on;
        run(sp, false, off);
        run(sp, true, on);
        CHECK(off == on, "speculation changed the output with penalties on");
        std::printf("    variant %d: %zu tokens identical with speculation on/off: %s\n", variant, off.size(),
                    m.tokenizer().decode(off).substr(0, 90).c_str());
    }
    std::vector<int32_t> plain, dry;
    run(SamplerParams{}, false, plain);
    SamplerParams d;
    d.dry_multiplier = 0.8f;
    run(d, false, dry);
    auto count_apple = [&](const std::vector<int32_t>& t) {
        const std::string s = m.tokenizer().decode(t);
        size_t n = 0;
        for (size_t p = s.find("apple"); p != std::string::npos; p = s.find("apple", p + 1)) ++n;
        return n;
    };
    std::printf("    'apple' count: plain %zu, DRY %zu\n", count_apple(plain), count_apple(dry));
    CHECK(count_apple(dry) < count_apple(plain), "DRY did not reduce the repetition");
    std::printf("    PASS\n");
}

bool matches(const std::shared_ptr<const Grammar>& g, const std::string& text) {
    GrammarMatcher m(g);
    return m.accept(text) && m.can_end();
}

std::shared_ptr<const Grammar> gbnf(const std::string& text) {
    auto g = parse_gbnf(text);
    if (!g) std::fprintf(stderr, "%s\n", g.error().message.c_str());
    CHECK(g.has_value(), "grammar parse");
    return *g;
}

std::shared_ptr<const Grammar> schema(const std::string& js) {
    auto t = json_schema_to_gbnf(js);
    if (!t) std::fprintf(stderr, "%s\n", t.error().message.c_str());
    CHECK(t.has_value(), "schema conversion");
    return gbnf(*t);
}

void test_grammar() {
    std::printf("[5] GBNF grammars...\n");
    auto g = gbnf("root ::= \"yes\" | \"no\" | num\nnum ::= [0-9]+ (\".\" [0-9]{1,2})?\n");
    CHECK(matches(g, "yes") && matches(g, "no") && matches(g, "42") && matches(g, "3.14"), "accepts");
    CHECK(!matches(g, "maybe") && !matches(g, "3.141") && !matches(g, "ye") && !matches(g, ""), "rejects");
    GrammarMatcher m(g);
    CHECK(m.allows("y") && !m.allows("x") && m.accept("ye") && !m.can_end() && m.accept("s") && m.can_end() && m.must_end(),
          "prefix states");
    auto u = gbnf("root ::= [^\\x00-\\x7F]+ \"!\"\n"); // non-ASCII, also split across tokens
    GrammarMatcher mu(u);
    const std::string e = "\xC3\xA9"; // e-acute
    CHECK(mu.accept(e.substr(0, 1)) && mu.accept(e.substr(1)) && mu.accept("!") && mu.can_end(), "UTF-8 split over tokens");
    GrammarMatcher ma(gbnf("root ::= \"ab\"\n"));
    CHECK(ma.accept("a") && !ma.allows("\xE2") && ma.allows("b"), "an incomplete UTF-8 prefix must be able to fit");
    GrammarMatcher mn(gbnf("root ::= [^a-z] \"!\"\n"));
    CHECK(mn.allows("\xE2") && !mn.allows("q"), "negated class accepts a non-ASCII prefix");
    {
        // Trigger: free output until tokens 7 8 appear, then only the grammar's "ok" (token 2), then end (token 9).
        std::vector<std::string> bytes{"x", "o", "ok", "k", "", "", "", "<t>", "</t>", "<e>"};
        std::vector<uint8_t> special{0, 0, 0, 0, 0, 0, 0, 1, 1, 1};
        SamplerParams sp;
        sp.grammar = gbnf("root ::= \"ok\"\n");
        sp.grammar_trigger = {7, 8};
        sp.token_bytes = &bytes;
        sp.special_tokens = &special;
        sp.eog_tokens = {9};
        Sampler smp(sp);
        std::vector<float> lg(10, 0.0f);
        lg[0] = 5.0f; // "x" is the model's favourite
        lg[7] = 4.0f;
        lg[8] = 3.0f;
        CHECK(smp.sample(lg.data(), 10, 0) == 0 && !smp.grammar_active(), "free before the trigger");
        lg[7] = 9.0f;
        CHECK(smp.sample(lg.data(), 10, 1) == 7 && !smp.grammar_active(), "partial trigger");
        lg[7] = 0.0f;
        lg[8] = 9.0f;
        CHECK(smp.sample(lg.data(), 10, 2) == 8 && smp.grammar_active(), "trigger complete");
        lg[8] = 0.0f;
        lg[9] = 8.0f; // the model wants to stop, but the grammar is not satisfied yet
        lg[2] = 1.0f; // "ok" beats "o" (which the grammar also allows)
        CHECK(smp.sample(lg.data(), 10, 3) == 2, "grammar picks the only valid token");
        CHECK(smp.sample(lg.data(), 10, 4) == 9, "complete grammar: end of generation");
    }
    CHECK(!parse_gbnf("root ::= root \"a\"\n").has_value(), "left recursion rejected");
    CHECK(!parse_gbnf("root ::= missing\n").has_value(), "undefined rule rejected");
    CHECK(!parse_gbnf("start ::= \"a\"\n").has_value(), "root required");
    auto rep = gbnf("root ::= \"a\"{2,3} # comment\n");
    CHECK(!matches(rep, "a") && matches(rep, "aa") && matches(rep, "aaa") && !matches(rep, "aaaa"), "{m,n}");
    std::printf("    PASS\n");
}

void test_json_schema() {
    std::printf("[6] JSON mode and JSON Schema...\n");
    auto any = gbnf(json_object_gbnf());
    CHECK(matches(any, "{\"a\": [1, 2.5, -3e4, true, null, \"x\\n\\u00e9\"], \"b\": {}}"), "json_object accepts");
    CHECK(matches(any, "\n{}") && !matches(any, "[1]") && !matches(any, "{\"a\":}") && !matches(any, "{'a': 1}"),
          "json_object rejects non-objects and invalid JSON");
    auto p = schema(R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},
        "tags":{"type":"array","items":{"enum":["red","green"]},"maxItems":2},"note":{"type":"string","maxLength":3}},
        "required":["name","age"]})");
    CHECK(matches(p, "{\"name\": \"Ann\", \"age\": 30}"), "required only");
    CHECK(matches(p, "{\"name\":\"Ann\",\"age\":30,\"note\":\"hey\",\"tags\":[\"red\",\"green\"]}"),
          "with optionals (required in listed order, then optional ones sorted)");
    CHECK(matches(p, "{\"name\":\"Ann\",\"age\":30,\"note\":\"hey\"}"), "skipping an optional");
    CHECK(!matches(p, "{\"age\":30}"), "missing required");
    CHECK(!matches(p, "{\"name\":\"Ann\",\"age\":30.5}"), "integer type");
    CHECK(!matches(p, "{\"name\":\"Ann\",\"age\":30,\"tags\":[\"blue\"]}"), "enum");
    CHECK(!matches(p, "{\"name\":\"Ann\",\"age\":30,\"tags\":[\"red\",\"red\",\"red\"]}"), "maxItems");
    CHECK(!matches(p, "{\"name\":\"Ann\",\"age\":30,\"note\":\"long\"}"), "maxLength");
    auto r = schema(R"({"$defs":{"node":{"type":"object","properties":{"v":{"type":"number"},
        "next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["v","next"]}},"$ref":"#/$defs/node"})");
    CHECK(matches(r, "{\"v\":1,\"next\":{\"v\":2,\"next\":null}}"), "recursive $ref");
    CHECK(!matches(r, "{\"v\":1,\"next\":{\"v\":2}}"), "recursive $ref requires fields");
    auto f = schema(R"({"type":"object","properties":{"d":{"type":"string","format":"date"},"k":{"const":"x"}},"required":["d","k"]})");
    CHECK(matches(f, "{\"d\":\"2026-12-09\",\"k\":\"x\"}") && !matches(f, "{\"d\":\"2026-13-09\",\"k\":\"x\"}"), "date format, const");
    std::printf("    PASS\n");
}

void test_model_json() {
    const wchar_t* path = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[7] SKIP: Qwen3.5-0.8B-Q8_0.packed not found\n");
        return;
    }
    std::printf("[7] schema-constrained generation on a real model always parses and fits the schema...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 1024;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model m;
    CHECK(m.load(path, cfg).has_value(), "load");
    const std::string sch = R"({"type":"object","properties":{"city":{"type":"string"},"population":{"type":"integer"},
        "continent":{"enum":["Africa","Asia","Europe","North America","South America","Oceania"]}},
        "required":["city","population","continent"]})";
    auto conv = json_schema_to_gbnf(sch);
    CHECK(conv.has_value(), "convert");
    auto g = parse_gbnf(*conv);
    CHECK(g.has_value(), "parse");
    // Thinking enabled: the grammar must wait for </think>, then constrain the answer.
    const std::string prompt = "<|im_start|>user\nGive me one large city as JSON.<|im_end|>\n<|im_start|>assistant\n";
    const auto ids = m.tokenizer().encode(prompt + "<think>\n\n</think>\n\n", true);
    const auto ids_think = m.tokenizer().encode(prompt + "<think>\nThe user wants one big city. Tokyo is a good answer.\n", true);
    for (int run = 0; run < 4; ++run) {
        SamplerParams sp;
        sp.temperature = run == 0 ? 0.0f : 1.0f;
        sp.seed = uint64_t(run);
        sp.grammar = *g;
        const bool think = run == 3;
        if (think) sp.temperature = 0.0f;
        if (think) sp.grammar_trigger = m.tokenizer().encode("</think>", true);
        std::vector<int32_t> out;
        m.reset_state();
        auto r = m.generate(think ? ids_think : ids, think ? 400 : 120, true, sp, [&](int32_t t) { out.push_back(t); });
        CHECK(r.has_value(), "generate");
        std::string text = m.tokenizer().decode(out);
        if (think) {
            const size_t e = text.find("</think>");
            CHECK(e != std::string::npos, "model never closed its thinking within 400 tokens");
            text = text.substr(e + 8);
        }
        const size_t end = text.find("<|im_end|>");
        if (end != std::string::npos) text = text.substr(0, end);
        auto j = parse_json(text);
        std::printf("    run %d (%s): %s\n", run, think ? "thinking" : sp.greedy() ? "greedy" : "sampled", text.c_str());
        CHECK(j.has_value() && j->get("city") && j->get("city")->as_string() && j->get("population") &&
                  j->get("population")->is_int() && j->get("continent") && j->get("continent")->as_string(),
              "output does not fit the schema");
    }
    std::printf("    PASS\n");
}

void test_logprobs() {
    std::printf("[8] logprobs: log-softmax of the raw logits, top alternatives, re-sampled positions...\n");
    std::vector<float> lg = {1.0f, 3.0f, 2.0f, 3.0f, -1.0f};
    double z = 0.0;
    for (float v : lg) z += std::exp(static_cast<double>(v));
    std::vector<TokenLogprob> out;
    SamplerParams p;
    p.logprobs_out = &out;
    p.logprobs_top = 3;
    p.repeat_penalty = 2.0f; // penalties change the pick but not the reported (model) probabilities
    CHECK(!p.plain_greedy(), "logprobs need the sampler");
    Sampler s(p);
    const std::vector<int32_t> hist = {1, 3};
    s.set_history(hist.data(), hist.size());
    const uint32_t t = s.sample(lg.data(), lg.size(), 2);
    CHECK(t == 2, "repeat penalty should move the pick to token 2");
    CHECK(out.size() == 1 && out[0].pos == 2 && out[0].token == 2, "entry for the sampled token");
    CHECK(std::fabs(out[0].logprob - (2.0 - std::log(z))) < 1e-5, "logprob = log softmax of the raw logits");
    CHECK(out[0].top.size() == 3 && out[0].top[0].first == 1 && out[0].top[1].first == 3 && out[0].top[2].first == 2,
          "top alternatives best first, ties to the lower id");
    s.sample(lg.data(), lg.size(), 3);
    s.sample(lg.data(), lg.size(), 4);
    s.sample(lg.data(), lg.size(), 3); // a speculative row re-sampled after a rejection replaces 3 and 4
    CHECK(out.size() == 2 && out[1].pos == 3, "re-sampled position replaces the later entries");

    const wchar_t* path = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("    real model SKIP: Qwen3.5-0.8B-Q8_0.packed not found\n    PASS\n");
        return;
    }
    Qwen35RunConfig cfg;
    cfg.max_context = 1024;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model m;
    auto lr = m.load(path, cfg);
    CHECK(lr.has_value(), lr ? "" : lr.error().message.c_str());
    const auto ids = m.tokenizer().encode(
        "<|im_start|>user\nCount from one to twenty in words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    auto run = [&](bool lp, bool spec, std::vector<int32_t>& toks, std::vector<TokenLogprob>& lps) {
        toks.clear();
        lps.clear();
        SamplerParams sp;
        if (lp) { sp.logprobs_out = &lps; sp.logprobs_top = 5; }
        m.reset_state();
        auto r = m.generate(ids, 40, spec, sp, [&](int32_t x) { toks.push_back(x); });
        CHECK(r.has_value(), "generate");
    };
    std::vector<int32_t> plain, with_lp, with_lp_spec;
    std::vector<TokenLogprob> none, a, b;
    run(false, false, plain, none);
    run(true, false, with_lp, a);
    run(true, true, with_lp_spec, b);
    CHECK(plain == with_lp && plain == with_lp_spec, "logprobs changed the greedy output");
    CHECK(a.size() >= plain.size() && a.size() <= plain.size() + 1, "one entry per generated token (+ end of turn)");
    CHECK(b.size() == a.size(), "speculation: same number of entries");
    double worst = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].pos == ids.size() + i, "entries in position order");
        if (i < plain.size()) CHECK(a[i].token == plain[i], "entry token = generated token");
        CHECK(a[i].top.size() == 5 && a[i].top[0].first == a[i].token, "greedy pick is the top alternative");
        CHECK(a[i].logprob <= 0.0f && std::fabs(a[i].logprob - a[i].top[0].second) < 1e-6, "logprob = top-1 logprob");
        double mass = 0.0;
        for (const auto& [id, l] : a[i].top) mass += std::exp(static_cast<double>(l));
        CHECK(mass <= 1.0 + 1e-4, "probabilities sum to at most 1");
        CHECK(b[i].pos == a[i].pos && b[i].token == a[i].token, "speculation: same entries");
        worst = (std::max)(worst, static_cast<double>(std::fabs(a[i].logprob - b[i].logprob)));
    }
    std::printf("    %zu tokens, first '%s' logprob %.4f; speculation on/off max logprob diff %.2e\n", a.size(),
                m.tokenizer().decode_token(a[0].token).c_str(), a[0].logprob, worst);
    CHECK(worst < 1e-3, "speculation changed the logprobs");
    std::printf("    PASS\n");
}

void test_draft_model() {
    const wchar_t* tpath = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    const std::wstring dpath = std::filesystem::path(tpath).replace_filename(L"Qwen3.5-0.8B-Q4_K_M.packed").wstring();
    if (!std::filesystem::exists(tpath) || !std::filesystem::exists(dpath)) {
        std::printf("[9] SKIP: Qwen3.5-0.8B-Q8_0.packed and Qwen3.5-0.8B-Q4_K_M.packed needed\n");
        return;
    }
    std::printf("[9] draft-model speculative decoding: identical output, follow-up turns, sampling...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 1024;
    cfg.gpu_mode = vk::GpuMode::Off;
    cfg.use_mtp = false;
    Qwen35Model m, d;
    auto lr = m.load(tpath, cfg);
    CHECK(lr.has_value(), lr ? "" : lr.error().message.c_str());
    auto dr = d.load(dpath, cfg);
    CHECK(dr.has_value(), dr ? "" : dr.error().message.c_str());
    CHECK(!m.set_draft_model(&m).has_value(), "a model cannot draft for itself");
    const auto turn1 = m.tokenizer().encode("<|im_start|>user\nList five fruits and one fact about each.<|im_end|>\n"
                                            "<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    auto gen = [&](const std::vector<int32_t>& ids, const SamplerParams& sp, bool draft, Qwen35GenStats* st = nullptr) {
        CHECK(m.set_draft_model(draft ? &d : nullptr).has_value(), "set_draft_model");
        std::vector<int32_t> out;
        auto r = m.generate(ids, 64, false, sp, [&](int32_t t) { out.push_back(t); });
        CHECK(r.has_value(), "generate");
        if (st) *st = *r;
        return out;
    };
    for (int variant = 0; variant < 2; ++variant) {
        SamplerParams sp;
        if (variant == 1) { sp.temperature = 0.8f; sp.seed = 11; sp.repeat_penalty = 1.1f; }
        m.reset_state(); d.reset_state();
        const auto ref1 = gen(turn1, sp, false);
        // The next turn's prompt, as a chat template renders it: the reply without the empty think block.
        const auto hist = m.tokenizer().encode("<|im_start|>user\nList five fruits and one fact about each.<|im_end|>\n"
                                               "<|im_start|>assistant\n" + m.tokenizer().decode(ref1) +
                                               "<|im_end|>\n<|im_start|>user\nNow two vegetables.<|im_end|>\n"
                                               "<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
        m.reset_state(); d.reset_state();
        const auto ref2 = gen(hist, sp, false);

        m.reset_state(); d.reset_state();
        Qwen35GenStats s1{}, s2{};
        const auto got1 = gen(turn1, sp, true, &s1);
        const auto got2 = gen(hist, sp, true, &s2); // follow-up: both models rewind through their snapshots
        CHECK(got1 == ref1, "the draft model changed the first reply");
        CHECK(got2 == ref2, "the draft model changed the follow-up reply");
        CHECK(s1.spec_model_drafted > 0 && s1.spec_accepted > 0, "the draft model was not used");
        CHECK(s2.reused_prompt_tokens > 0, "the follow-up did not reuse the cache");
        std::printf("    variant %d: identical (%zu + %zu tokens), accepted %llu of %llu drafts, follow-up reused %zu\n",
                    variant, got1.size(), got2.size(), static_cast<unsigned long long>(s1.spec_accepted + s2.spec_accepted),
                    static_cast<unsigned long long>(s1.spec_drafted + s2.spec_drafted), s2.reused_prompt_tokens);
    }
    std::printf("    PASS\n");
}

// 448 x 320 picture: a filled circle of `circle` color on the left, a blue square on the right, white background.
std::vector<uint8_t> picture(uint8_t cr, uint8_t cg, uint8_t cb) {
    const int w = 448, h = 320;
    std::vector<uint8_t> px(size_t(w) * h * 3, 255);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &px[(size_t(y) * w + x) * 3];
            if ((x - 120) * (x - 120) + (y - 160) * (y - 160) < 80 * 80) { p[0] = cr; p[1] = cg; p[2] = cb; }
            else if (x >= 260 && x < 400 && y >= 90 && y < 230) { p[0] = 30; p[1] = 60; p[2] = 220; }
        }
    return px;
}

void test_vision() {
    const wchar_t* tpath = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    const std::wstring vpath = (std::filesystem::path(tpath).parent_path() / L"vision" / L"mmproj-Qwen3.5-0.8B-F16.gguf").wstring();
    if (!std::filesystem::exists(tpath) || !std::filesystem::exists(vpath)) {
        std::printf("[10] SKIP: Qwen3.5-0.8B-Q8_0.packed and vision/mmproj-Qwen3.5-0.8B-F16.gguf needed\n");
        return;
    }
    std::printf("[10] image input: encoder shape and determinism, answers, no cache mix-ups between images...\n");
    Qwen35RunConfig cfg;
    cfg.max_context = 1024;
    cfg.gpu_mode = vk::GpuMode::Off;
    Qwen35Model m;
    auto lr = m.load(tpath, cfg);
    CHECK(lr.has_value(), lr ? "" : lr.error().message.c_str());
    CHECK(m.supports_images(), "Qwen3.5 should accept images");
    VisionEncoder enc;
    auto er = enc.load(vpath);
    CHECK(er.has_value(), er ? "" : er.error().message.c_str());
    CHECK(enc.out_dim() == m.config().n_embd, "projector width");
    const auto red = picture(220, 30, 30), green = picture(30, 180, 40);
    auto e1 = enc.encode_rgb(red.data(), 448, 320, m.pool());
    CHECK(e1.has_value(), "encode");
    CHECK(e1->gw == 14 && e1->gh == 10, "448x320 should give a 14 x 10 grid");
    CHECK(e1->embd.size() == size_t(140) * m.config().n_embd, "embedding size");
    for (float v : e1->embd) CHECK(std::isfinite(v), "non-finite image embedding");
    auto e1b = enc.encode_rgb(red.data(), 448, 320, m.pool());
    CHECK(e1b.has_value() && e1b->embd == e1->embd, "encoding the same image twice must give the same result");
    auto e2 = enc.encode_rgb(green.data(), 448, 320, m.pool());
    CHECK(e2.has_value() && e2->hash != e1->hash, "different images need different hashes");

    const auto pad = m.tokenizer().encode("<|image_pad|>", true);
    CHECK(pad.size() == 1, "image pad token");
    auto ask = [&](const VisionImage& img) {
        std::vector<int32_t> ids = m.tokenizer().encode("<|im_start|>user\n<|vision_start|>", true);
        Qwen35Model::ImageSpan sp;
        sp.pos = ids.size();
        sp.gw = img.gw; sp.gh = img.gh; sp.embd = img.embd; sp.hash = img.hash;
        ids.insert(ids.end(), img.n_tokens(), pad[0]);
        const auto tail = m.tokenizer().encode("<|vision_end|>What color is the circle? Answer with one word.<|im_end|>\n"
                                               "<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
        ids.insert(ids.end(), tail.begin(), tail.end());
        return std::make_pair(ids, sp);
    };
    auto answer = [&](const VisionImage& img) {
        auto [ids, sp] = ask(img);
        std::vector<Qwen35Model::ImageSpan> v;
        v.push_back(std::move(sp));
        CHECK(m.set_images(std::move(v)).has_value(), "set_images");
        std::vector<int32_t> out;
        auto r = m.generate(ids, 6, false, SamplerParams{}, [&](int32_t t) { out.push_back(t); });
        CHECK(r.has_value(), "generate");
        std::string text = m.tokenizer().decode(out);
        for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return text;
    };
    m.reset_state();
    const std::string a_red = answer(*e1);
    m.reset_state();
    const std::string a_green_fresh = answer(*e2);
    m.reset_state();
    (void)answer(*e1);
    const std::string a_green_after = answer(*e2); // same text, different picture: must not reuse the red one
    std::printf("    red picture: '%s'  green picture: '%s' (after the red one: '%s')\n", a_red.c_str(),
                a_green_fresh.c_str(), a_green_after.c_str());
    CHECK(a_red.find("red") != std::string::npos, "the model should see the red circle");
    CHECK(a_green_fresh.find("green") != std::string::npos, "the model should see the green circle");
    CHECK(a_green_after == a_green_fresh, "a different image with the same text reused the old image's cache");
    std::printf("    PASS\n");
}
} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== winfer feature tests ===\n");
    test_penalties();
    test_dry();
    test_flags();
    test_model_lossless();
    test_grammar();
    test_json_schema();
    test_model_json();
    test_logprobs();
    test_draft_model();
    test_vision();
    std::printf("=== ALL FEATURE TESTS PASSED ===\n");
    return 0;
}
