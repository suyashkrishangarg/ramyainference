// Tests for the chat layer: tool-call parsing (Qwen3.5 XML with schema-typed values, Qwen3 JSON, Inkling),
// chat-template trait detection, prompt rendering of tool conversations, and the streaming reply parser
// splitting thinking / answer / tool calls on a real tokenizer (when the Qwen3.5 0.8B model is present), and
// parallel requests (several generate() calls at once give what each gives alone).
#include "test_paths.hpp"
#include "app/engine.hpp"
#include "core/json_min.hpp"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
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

std::vector<JsonValue> weather_tools() {
    auto j = parse_json(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
        "properties":{"city":{"type":"string"},"zip":{"type":"string"},"days":{"type":"integer"},
        "metric":{"type":"boolean"},"opts":{"type":"object"},"tags":{"type":"array"}}}}}])");
    return *j->as_array();
}

JsonValue args_of(const ToolCall& c) {
    auto j = parse_json(c.arguments);
    CHECK(j.has_value() && j->as_object(), "arguments must be a JSON object");
    return *j;
}

void test_parse_xml() {
    std::printf("[1] Qwen3.5 XML tool calls: values typed by the tool's schema...\n");
    const auto tools = weather_tools();
    const std::string body =
        "\n<function=get_weather>\n<parameter=city>\nNew York\nCity\n</parameter>\n<parameter=zip>\n00501\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n"
        "<parameter=opts>\n{\"a\": [1, 2.5]}\n</parameter>\n<parameter=tags>\n[\"x\"]\n</parameter>\n"
        "<parameter=extra>\n42\n</parameter>\n<parameter=note>\nnot json\n</parameter>\n</function>\n";
    auto c = parse_tool_call(ChatStyle::Qwen35, "", body, tools);
    CHECK(c.has_value(), c ? "" : c.error().message.c_str());
    CHECK(c->name == "get_weather", "function name");
    const JsonValue a = args_of(*c);
    CHECK(a.get("city")->as_string() && *a.get("city")->as_string() == "New York\nCity", "multi-line string kept");
    CHECK(a.get("zip")->as_string() && *a.get("zip")->as_string() == "00501", "string-typed digits stay a string");
    CHECK(a.get("days")->is_int() && *a.get("days")->as_int() == 3, "integer parameter");
    CHECK(a.get("metric")->as_bool() && *a.get("metric")->as_bool(), "Python-style True for a boolean");
    CHECK(a.get("opts")->as_object() && a.get("opts")->get("a")->as_array()->size() == 2, "object parameter");
    CHECK(a.get("tags")->as_array(), "array parameter");
    CHECK(a.get("extra")->is_int(), "no schema: read as JSON");
    CHECK(a.get("note")->as_string() && *a.get("note")->as_string() == "not json", "no schema, not JSON: text");

    // A parameter whose close tag is missing ends at the next parameter.
    auto c2 = parse_tool_call(ChatStyle::Qwen35, "", "<function=get_weather>\n<parameter=city>\nRome\n<parameter=days>\n2\n</parameter>\n</function>", tools);
    CHECK(c2.has_value() && *args_of(*c2).get("city")->as_string() == "Rome" && *args_of(*c2).get("days")->as_int() == 2,
          "missing </parameter>");
    CHECK(!parse_tool_call(ChatStyle::Qwen35, "", "just text", tools), "no <function=...> is an error");
    std::printf("    PASS\n");
}

void test_parse_json_forms() {
    std::printf("[2] Qwen3 JSON and Inkling tool calls...\n");
    auto c = parse_tool_call(ChatStyle::Qwen3, "", "\n{\"name\": \"f\", \"arguments\": {\"a\": 1, \"b\": \"x\"}}\n", {});
    CHECK(c.has_value() && c->name == "f" && *args_of(*c).get("a")->as_int() == 1, "Qwen3 JSON call");
    auto s = parse_tool_call(ChatStyle::Qwen3, "", "{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 2}\"}", {});
    CHECK(s.has_value() && *args_of(*s).get("a")->as_int() == 2, "arguments given as JSON text");
    auto k = parse_tool_call(ChatStyle::Inkling, "get_weather", "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}", {});
    CHECK(k.has_value() && k->name == "get_weather" && *args_of(*k).get("city")->as_string() == "Oslo", "Inkling call");
    auto k2 = parse_tool_call(ChatStyle::Inkling, "lookup", "{\"args\":{}}", {});
    CHECK(k2.has_value() && k2->name == "lookup" && k2->arguments == "{}", "Inkling: name from the message header");
    CHECK(!parse_tool_call(ChatStyle::Inkling, "f", "{broken", {}), "invalid JSON is an error");
    std::printf("    PASS\n");
}

void test_traits_and_render() {
    std::printf("[3] template traits and tool-conversation rendering...\n");
    const TemplateTraits q35 = detect_template_traits(ChatStyle::Qwen35,
        "{%- if enable_thinking is defined and enable_thinking is true %}{{- '<think>\\n' }}<function=");
    CHECK(!q35.think_by_default && q35.xml_tool_calls && !q35.keep_thinking, "Qwen3.5 traits");
    const TemplateTraits bonsai = detect_template_traits(ChatStyle::Qwen35,
        "enable_thinking is defined and enable_thinking is false <function= preserve_thinking is undefined or "
        "preserve_thinking is true Reasoning effort is set to xhigh");
    CHECK(bonsai.think_by_default && bonsai.keep_thinking && bonsai.effort_instructions, "Bonsai traits");

    std::vector<ChatMessage> msgs(3);
    msgs[0].role = "user";
    msgs[0].content = "Weather?";
    msgs[1].role = "assistant";
    msgs[1].tool_calls.push_back({"call_1", "get_weather", "{\"days\":2,\"city\":\"Paris\",\"metric\":true}"});
    msgs[2].role = "tool";
    msgs[2].tool_call_id = "call_1";
    msgs[2].content = "sunny";
    const std::string p = render_chat(ChatStyle::Qwen35, msgs, Reasoning::Off, weather_tools());
    CHECK(p.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"function\": {"),
          "tools in the system prompt");
    CHECK(p.find("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n"
                 "</parameter>\n<parameter=metric>\nTrue\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos,
          "the call in Qwen3.5 XML, Python-style True");
    CHECK(p.ends_with("<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n"), "the result as a user turn, then the opener");
    TemplateTraits b = bonsai;
    b.json_scalar_args = true;
    const std::string pb = render_chat(ChatStyle::Qwen35, msgs, Reasoning::High, weather_tools(), &b);
    CHECK(pb.starts_with("<|im_start|>system\nReasoning effort is set to xhigh."), "Bonsai effort line");
    CHECK(pb.find("<parameter=metric>\ntrue\n</parameter>") != std::string::npos, "json_scalar_args: JSON true");
    const std::string p3 = render_chat(ChatStyle::Qwen3, msgs, Reasoning::Low, weather_tools());
    CHECK(p3.find("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2, \"metric\": true}}\n</tool_call>") !=
              std::string::npos, "Qwen3 JSON call rendering");
    const std::string pi = render_chat(ChatStyle::Inkling, msgs, Reasoning::Off, weather_tools());
    CHECK(pi.starts_with("<|message_system|>tool_declare<|content_xml|>[{\"description\":\"\",\"name\":\"get_weather\""),
          "Inkling tool declaration");
    CHECK(pi.find("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"days\":2,\"metric\":true}}<|end_message|><|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>sunny<|end_message|>") !=
              std::string::npos, "Inkling call and result (name found from tool_call_id)");
    // Qwen4: effort system turn with the tools, <think></think> history, a "tool" turn, "<think>" opener.
    const TemplateTraits q4 = detect_template_traits(ChatStyle::Qwen4, "");
    CHECK(q4.think_by_default && q4.keep_thinking && q4.json_scalar_args && q4.xml_tool_calls, "Qwen4 traits");
    const std::string p4 = render_chat(ChatStyle::Qwen4, msgs, Reasoning::Medium, weather_tools(), &q4);
    CHECK(p4.starts_with("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more "
                         "functions to assist with the user query.\n\nYou are provided with function signatures within "
                         "<tools></tools> XML tags:\n<tools>\n{"), "Qwen4 system turn");
    CHECK(p4.find("}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                  "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
                  "<|im_start|>user\nWeather?<|im_end|>\n") != std::string::npos, "Qwen4 tool help and user turn");
    CHECK(p4.ends_with("<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n"
                       "</parameter>\n<parameter=days>\n2\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n"
                       "</tool_call><|im_end|>\n<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>assistant\n<think>"),
          "Qwen4 call, tool turn and opener");
    const std::string p4off = render_chat(ChatStyle::Qwen4, {msgs[0]}, Reasoning::Off, {}, &q4);
    CHECK(p4off == "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n"
                   "<|im_start|>assistant\n<think></think>", "Qwen4 without thinking");
    std::printf("    PASS\n");
}

void test_reply_parser() {
    const wchar_t* path = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[4] SKIP: Qwen3.5-0.8B-Q8_0.packed not found\n");
        return;
    }
    std::printf("[4] reply parser on real tokens: thinking, answer and a tool call...\n");
    EngineOptions o;
    o.model_path = path;
    o.max_context = 512;
    o.gpu_mode = vk::GpuMode::Off;
    auto e = load_chat_engine(o);
    CHECK(e.has_value(), e ? "" : e.error().message.c_str());
    ChatEngine& eng = **e;
    CHECK(eng.style() == ChatStyle::Qwen35 && eng.template_traits().xml_tool_calls && !eng.template_traits().think_by_default,
          "Qwen3.5 0.8B: style and traits from its template");
    const Tokenizer& tok = eng.tokenizer();
    const auto ids = tok.encode("I should check.\n</think>\n\nLet me look.\n\n<tool_call>\n<function=get_weather>\n"
                                "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call><|im_end|>", true);
    ReplyParser rp(ChatStyle::Qwen35, Reasoning::Low);
    std::string think, text;
    std::vector<ReplyParser::RawToolCall> calls;
    bool tool_seen = false;
    for (int32_t t : ids) {
        auto d = rp.feed(tok, t);
        think += d.thinking;
        text += d.content;
        tool_seen = tool_seen || rp.in_tool_call();
        for (auto& c : d.calls) calls.push_back(c);
    }
    auto f = rp.flush();
    think += f.thinking;
    text += f.content;
    CHECK(think == "I should check.\n", "thinking");
    CHECK(text == "Let me look.\n\n", "answer text stops at the tool call");
    CHECK(tool_seen && !rp.in_tool_call(), "in_tool_call during the call only");
    CHECK(calls.size() == 1, "one tool call");
    auto c = parse_tool_call(ChatStyle::Qwen35, calls[0].name, calls[0].body, weather_tools());
    CHECK(c.has_value() && c->name == "get_weather" && *args_of(*c).get("city")->as_string() == "Paris", "parsed call");
    std::printf("    PASS\n");
}

void test_parallel_engine() {
    const wchar_t* path = model_file(L"Qwen3.5-0.8B-Q8_0.packed");
    if (!std::filesystem::exists(path)) {
        std::printf("[5] SKIP: Qwen3.5-0.8B-Q8_0.packed not found\n");
        return;
    }
    std::printf("[5] parallel requests: five at once (three sequences) == each alone; a stop ends only its own...\n");
    EngineOptions o;
    o.model_path = path;
    o.max_context = 512;
    o.gpu_mode = vk::GpuMode::Off;
    o.draft = "off";
    o.mmproj = "off";
    auto e = load_chat_engine(o);
    CHECK(e.has_value(), e ? "" : e.error().message.c_str());
    ChatEngine& eng = **e;
    const char* prompts[5] = {"Count from one to twenty in words.", "Write a haiku about rain.",
                              "List three uses of copper, one per line.", "Say hello in five languages.",
                              "Describe a cat in two sentences."};
    const size_t K = 20, kStopAt = 5; // request 3 stops itself after 5 tokens
    std::vector<std::vector<int32_t>> ids(5), ref(5), got(5);
    std::vector<std::vector<float>> ref_lp(5), got_lp(5);
    auto params = [](int i, std::vector<TokenLogprob>* lp) {
        SamplerParams sp;
        sp.logprobs_out = lp;
        sp.logprobs_top = 1;
        if (i == 1) { sp.repeat_penalty = 1.3f; sp.repeat_last_n = 32; } // penalties read each request's history
        return sp;
    };
    for (int i = 0; i < 5; ++i) {
        ids[i] = eng.tokenizer().encode(render_chat(eng.style(), {{"user", prompts[i]}}, Reasoning::Off), true);
        std::vector<TokenLogprob> lps;
        eng.clear_state();
        auto r = eng.generate(ids[i], K, params(i, &lps), [&](int32_t t) { ref[i].push_back(t); });
        CHECK(r.has_value(), "reference generate");
        for (const TokenLogprob& x : lps) ref_lp[i].push_back(x.logprob);
    }
    std::mutex mu;
    std::condition_variable cv;
    bool work = false, quit = false;
    CHECK(eng.enable_parallel(3, [&] { std::lock_guard<std::mutex> l(mu); work = true; cv.notify_one(); }),
          "the 0.8B model takes parallel requests");
    std::thread model_thread([&] {
        for (;;) {
            std::unique_lock<std::mutex> l(mu);
            cv.wait(l, [&] { return work || quit; });
            if (!work) return;
            work = false;
            l.unlock();
            while (eng.pump()) {}
        }
    });
    std::vector<std::thread> users;
    std::vector<EngineResult> res(5);
    std::atomic<int> failures{0};
    for (int i = 0; i < 5; ++i)
        users.emplace_back([&, i] {
            std::vector<TokenLogprob> lps;
            auto r = eng.generate(ids[i], K, params(i, &lps), [&](int32_t t) {
                got[i].push_back(t);
                if (i == 3 && got[i].size() == kStopAt) eng.request_stop();
            });
            if (!r) { ++failures; return; }
            res[i] = *r;
            for (const TokenLogprob& x : lps) got_lp[i].push_back(x.logprob);
        });
    for (auto& t : users) t.join();
    {
        std::lock_guard<std::mutex> l(mu);
        quit = true;
    }
    cv.notify_one();
    model_thread.join();
    CHECK(failures == 0, "parallel generate failed");
    float max_d = 0.0f;
    for (int i = 0; i < 5; ++i) {
        if (i == 3) {
            CHECK(got[i].size() == kStopAt && std::equal(got[i].begin(), got[i].end(), ref[i].begin()),
                  "a stopped request ends after the token it stopped on");
            continue;
        }
        CHECK(got[i] == ref[i], "parallel tokens == one request at a time");
        CHECK(res[i].generated_tokens == got[i].size() && res[i].prompt_tokens == ids[i].size(), "result counts");
        CHECK(got_lp[i].size() == ref_lp[i].size(), "one logprob per token");
        for (size_t k = 0; k < got_lp[i].size(); ++k) max_d = (std::max)(max_d, std::fabs(got_lp[i][k] - ref_lp[i][k]));
    }
    CHECK(max_d < 1e-3f, "logprobs match");
    std::printf("    PASS (max logprob difference %.2g)\n", max_d);
}

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== winfer chat tests ===\n");
    test_parse_xml();
    test_parse_json_forms();
    test_traits_and_render();
    test_reply_parser();
    test_parallel_engine();
    std::printf("=== ALL CHAT TESTS PASSED ===\n");
    return 0;
}
