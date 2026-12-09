// Tests for the chat layer: tool-call parsing (Qwen3.5 XML with schema-typed values, Qwen3 JSON, Inkling),
// chat-template trait detection, prompt rendering of tool conversations, and the streaming reply parser
// splitting thinking / answer / tool calls on a real tokenizer (when the Qwen3.5 0.8B model is present).
#include "test_paths.hpp"
#include "app/engine.hpp"
#include "core/json_min.hpp"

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

} // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== winfer chat tests ===\n");
    test_parse_xml();
    test_parse_json_forms();
    test_traits_and_render();
    test_reply_parser();
    std::printf("=== ALL CHAT TESTS PASSED ===\n");
    return 0;
}
