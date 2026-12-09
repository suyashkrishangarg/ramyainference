#include "app/api_compat.hpp"

#include <cstdio>

namespace winfer {
namespace {

std::string str_of(const JsonValue& o, const char* key, const std::string& def = {}) {
    const JsonValue* v = o.get(key);
    return v && v->as_string() ? *v->as_string() : def;
}

std::string q(const std::string& s) { return "\"" + json_escape(s) + "\""; }

JsonValue jv(std::string s) { return JsonValue{std::move(s)}; }

JsonObject text_part(const std::string& t) {
    JsonObject p;
    p["type"] = jv("text");
    p["text"] = jv(t);
    return p;
}

JsonObject image_part(const std::string& url) {
    JsonObject p, iu;
    iu["url"] = jv(url);
    p["type"] = jv("image_url");
    p["image_url"] = JsonValue{iu};
    return p;
}

JsonObject chat_msg(const std::string& role, JsonValue content) {
    JsonObject m;
    m["role"] = jv(role);
    m["content"] = std::move(content);
    return m;
}

JsonObject openai_tool_call(const std::string& id, const std::string& name, const std::string& args) {
    JsonObject fn, c;
    fn["name"] = jv(name);
    fn["arguments"] = jv(args.empty() ? std::string("{}") : args);
    c["id"] = jv(id);
    c["type"] = jv("function");
    c["function"] = JsonValue{fn};
    return c;
}

JsonObject openai_tool(const std::string& name, const JsonValue* desc, const JsonValue* params) {
    JsonObject fn, t;
    fn["name"] = jv(name);
    if (desc && desc->as_string()) fn["description"] = *desc;
    if (params && params->as_object()) fn["parameters"] = *params;
    else {
        JsonObject empty;
        empty["type"] = jv("object");
        empty["properties"] = JsonValue{JsonObject{}};
        fn["parameters"] = JsonValue{empty};
    }
    t["type"] = jv("function");
    t["function"] = JsonValue{fn};
    return t;
}

void copy_if(JsonObject& out, const JsonValue& in, const char* from, const char* to) {
    if (const JsonValue* v = in.get(from); v && !v->is_null()) out[to] = *v;
}

// Anthropic content (a string or a list of blocks) as chat parts. tool_result blocks become tool messages
// (appended to `tool_msgs`), tool_use blocks tool calls, thinking blocks reasoning text.
Result<JsonArray> anthropic_parts(const JsonValue& content, JsonArray& tool_msgs, JsonArray& calls, std::string& thinking) {
    JsonArray parts;
    if (content.as_string()) {
        parts.push_back(JsonValue{text_part(*content.as_string())});
        return parts;
    }
    const JsonArray* blocks = content.as_array();
    if (!blocks) return parts;
    for (const JsonValue& b : *blocks) {
        const std::string type = str_of(b, "type");
        if (type == "text") {
            parts.push_back(JsonValue{text_part(str_of(b, "text"))});
        } else if (type == "image") {
            const JsonValue* src = b.get("source");
            if (!src || str_of(*src, "type") != "base64")
                return fail("images must be sent inline (source type \"base64\"); image URLs are not fetched");
            parts.push_back(JsonValue{image_part("data:" + str_of(*src, "media_type", "image/png") + ";base64," + str_of(*src, "data"))});
        } else if (type == "tool_use") {
            const JsonValue* input = b.get("input");
            calls.push_back(JsonValue{openai_tool_call(str_of(b, "id"), str_of(b, "name"), input ? dump_json(*input) : "{}")});
        } else if (type == "tool_result") {
            JsonArray dummy_calls;
            std::string dummy_think;
            JsonArray inner_tools;
            JsonValue c = b.get("content") ? *b.get("content") : jv("");
            auto inner = anthropic_parts(c, inner_tools, dummy_calls, dummy_think);
            if (!inner) return fail(inner.error().message);
            std::string text;
            JsonArray kept; // text and images of the result
            for (const JsonValue& p : *inner) {
                if (str_of(p, "type") == "text") text += (text.empty() ? "" : "\n") + str_of(p, "text");
                else kept.push_back(p);
            }
            if (const JsonValue* e = b.get("is_error"); e && e->as_bool() && *e->as_bool()) text = "Error: " + text;
            JsonObject m;
            m["role"] = jv("tool");
            m["tool_call_id"] = jv(str_of(b, "tool_use_id"));
            if (kept.empty()) {
                m["content"] = jv(text);
            } else {
                kept.insert(kept.begin(), JsonValue{text_part(text)});
                m["content"] = JsonValue{kept};
            }
            tool_msgs.push_back(JsonValue{m});
        } else if (type == "thinking") {
            thinking += str_of(b, "thinking");
        } else if (type == "redacted_thinking") {
            // nothing readable to keep
        } else if (type == "document") {
            const JsonValue* src = b.get("source");
            if (src && str_of(*src, "type") == "text") parts.push_back(JsonValue{text_part(str_of(*src, "data"))});
            else return fail("only text documents are supported (source type \"text\")");
        } else if (!type.empty()) {
            return fail("unsupported content block type '" + type + "'");
        }
    }
    return parts;
}

// Chat parts back to the simplest content: a string when it is text only.
JsonValue simplify(const JsonArray& parts) {
    std::string t;
    for (const JsonValue& p : parts) {
        if (str_of(p, "type") != "text") return JsonValue{parts};
        t += str_of(p, "text");
    }
    return jv(t);
}

} // namespace

Result<JsonValue> anthropic_to_openai(const JsonValue& in) {
    JsonObject out;
    JsonArray msgs;
    if (const JsonValue* sys = in.get("system")) {
        std::string s;
        if (sys->as_string()) s = *sys->as_string();
        else if (const JsonArray* a = sys->as_array())
            for (const JsonValue& b : *a) s += (s.empty() ? "" : "\n\n") + str_of(b, "text");
        if (!s.empty()) msgs.push_back(JsonValue{chat_msg("system", jv(s))});
    }
    const JsonValue* in_msgs = in.get("messages");
    if (!in_msgs || !in_msgs->as_array() || in_msgs->as_array()->empty()) return fail("'messages' must be a non-empty array");
    for (const JsonValue& m : *in_msgs->as_array()) {
        const std::string role = str_of(m, "role", "user");
        if (role != "user" && role != "assistant") return fail("message role must be \"user\" or \"assistant\", not '" + role + "'");
        JsonArray tool_msgs, calls;
        std::string thinking;
        const JsonValue* c = m.get("content");
        auto parts = anthropic_parts(c ? *c : jv(""), tool_msgs, calls, thinking);
        if (!parts) return fail(parts.error().message);
        // Tool results answer the calls of the assistant turn before; they come before the user's own words.
        for (JsonValue& t : tool_msgs) msgs.push_back(std::move(t));
        if (role == "assistant") {
            JsonObject a = chat_msg("assistant", simplify(*parts));
            if (!thinking.empty()) a["reasoning_content"] = jv(thinking);
            if (!calls.empty()) a["tool_calls"] = JsonValue{calls};
            msgs.push_back(JsonValue{a});
        } else if (!parts->empty() || tool_msgs.empty()) {
            msgs.push_back(JsonValue{chat_msg("user", simplify(*parts))});
        }
    }
    out["messages"] = JsonValue{msgs};
    if (const JsonValue* tools = in.get("tools"); tools && tools->as_array()) {
        JsonArray ts;
        for (const JsonValue& t : *tools->as_array()) {
            const std::string type = str_of(t, "type", "custom");
            if (type != "custom" && !t.get("input_schema")) continue; // Anthropic's server tools (web search, ...)
            ts.push_back(JsonValue{openai_tool(str_of(t, "name"), t.get("description"), t.get("input_schema"))});
        }
        if (!ts.empty()) out["tools"] = JsonValue{ts};
    }
    if (const JsonValue* tc = in.get("tool_choice"); tc && str_of(*tc, "type") == "none") out["tool_choice"] = jv("none");
    // Thinking is off unless the request turns it on, as in Anthropic's API.
    {
        bool think = false;
        if (const JsonValue* th = in.get("thinking")) {
            const std::string t = str_of(*th, "type");
            think = t == "enabled" || t == "adaptive";
        }
        JsonObject kw;
        kw["enable_thinking"] = JsonValue{think};
        out["chat_template_kwargs"] = JsonValue{kw};
    }
    copy_if(out, in, "stop_sequences", "stop");
    for (const char* k : {"max_tokens", "temperature", "top_p", "top_k", "stream", "model"}) copy_if(out, in, k, k);
    return JsonValue{out};
}

Result<JsonValue> responses_to_openai(const JsonValue& in, const JsonArray* history) {
    JsonObject out;
    JsonArray msgs;
    const std::string instructions = str_of(in, "instructions");
    if (!instructions.empty()) msgs.push_back(JsonValue{chat_msg("system", jv(instructions))});
    if (history)
        for (const JsonValue& m : *history)
            if (str_of(m, "role") != "system") msgs.push_back(m); // the earlier instructions do not carry over
    const JsonValue* input = in.get("input");
    if (!input) return fail("'input' is required");
    if (input->as_string()) {
        msgs.push_back(JsonValue{chat_msg("user", *input)});
    } else if (const JsonArray* items = input->as_array()) {
        std::string pending_reasoning; // a reasoning item belongs to the assistant turn after it
        auto assistant = [&]() -> JsonObject& {
            // Function calls and the text before them form one assistant turn.
            if (msgs.empty() || str_of(msgs.back(), "role") != "assistant") msgs.push_back(JsonValue{chat_msg("assistant", jv(""))});
            JsonObject& a = std::get<JsonObject>(msgs.back().data);
            if (!pending_reasoning.empty()) {
                a["reasoning_content"] = jv(pending_reasoning);
                pending_reasoning.clear();
            }
            return a;
        };
        for (const JsonValue& it : *items) {
            const std::string type = str_of(it, "type", it.get("role") ? "message" : "");
            if (type == "message") {
                std::string role = str_of(it, "role", "user");
                if (role == "developer") role = "system";
                const JsonValue* c = it.get("content");
                JsonValue content = c ? *c : jv("");
                if (const JsonArray* parts = content.as_array()) {
                    JsonArray conv;
                    for (const JsonValue& p : *parts) {
                        const std::string pt = str_of(p, "type");
                        if (pt == "input_text" || pt == "output_text" || pt == "text") conv.push_back(JsonValue{text_part(str_of(p, "text"))});
                        else if (pt == "input_image") {
                            const std::string url = str_of(p, "image_url");
                            if (url.empty()) return fail("input_image needs an inline image_url (data:image/png;base64,...)");
                            conv.push_back(JsonValue{image_part(url)});
                        } else if (pt == "refusal") conv.push_back(JsonValue{text_part(str_of(p, "refusal"))});
                        else return fail("unsupported content part type '" + pt + "'");
                    }
                    content = simplify(conv);
                }
                if (role == "assistant") {
                    JsonObject& a = assistant();
                    const std::string prev = str_of(JsonValue{a}, "content");
                    if (content.as_string()) a["content"] = jv(prev + *content.as_string());
                    else a["content"] = content;
                } else {
                    msgs.push_back(JsonValue{chat_msg(role, content)});
                }
            } else if (type == "function_call") {
                JsonObject& a = assistant();
                JsonArray calls;
                if (const JsonValue* tc = a.count("tool_calls") ? &a["tool_calls"] : nullptr; tc && tc->as_array()) calls = *tc->as_array();
                calls.push_back(JsonValue{openai_tool_call(str_of(it, "call_id"), str_of(it, "name"), str_of(it, "arguments"))});
                a["tool_calls"] = JsonValue{calls};
            } else if (type == "function_call_output") {
                JsonObject m;
                m["role"] = jv("tool");
                m["tool_call_id"] = jv(str_of(it, "call_id"));
                const JsonValue* o = it.get("output");
                if (o && o->as_string()) m["content"] = *o;
                else if (o && o->as_array()) {
                    std::string t;
                    for (const JsonValue& p : *o->as_array()) t += str_of(p, "text");
                    m["content"] = jv(t);
                } else m["content"] = jv(o ? dump_json(*o) : "");
                msgs.push_back(JsonValue{m});
            } else if (type == "reasoning") {
                for (const char* key : {"content", "summary"}) {
                    if (const JsonValue* c = it.get(key); c && c->as_array()) {
                        for (const JsonValue& p : *c->as_array()) pending_reasoning += str_of(p, "text");
                        if (!pending_reasoning.empty()) break;
                    }
                }
            } else if (type == "item_reference") {
                return fail("item_reference inputs are not supported; send the items themselves or use previous_response_id");
            } else {
                return fail("unsupported input item type '" + type + "'");
            }
        }
    } else {
        return fail("'input' must be a string or a list of items");
    }
    if (msgs.empty()) return fail("'input' is empty");
    out["messages"] = JsonValue{msgs};
    if (const JsonValue* tools = in.get("tools"); tools && tools->as_array()) {
        JsonArray ts;
        for (const JsonValue& t : *tools->as_array()) {
            if (str_of(t, "type", "function") != "function") continue; // hosted tools (web search, ...) are not available
            ts.push_back(JsonValue{openai_tool(str_of(t, "name"), t.get("description"), t.get("parameters"))});
        }
        if (!ts.empty()) out["tools"] = JsonValue{ts};
    }
    if (const JsonValue* tc = in.get("tool_choice"); tc && tc->as_string() && *tc->as_string() == "none") out["tool_choice"] = jv("none");
    if (const JsonValue* r = in.get("reasoning")) {
        const std::string effort = str_of(*r, "effort");
        if (!effort.empty()) out["reasoning_effort"] = jv(effort);
    }
    if (const JsonValue* t = in.get("text")) {
        if (const JsonValue* f = t->get("format")) {
            const std::string ft = str_of(*f, "type");
            JsonObject rf;
            if (ft == "json_schema") {
                JsonObject js;
                if (const JsonValue* sc = f->get("schema")) js["schema"] = *sc;
                js["name"] = jv(str_of(*f, "name", "response"));
                rf["type"] = jv("json_schema");
                rf["json_schema"] = JsonValue{js};
                out["response_format"] = JsonValue{rf};
            } else if (ft == "json_object") {
                rf["type"] = jv("json_object");
                out["response_format"] = JsonValue{rf};
            }
        }
    }
    copy_if(out, in, "max_output_tokens", "max_tokens");
    for (const char* k : {"temperature", "top_p", "top_k", "stream", "model", "stop", "seed"}) copy_if(out, in, k, k);
    JsonObject echo;
    for (const char* k : {"instructions", "max_output_tokens", "previous_response_id", "temperature", "top_p", "tools",
                          "tool_choice", "metadata", "reasoning", "text", "store"})
        copy_if(echo, in, k, k);
    out["_echo"] = JsonValue{echo};
    return JsonValue{out};
}

namespace {

const char* anthropic_stop_reason(const AltReply& r) {
    if (r.finish == "length") return "max_tokens";
    if (r.finish == "tool_calls") return "tool_use";
    if (!r.stop_sequence.empty()) return "stop_sequence";
    return "end_turn";
}

std::string anthropic_usage(const AltReply& r) {
    return "{\"input_tokens\":" + std::to_string(r.input_tokens - r.cached_tokens) +
           ",\"cache_read_input_tokens\":" + std::to_string(r.cached_tokens) +
           ",\"cache_creation_input_tokens\":0,\"output_tokens\":" + std::to_string(r.output_tokens) + "}";
}

std::string tool_input(const std::string& args) {
    if (args.empty()) return "{}";
    auto j = parse_json(args);
    return j && j->as_object() ? args : "{}";
}

std::string responses_usage(const AltReply& r) {
    return "{\"input_tokens\":" + std::to_string(r.input_tokens) + ",\"input_tokens_details\":{\"cached_tokens\":" +
           std::to_string(r.cached_tokens) + "},\"output_tokens\":" + std::to_string(r.output_tokens) +
           ",\"output_tokens_details\":{\"reasoning_tokens\":" + std::to_string(r.reasoning_tokens) +
           "},\"total_tokens\":" + std::to_string(r.input_tokens + r.output_tokens) + "}";
}

std::string reasoning_item(const std::string& id, const std::string& text) {
    return "{\"id\":" + q(id) + ",\"type\":\"reasoning\",\"summary\":[],\"content\":[{\"type\":\"reasoning_text\",\"text\":" +
           q(text) + "}]}";
}
std::string text_part_json(const std::string& text) {
    return "{\"type\":\"output_text\",\"text\":" + q(text) + ",\"annotations\":[],\"logprobs\":[]}";
}
std::string message_item(const std::string& id, const std::string& text, const char* status) {
    return "{\"id\":" + q(id) + ",\"type\":\"message\",\"status\":\"" + status + "\",\"role\":\"assistant\",\"content\":[" +
           (status[0] == 'i' ? std::string() : text_part_json(text)) + "]}";
}
std::string call_item(const std::string& id, const ToolCall& c, const char* status, bool with_args) {
    return "{\"id\":" + q(id) + ",\"type\":\"function_call\",\"status\":\"" + status + "\",\"call_id\":" + q(c.id) +
           ",\"name\":" + q(c.name) + ",\"arguments\":" + q(with_args ? c.arguments : std::string()) + "}";
}

// The Responses object around `output` (a JSON array body without brackets).
std::string response_object(const std::string& id, const std::string& model, long long created, const char* status,
                            const std::string& output, const AltReply* r, const JsonValue* echo) {
    auto e = [&](const char* k, const char* def) {
        const JsonValue* v = echo ? echo->get(k) : nullptr;
        return v ? dump_json(*v) : std::string(def);
    };
    std::string j = "{\"id\":" + q(id) + ",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
                    ",\"status\":\"" + status + "\",\"model\":" + q(model) + ",\"output\":[" + output + "]";
    j += ",\"error\":null,\"incomplete_details\":";
    j += (r && r->finish == "length") ? "{\"reason\":\"max_output_tokens\"}" : "null";
    j += ",\"instructions\":" + e("instructions", "null") + ",\"max_output_tokens\":" + e("max_output_tokens", "null") +
         ",\"previous_response_id\":" + e("previous_response_id", "null") + ",\"temperature\":" + e("temperature", "null") +
         ",\"top_p\":" + e("top_p", "null") + ",\"tools\":" + e("tools", "[]") + ",\"tool_choice\":" + e("tool_choice", "\"auto\"") +
         ",\"parallel_tool_calls\":true,\"metadata\":" + e("metadata", "{}") + ",\"reasoning\":" + e("reasoning", "null") +
         ",\"text\":" + e("text", "{\"format\":{\"type\":\"text\"}}") + ",\"store\":" + e("store", "true");
    j += ",\"usage\":" + (r ? responses_usage(*r) : std::string("null")) + "}";
    return j;
}

} // namespace

std::string alt_reply_json(AltApi api, const std::string& id, const std::string& model, long long created,
                           const AltReply& r, const JsonValue* echo) {
    if (api == AltApi::Anthropic) {
        std::string content;
        auto add = [&](const std::string& b) { content += (content.empty() ? "" : ",") + b; };
        if (!r.thinking.empty()) add("{\"type\":\"thinking\",\"thinking\":" + q(r.thinking) + ",\"signature\":\"\"}");
        if (!r.text.empty() || r.calls.empty()) add("{\"type\":\"text\",\"text\":" + q(r.text) + "}");
        for (const ToolCall& c : r.calls)
            add("{\"type\":\"tool_use\",\"id\":" + q(c.id) + ",\"name\":" + q(c.name) + ",\"input\":" + tool_input(c.arguments) + "}");
        return "{\"id\":" + q(id) + ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" + q(model) + ",\"content\":[" +
               content + "],\"stop_reason\":\"" + anthropic_stop_reason(r) + "\",\"stop_sequence\":" +
               (r.stop_sequence.empty() ? std::string("null") : q(r.stop_sequence)) + ",\"usage\":" + anthropic_usage(r) + "}";
    }
    std::string output;
    auto add = [&](const std::string& b) { output += (output.empty() ? "" : ",") + b; };
    if (!r.thinking.empty()) add(reasoning_item("rs_" + id + "_0", r.thinking));
    if (!r.text.empty() || r.calls.empty()) add(message_item("msg_" + id + "_1", r.text, "completed"));
    for (size_t i = 0; i < r.calls.size(); ++i) add(call_item("fc_" + id + "_" + std::to_string(i + 2), r.calls[i], "completed", true));
    return response_object(id, model, created, r.finish == "length" ? "incomplete" : "completed", output, &r, echo);
}

std::string alt_error_json(AltApi api, int code, const std::string& msg) {
    if (api == AltApi::Anthropic) {
        const char* type = code == 404 ? "not_found_error" : code == 503 ? "overloaded_error" : code >= 500 ? "api_error"
                                                                                                         : "invalid_request_error";
        return "{\"type\":\"error\",\"error\":{\"type\":\"" + std::string(type) + "\",\"message\":" + q(msg) + "}}";
    }
    return "{\"error\":{\"message\":" + q(msg) + ",\"type\":\"" + (code >= 500 ? "server_error" : "invalid_request_error") +
           "\",\"param\":null,\"code\":null}}";
}

JsonValue alt_assistant_message(const AltReply& r) {
    JsonObject a = chat_msg("assistant", jv(r.text));
    if (!r.thinking.empty()) a["reasoning_content"] = jv(r.thinking);
    if (!r.calls.empty()) {
        JsonArray calls;
        for (const ToolCall& c : r.calls) calls.push_back(JsonValue{openai_tool_call(c.id, c.name, c.arguments)});
        a["tool_calls"] = JsonValue{calls};
    }
    return JsonValue{a};
}

AltStream::AltStream(AltApi api, std::string id, std::string model, long long created, const JsonValue* echo,
                     std::function<void(const std::string&)> send)
    : api_(api), id_(std::move(id)), model_(std::move(model)), created_(created), echo_(echo), send_(std::move(send)) {}

void AltStream::event(const std::string& type, const std::string& json) {
    if (api_ == AltApi::Responses) {
        // {"type": ..., "sequence_number": n, <fields>}
        std::string j = "{\"type\":" + q(type) + ",\"sequence_number\":" + std::to_string(seq_++);
        if (json.size() > 2) j += "," + json.substr(1);
        else j += "}";
        send_("event: " + type + "\ndata: " + j + "\n\n");
    } else {
        send_("event: " + type + "\ndata: {\"type\":" + q(type) + (json.size() > 2 ? "," + json.substr(1) : "}") + "\n\n");
    }
}

void AltStream::start(size_t input_tokens) {
    if (api_ == AltApi::Anthropic) {
        event("message_start", "{\"message\":{\"id\":" + q(id_) + ",\"type\":\"message\",\"role\":\"assistant\",\"model\":" +
                                   q(model_) + ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":" +
                                   std::to_string(input_tokens) + ",\"output_tokens\":0}}}");
        event("ping", "{}");
    } else {
        const std::string r = response_object(id_, model_, created_, "in_progress", "", nullptr, echo_);
        event("response.created", "{\"response\":" + r + "}");
        event("response.in_progress", "{\"response\":" + r + "}");
    }
}

void AltStream::open(Block b) {
    if (open_ == b) return;
    close();
    open_ = b;
    index_ = next_index_++;
    cur_.clear();
    const std::string idx = std::to_string(index_);
    if (api_ == AltApi::Anthropic) {
        event("content_block_start", "{\"index\":" + idx + ",\"content_block\":" +
                                         (b == Block::Thinking ? "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"
                                                               : "{\"type\":\"text\",\"text\":\"\"}") + "}");
        return;
    }
    if (b == Block::Thinking) {
        event("response.output_item.added", "{\"output_index\":" + idx + ",\"item\":{\"id\":" + q("rs_" + id_ + "_" + idx) +
                                                ",\"type\":\"reasoning\",\"summary\":[],\"content\":[]}}");
        event("response.content_part.added", "{\"item_id\":" + q("rs_" + id_ + "_" + idx) + ",\"output_index\":" + idx +
                                                 ",\"content_index\":0,\"part\":{\"type\":\"reasoning_text\",\"text\":\"\"}}");
    } else {
        const std::string mid = "msg_" + id_ + "_" + idx;
        event("response.output_item.added", "{\"output_index\":" + idx + ",\"item\":" + message_item(mid, "", "in_progress") + "}");
        event("response.content_part.added", "{\"item_id\":" + q(mid) + ",\"output_index\":" + idx +
                                                 ",\"content_index\":0,\"part\":" + text_part_json("") + "}");
    }
}

void AltStream::close() {
    if (open_ == Block::None) return;
    const std::string idx = std::to_string(index_);
    if (api_ == AltApi::Anthropic) {
        if (open_ == Block::Thinking) event("content_block_delta", "{\"index\":" + idx + ",\"delta\":{\"type\":\"signature_delta\",\"signature\":\"\"}}");
        event("content_block_stop", "{\"index\":" + idx + "}");
    } else if (open_ == Block::Thinking) {
        const std::string rid = "rs_" + id_ + "_" + idx;
        const std::string head = "{\"item_id\":" + q(rid) + ",\"output_index\":" + idx + ",\"content_index\":0";
        event("response.reasoning_text.done", head + ",\"text\":" + q(cur_) + "}");
        event("response.content_part.done", head + ",\"part\":{\"type\":\"reasoning_text\",\"text\":" + q(cur_) + "}}");
        items_.push_back(reasoning_item(rid, cur_));
        event("response.output_item.done", "{\"output_index\":" + idx + ",\"item\":" + items_.back() + "}");
    } else {
        const std::string mid = "msg_" + id_ + "_" + idx;
        const std::string head = "{\"item_id\":" + q(mid) + ",\"output_index\":" + idx + ",\"content_index\":0";
        event("response.output_text.done", head + ",\"text\":" + q(cur_) + ",\"logprobs\":[]}");
        event("response.content_part.done", head + ",\"part\":" + text_part_json(cur_) + "}");
        items_.push_back(message_item(mid, cur_, "completed"));
        event("response.output_item.done", "{\"output_index\":" + idx + ",\"item\":" + items_.back() + "}");
    }
    open_ = Block::None;
}

void AltStream::thinking(const std::string& d) {
    if (d.empty()) return;
    open(Block::Thinking);
    cur_ += d;
    const std::string idx = std::to_string(index_);
    if (api_ == AltApi::Anthropic)
        event("content_block_delta", "{\"index\":" + idx + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":" + q(d) + "}}");
    else
        event("response.reasoning_text.delta", "{\"item_id\":" + q("rs_" + id_ + "_" + idx) + ",\"output_index\":" + idx +
                                                   ",\"content_index\":0,\"delta\":" + q(d) + "}");
}

void AltStream::text(const std::string& d) {
    if (d.empty()) return;
    open(Block::Text);
    cur_ += d;
    const std::string idx = std::to_string(index_);
    if (api_ == AltApi::Anthropic)
        event("content_block_delta", "{\"index\":" + idx + ",\"delta\":{\"type\":\"text_delta\",\"text\":" + q(d) + "}}");
    else
        event("response.output_text.delta", "{\"item_id\":" + q("msg_" + id_ + "_" + idx) + ",\"output_index\":" + idx +
                                                ",\"content_index\":0,\"delta\":" + q(d) + ",\"logprobs\":[]}");
}

void AltStream::tool_call(const ToolCall& c) {
    close();
    const std::string idx = std::to_string(next_index_++);
    if (api_ == AltApi::Anthropic) {
        event("content_block_start", "{\"index\":" + idx + ",\"content_block\":{\"type\":\"tool_use\",\"id\":" + q(c.id) +
                                         ",\"name\":" + q(c.name) + ",\"input\":{}}}");
        event("content_block_delta", "{\"index\":" + idx + ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":" +
                                         q(tool_input(c.arguments)) + "}}");
        event("content_block_stop", "{\"index\":" + idx + "}");
        return;
    }
    const std::string fid = "fc_" + id_ + "_" + idx;
    event("response.output_item.added", "{\"output_index\":" + idx + ",\"item\":" + call_item(fid, c, "in_progress", false) + "}");
    const std::string head = "{\"item_id\":" + q(fid) + ",\"output_index\":" + idx;
    event("response.function_call_arguments.delta", head + ",\"delta\":" + q(c.arguments) + "}");
    event("response.function_call_arguments.done", head + ",\"name\":" + q(c.name) + ",\"arguments\":" + q(c.arguments) + "}");
    items_.push_back(call_item(fid, c, "completed", true));
    event("response.output_item.done", "{\"output_index\":" + idx + ",\"item\":" + items_.back() + "}");
}

void AltStream::finish(const AltReply& r) {
    if (api_ == AltApi::Responses && items_.empty() && open_ == Block::None) open(Block::Text); // an empty answer still has a message
    close();
    if (api_ == AltApi::Anthropic) {
        if (next_index_ == 0) { // an empty answer still has one text block
            event("content_block_start", "{\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
            event("content_block_stop", "{\"index\":0}");
        }
        event("message_delta", "{\"delta\":{\"stop_reason\":\"" + std::string(anthropic_stop_reason(r)) + "\",\"stop_sequence\":" +
                                   (r.stop_sequence.empty() ? std::string("null") : q(r.stop_sequence)) + "},\"usage\":" +
                                   anthropic_usage(r) + "}");
        event("message_stop", "{}");
        return;
    }
    std::string output;
    for (const std::string& it : items_) output += (output.empty() ? "" : ",") + it;
    const bool incomplete = r.finish == "length";
    event(incomplete ? "response.incomplete" : "response.completed",
          "{\"response\":" + response_object(id_, model_, created_, incomplete ? "incomplete" : "completed", output, &r, echo_) + "}");
}

void AltStream::error(const std::string& msg) {
    if (api_ == AltApi::Anthropic) event("error", "{\"error\":{\"type\":\"api_error\",\"message\":" + q(msg) + "}}");
    else event("error", "{\"code\":\"server_error\",\"message\":" + q(msg) + ",\"param\":null}");
}

} // namespace winfer
