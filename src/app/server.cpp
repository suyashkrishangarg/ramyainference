// OpenAI-compatible HTTP server with a built-in chat web page (ARCHITECTURE.md §15, Slice 6).
//
//   ramyainfer serve -m <model> [--host 127.0.0.1] [--port 8080] [--ctx 4096] [-t threads] [--speculate]
//   ramyainfer web   [-m <model>]          same, and opens the chat page in the browser
//
// Endpoints (llama-server compatible where they overlap):
//   GET  /                       llama.cpp's chat web UI (third_party/llama-ui), served gzipped
//   GET  /lite                   our small single-file chat page
//   GET  /health, /v1/health     {"status":"ok"}
//   GET  /v1/models              the loaded model
//   GET  /props                  model, context size, chat template (llama-server layout)
//   GET  /slots                  one slot; is_processing while generating
//   DELETE /v1/stream            stops the reply being generated (the web UI's Stop button)
//   POST /v1/chat/completions    messages -> reply; "stream": true for Server-Sent Events.
//                                Thinking goes to "reasoning_content", the answer to "content".
//                                Thinking control: "reasoning_effort": none|low|medium|high, or
//                                "chat_template_kwargs": {"enable_thinking": bool}.
//   POST /v1/completions         raw prompt -> text
//   POST /tokenize, /detokenize  {"content": "..."} <-> {"tokens": [...]}
// Each connection gets a thread; generation is serialized on the one model instance. Closing the connection
// stops generation. Tools/function calling are not supported ("tools" in a request is ignored).

#include "app/server.hpp"

#include "app/engine.hpp"
#include "app/model_store.hpp"
#include "app/ui_assets.hpp"
#include "core/json_min.hpp"
#include "core/sampling.hpp"
#include "platform/os.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <shellapi.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SOCKET = int;
#define INVALID_SOCKET (-1)
#define SD_BOTH SHUT_RDWR
inline int closesocket(SOCKET s) { return ::close(s); }
inline int WSAGetLastError() { return errno; }
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace winfer {

namespace {

#include "webui_html.inc" // kWebUiHtml[] (generated from src/app/webui/index.html at configure time)

bool send_all(SOCKET s, std::string_view data) {
    while (!data.empty()) {
        const int n = send(s, data.data(), static_cast<int>((std::min)(data.size(), size_t(1) << 20)), 0);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

void send_response(SOCKET s, int code, const char* status, std::string_view body,
                   const char* ctype = "application/json") {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + status + "\r\n";
    h += std::string("Content-Type: ") + ctype + "\r\n";
    h += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    h += "Access-Control-Allow-Origin: *\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    send_all(s, h);
    send_all(s, body);
}

void send_error(SOCKET s, int code, const char* status, const std::string& msg) {
    send_response(s, code, status, "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}");
}

struct HttpRequest {
    std::string method, path, body;
    bool accept_gzip = false;
    std::string if_none_match;
};

bool read_request(SOCKET s, HttpRequest& req) {
    std::string buf;
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20) && hdr_end == std::string::npos) return false;
    }
    const std::string head = buf.substr(0, hdr_end);
    const size_t sp1 = head.find(' ');
    const size_t sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = head.substr(0, sp1);
    req.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t content_length = 0;
    size_t pos = head.find("\r\n");
    while (pos != std::string::npos && pos < head.size()) {
        const size_t next = head.find("\r\n", pos + 2);
        std::string line = head.substr(pos + 2, (next == std::string::npos ? head.size() : next) - pos - 2);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = line.substr(0, colon);
            for (auto& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            const size_t vb = line.find_first_not_of(' ', colon + 1);
            const std::string val = (vb == std::string::npos) ? std::string() : line.substr(vb);
            if (key == "content-length") content_length = static_cast<size_t>(std::strtoull(val.c_str(), nullptr, 10));
            else if (key == "accept-encoding") req.accept_gzip = val.find("gzip") != std::string::npos;
            else if (key == "if-none-match") req.if_none_match = val;
        }
        pos = next;
    }
    if (content_length > (64u << 20)) return false;
    req.body = buf.substr(hdr_end + 4);
    while (req.body.size() < content_length) {
        const int n = recv(s, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, static_cast<size_t>(n));
    }
    req.body.resize(content_length);
    return true;
}

std::string get_str(const JsonValue& v, const char* key, const std::string& def = "") {
    const JsonValue* x = v.get(key);
    return (x && x->as_string()) ? *x->as_string() : def;
}
double get_num(const JsonValue& v, const char* key, double def) {
    const JsonValue* x = v.get(key);
    if (!x) return def;
    if (auto d = x->as_double()) return *d;
    return def;
}
bool has_num(const JsonValue& v, const char* key) {
    const JsonValue* x = v.get(key);
    return x && x->as_double().has_value();
}
bool get_bool(const JsonValue& v, const char* key, bool def) {
    const JsonValue* x = v.get(key);
    if (!x) return def;
    if (auto b = x->as_bool()) return *b;
    return def;
}

std::string content_text(const JsonValue& m, const char* key) {
    std::string content;
    if (const JsonValue* c = m.get(key)) {
        if (c->as_string()) {
            content = *c->as_string();
        } else if (const JsonArray* parts = c->as_array()) { // [{type:"text", text:"..."}]
            for (const JsonValue& part : *parts) content += get_str(part, "text");
        }
    }
    return content;
}

std::vector<std::string> get_stops(const JsonValue& req) {
    std::vector<std::string> stops;
    if (const JsonValue* st = req.get("stop")) {
        if (st->as_string()) stops.push_back(*st->as_string());
        else if (const JsonArray* a = st->as_array())
            for (const JsonValue& v : *a) if (v.as_string() && !v.as_string()->empty()) stops.push_back(*v.as_string());
    }
    return stops;
}

long long unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

const char* style_name(ChatStyle s) {
    switch (s) {
    case ChatStyle::Qwen3: return "chatml-qwen3";
    case ChatStyle::Qwen35: return "chatml-qwen3.5";
    case ChatStyle::Inkling: return "inkling2";
    }
    return "chatml";
}

// Runs model work on the thread that loaded the model. The compute pool pins that thread to the first P-core
// and makes it worker 0 of every parallel kernel; on any other thread decode runs ~2.5x slower (measured:
// 22 vs 53 tokens/s, Qwen3-0.6B, i5-13420H).
class ModelThread {
public:
    void run(std::function<void()> fn) { // from a connection thread; returns when fn has run
        std::packaged_task<void()> task(std::move(fn));
        std::future<void> done = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mu_);
            jobs_.push_back(std::move(task));
        }
        cv_.notify_one();
        done.wait();
    }
    [[noreturn]] void serve_forever() { // on the model's thread
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return !jobs_.empty(); });
                task = std::move(jobs_.front());
                jobs_.pop_front();
            }
            task();
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> jobs_;
};

struct ServerState {
    ChatEngine* engine = nullptr;
    ModelThread model_thread;
    std::string model_id;
    std::atomic<uint64_t> req_counter{0};
    std::mutex engine_mu;          // one generation (or tokenizer call) at a time
    std::atomic<bool> busy{false}; // a generation is running (for /slots and Stop)
    std::atomic<bool> end_reasoning{false}; // "Skip reasoning": close the thinking and answer now
};

// Text that closes a thinking block, as the model itself would write it.
const char* reasoning_close(ChatStyle style) {
    return style == ChatStyle::Inkling ? "<|end_message|><|message_model|><|content_text|>" : "\n</think>\n\n";
}

// Thinking requested by the client; otherwise what the model's own template does by default.
Reasoning request_reasoning(const JsonValue& body, ChatStyle style) {
    Reasoning r = (style == ChatStyle::Qwen35) ? Reasoning::Off
                : (style == ChatStyle::Inkling) ? Reasoning::High : Reasoning::Low;
    if (const JsonValue* kw = body.get("chat_template_kwargs")) {
        if (const JsonValue* et = kw->get("enable_thinking"); et && et->as_bool())
            r = *et->as_bool() ? (r == Reasoning::Off ? Reasoning::Low : r) : Reasoning::Off;
        if (const JsonValue* re = kw->get("reasoning_effort"); re && re->as_string()) {
            Reasoning x;
            if (parse_reasoning(*re->as_string(), x)) r = x;
        }
    }
    if (const JsonValue* et = body.get("enable_thinking"); et && et->as_bool())
        r = *et->as_bool() ? (r == Reasoning::Off ? Reasoning::Low : r) : Reasoning::Off;
    const std::string eff = get_str(body, "reasoning_effort");
    if (eff == "minimal") r = Reasoning::Low;
    else if (!eff.empty()) { Reasoning x; if (parse_reasoning(eff, x)) r = x; }
    return r;
}

void handle_generate(SOCKET s, ServerState& st, const HttpRequest& req, bool chat) {
    auto jr = parse_json(req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return; }
    const JsonValue& body = *jr;
    std::lock_guard<std::mutex> lock(st.engine_mu);
    struct BusyFlag {
        std::atomic<bool>& b;
        explicit BusyFlag(std::atomic<bool>& x) : b(x) { b = true; }
        ~BusyFlag() { b = false; }
    } busy_flag(st.busy);
    ChatEngine& engine = *st.engine;
    const Tokenizer& tok = engine.tokenizer();
    const ChatStyle style = engine.style();

    std::string prompt;
    Reasoning reasoning = Reasoning::Off;
    if (chat) {
        const JsonValue* msgs = body.get("messages");
        if (!msgs || !msgs->as_array() || msgs->as_array()->empty()) {
            send_error(s, 400, "Bad Request", "'messages' must be a non-empty array");
            return;
        }
        std::vector<ChatMessage> cm;
        for (const JsonValue& m : *msgs->as_array()) {
            ChatMessage x;
            x.role = get_str(m, "role", "user");
            x.content = content_text(m, "content");
            x.reasoning = content_text(m, "reasoning_content");
            cm.push_back(std::move(x));
        }
        reasoning = request_reasoning(body, style);
        prompt = render_chat(style, cm, reasoning);
    } else {
        prompt = get_str(body, "prompt");
        if (prompt.empty()) { send_error(s, 400, "Bad Request", "'prompt' must be a non-empty string"); return; }
    }

    SamplerParams sp;
    sp.temperature = static_cast<float>(get_num(body, "temperature", chat ? 0.7 : 0.0));
    sp.top_p = static_cast<float>(get_num(body, "top_p", chat ? 0.8 : 0.95));
    sp.top_k = static_cast<uint32_t>(get_num(body, "top_k", chat ? 20 : 40));
    sp.min_p = static_cast<float>(get_num(body, "min_p", chat ? 0.0 : 0.05));
    sp.seed = has_num(body, "seed") ? static_cast<uint64_t>(get_num(body, "seed", 0))
                                    : static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const bool stream = get_bool(body, "stream", false);
    const bool per_token_timings = get_bool(body, "timings_per_token", false); // llama-server extensions
    const bool return_progress = get_bool(body, "return_progress", false);
    bool include_usage = false;
    if (const JsonValue* so = body.get("stream_options")) include_usage = get_bool(*so, "include_usage", false);
    const std::vector<std::string> stops = get_stops(body);

    std::vector<int32_t> ids = tok.encode(prompt, true);
    if (ids.empty()) { send_error(s, 400, "Bad Request", "prompt tokenized to nothing"); return; }
    const size_t ctx = engine.context();
    if (ids.size() + 1 >= ctx) {
        send_error(s, 400, "Bad Request", "the conversation (" + std::to_string(ids.size()) +
                   " tokens) does not fit the context window of " + std::to_string(ctx) + " tokens");
        return;
    }
    size_t max_tokens = static_cast<size_t>(get_num(body, "max_completion_tokens", get_num(body, "max_tokens", get_num(body, "n_predict", -1))));
    if (get_num(body, "max_completion_tokens", get_num(body, "max_tokens", get_num(body, "n_predict", -1))) < 0) max_tokens = ctx;
    max_tokens = (std::max)(size_t(1), (std::min)(max_tokens, ctx - ids.size() - 1));

    const std::string id = std::string(chat ? "chatcmpl-" : "cmpl-") + std::to_string(++st.req_counter);
    const long long created = unix_now();
    std::string text, thinking;
    size_t emitted = 0;      // bytes of `text` already streamed
    bool stopped_by_string = false;
    bool client_gone = false;

    if (stream) {
        send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    }
    auto chunk_head = [&] {
        return "{\"id\":\"" + id + "\",\"object\":\"" + (chat ? "chat.completion.chunk" : "text_completion") +
               "\",\"created\":" + std::to_string(created) + ",\"model\":\"" + json_escape(st.model_id) + "\",\"choices\":[{\"index\":0,";
    };
    // Live timings for clients that ask for them (llama-server's "timings_per_token"): prompt time is measured
    // to the first token; the exact numbers (incl. reused prompt tokens) come in the last chunk.
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();
    clock::time_point t_first{};
    size_t n_generated = 0;
    auto ms_since = [](clock::time_point a) { return std::chrono::duration<double, std::milli>(clock::now() - a).count(); };
    auto live_timings = [&]() -> std::string {
        if (!per_token_timings || n_generated == 0) return {};
        const double p_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
        const double d_ms = ms_since(t_first);
        char b[320];
        std::snprintf(b, sizeof(b),
                      ",\"timings\":{\"cache_n\":0,\"prompt_n\":%zu,\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,"
                      "\"predicted_n\":%zu,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f}",
                      ids.size(), p_ms, p_ms > 0 ? 1000.0 * static_cast<double>(ids.size()) / p_ms : 0.0, n_generated,
                      d_ms, (n_generated > 1 && d_ms > 0) ? 1000.0 * static_cast<double>(n_generated - 1) / d_ms : 0.0);
        return b;
    };
    auto chunk_json = [&](const std::string& delta, const std::string& think_delta, const char* finish) {
        std::string j = chunk_head();
        if (chat) {
            j += "\"delta\":{";
            bool any = false;
            if (!think_delta.empty()) { j += "\"reasoning_content\":\"" + json_escape(think_delta) + "\""; any = true; }
            if (!delta.empty() || !any) { if (any) j += ","; j += "\"content\":\"" + json_escape(delta) + "\""; }
            j += "}";
        } else {
            j += "\"text\":\"" + json_escape(delta) + "\"";
        }
        j += std::string(",\"finish_reason\":") + (finish ? std::string("\"") + finish + "\"" : "null") + "}]";
        if (!finish) j += live_timings();
        return j + "}";
    };
    auto sse = [&](const std::string& json) {
        if (client_gone) return;
        if (!send_all(s, "data: " + json + "\n\n")) {
            client_gone = true;
            engine.request_stop();
        }
    };
    auto progress = [&](size_t processed, double ms) {
        if (!return_progress) return std::string();
        char b[160];
        std::snprintf(b, sizeof(b), ",\"prompt_progress\":{\"total\":%zu,\"cache\":0,\"processed\":%zu,\"time_ms\":%.0f}",
                      ids.size(), processed, ms);
        return std::string(b);
    };
    if (stream && chat) {
        sse(chunk_head() + "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]" +
            progress(0, 0.0) + "}");
    }

    size_t hold = 0;
    for (const std::string& stop : stops) hold = (std::max)(hold, stop.size() - 1);
    ReplyParser parser(style, reasoning);
    auto on_delta = [&](const ReplyParser::Delta& d) {
        if (!d.thinking.empty()) {
            thinking += d.thinking;
            if (stream) sse(chunk_json("", d.thinking, nullptr));
        }
        if (d.content.empty() || stopped_by_string) return;
        text += d.content;
        for (const std::string& stop : stops) {
            const size_t at = text.find(stop, emitted > stop.size() ? emitted - stop.size() : 0);
            if (at != std::string::npos) {
                text.resize(at);
                stopped_by_string = true;
                engine.request_stop();
                break;
            }
        }
        if (stream) {
            // Hold back a possible partial stop-string match at the end of the text (on a UTF-8 boundary).
            size_t safe = stopped_by_string ? text.size() : (text.size() > hold ? text.size() - hold : 0);
            while (safe > emitted && safe < text.size() && (static_cast<unsigned char>(text[safe]) & 0xC0) == 0x80) --safe;
            if (safe > emitted) {
                sse(chunk_json(text.substr(emitted, safe - emitted), "", nullptr));
                emitted = safe;
            }
        }
    };

    st.end_reasoning = false;
    bool skip_thinking = false; // set when "Skip reasoning" arrived while the model was thinking
    std::vector<int32_t> generated;
    auto on_token = [&](int32_t t) {
        generated.push_back(t);
        if (n_generated++ == 0) {
            t_first = clock::now();
            if (stream && chat && return_progress)
                sse(chunk_head() + "\"delta\":{},\"finish_reason\":null}]" +
                    progress(ids.size(), std::chrono::duration<double, std::milli>(t_first - t_start).count()) + "}");
        }
        if (stopped_by_string || client_gone) return;
        if (chat) {
            on_delta(parser.feed(tok, t));
        } else {
            ReplyParser::Delta d;
            d.content = tok.decode_token(t);
            on_delta(d);
        }
        if (chat && st.end_reasoning && !skip_thinking && parser.in_thinking()) {
            skip_thinking = true;
            engine.request_stop();
        }
    };
    auto gr = engine.generate(ids, max_tokens, sp, on_token);
    if (gr && skip_thinking && !client_gone && !stopped_by_string) {
        // Close the thinking the way the model would and let it answer. The prompt + thinking so far are
        // still in the KV cache, so this continues without recomputing them.
        std::vector<int32_t> cont = ids;
        cont.insert(cont.end(), generated.begin(), generated.end());
        const std::vector<int32_t> close = tok.encode(reasoning_close(style), true);
        for (int32_t t : close) on_delta(parser.feed(tok, t));
        cont.insert(cont.end(), close.begin(), close.end());
        const size_t used = gr->generated_tokens + close.size();
        if (used < max_tokens && cont.size() + 1 < ctx) {
            const size_t left = (std::min)(max_tokens - used, ctx - cont.size() - 1);
            auto gr2 = engine.generate(cont, left, sp, on_token);
            if (!gr2) {
                gr = gr2;
            } else {
                gr->generated_tokens += close.size() + gr2->generated_tokens;
                gr->decode_ms += gr2->decode_ms + gr2->prefill_ms;
                gr->decode_tps = gr->decode_ms > 0 ? 1000.0 * static_cast<double>(gr->generated_tokens) / gr->decode_ms : 0.0;
                gr->ended_turn = gr2->ended_turn;
            }
        }
    }
    if (gr && chat && !stopped_by_string) on_delta(parser.flush());
    if (!gr) {
        if (stream) sse("{\"error\":{\"message\":\"" + json_escape(gr.error().message) + "\"}}");
        else send_error(s, 500, "Internal Server Error", gr.error().message);
        return;
    }
    const char* finish = (stopped_by_string || gr->ended_turn) ? "stop" : "length";
    const std::string usage = "{\"prompt_tokens\":" + std::to_string(ids.size()) +
                              ",\"completion_tokens\":" + std::to_string(gr->generated_tokens) +
                              ",\"total_tokens\":" + std::to_string(ids.size() + gr->generated_tokens) + "}";
    char tbuf[320];
    std::snprintf(tbuf, sizeof(tbuf),
                  "{\"cache_n\":%zu,\"prompt_n\":%zu,\"prompt_ms\":%.2f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%zu,\"predicted_ms\":%.2f,\"predicted_per_second\":%.3f}",
                  gr->reused_tokens, gr->prompt_tokens - gr->reused_tokens, gr->prefill_ms, gr->prefill_tps,
                  gr->generated_tokens, gr->decode_ms, gr->decode_tps);
    const std::string timings = tbuf;
    if (stream) {
        if (text.size() > emitted) sse(chunk_json(text.substr(emitted), "", nullptr));
        std::string fin = chunk_json("", "", finish);
        fin.pop_back(); // '}' -> add usage + timings like llama-server's last chunk
        fin += ",\"timings\":" + timings + (include_usage ? ",\"usage\":" + usage : std::string()) + "}";
        sse(fin);
        if (!client_gone) send_all(s, "data: [DONE]\n\n");
        return;
    }
    std::string out = "{\"id\":\"" + id + "\",\"object\":\"" + (chat ? "chat.completion" : "text_completion") +
                      "\",\"created\":" + std::to_string(created) + ",\"model\":\"" + json_escape(st.model_id) +
                      "\",\"choices\":[{\"index\":0,";
    if (chat) {
        out += "\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(text) + "\"";
        if (!thinking.empty()) out += ",\"reasoning_content\":\"" + json_escape(thinking) + "\"";
        out += "}";
    } else {
        out += "\"text\":\"" + json_escape(text) + "\"";
    }
    out += std::string(",\"finish_reason\":\"") + finish + "\"}],\"usage\":" + usage + ",\"timings\":" + timings + "}";
    send_response(s, 200, "OK", out);
}

void handle_tokenize(SOCKET s, ServerState& st, const HttpRequest& req) {
    auto jr = parse_json(req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return; }
    std::vector<int32_t> ids;
    {
        std::lock_guard<std::mutex> lock(st.engine_mu);
        ids = st.engine->tokenizer().encode(get_str(*jr, "content"), true);
    }
    std::string out = "{\"tokens\":[";
    for (size_t i = 0; i < ids.size(); ++i) out += (i ? "," : "") + std::to_string(ids[i]);
    send_response(s, 200, "OK", out + "]}");
}

void handle_detokenize(SOCKET s, ServerState& st, const HttpRequest& req) {
    auto jr = parse_json(req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return; }
    std::vector<int32_t> ids;
    if (const JsonValue* t = jr->get("tokens"); t && t->as_array())
        for (const JsonValue& v : *t->as_array()) if (auto d = v.as_double()) ids.push_back(static_cast<int32_t>(*d));
    std::string text;
    {
        std::lock_guard<std::mutex> lock(st.engine_mu);
        text = st.engine->tokenizer().decode(ids);
    }
    send_response(s, 200, "OK", "{\"content\":\"" + json_escape(text) + "\"}");
}

// Files of the llama.cpp web UI. Returns false if `path` is not one of them.
bool serve_ui_file(SOCKET s, const HttpRequest& req, const std::string& path) {
    const std::string want = (path == "/") ? "/index.html" : path;
    const UiAsset* a = nullptr;
    for (size_t i = 0; i < kUiAssetCount; ++i)
        if (want == kUiAssets[i].path) { a = &kUiAssets[i]; break; }
    if (!a) return false;
    if (!req.accept_gzip) { // the files are stored gzipped (every browser accepts that)
        send_response(s, 415, "Unsupported Media Type", "This page needs a web browser (gzip).", "text/plain");
        return true;
    }
    const bool immutable = want.rfind("/_app/immutable/", 0) == 0;
    if (!req.if_none_match.empty() && req.if_none_match == a->etag) {
        send_all(s, std::string("HTTP/1.1 304 Not Modified\r\nETag: ") + a->etag + "\r\nConnection: close\r\n\r\n");
        return true;
    }
    std::string h = "HTTP/1.1 200 OK\r\nContent-Type: ";
    h += a->mime;
    h += "\r\nContent-Encoding: gzip\r\nContent-Length: " + std::to_string(a->gz_size);
    h += std::string("\r\nETag: ") + a->etag;
    h += immutable ? "\r\nCache-Control: public, max-age=31536000, immutable" : "\r\nCache-Control: no-cache";
    h += "\r\nVary: Accept-Encoding\r\nConnection: close\r\n\r\n";
    if (send_all(s, h)) send_all(s, std::string_view(reinterpret_cast<const char*>(a->gz), a->gz_size));
    return true;
}

std::string props_json(const ServerState& st) {
    const ChatEngine& e = *st.engine;
    const std::string n_ctx = std::to_string(e.context());
    const bool inkling = e.style() == ChatStyle::Inkling;
    std::string j = "{\"default_generation_settings\":{\"params\":{\"temperature\":0.7,\"top_k\":20,\"top_p\":0.8,"
                    "\"min_p\":0.0,\"max_tokens\":-1,\"n_predict\":-1,\"stream\":false,"
                    "\"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"],\"reasoning_format\":\"auto\"},"
                    "\"n_ctx\":" + n_ctx + "},";
    j += "\"total_slots\":1,\"model_alias\":\"" + json_escape(st.model_id) + "\",\"model_path\":\"" +
         json_escape(st.model_id) + "\",";
    j += "\"modalities\":{\"vision\":false,\"video\":false,\"audio\":false},"
         "\"endpoint_slots\":true,\"endpoint_props\":false,\"endpoint_metrics\":false,\"ui\":true,\"ui_settings\":{},";
    j += "\"chat_template\":\"" + json_escape(e.chat_template()) + "\",";
    // Thinking: Qwen has on/off (the UI's Off / Low / Medium / High all map to on); Inkling has effort levels.
    j += std::string("\"chat_template_caps\":{\"supports_object_arguments\":false,\"supports_parallel_tool_calls\":false,"
                     "\"supports_preserve_reasoning\":false,\"supports_reasoning_effort\":") +
         (inkling ? "true" : "false") +
         ",\"supports_string_content\":true,\"supports_system_role\":true,\"supports_tool_calls\":false,"
         "\"supports_tools\":false,\"supports_typed_content\":false,\"reasoning_effort_levels\":" +
         (inkling ? "[\"low\",\"medium\",\"high\"]" : "[]") + ",\"reasoning_effort_rejected\":[]},";
    j += "\"build_info\":\"ramyainfer\",\"is_sleeping\":false,\"cors_proxy_enabled\":false,";
    // Ours (used by /lite and scripts).
    j += "\"n_ctx\":" + n_ctx + ",\"chat_format\":\"" + style_name(e.style()) + "\",\"architecture\":\"" +
         json_escape(e.arch()) + "\",\"description\":\"" + json_escape(e.description()) + "\"}";
    return j;
}

std::string models_json(const ServerState& st) {
    const ChatEngine& e = *st.engine;
    const std::string id = json_escape(st.model_id);
    return "{\"object\":\"list\",\"data\":[{\"id\":\"" + id + "\",\"aliases\":[\"" + id +
           "\"],\"tags\":[],\"object\":\"model\",\"architecture\":{\"input_modalities\":[\"text\"],"
           "\"output_modalities\":[\"text\"]},\"created\":" + std::to_string(unix_now()) +
           ",\"owned_by\":\"ramyainfer\",\"meta\":{\"n_ctx\":" + std::to_string(e.context()) +
           ",\"size\":" + std::to_string(e.file_bytes()) + "}}],"
           "\"models\":[{\"name\":\"" + id + "\",\"model\":\"" + id + "\",\"type\":\"model\","
           "\"capabilities\":[\"completion\"],\"details\":{\"format\":\"gguf\"}}]}";
}

void handle_client(SOCKET s, ServerState& st) {
    HttpRequest req;
    if (!read_request(s, req)) return;
    const size_t q = req.path.find('?');
    const std::string path = (q == std::string::npos) ? req.path : req.path.substr(0, q);
    const bool quiet = path == "/health" || path == "/props" || path == "/slots" ||
                       (req.method == "GET" && path != "/" && path.find('.') != std::string::npos); // page files
    if (!quiet) std::fprintf(stderr, "[serve] %s %s (%zu B)\n", req.method.c_str(), path.c_str(), req.body.size());
    if (req.method == "OPTIONS") {
        send_all(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nConnection: close\r\n\r\n");
    } else if (req.method == "GET" && (path == "/lite" || path == "/lite/")) {
        send_response(s, 200, "OK", std::string_view(reinterpret_cast<const char*>(kWebUiHtml), sizeof(kWebUiHtml) - 1),
                      "text/html; charset=utf-8");
    } else if (req.method == "GET" && (path == "/health" || path == "/v1/health")) {
        send_response(s, 200, "OK", "{\"status\":\"ok\"}");
    } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
        send_response(s, 200, "OK", models_json(st));
    } else if (req.method == "GET" && path == "/props") {
        send_response(s, 200, "OK", props_json(st));
    } else if (req.method == "GET" && path == "/slots") {
        send_response(s, 200, "OK", "[{\"id\":0,\"n_ctx\":" + std::to_string(st.engine->context()) +
                                    ",\"speculative\":false,\"is_processing\":" + (st.busy ? "true" : "false") + "}]");
    } else if (req.method == "POST" && (path == "/v1/completions" || path == "/completions" || path == "/completion")) {
        st.model_thread.run([&] { handle_generate(s, st, req, false); });
    } else if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
        st.model_thread.run([&] { handle_generate(s, st, req, true); });
    } else if (req.method == "POST" && path == "/tokenize") {
        handle_tokenize(s, st, req);
    } else if (req.method == "POST" && path == "/detokenize") {
        handle_detokenize(s, st, req);
    } else if (req.method == "POST" && path == "/v1/chat/completions/control") {
        auto jr = parse_json(req.body);
        if (!jr || get_str(*jr, "action") != "reasoning_end") {
            send_error(s, 400, "Bad Request", "unknown control action (supported: reasoning_end)");
        } else if (!st.busy) {
            send_response(s, 200, "OK", "{\"success\":false,\"message\":\"no active completion\"}");
        } else {
            st.end_reasoning = true;
            send_response(s, 200, "OK", "{\"success\":true}");
        }
    } else if (req.method == "DELETE" && path == "/v1/stream") {
        if (st.busy) st.engine->request_stop();
        send_response(s, 200, "OK", "{\"success\":true}");
    } else if (req.method == "POST" && path == "/v1/streams/lookup") {
        send_response(s, 200, "OK", "[]"); // no resumable streams
    } else if (path == "/tools" || path == "/cors-proxy") {
        send_response(s, 403, "Forbidden", "{\"error\":{\"message\":\"this feature is disabled\",\"type\":\"feature_disabled\"}}");
    } else if (req.method == "GET" && serve_ui_file(s, req, path)) {
        // served
    } else {
        send_error(s, 404, "Not Found", "unknown endpoint " + path);
    }
}

void open_browser(const std::string& url) {
#ifdef _WIN32
    std::wstring w(url.begin(), url.end());
    ShellExecuteW(nullptr, L"open", w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#elif defined(__APPLE__)
    const int rc = std::system(("open '" + url + "' >/dev/null 2>&1 &").c_str());
    (void)rc; // best effort: the URL is printed anyway
#else
    const int rc = std::system(("xdg-open '" + url + "' >/dev/null 2>&1 &").c_str());
    (void)rc; // best effort: the URL is printed anyway
#endif
}

} // namespace

int run_server(const ServeOptions& opt) {
    EngineOptions eo;
    eo.model_path = opt.model_path;
    eo.max_context = opt.max_context;
    eo.threads = opt.threads;
    eo.max_isa = opt.max_isa;
    eo.mem_mode = opt.mem_mode;
    eo.gpu_mode = opt.gpu_mode;
    eo.speculate = opt.speculate;
    std::fprintf(stderr, "Loading the model ...\n");
    auto er = load_chat_engine(eo);
    if (!er) {
        std::fprintf(stderr, "Load failed: %s\n", er.error().message.c_str());
        return 1;
    }
    std::unique_ptr<ChatEngine> engine = std::move(*er);
    ServerState st;
    st.engine = engine.get();
    st.model_id = opt.model_id;

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) { std::fprintf(stderr, "WSAStartup failed\n"); return 1; }
#else
    auto WSACleanup = [] {};
#endif
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) { std::fprintf(stderr, "socket() failed\n"); WSACleanup(); return 1; }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opt.port);
    if (inet_pton(AF_INET, opt.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "Invalid --host %s\n", opt.host.c_str());
        closesocket(ls); WSACleanup(); return 1;
    }
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(ls, 16) != 0) {
        std::fprintf(stderr, "Cannot listen on %s:%u (error %d). Is another copy already running? Try --port %u\n",
                     opt.host.c_str(), opt.port, WSAGetLastError(), static_cast<unsigned>(opt.port + 1));
        closesocket(ls); WSACleanup(); return 1;
    }
    const std::string shown_host = (opt.host == "0.0.0.0") ? "127.0.0.1" : opt.host;
    const std::string url = "http://" + shown_host + ":" + std::to_string(opt.port) + "/";
    std::fprintf(stderr, "%s\n\n  Chat in your browser:  %s\n  OpenAI-compatible API: %sv1\n\n"
                         "Keep this window open while you chat. Close it (or press Ctrl+C) to stop.\n",
                 engine->description().c_str(), url.c_str(), url.c_str());
    if (opt.open_browser) open_browser(url);
    // One thread per connection: the page loads many files and polls /props and /slots while a reply is being
    // generated. Generation is handed to this (the model's) thread.
    std::thread([ls, &st] {
        for (;;) {
            SOCKET cs = accept(ls, nullptr, nullptr);
            if (cs == INVALID_SOCKET) continue;
            std::thread([cs, &st] {
                handle_client(cs, st);
                shutdown(cs, SD_BOTH);
                closesocket(cs);
            }).detach();
        }
    }).detach();
    st.model_thread.serve_forever();
}

int cmd_serve(int argc, char** argv, bool web) {
    ServeOptions o;
    o.open_browser = web;
    std::string model_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "-m" || a == "--model") model_path = next();
        else if (a == "--host") o.host = next();
        else if (a == "--port") o.port = static_cast<uint16_t>(std::atoi(next()));
        else if (a == "--ctx" || a == "-c") o.max_context = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "-t" || a == "--threads") o.threads = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--isa") { const std::string v = next(); o.max_isa = (v == "avx2") ? IsaTier::AVX2_FMA_F16C : (v == "avx_vnni" ? IsaTier::AVX_VNNI : IsaTier::AVX10_2); }
        else if (a == "--mem-mode") { const std::string v = next(); o.mem_mode = v == "ram" ? Qwen35MemMode::RamOnly : v == "hybrid" ? Qwen35MemMode::HybridMap : v == "stream" ? Qwen35MemMode::StreamIoRing : Qwen35MemMode::Auto; }
        else if (a == "--gpu") { if (!vk::parse_gpu_mode(next(), o.gpu_mode)) { std::fprintf(stderr, "--gpu takes auto|cuda|vk|off\n"); return 1; } }
        else if (a == "--speculate") o.speculate = true;
        else if (a == "--alias") o.model_id = next();
        else if (a == "--open") o.open_browser = true;
        else if (a == "--no-open") o.open_browser = false;
        else if (a == "-h" || a == "--help") {
            std::printf("ramyainfer %s [-m model] [--host 127.0.0.1] [--port 8080] [--ctx 4096] [-t threads]\n"
                        "               [--gpu auto|cuda|vk|off] [--speculate] [--alias name] [--%s]\n"
                        "Without -m it uses the model in the 'models' folder (or asks which one).\n"
                        "Use --host 0.0.0.0 to allow other devices on your network (no password protection!).\n",
                        web ? "web" : "serve", web ? "no-open" : "open");
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option '%s' (see: ramyainfer %s --help)\n", a.c_str(), web ? "web" : "serve");
            return 1;
        }
    }
    if (model_path.empty()) {
        model_path = choose_model_interactively();
        if (model_path.empty()) return 1;
    }
    {
        const int n = MultiByteToWideChar(CP_UTF8, 0, model_path.data(), static_cast<int>(model_path.size()), nullptr, 0);
        std::wstring w(static_cast<size_t>(n), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, model_path.data(), static_cast<int>(model_path.size()), w.data(), n);
        o.model_path = w;
    }
    if (o.model_id == "ramyainfer") {
        const size_t slash = model_path.find_last_of("/\\");
        o.model_id = (slash == std::string::npos) ? model_path : model_path.substr(slash + 1);
        for (const char* ext : {".packed", ".gguf"})
            if (o.model_id.size() > std::strlen(ext) && o.model_id.ends_with(ext)) o.model_id.resize(o.model_id.size() - std::strlen(ext));
    }
    return run_server(o);
}

} // namespace winfer
