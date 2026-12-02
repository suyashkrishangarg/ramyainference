// OpenAI-compatible HTTP server with a built-in chat web page (ARCHITECTURE.md §15, Slice 6).
//
//   ramyainfer serve -m <model> [--host 127.0.0.1] [--port 8080] [--ctx 4096] [-t threads] [--speculate]
//   ramyainfer web   [-m <model>]          same, and opens the chat page in the browser
//
// Endpoints (llama-server compatible where they overlap):
//   GET  /                       chat web page
//   GET  /health, /v1/health     {"status":"ok"}
//   GET  /v1/models              the loaded model
//   GET  /props                  model name, context size, chat format
//   POST /v1/chat/completions    messages -> reply; "stream": true for Server-Sent Events.
//                                Thinking goes to "reasoning_content", the answer to "content".
//                                Thinking control: "reasoning_effort": none|low|medium|high, or
//                                "chat_template_kwargs": {"enable_thinking": bool}.
//   POST /v1/completions         raw prompt -> text
//   POST /tokenize, /detokenize  {"content": "..."} <-> {"tokens": [...]}
// Requests are served one at a time on one model instance. Closing the connection stops generation.

#include "app/server.hpp"

#include "app/engine.hpp"
#include "app/model_store.hpp"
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

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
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
            if (key == "content-length") content_length = static_cast<size_t>(std::strtoull(line.c_str() + colon + 1, nullptr, 10));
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

struct ServerState {
    ChatEngine* engine = nullptr;
    std::string model_id;
    uint64_t req_counter = 0;
};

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
        j += std::string(",\"finish_reason\":") + (finish ? std::string("\"") + finish + "\"" : "null") + "}]}";
        return j;
    };
    auto sse = [&](const std::string& json) {
        if (client_gone) return;
        if (!send_all(s, "data: " + json + "\n\n")) {
            client_gone = true;
            engine.request_stop();
        }
    };
    if (stream && chat) {
        sse(chunk_head() + "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}");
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

    auto gr = engine.generate(ids, max_tokens, sp, [&](int32_t t) {
        if (stopped_by_string || client_gone) return;
        if (chat) {
            on_delta(parser.feed(tok, t));
        } else {
            ReplyParser::Delta d;
            d.content = tok.decode_token(t);
            on_delta(d);
        }
    });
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
    const std::vector<int32_t> ids = st.engine->tokenizer().encode(get_str(*jr, "content"), true);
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
    send_response(s, 200, "OK", "{\"content\":\"" + json_escape(st.engine->tokenizer().decode(ids)) + "\"}");
}

void handle_client(SOCKET s, ServerState& st) {
    HttpRequest req;
    if (!read_request(s, req)) return;
    const size_t q = req.path.find('?');
    const std::string path = (q == std::string::npos) ? req.path : req.path.substr(0, q);
    if (path != "/health") std::fprintf(stderr, "[serve] %s %s (%zu B)\n", req.method.c_str(), path.c_str(), req.body.size());
    if (req.method == "OPTIONS") {
        send_all(s, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n");
    } else if (req.method == "GET" && (path == "/" || path == "/index.html")) {
        send_response(s, 200, "OK", std::string_view(reinterpret_cast<const char*>(kWebUiHtml), sizeof(kWebUiHtml) - 1),
                      "text/html; charset=utf-8");
    } else if (req.method == "GET" && (path == "/health" || path == "/v1/health")) {
        send_response(s, 200, "OK", "{\"status\":\"ok\"}");
    } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
        send_response(s, 200, "OK", "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(st.model_id) +
                                    "\",\"object\":\"model\",\"created\":" + std::to_string(unix_now()) +
                                    ",\"owned_by\":\"ramyainfer\",\"meta\":{\"n_ctx\":" + std::to_string(st.engine->context()) + "}}]}");
    } else if (req.method == "GET" && path == "/props") {
        send_response(s, 200, "OK", "{\"model_alias\":\"" + json_escape(st.model_id) + "\",\"model_path\":\"" +
                                    json_escape(st.model_id) + "\",\"n_ctx\":" + std::to_string(st.engine->context()) +
                                    ",\"default_generation_settings\":{\"n_ctx\":" + std::to_string(st.engine->context()) +
                                    "},\"chat_format\":\"" + style_name(st.engine->style()) + "\",\"architecture\":\"" +
                                    json_escape(st.engine->arch()) + "\",\"description\":\"" +
                                    json_escape(st.engine->description()) + "\",\"build_info\":\"ramyainfer\"}");
    } else if (req.method == "POST" && (path == "/v1/completions" || path == "/completions" || path == "/completion")) {
        handle_generate(s, st, req, false);
    } else if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
        handle_generate(s, st, req, true);
    } else if (req.method == "POST" && path == "/tokenize") {
        handle_tokenize(s, st, req);
    } else if (req.method == "POST" && path == "/detokenize") {
        handle_detokenize(s, st, req);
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
    for (;;) {
        SOCKET cs = accept(ls, nullptr, nullptr);
        if (cs == INVALID_SOCKET) continue;
        handle_client(cs, st);
        shutdown(cs, SD_BOTH);
        closesocket(cs);
    }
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
    }
    return run_server(o);
}

} // namespace winfer
