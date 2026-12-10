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
//   POST /v1/messages            Anthropic Messages API (+ /v1/messages/count_tokens)
//   POST /v1/responses           OpenAI Responses API (previous_response_id: the last 256 responses are kept)
//   POST /tokenize, /detokenize  {"content": "..."} <-> {"tokens": [...]}
// Each connection gets a thread; generation is serialized on the one model instance. Closing the connection
// stops generation. Tools/function calling are not supported ("tools" in a request is ignored).

#include "app/server.hpp"

#include "app/api_compat.hpp"
#include "app/engine.hpp"
#include "app/model_store.hpp"
#include "app/ui_assets.hpp"
#include "core/json_min.hpp"
#include "core/grammar.hpp"
#include "core/sampling.hpp"
#include "platform/os.hpp"

#include <deque>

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
#include <cctype>
#include <cmath>
#include <array>
#include <filesystem>
#include <functional>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <optional>
#include <shared_mutex>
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
    std::string host, origin, fetch_site; // for same_origin()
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
            else if (key == "host") req.host = val;
            else if (key == "origin") req.origin = val;
            else if (key == "sec-fetch-site") req.fetch_site = val;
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

std::string base64_decode(std::string_view in, bool& ok) {
    static const auto table = [] {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) t[static_cast<uint8_t>(a[i])] = static_cast<int8_t>(i);
        t['-'] = 62; t['_'] = 63; // URL-safe alphabet too
        return t;
    }();
    std::string out;
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    ok = true;
    for (char ch : in) {
        if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ') continue;
        const int8_t v = table[static_cast<uint8_t>(ch)];
        if (v < 0) { ok = false; return {}; }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back(static_cast<char>((acc >> bits) & 0xFF)); }
    }
    return out;
}

// Message content: a string, or OpenAI parts [{type:"text", text}, {type:"image_url", image_url:{url}}]. Images
// (data: URLs) are marked in the text with kImageMarker and their bytes appended to `images`.
std::string content_text(const JsonValue& m, const char* key, std::vector<std::string>* images = nullptr,
                         std::string* error = nullptr) {
    std::string content;
    if (const JsonValue* c = m.get(key)) {
        if (c->as_string()) {
            content = *c->as_string();
        } else if (const JsonArray* parts = c->as_array()) {
            for (const JsonValue& part : *parts) {
                const std::string type = get_str(part, "type");
                if (type == "image_url" || type == "input_image" || type == "image") {
                    std::string url;
                    if (const JsonValue* iu = part.get("image_url")) url = iu->as_string() ? *iu->as_string() : get_str(*iu, "url");
                    if (url.empty()) url = get_str(part, "url", get_str(part, "image"));
                    if (!images) continue;
                    const size_t comma = url.find(',');
                    if (!url.starts_with("data:") || comma == std::string::npos || url.find(";base64") > comma) {
                        if (error) *error = "images must be sent inline as data: URLs (data:image/png;base64,...)";
                        return {};
                    }
                    bool ok = false;
                    std::string bytes = base64_decode(std::string_view(url).substr(comma + 1), ok);
                    if (!ok || bytes.empty()) { if (error) *error = "an image's base64 data is invalid"; return {}; }
                    images->push_back(std::move(bytes));
                    content += kImageMarker;
                } else {
                    content += get_str(part, "text");
                }
            }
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
    case ChatStyle::Qwen4: return "chatml-qwen4";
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
    // Parallel requests: after wake(), `idle` runs between jobs until it returns false (no more work).
    void set_idle(std::function<bool()> idle) { idle_ = std::move(idle); }
    void wake() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            work_ = true;
        }
        cv_.notify_one();
    }
    [[noreturn]] void serve_forever() { // on the model's thread
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return !jobs_.empty() || work_; });
                if (!jobs_.empty()) {
                    task = std::move(jobs_.front());
                    jobs_.pop_front();
                } else {
                    work_ = false;
                }
            }
            if (task.valid()) { task(); continue; }
            if (idle_ && idle_()) {
                std::lock_guard<std::mutex> lock(mu_);
                work_ = true;
            }
        }
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::packaged_task<void()>> jobs_;
    bool work_ = false;
    std::function<bool()> idle_;
};

struct ServerState {
    ChatEngine* engine = nullptr;
    std::unique_ptr<ChatEngine> owned; // the loaded model
    EngineOptions engine_opts;         // how it was loaded (a switch loads the next model the same way)
    bool allow_switch = true;
    bool local_only = true; // listening on this computer only (127.0.0.1): models may be loaded by path
    std::string slot_save_path;
    // Readers on connection threads (/props, /v1/models, ...) hold it shared; a model switch holds it
    // exclusively, so nobody uses a model while it is being replaced.
    std::shared_mutex model_mu;
    ModelThread model_thread;
    std::string model_id;
    std::atomic<uint64_t> req_counter{0};
    std::mutex engine_mu;          // one generation at a time (unless the engine takes parallel requests)
    std::atomic<int> busy{0};      // requests in progress (for /slots and Stop; no model switch while > 0)
    int parallel = -1;             // --parallel
    bool pooling_last = false;     // --pooling last
    std::atomic<bool> end_reasoning{false}; // "Skip reasoning": close the thinking and answer now
    // /v1/responses: the conversations of recent responses, for previous_response_id (the oldest are forgotten).
    std::mutex responses_mu;
    std::map<std::string, JsonArray> responses;
    std::deque<std::string> response_order;
};

// Text that closes a thinking block, as the model itself would write it.
const char* reasoning_close(ChatStyle style) {
    if (style == ChatStyle::Qwen4) return "</think>";
    return style == ChatStyle::Inkling ? "<|end_message|><|message_model|><|content_text|>" : "\n</think>\n\n";
}

// Structured output: llama-server's "grammar" (GBNF) and "json_schema", OpenAI's response_format
// (json_object / json_schema), Ollama's "format" ("json" or a schema). Empty = unconstrained.
Result<std::string> request_grammar(const JsonValue& body) {
    if (const JsonValue* g = body.get("grammar"); g && g->as_string() && !g->as_string()->empty()) return *g->as_string();
    if (const JsonValue* js = body.get("json_schema"); js && js->as_object()) return json_schema_to_gbnf(dump_json(*js));
    if (const JsonValue* f = body.get("format")) {
        if (f->as_string() && *f->as_string() == "json") return json_object_gbnf();
        if (f->as_object()) return json_schema_to_gbnf(dump_json(*f));
    }
    if (const JsonValue* rf = body.get("response_format"); rf && rf->as_object()) {
        const std::string type = get_str(*rf, "type");
        if (type == "json_object") {
            if (const JsonValue* sc = rf->get("schema"); sc && sc->as_object()) return json_schema_to_gbnf(dump_json(*sc));
            return json_object_gbnf();
        }
        if (type == "json_schema") {
            const JsonValue* js = rf->get("json_schema");
            const JsonValue* sc = js ? js->get("schema") : rf->get("schema");
            if (!sc) return fail("response_format json_schema needs json_schema.schema");
            return json_schema_to_gbnf(dump_json(*sc));
        }
        if (!type.empty() && type != "text") return fail("unsupported response_format type '" + type + "'");
    }
    return std::string();
}

// Thinking requested by the client; otherwise what the model's own template does by default.
Reasoning request_reasoning(const JsonValue& body, ChatStyle style, const TemplateTraits& tr) {
    // "Thinking on" without a level: Bonsai's template means its xhigh effort, the others have one level.
    const Reasoning on = tr.effort_instructions ? Reasoning::High : style == ChatStyle::Qwen4 ? Reasoning::Medium : Reasoning::Low;
    Reasoning r = (style == ChatStyle::Inkling) ? Reasoning::High : tr.think_by_default ? on : Reasoning::Off;
    if (const JsonValue* kw = body.get("chat_template_kwargs")) {
        if (const JsonValue* et = kw->get("enable_thinking"); et && et->as_bool())
            r = *et->as_bool() ? (r == Reasoning::Off ? on : r) : Reasoning::Off;
        if (const JsonValue* re = kw->get("reasoning_effort"); re && re->as_string()) {
            Reasoning x;
            if (parse_reasoning(*re->as_string(), x)) r = x;
        }
    }
    if (const JsonValue* et = body.get("enable_thinking"); et && et->as_bool())
        r = *et->as_bool() ? (r == Reasoning::Off ? on : r) : Reasoning::Off;
    const std::string eff = get_str(body, "reasoning_effort");
    if (eff == "minimal") r = Reasoning::Low;
    else if (!eff.empty()) { Reasoning x; if (parse_reasoning(eff, x)) r = x; }
    return r;
}

// Output format of a generation request. The Ollama endpoints are translated into the OpenAI request shape
// (see ollama_to_openai) and differ only in how the reply is written: NDJSON lines with Ollama's fields.
// Anthropic (/v1/messages) and Responses (/v1/responses) requests are translated the same way (api_compat).
enum class Api { OpenAI, OllamaChat, OllamaGenerate, Anthropic, Responses };

// ISO-8601 UTC time with microseconds, as Ollama writes created_at.
std::string iso_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count() % 1000000;
    std::tm g{};
#ifdef _WIN32
    gmtime_s(&g, &t);
#else
    gmtime_r(&t, &g);
#endif
    char b[64];
    std::snprintf(b, sizeof(b), "%04d-%02d-%02dT%02d:%02d:%02d.%06lldZ", g.tm_year + 1900, g.tm_mon + 1, g.tm_mday,
                  g.tm_hour, g.tm_min, g.tm_sec, us);
    return b;
}

// A token's text can be part of a UTF-8 character; JSON strings must be valid UTF-8, so invalid or cut
// sequences become U+FFFD (the exact bytes are reported separately in "bytes").
std::string utf8_lossy(const std::string& in) {
    std::string out;
    size_t i = 0;
    while (i < in.size()) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        bool ok = len > 0 && i + len <= in.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (static_cast<unsigned char>(in[i + k]) & 0xC0) == 0x80;
        if (ok) { out.append(in, i, len); i += len; }
        else { out += "\xEF\xBF\xBD"; ++i; }
    }
    return out;
}

void send_ollama_error(SOCKET s, int code, const char* status, const std::string& msg) {
    send_response(s, code, status, "{\"error\":\"" + json_escape(msg) + "\"}");
}

// UTF-8 <-> wide paths (model files may have non-ASCII names).
std::wstring widen_utf8(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
std::string narrow_utf8(const std::wstring& w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

// Model file name without folder and extension ("models/Qwen3.5-2B-Q8_0.packed" -> "Qwen3.5-2B-Q8_0").
std::string model_stem(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string n = slash == std::string::npos ? path : path.substr(slash + 1);
    for (const char* ext : {".packed", ".gguf"})
        if (n.size() > std::strlen(ext) && n.ends_with(ext)) n.resize(n.size() - std::strlen(ext));
    return n;
}

// Lower case, without an Ollama ":latest" tag or a file extension, for comparing model names.
std::string model_key(const std::string& name) {
    std::string n = model_stem(name);
    if (n.ends_with(":latest")) n.resize(n.size() - 7);
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return n;
}

// Lets the loaded engine generate several requests at once (--parallel), where it can.
void setup_parallel(ServerState& st) {
    if (!st.engine || st.parallel == 0 || st.parallel == 1) return;
    const size_t n = st.parallel < 0 ? 4 : static_cast<size_t>(st.parallel);
    if (st.engine->enable_parallel(n, [&st] { st.model_thread.wake(); }))
        std::fprintf(stderr, "[serve] up to %zu requests are generated at once\n", n);
    else if (st.parallel > 1)
        std::fprintf(stderr, "[serve] --parallel: this model (or its settings) handles one request at a time\n");
}

// Switches to the model a request names, if it is another model in the models folder (by file name, or by
// its `ramyainfer pull` name). Unknown names keep the loaded model: many apps send a fixed name.
// Runs on the model thread; refuses while parallel requests are still using the current model.
// A full path to a model file also works when the server listens on this computer only (local_only): any model on
// the computer can be loaded, while a server open to the network only offers the models it lists.
Result<void> ensure_model(ServerState& st, const std::string& requested) {
    if (!st.allow_switch || requested.empty()) return {};
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string target;
    if (st.local_only && requested.find_first_of("/\\") != std::string::npos && is_model_file_path(requested) &&
        fs::is_regular_file(widen_utf8(requested), ec)) {
        if (fs::equivalent(widen_utf8(requested), st.engine_opts.model_path, ec)) return {};
        target = requested;
    } else {
        const std::string want = model_key(requested);
        if (want == model_key(st.model_id)) return {};
        std::string cat_key;
        if (const CatalogModel* c = find_catalog_model(want)) cat_key = model_key(c->file);
        for (const LocalModel& m : find_local_models()) {
            const std::string k = model_key(m.name);
            if (k == want || (!cat_key.empty() && k == cat_key)) { target = m.path; break; }
        }
        if (target.empty() || model_key(target) == model_key(narrow_utf8(st.engine_opts.model_path))) return {};
    }
    if (st.busy > 0)
        return fail("cannot switch to '" + requested + "' while other requests use " + st.model_id + "; try again when they finish");
    std::fprintf(stderr, "[serve] switching model: %s -> %s\n", st.model_id.c_str(), model_stem(target).c_str());
    std::unique_lock<std::shared_mutex> lk(st.model_mu);
    st.engine = nullptr;
    st.owned.reset(); // free the old model's memory before loading the next
    EngineOptions eo = st.engine_opts;
    eo.model_path = widen_utf8(target);
    auto er = load_chat_engine(eo);
    if (!er) {
        std::fprintf(stderr, "[serve] cannot load %s: %s; reloading %s\n", target.c_str(), er.error().message.c_str(),
                     st.model_id.c_str());
        if (auto back = load_chat_engine(st.engine_opts)) {
            st.owned = std::move(*back);
            st.engine = st.owned.get();
            setup_parallel(st);
        }
        return fail("cannot load model '" + requested + "': " + er.error().message);
    }
    st.owned = std::move(*er);
    st.engine = st.owned.get();
    st.engine_opts = eo;
    st.model_id = model_stem(target);
    setup_parallel(st);
    std::fprintf(stderr, "[serve] %s\n", st.engine->description().c_str());
    return {};
}

// template_only: llama-server's /apply-template, which returns the prompt a chat request renders to.
// A conversation longer than the context: drop whole old turns (a user message with the replies and tool results
// that follow it), keeping the system messages and the latest user turn. The cut is made in steps of a quarter of
// the context, measured on each message alone, so it stays at the same message while the conversation grows by
// a few turns: the cached prefix keeps matching instead of every request being read again from the start.
// Returns how many messages were dropped; `count` renders and measures a message list.
size_t drop_old_turns(std::vector<ChatMessage>& cm, size_t limit, const Tokenizer& tok,
                      const std::function<size_t(const std::vector<ChatMessage>&)>& count) {
    size_t full = count(cm);
    if (full <= limit) return 0;
    size_t head = 0;
    while (head < cm.size() && (cm[head].role == "system" || cm[head].role == "developer")) ++head;
    std::vector<size_t> starts; // turn starts after the system messages
    for (size_t i = head; i < cm.size(); ++i)
        if (cm[i].role == "user") starts.push_back(i);
    if (starts.size() < 2) return 0; // only the latest turn: nothing to drop
    auto est = [&](const ChatMessage& m) {
        std::string t = m.content + m.reasoning;
        for (const ToolCall& c : m.tool_calls) t += c.name + c.arguments;
        return tok.encode(t, false).size() + 8;
    };
    const size_t step = (std::max)(size_t(256), limit / 4);
    const size_t target = ((full - limit + step - 1) / step) * step;
    size_t cut = starts.back(), dropped_est = 0; // the first turn start once `target` tokens are dropped
    for (size_t i = head; i < starts.back(); ++i) {
        dropped_est += est(cm[i]);
        if (dropped_est >= target && cm[i + 1].role == "user") { cut = i + 1; break; }
    }
    size_t dropped = cut - head;
    cm.erase(cm.begin() + static_cast<ptrdiff_t>(head), cm.begin() + static_cast<ptrdiff_t>(cut));
    while (count(cm) > limit) { // the estimate was short: drop one more turn
        size_t next = 0;
        for (size_t i = head + 1; i < cm.size(); ++i)
            if (cm[i].role == "user") { next = i; break; }
        if (next == 0) break;
        dropped += next - head;
        cm.erase(cm.begin() + static_cast<ptrdiff_t>(head), cm.begin() + static_cast<ptrdiff_t>(next));
    }
    return dropped;
}

void handle_generate_on(SOCKET s, ServerState& st, const JsonValue& body, bool chat, Api api, bool template_only,
                        const Result<void>& switched) {
    const bool ollama = api == Api::OllamaChat || api == Api::OllamaGenerate;
    const bool alt = api == Api::Anthropic || api == Api::Responses;
    const AltApi alt_api = api == Api::Anthropic ? AltApi::Anthropic : AltApi::Responses;
    auto send_error = [&](SOCKET so, int code, const char* status, const std::string& msg) {
        if (ollama) send_ollama_error(so, code, status, msg);
        else if (alt) send_response(so, code, status, alt_error_json(alt_api, code, msg));
        else winfer::send_error(so, code, status, msg);
    };
    if (!switched) {
        send_error(s, 404, "Not Found", switched.error().message);
        return;
    }
    if (!st.engine) { send_error(s, 503, "Service Unavailable", "no model is loaded"); return; }
    ChatEngine& engine = *st.engine;
    const bool par = engine.parallel() > 0; // on a connection thread: model-thread work goes through run()
    const Tokenizer& tok = engine.tokenizer();
    const ChatStyle style = engine.style();

    std::string prompt;
    size_t dropped_messages = 0; // old turns left out so the conversation fits the context
    std::vector<std::string> images; // image files of the messages kept, in prompt order
    Reasoning reasoning = Reasoning::Off;
    // Function calling: OpenAI "tools" (also Ollama's). tool_choice "none" leaves them out of the prompt.
    std::vector<JsonValue> tools;
    if (const JsonValue* tv = body.get("tools"); tv && tv->as_array() && get_str(body, "tool_choice") != "none") {
        for (const JsonValue& t : *tv->as_array()) {
            const JsonValue* fn = t.get("function") ? t.get("function") : &t;
            const JsonValue* n = fn->get("name");
            if (!n || !n->as_string() || n->as_string()->empty()) {
                send_error(s, 400, "Bad Request", "every tool needs a function name");
                return;
            }
            tools.push_back(t);
        }
    }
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
            std::string img_err;
            x.content = content_text(m, "content", &x.images, &img_err);
            if (!img_err.empty()) { send_error(s, 400, "Bad Request", img_err); return; }
            x.reasoning = content_text(m, "reasoning_content");
            x.name = get_str(m, "name", get_str(m, "tool_name"));
            x.tool_call_id = get_str(m, "tool_call_id");
            if (const JsonValue* tcs = m.get("tool_calls"); tcs && tcs->as_array()) {
                for (const JsonValue& c : *tcs->as_array()) {
                    const JsonValue* fn = c.get("function") ? c.get("function") : &c;
                    ToolCall tc;
                    tc.id = get_str(c, "id");
                    tc.name = get_str(*fn, "name");
                    // OpenAI sends the arguments as JSON text, Ollama as an object.
                    if (const JsonValue* a = fn->get("arguments"))
                        tc.arguments = a->as_string() ? *a->as_string() : dump_json(*a);
                    x.tool_calls.push_back(std::move(tc));
                }
            }
            cm.push_back(std::move(x));
        }
        reasoning = request_reasoning(body, style, engine.template_traits());
        if (!template_only) { // leave room for the reply: what was asked for, at most a quarter of the context
            const size_t ctx = engine.context();
            const double asked = get_num(body, "max_completion_tokens", get_num(body, "max_tokens", get_num(body, "n_predict", -1)));
            const size_t reserve = (std::min)(ctx / 4, asked > 0 ? static_cast<size_t>(asked) : ctx / 4);
            dropped_messages = drop_old_turns(cm, ctx - reserve - 1, tok, [&](const std::vector<ChatMessage>& v) {
                return tok.encode(render_chat(style, v, reasoning, tools, &engine.template_traits()), true).size();
            });
        }
        prompt = render_chat(style, cm, reasoning, tools, &engine.template_traits());
        for (ChatMessage& m : cm) for (std::string& im : m.images) images.push_back(std::move(im));
        if (template_only) {
            if (api == Api::Anthropic) // /v1/messages/count_tokens
                send_response(s, 200, "OK", "{\"input_tokens\":" + std::to_string(tok.encode(prompt, true).size()) + "}");
            else
                send_response(s, 200, "OK", "{\"prompt\":\"" + json_escape(prompt) + "\"}");
            return;
        }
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
    // Repetition control (llama-server / OpenAI names; llama.cpp's web page sends these from its settings).
    sp.repeat_penalty = static_cast<float>(get_num(body, "repeat_penalty", 1.0));
    sp.repeat_last_n = static_cast<int32_t>(get_num(body, "repeat_last_n", get_num(body, "penalty_last_n", 64)));
    sp.presence_penalty = static_cast<float>(get_num(body, "presence_penalty", 0.0));
    sp.frequency_penalty = static_cast<float>(get_num(body, "frequency_penalty", 0.0));
    sp.dry_multiplier = static_cast<float>(get_num(body, "dry_multiplier", 0.0));
    sp.dry_base = static_cast<float>(get_num(body, "dry_base", 1.75));
    sp.dry_allowed_length = static_cast<int32_t>(get_num(body, "dry_allowed_length", 2));
    sp.dry_penalty_last_n = static_cast<int32_t>(get_num(body, "dry_penalty_last_n", -1));
    if (const JsonValue* br = body.get("dry_sequence_breakers")) {
        if (const JsonArray* a = br->as_array()) {
            for (const JsonValue& v : *a) if (v.as_string()) sp.dry_sequence_breakers.push_back(*v.as_string());
            if (sp.dry_sequence_breakers.empty()) sp.dry_sequence_breakers = {std::string()}; // [] = no breakers
        }
    }
    {
        auto gbnf = request_grammar(body);
        if (!gbnf) { send_error(s, 400, "Bad Request", gbnf.error().message); return; }
        if (!gbnf->empty()) {
            auto g = parse_gbnf(*gbnf);
            if (!g) { send_error(s, 400, "Bad Request", g.error().message); return; }
            sp.grammar = *g;
            // While the model thinks, output is free; the grammar starts with the answer.
            if (chat && reasoning != Reasoning::Off)
                sp.grammar_trigger = tok.encode(style == ChatStyle::Inkling ? "<|content_text|>" : "</think>", true);
        }
    }
    // Log-probabilities: chat "logprobs": true + "top_logprobs": n (OpenAI, Ollama); completions "logprobs": n
    // (OpenAI legacy); "n_probs": n (llama-server). At most 20 alternatives, like OpenAI.
    int lp_top = -1;
    if (const JsonValue* lp = body.get("logprobs")) {
        if (auto b = lp->as_bool()) { if (*b) lp_top = static_cast<int>(get_num(body, "top_logprobs", 0)); }
        else if (auto n = lp->as_int()) lp_top = static_cast<int>(*n);
    }
    if (lp_top < 0 && get_num(body, "n_probs", 0) > 0) lp_top = static_cast<int>(get_num(body, "n_probs", 0));
    if (lp_top > 20) { send_error(s, 400, "Bad Request", "top_logprobs must be at most 20"); return; }
    std::vector<TokenLogprob> lp_all;    // filled by the sampler, one entry per generated position
    std::vector<TokenLogprob> lp_answer; // the entries of the answer's tokens (thinking left out), in order
    size_t lp_sent = 0;                  // entries of lp_answer already sent
    size_t lp_text_off = 0;              // completions: text offset of the next token
    if (lp_top >= 0) {
        sp.logprobs_out = &lp_all;
        sp.logprobs_top = static_cast<uint32_t>(lp_top);
    }
    const bool stream = get_bool(body, "stream", false);
    const bool per_token_timings = get_bool(body, "timings_per_token", false); // llama-server extensions
    const bool return_progress = get_bool(body, "return_progress", false);
    bool include_usage = false;
    if (const JsonValue* so = body.get("stream_options")) include_usage = get_bool(*so, "include_usage", false);
    const std::vector<std::string> stops = get_stops(body);

    std::vector<int32_t> ids = tok.encode(prompt, true);
    // Models whose tokenizer adds a BOS (Nanbeige: <|im_start|>) get it in front of raw prompts, as llama.cpp and
    // Hugging Face do; chat prompts that already start with it are left alone.
    if (tok.add_bos_token() && tok.bos_id() >= 0 && (ids.empty() || ids[0] != tok.bos_id())) ids.insert(ids.begin(), tok.bos_id());
    if (ids.empty()) { send_error(s, 400, "Bad Request", "prompt tokenized to nothing"); return; }
    double image_ms = 0.0;
    if (!images.empty()) {
        if (!engine.can_see_images()) {
            send_error(s, 400, "Bad Request", "this model cannot see images: put its vision projector (mmproj-<model>-F16.gguf) "
                                              "next to the model file, or pass --mmproj <file>");
            return;
        }
        std::vector<VisionImage> enc;
        for (const std::string& bytes : images) {
            Result<VisionImage> r = fail("");
            if (par) st.model_thread.run([&] { r = engine.encode_image(bytes); });
            else r = engine.encode_image(bytes);
            if (!r) { send_error(s, 400, "Bad Request", r.error().message); return; }
            image_ms += r->encode_ms;
            enc.push_back(std::move(*r));
        }
        auto placed = engine.place_images(ids, std::move(enc));
        if (!placed) { send_error(s, 400, "Bad Request", placed.error().message); return; }
        ids = std::move(*placed);
    }
    const size_t ctx = engine.context();
    if (ids.size() + 1 >= ctx) {
        send_error(s, 400, "Bad Request", "the conversation (" + std::to_string(ids.size()) +
                   " tokens) does not fit the context window of " + std::to_string(ctx) + " tokens");
        return;
    }
    size_t max_tokens = static_cast<size_t>(get_num(body, "max_completion_tokens", get_num(body, "max_tokens", get_num(body, "n_predict", -1))));
    if (get_num(body, "max_completion_tokens", get_num(body, "max_tokens", get_num(body, "n_predict", -1))) < 0) max_tokens = ctx;
    max_tokens = (std::max)(size_t(1), (std::min)(max_tokens, ctx - ids.size() - 1));

    const std::string id = std::string(api == Api::Anthropic ? "msg_" : api == Api::Responses ? "resp_" : chat ? "chatcmpl-" : "cmpl-") +
                           std::to_string(++st.req_counter);
    const long long created = unix_now();
    std::string text, thinking;
    size_t emitted = 0;      // bytes of `text` already streamed
    bool stopped_by_string = false;
    std::string stop_matched; // the stop string that ended the reply
    bool client_gone = false;
    std::vector<ToolCall> calls; // tool calls the model made

    if (stream) {
        send_all(s, std::string("HTTP/1.1 200 OK\r\nContent-Type: ") +
                        (ollama ? "application/x-ndjson" : "text/event-stream") +
                        "\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    }
    // One Ollama NDJSON object (message for /api/chat, response for /api/generate) without its closing brace.
    auto ollama_obj = [&](const std::string& content, const std::string& think, bool done, const std::string& tool_calls = {}) {
        std::string j = "{\"model\":\"" + json_escape(st.model_id) + "\",\"created_at\":\"" + iso_now() + "\",";
        if (api == Api::OllamaChat) {
            j += "\"message\":{\"role\":\"assistant\",\"content\":\"" + json_escape(content) + "\"";
            if (!think.empty()) j += ",\"thinking\":\"" + json_escape(think) + "\"";
            if (!tool_calls.empty()) j += ",\"tool_calls\":" + tool_calls;
            j += "},";
        } else {
            j += "\"response\":\"" + json_escape(content) + "\",";
            if (!think.empty()) j += "\"thinking\":\"" + json_escape(think) + "\",";
        }
        return j + "\"done\":" + (done ? "true" : "false");
    };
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
    // The not-yet-sent answer logprobs as a JSON field (",\"logprobs\":..."), empty when there are none.
    auto lp_take = [&](bool always = false) -> std::string {
        if (lp_top < 0 || (lp_sent >= lp_answer.size() && !always)) return {};
        auto bytes = [](const std::string& b) {
            std::string j = "[";
            for (size_t i = 0; i < b.size(); ++i) j += (i ? "," : "") + std::to_string(static_cast<unsigned char>(b[i]));
            return j + "]";
        };
        auto num = [](float v) {
            char b[32];
            std::snprintf(b, sizeof(b), "%.6g", std::isfinite(v) ? v : -9999.0f);
            return std::string(b);
        };
        auto item = [&](int32_t t, float lp) {
            const std::string b = tok.decode_token(t);
            return "{\"token\":\"" + json_escape(utf8_lossy(b)) + "\",\"logprob\":" + num(lp) + ",\"bytes\":" + bytes(b);
        };
        std::string j;
        if (chat || ollama) {
            // OpenAI chat: {"content":[{token, logprob, bytes, top_logprobs:[...]}]}; Ollama: the array alone.
            std::string arr = "[";
            for (size_t i = lp_sent; i < lp_answer.size(); ++i) {
                const TokenLogprob& e = lp_answer[i];
                arr += (i > lp_sent ? "," : "") + item(e.token, e.logprob) + ",\"top_logprobs\":[";
                for (size_t k = 0; k < e.top.size(); ++k) arr += (k ? "," : "") + item(e.top[k].first, e.top[k].second) + "}";
                arr += "]}";
            }
            arr += "]";
            j = ollama ? ",\"logprobs\":" + arr : ",\"logprobs\":{\"content\":" + arr + "}";
        } else {
            // OpenAI completions (legacy): parallel arrays; top_logprobs maps token text -> logprob.
            std::string toks = "[", lps = "[", tops = "[", offs = "[";
            for (size_t i = lp_sent; i < lp_answer.size(); ++i) {
                const TokenLogprob& e = lp_answer[i];
                const char* sep = i > lp_sent ? "," : "";
                const std::string b = tok.decode_token(e.token);
                toks += sep + ("\"" + json_escape(utf8_lossy(b)) + "\"");
                lps += sep + num(e.logprob);
                offs += sep + std::to_string(lp_text_off);
                lp_text_off += b.size();
                tops += std::string(sep) + "{";
                for (size_t k = 0; k < e.top.size(); ++k)
                    tops += (k ? "," : "") + ("\"" + json_escape(utf8_lossy(tok.decode_token(e.top[k].first))) + "\":") +
                            num(e.top[k].second);
                tops += "}";
            }
            j = ",\"logprobs\":{\"tokens\":" + toks + "],\"token_logprobs\":" + lps + "],\"top_logprobs\":" + tops +
                "],\"text_offset\":" + offs + "]}";
        }
        lp_sent = lp_answer.size();
        return j;
    };
    // Tool calls [from, to) as JSON: OpenAI {"index", "id", "type", "function": {"name", "arguments": "<json>"}};
    // Ollama {"function": {"index", "name", "arguments": {...}}}.
    auto calls_json = [&](size_t from, size_t to) {
        std::string j = "[";
        for (size_t i = from; i < to; ++i) {
            const ToolCall& c = calls[i];
            if (i > from) j += ",";
            if (ollama) {
                j += "{\"id\":\"" + json_escape(c.id) + "\",\"function\":{\"index\":" + std::to_string(i) + ",\"name\":\"" +
                     json_escape(c.name) + "\",\"arguments\":" + c.arguments + "}}";
            } else {
                j += "{\"index\":" + std::to_string(i) + ",\"id\":\"" + json_escape(c.id) +
                     "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(c.name) + "\",\"arguments\":\"" +
                     json_escape(c.arguments) + "\"}}";
            }
        }
        return j + "]";
    };
    std::optional<AltStream> alt_stream; // Anthropic / Responses streaming
    if (stream && alt) {
        alt_stream.emplace(alt_api, id, st.model_id, created, body.get("_echo"), [&](const std::string& rec) {
            if (client_gone) return;
            if (!send_all(s, rec)) { client_gone = true; engine.request_stop(); }
        });
    }
    auto chunk_json = [&](const std::string& delta, const std::string& think_delta, const char* finish) {
        if (alt) { // written by alt_stream; nothing for sse()
            if (alt_stream) { alt_stream->thinking(think_delta); alt_stream->text(delta); }
            return std::string();
        }
        // Logprobs go with the chunks that carry answer text (and the last one).
        const std::string lp = (!delta.empty() || finish) ? lp_take() : std::string();
        if (ollama) return ollama_obj(delta, think_delta, false) + lp + "}";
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
        j += lp + std::string(",\"finish_reason\":") + (finish ? std::string("\"") + finish + "\"" : "null") + "}]";
        if (!finish) j += live_timings();
        return j + "}";
    };
    auto sse = [&](const std::string& json) {
        if (client_gone || json.empty()) return;
        if (!send_all(s, ollama ? json + "\n" : "data: " + json + "\n\n")) {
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
    if (alt_stream) alt_stream->start(ids.size());
    if (stream && chat && api == Api::OpenAI) {
        sse(chunk_head() + "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]" +
            progress(0, 0.0) + "}");
    }

    size_t hold = 0;
    for (const std::string& stop : stops) hold = (std::max)(hold, stop.size() - 1);
    ReplyParser parser(style, reasoning);
    auto on_delta = [&](const ReplyParser::Delta& d) {
        for (const ReplyParser::RawToolCall& rc : d.calls) {
            auto tc = parse_tool_call(style, rc.name, rc.body, tools);
            if (!tc) {
                // Not a well-formed call: keep the model's text as part of the answer instead of losing it.
                ReplyParser::Delta t;
                t.content = style == ChatStyle::Inkling ? rc.body : "<tool_call>" + rc.body + "</tool_call>";
                if (!stopped_by_string) { text += t.content; if (stream) { sse(chunk_json(t.content, "", nullptr)); emitted = text.size(); } }
                continue;
            }
            tc->id = "call_" + std::to_string(created) + "_" + std::to_string(st.req_counter) + "_" + std::to_string(calls.size());
            calls.push_back(std::move(*tc));
            if (stream) {
                // Send any answer text held back for stop strings first, then the call.
                if (text.size() > emitted) { sse(chunk_json(text.substr(emitted), "", nullptr)); emitted = text.size(); }
                if (ollama) {
                    sse(ollama_obj("", "", false, calls_json(calls.size() - 1, calls.size())) + "}");
                } else if (alt) {
                    if (alt_stream) alt_stream->tool_call(calls.back());
                } else {
                    sse(chunk_head() + "\"delta\":{\"tool_calls\":" + calls_json(calls.size() - 1, calls.size()) +
                        "},\"finish_reason\":null}]}");
                }
            }
        }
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
                stop_matched = stop;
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
    uint64_t next_pos = ids.size(); // sequence position of the next reported token
    // Copies the sampler's entry for the token at `pos` into lp_answer (entries are in position order).
    auto lp_keep = [&](uint64_t pos) {
        for (size_t i = lp_all.size(); i-- > 0;) {
            if (lp_all[i].pos == pos) { lp_answer.push_back(lp_all[i]); return; }
            if (lp_all[i].pos < pos) return;
        }
    };
    auto on_token = [&](int32_t t) {
        generated.push_back(t);
        const uint64_t pos = next_pos++;
        if (n_generated++ == 0) {
            t_first = clock::now();
            if (stream && chat && return_progress && api == Api::OpenAI)
                sse(chunk_head() + "\"delta\":{},\"finish_reason\":null}]" +
                    progress(ids.size(), std::chrono::duration<double, std::milli>(t_first - t_start).count()) + "}");
        }
        if (stopped_by_string || client_gone) return;
        if (chat) {
            const ReplyParser::Delta d = parser.feed(tok, t);
            if (lp_top >= 0 && !parser.in_thinking() && !parser.in_tool_call() && !tok.is_special(t)) lp_keep(pos);
            on_delta(d);
        } else {
            if (lp_top >= 0) lp_keep(pos);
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
        next_pos += close.size();
        const size_t used = gr->generated_tokens + close.size();
        if (used < max_tokens && cont.size() + 1 < ctx) {
            const size_t left = (std::min)(max_tokens - used, ctx - cont.size() - 1);
            SamplerParams sp2 = sp;
            sp2.grammar_trigger.clear(); // the thinking is closed: the answer starts now
            auto gr2 = engine.generate(cont, left, sp2, on_token);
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
        if (alt_stream) alt_stream->error(gr.error().message);
        else if (stream && ollama) sse("{\"error\":\"" + json_escape(gr.error().message) + "\"}");
        else if (stream) sse("{\"error\":{\"message\":\"" + json_escape(gr.error().message) + "\"}}");
        else send_error(s, 500, "Internal Server Error", gr.error().message);
        return;
    }
    const char* finish = (stopped_by_string || gr->ended_turn) ? (calls.empty() ? "stop" : "tool_calls") : "length";
    const std::string usage = "{\"prompt_tokens\":" + std::to_string(ids.size()) +
                              ",\"completion_tokens\":" + std::to_string(gr->generated_tokens) +
                              ",\"total_tokens\":" + std::to_string(ids.size() + gr->generated_tokens) + "}";
    char tbuf[400];
    std::snprintf(tbuf, sizeof(tbuf),
                  "{\"cache_n\":%zu,\"prompt_n\":%zu,\"prompt_ms\":%.2f,\"prompt_per_second\":%.3f,"
                  "\"predicted_n\":%zu,\"predicted_ms\":%.2f,\"predicted_per_second\":%.3f",
                  gr->reused_tokens, gr->prompt_tokens - gr->reused_tokens, gr->prefill_ms, gr->prefill_tps,
                  gr->generated_tokens, gr->decode_ms, gr->decode_tps);
    std::string timings = tbuf;
    if (dropped_messages > 0) timings += ",\"dropped_messages\":" + std::to_string(dropped_messages);
    if (image_ms > 0.0) { char ib[48]; std::snprintf(ib, sizeof(ib), ",\"image_ms\":%.2f", image_ms); timings += ib; }
    if (gr->draft_n > 0) // llama-server's names
        timings += ",\"draft_n\":" + std::to_string(gr->draft_n) + ",\"draft_n_accepted\":" + std::to_string(gr->draft_accepted);
    timings += "}";
    if (alt) {
        AltReply r;
        r.text = text;
        r.thinking = thinking;
        r.calls = calls;
        r.finish = finish;
        r.stop_sequence = stop_matched;
        r.input_tokens = ids.size();
        r.cached_tokens = gr->reused_tokens;
        r.output_tokens = gr->generated_tokens;
        if (!thinking.empty()) r.reasoning_tokens = tok.encode(thinking, false).size();
        if (stream) {
            if (text.size() > emitted) alt_stream->text(text.substr(emitted));
            alt_stream->finish(r);
        } else {
            send_response(s, 200, "OK", alt_reply_json(alt_api, id, st.model_id, created, r, body.get("_echo")));
        }
        const JsonValue* echo = body.get("_echo");
        const JsonValue* store = echo ? echo->get("store") : nullptr;
        if (api == Api::Responses && !(store && store->as_bool() && !*store->as_bool())) {
            JsonArray conv = *body.get("messages")->as_array();
            conv.push_back(alt_assistant_message(r));
            std::lock_guard<std::mutex> lk(st.responses_mu);
            st.responses[id] = std::move(conv);
            st.response_order.push_back(id);
            while (st.response_order.size() > 256) {
                st.responses.erase(st.response_order.front());
                st.response_order.pop_front();
            }
        }
        return;
    }
    if (ollama) {
        const double total_ms = std::chrono::duration<double, std::milli>(clock::now() - t_start).count();
        char ob[400];
        std::snprintf(ob, sizeof(ob),
                      ",\"done_reason\":\"%s\",\"total_duration\":%lld,\"load_duration\":0,\"prompt_eval_count\":%zu,"
                      "\"prompt_eval_duration\":%lld,\"eval_count\":%zu,\"eval_duration\":%lld}",
                      std::strcmp(finish, "length") == 0 ? "length" : "stop", (long long)(total_ms * 1e6), ids.size(),
                      (long long)(gr->prefill_ms * 1e6), gr->generated_tokens, (long long)(gr->decode_ms * 1e6));
        if (stream) {
            if (text.size() > emitted) sse(chunk_json(text.substr(emitted), "", nullptr));
            sse(ollama_obj("", "", true) + lp_take() + ob);
        } else {
            send_response(s, 200, "OK",
                          ollama_obj(text, thinking, true, calls.empty() ? std::string() : calls_json(0, calls.size())) +
                              lp_take(true) + ob);
        }
        return;
    }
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
        // OpenAI: content is null when the reply is only tool calls.
        out += "\"message\":{\"role\":\"assistant\",\"content\":" +
               (text.empty() && !calls.empty() ? std::string("null") : "\"" + json_escape(text) + "\"");
        if (!thinking.empty()) out += ",\"reasoning_content\":\"" + json_escape(thinking) + "\"";
        if (!calls.empty()) out += ",\"tool_calls\":" + calls_json(0, calls.size());
        out += "}";
    } else {
        out += "\"text\":\"" + json_escape(text) + "\"";
    }
    out += lp_take(true) + std::string(",\"finish_reason\":\"") + finish + "\"}],\"usage\":" + usage + ",\"timings\":" + timings + "}";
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
    const bool levels = inkling || e.style() == ChatStyle::Qwen4; // the UI's Low / Medium / High pick an effort
    std::string j = "{\"default_generation_settings\":{\"params\":{\"temperature\":0.7,\"top_k\":20,\"top_p\":0.8,"
                    "\"min_p\":0.0,\"max_tokens\":-1,\"n_predict\":-1,\"stream\":false,"
                    "\"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"],\"reasoning_format\":\"auto\"},"
                    "\"n_ctx\":" + n_ctx + "},";
    j += "\"total_slots\":1,\"model_alias\":\"" + json_escape(st.model_id) + "\",\"model_path\":\"" +
         json_escape(st.model_id) + "\",";
    j += std::string("\"modalities\":{\"vision\":") + (e.can_see_images() ? "true" : "false") +
         ",\"video\":false,\"audio\":false},"
         "\"endpoint_slots\":true,\"endpoint_props\":false,\"endpoint_metrics\":false,\"ui\":true,\"ui_settings\":{},";
    j += "\"chat_template\":\"" + json_escape(e.chat_template()) + "\",";
    // Thinking: Qwen3.5 has on/off (the UI's Off / Low / Medium / High all map to on); Inkling and Qwen4 have effort
    // levels (Qwen4: low / high = its default / xhigh; Low thinks far less, which on a slow PC is most of the wait).
    j += std::string("\"chat_template_caps\":{\"supports_object_arguments\":false,\"supports_parallel_tool_calls\":false,"
                     "\"supports_preserve_reasoning\":false,\"supports_reasoning_effort\":") +
         (levels ? "true" : "false") +
         ",\"supports_string_content\":true,\"supports_system_role\":true,\"supports_tool_calls\":false,"
         "\"supports_tools\":false,\"supports_typed_content\":false,\"reasoning_effort_levels\":" +
         (levels ? "[\"low\",\"medium\",\"high\"]" : "[]") + ",\"reasoning_effort_rejected\":[]},";
    j += "\"build_info\":\"ramyainfer\",\"is_sleeping\":false,\"cors_proxy_enabled\":false,";
    // Ours (used by /lite and scripts).
    j += "\"n_ctx\":" + n_ctx + ",\"chat_format\":\"" + style_name(e.style()) + "\",\"architecture\":\"" +
         json_escape(e.arch()) + "\",\"description\":\"" + json_escape(e.description()) + "\"}";
    return j;
}

// A generation request. A model switch (if the request names another model) is done on the model thread; then
// the request runs on this connection thread if the engine takes parallel requests, else on the model thread.
void handle_generate(SOCKET s, ServerState& st, const JsonValue& body, bool chat, Api api = Api::OpenAI,
                     bool template_only = false) {
    struct Busy {
        std::atomic<int>& b;
        explicit Busy(std::atomic<int>& x) : b(x) { ++b; }
        ~Busy() { --b; }
    };
    Result<void> sw;
    bool par = false;
    std::optional<Busy> busy; // counted in the same model-thread job as the switch, so none can come in between
    st.model_thread.run([&] {
        sw = ensure_model(st, get_str(body, "model"));
        par = sw && st.engine && st.engine->parallel() > 0;
        if (par) { busy.emplace(st.busy); return; }
        // one request at a time: all of it runs here
        Busy b(st.busy);
        std::shared_lock<std::shared_mutex> model_lock(st.model_mu);
        std::lock_guard<std::mutex> lock(st.engine_mu);
        handle_generate_on(s, st, body, chat, api, template_only, sw);
    });
    if (!par) return;
    std::shared_lock<std::shared_mutex> model_lock(st.model_mu);
    handle_generate_on(s, st, body, chat, api, template_only, sw);
}

// Embeddings: OpenAI /v1/embeddings ("input": text, list of texts, token ids or lists of them; "encoding_format":
// "float" or "base64"), llama-server /embedding ("content"), Ollama /api/embed ("input") and /api/embeddings
// ("prompt"). Runs on the model thread.
void handle_embeddings(SOCKET s, ServerState& st, const JsonValue& body, int kind /*0 OpenAI, 1 Ollama embed, 2 Ollama embeddings*/) {
    auto err = [&](int code, const char* status, const std::string& msg) {
        if (kind) send_ollama_error(s, code, status, msg);
        else send_error(s, code, status, msg);
    };
    if (auto sw = ensure_model(st, get_str(body, "model")); !sw) { err(404, "Not Found", sw.error().message); return; }
    std::shared_lock<std::shared_mutex> model_lock(st.model_mu);
    std::lock_guard<std::mutex> lock(st.engine_mu);
    if (!st.engine) { err(503, "Service Unavailable", "no model is loaded"); return; }
    const Tokenizer& tok = st.engine->tokenizer();
    const JsonValue* in = body.get(kind == 2 ? "prompt" : "input");
    if (!in && kind == 0) in = body.get("content");
    std::vector<std::vector<int32_t>> inputs;
    std::string bad;
    auto add = [&](const JsonValue& v) {
        if (const std::string* t = v.as_string()) { inputs.push_back(tok.encode(*t, false)); return; }
        if (const JsonArray* a = v.as_array()) { // token ids
            std::vector<int32_t> ids;
            for (const JsonValue& x : *a) {
                auto i = x.as_int();
                if (!i || *i < 0 || *i >= static_cast<int64_t>(tok.vocab_size())) { bad = "token ids must be numbers in the vocabulary"; return; }
                ids.push_back(static_cast<int32_t>(*i));
            }
            inputs.push_back(std::move(ids));
            return;
        }
        bad = "'input' must be a text, a list of texts, or token ids";
    };
    if (!in) bad = kind == 2 ? "'prompt' is required" : "'input' is required";
    else if (const JsonArray* a = in->as_array(); a && !a->empty() && !(*a)[0].as_int()) for (const JsonValue& v : *a) add(v);
    else add(*in);
    if (bad.empty() && inputs.empty()) bad = "'input' is empty";
    for (const auto& ids : inputs) if (bad.empty() && ids.empty()) bad = "an input is empty";
    if (!bad.empty()) { err(400, "Bad Request", bad); return; }
    const bool b64 = get_str(body, "encoding_format") == "base64";
    size_t n_tok = 0;
    std::string items;
    for (size_t k = 0; k < inputs.size(); ++k) {
        auto e = st.engine->embed(inputs[k], st.pooling_last);
        if (!e) { err(400, "Bad Request", e.error().message); return; }
        n_tok += inputs[k].size();
        std::string vec;
        if (b64 && kind == 0) {
            static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            const auto* p = reinterpret_cast<const uint8_t*>(e->data());
            const size_t n = e->size() * sizeof(float);
            vec = "\"";
            for (size_t i = 0; i < n; i += 3) {
                const uint32_t v = (uint32_t(p[i]) << 16) | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
                vec += A[(v >> 18) & 63];
                vec += A[(v >> 12) & 63];
                vec += i + 1 < n ? A[(v >> 6) & 63] : '=';
                vec += i + 2 < n ? A[v & 63] : '=';
            }
            vec += "\"";
        } else {
            vec = "[";
            char b[32];
            for (size_t i = 0; i < e->size(); ++i) {
                std::snprintf(b, sizeof(b), i ? ",%.7g" : "%.7g", static_cast<double>((*e)[i]));
                vec += b;
            }
            vec += "]";
        }
        if (kind == 0) items += std::string(k ? "," : "") + "{\"object\":\"embedding\",\"index\":" + std::to_string(k) + ",\"embedding\":" + vec + "}";
        else items += (k ? "," : "") + vec;
    }
    const std::string model = json_escape(st.model_id);
    if (kind == 0)
        send_response(s, 200, "OK", "{\"object\":\"list\",\"data\":[" + items + "],\"model\":\"" + model +
                                    "\",\"usage\":{\"prompt_tokens\":" + std::to_string(n_tok) + ",\"total_tokens\":" + std::to_string(n_tok) + "}}");
    else if (kind == 1)
        send_response(s, 200, "OK", "{\"model\":\"" + model + "\",\"embeddings\":[" + items + "],\"prompt_eval_count\":" + std::to_string(n_tok) + "}");
    else
        send_response(s, 200, "OK", "{\"embedding\":" + items + "}");
}

// llama-server's slot persistence: POST /slots/0?action=save|restore|erase {"filename": "name.bin"}. Files live in
// --slot-save-path; names with a path are refused. Runs on the model thread.
void handle_slot_action(SOCKET s, ServerState& st, const std::string& action, const JsonValue& body) {
    std::shared_lock<std::shared_mutex> model_lock(st.model_mu);
    std::lock_guard<std::mutex> lock(st.engine_mu);
    if (!st.engine) { send_error(s, 503, "Service Unavailable", "no model is loaded"); return; }
    if (st.busy > 0) { send_error(s, 503, "Service Unavailable", "requests are being generated; try again when they finish"); return; }
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    auto ms = [&] { return std::chrono::duration<double, std::milli>(clock::now() - t0).count(); };
    if (action == "erase") {
        st.engine->clear_state();
        send_response(s, 200, "OK", "{\"id_slot\":0,\"n_erased\":1}");
        return;
    }
    const std::string name = get_str(body, "filename");
    if (name.empty() || name.size() > 200 || name.find_first_of("/\\:") != std::string::npos || name.find("..") != std::string::npos) {
        send_error(s, 400, "Bad Request", "'filename' must be a plain file name (no folders)");
        return;
    }
    const std::filesystem::path dir = widen_utf8(st.slot_save_path);
    const std::filesystem::path file = dir / widen_utf8(name);
    char b[256];
    if (action == "save") {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        auto r = st.engine->save_state(file.wstring());
        if (!r) { send_error(s, 400, "Bad Request", r.error().message); return; }
        const auto bytes = std::filesystem::file_size(file, ec);
        std::snprintf(b, sizeof(b), "\",\"n_saved\":%zu,\"n_written\":%llu,\"timings\":{\"save_ms\":%.3f}}", *r,
                      static_cast<unsigned long long>(ec ? 0 : bytes), ms());
    } else if (action == "restore") {
        auto r = st.engine->load_state(file.wstring());
        if (!r) { send_error(s, 400, "Bad Request", r.error().message); return; }
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(file, ec);
        std::snprintf(b, sizeof(b), "\",\"n_restored\":%zu,\"n_read\":%llu,\"timings\":{\"restore_ms\":%.3f}}", r->size(),
                      static_cast<unsigned long long>(ec ? 0 : bytes), ms());
    } else {
        send_error(s, 400, "Bad Request", "unknown action (supported: save, restore, erase)");
        return;
    }
    send_response(s, 200, "OK", "{\"id_slot\":0,\"filename\":\"" + json_escape(name) + b);
}

// The loaded model first, then (when switching is on) the other models in the models folder.
struct ListedModel { std::string id; uint64_t bytes = 0; bool loaded = false; };
std::vector<ListedModel> listed_models(const ServerState& st) {
    std::vector<ListedModel> v;
    v.push_back({st.model_id, st.engine->file_bytes(), true});
    if (!st.allow_switch) return v;
    const std::string loaded = model_key(narrow_utf8(st.engine_opts.model_path));
    for (const LocalModel& m : find_local_models()) {
        if (model_key(m.name) == loaded) continue;
        std::error_code ec;
        const auto n = std::filesystem::file_size(widen_utf8(m.path), ec);
        v.push_back({model_stem(m.name), ec ? 0 : static_cast<uint64_t>(n), false});
    }
    return v;
}

std::string models_json(const ServerState& st) {
    std::string data, models;
    for (const ListedModel& m : listed_models(st)) {
        const std::string id = json_escape(m.id);
        const std::string ctx = m.loaded ? ",\"n_ctx\":" + std::to_string(st.engine->context()) : std::string();
        const bool sees = m.loaded && st.engine->can_see_images();
        if (!data.empty()) { data += ","; models += ","; }
        data += "{\"id\":\"" + id + "\",\"aliases\":[\"" + id + "\"],\"tags\":[],\"object\":\"model\","
                "\"architecture\":{\"input_modalities\":[\"text\"" + (sees ? ",\"image\"" : "") + "],\"output_modalities\":[\"text\"]},\"created\":" +
                std::to_string(unix_now()) + ",\"owned_by\":\"ramyainfer\",\"status\":{\"value\":\"" +
                (m.loaded ? "loaded" : "unloaded") + "\"},\"meta\":{\"size\":" + std::to_string(m.bytes) + ctx + "}}";
        models += "{\"name\":\"" + id + "\",\"model\":\"" + id + "\",\"type\":\"model\","
                  "\"capabilities\":[\"completion\"" + (sees ? ",\"vision\"" : "") + "],\"details\":{\"format\":\"gguf\"}}";
    }
    return "{\"object\":\"list\",\"data\":[" + data + "],\"models\":[" + models + "]}";
}

template <class F>
void with_json(SOCKET s, const HttpRequest& req, F&& f) {
    auto jr = parse_json(req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return; }
    f(*jr);
}

// Ollama request -> the OpenAI-shaped body handle_generate reads. /api/generate becomes a chat turn
// (system + prompt) unless "raw" is set, in which case the prompt goes to the model as is.
// Ollama sends images as base64 strings next to the text; as OpenAI content parts: the images, then the text.
JsonValue ollama_content(const std::string& text, const JsonValue* images) {
    if (!images || !images->as_array() || images->as_array()->empty()) return JsonValue{text};
    JsonArray parts;
    for (const JsonValue& im : *images->as_array()) {
        if (!im.as_string()) continue;
        JsonObject url, part;
        url["url"] = JsonValue{"data:image/*;base64," + *im.as_string()};
        part["type"] = JsonValue{std::string("image_url")};
        part["image_url"] = JsonValue{url};
        parts.push_back(JsonValue{part});
    }
    JsonObject tp;
    tp["type"] = JsonValue{std::string("text")};
    tp["text"] = JsonValue{text};
    parts.push_back(JsonValue{tp});
    return JsonValue{parts};
}

JsonValue ollama_to_openai(const JsonValue& in, bool is_chat, bool& as_chat) {
    JsonObject out;
    if (is_chat) {
        JsonArray msgs;
        if (const JsonValue* m = in.get("messages"); m && m->as_array()) {
            for (const JsonValue& x : *m->as_array()) {
                JsonObject mo;
                mo["role"] = JsonValue{get_str(x, "role", "user")};
                mo["content"] = ollama_content(get_str(x, "content"), x.get("images"));
                if (const JsonValue* th = x.get("thinking"); th && th->as_string()) mo["reasoning_content"] = *th;
                for (const char* k : {"tool_calls", "tool_name", "tool_call_id", "name"})
                    if (const JsonValue* v = x.get(k)) mo[k] = *v;
                msgs.push_back(JsonValue{mo});
            }
        }
        out["messages"] = JsonValue{msgs};
        as_chat = true;
    } else if (get_bool(in, "raw", false)) {
        out["prompt"] = JsonValue{get_str(in, "prompt")};
        as_chat = false;
    } else {
        JsonArray msgs;
        const std::string sys = get_str(in, "system");
        if (!sys.empty()) {
            JsonObject m;
            m["role"] = JsonValue{std::string("system")};
            m["content"] = JsonValue{sys};
            msgs.push_back(JsonValue{m});
        }
        JsonObject m;
        m["role"] = JsonValue{std::string("user")};
        m["content"] = ollama_content(get_str(in, "prompt"), in.get("images"));
        msgs.push_back(JsonValue{m});
        out["messages"] = JsonValue{msgs};
        as_chat = true;
    }
    out["stream"] = JsonValue{get_bool(in, "stream", true)}; // Ollama streams unless told not to
    if (const JsonValue* f = in.get("format")) out["format"] = *f;
    if (const JsonValue* t = in.get("tools")) out["tools"] = *t;
    if (const JsonValue* m = in.get("model")) out["model"] = *m;
    if (const JsonValue* v = in.get("logprobs")) out["logprobs"] = *v;
    if (const JsonValue* v = in.get("top_logprobs")) out["top_logprobs"] = *v;
    if (const JsonValue* t = in.get("think")) {
        if (t->as_bool()) {
            JsonObject kw;
            kw["enable_thinking"] = *t;
            out["chat_template_kwargs"] = JsonValue{kw};
        } else if (t->as_string()) {
            out["reasoning_effort"] = *t;
        }
    }
    if (const JsonValue* o = in.get("options"); o && o->as_object()) {
        static const std::pair<const char*, const char*> kMap[] = {
            {"temperature", "temperature"}, {"top_p", "top_p"}, {"top_k", "top_k"}, {"min_p", "min_p"},
            {"seed", "seed"}, {"num_predict", "max_tokens"}, {"repeat_penalty", "repeat_penalty"},
            {"repeat_last_n", "repeat_last_n"}, {"presence_penalty", "presence_penalty"},
            {"frequency_penalty", "frequency_penalty"}, {"stop", "stop"}};
        for (const auto& [from, to] : kMap)
            if (const JsonValue* v = o->get(from)) out[to] = *v;
    }
    return JsonValue{out};
}

// Model size and quantization guessed from the file name (e.g. "Qwen3.5-4B-Q4_K_M").
void name_details(const std::string& id, std::string& params, std::string& quant) {
    params.clear();
    quant.clear();
    for (size_t i = 0; i < id.size(); ++i) {
        if ((i == 0 || id[i - 1] == '-' || id[i - 1] == '_') && std::isdigit(static_cast<unsigned char>(id[i]))) {
            size_t j = i;
            while (j < id.size() && (std::isdigit(static_cast<unsigned char>(id[j])) || id[j] == '.')) ++j;
            if (j < id.size() && (id[j] == 'B' || id[j] == 'b') && (j + 1 == id.size() || id[j + 1] == '-' || id[j + 1] == '_')) {
                params = id.substr(i, j - i + 1);
                params.back() = 'B';
            }
        }
    }
    const size_t q = id.find("-Q");
    const size_t t = id.find("-PTQ");
    if (q != std::string::npos) quant = id.substr(q + 1);
    else if (t != std::string::npos) quant = id.substr(t + 1);
    for (const char* tag : {"-mtp"}) if (quant.size() > 4 && quant.substr(quant.size() - 4) == tag) quant.resize(quant.size() - 4);
}

std::string ollama_details(const std::string& name) {
    std::string params, quant;
    name_details(name, params, quant);
    std::string low = model_key(name);
    const char* family = low.find("inkling") != std::string::npos ? "inkling2" : "qwen";
    return "{\"parent_model\":\"\",\"format\":\"gguf\",\"family\":\"" + std::string(family) + "\",\"families\":[\"" +
           family + "\"],\"parameter_size\":\"" + json_escape(params) + "\",\"quantization_level\":\"" +
           json_escape(quant) + "\"}";
}

// /api/tags: every listed model; /api/ps: the loaded one.
std::string ollama_models_json(const ServerState& st, bool running) {
    std::string out;
    for (const ListedModel& m : listed_models(st)) {
        if (running && !m.loaded) continue;
        const std::string id = json_escape(m.id);
        std::string j = "{\"name\":\"" + id + "\",\"model\":\"" + id + "\",\"size\":" + std::to_string(m.bytes) +
                        ",\"digest\":\"\",\"details\":" + ollama_details(m.id);
        if (running) j += ",\"expires_at\":\"2099-01-01T00:00:00Z\",\"size_vram\":0,\"context_length\":" +
                          std::to_string(st.engine->context());
        else j += ",\"modified_at\":\"" + iso_now() + "\"";
        out += (out.empty() ? "" : ",") + j + "}";
    }
    return out;
}

std::string ollama_show_json(const ServerState& st) {
    return "{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"" + json_escape(st.engine->chat_template()) +
           "\",\"details\":" + ollama_details(st.model_id) + ",\"model_info\":{\"general.context_length\":" +
           std::to_string(st.engine->context()) + "},\"capabilities\":[\"completion\",\"thinking\",\"tools\"" +
           (st.engine->can_see_images() ? ",\"vision\"" : "") + "]}";
}

// Downloads started from the web page's Hugging Face browser. Each runs on its own thread; the page polls
// /ramyainfer/downloads for progress. They finish into the models folder, where the model list finds them.
struct DlJob {
    int id = 0;
    std::string repo, file, state = "starting", error, part, path; // state: starting|downloading|extras|done|failed|cancelled
    std::vector<HfFile> files;
    double total = 0, done_before = 0;
    std::atomic<bool> cancel{false};
};
std::mutex g_dl_mu;
std::vector<std::shared_ptr<DlJob>> g_dl;

void run_download(std::shared_ptr<DlJob> j, bool extras) {
    auto set = [&](const char* st, const std::string& err = "") {
        std::lock_guard<std::mutex> lk(g_dl_mu);
        j->state = st;
        j->error = err;
    };
    std::vector<HfFile> files;
    if (std::string e = hf_plan(j->repo, j->file, extras, files); !e.empty()) { set("failed", e); return; }
    {
        std::lock_guard<std::mutex> lk(g_dl_mu);
        j->files = files;
        for (const HfFile& f : files) j->total += f.size;
        j->path = files.front().dest;
        j->state = "downloading";
    }
    std::fprintf(stderr, "[serve] downloading %s from %s\n", j->file.c_str(), j->repo.c_str());
    for (const HfFile& f : files) {
        std::string part;
        {
            std::lock_guard<std::mutex> lk(g_dl_mu);
            j->part = narrow_utf8(std::filesystem::path(widen_utf8(f.dest + ".part")).wstring());
        }
        const std::string e = hf_download(f, j->cancel, part);
        if (!e.empty() && (!f.optional || j->cancel.load())) {
            set(j->cancel.load() ? "cancelled" : "failed", e);
            std::fprintf(stderr, "[serve] download of %s: %s\n", j->file.c_str(), e.c_str());
            return;
        }
        std::lock_guard<std::mutex> lk(g_dl_mu);
        j->done_before += f.size;
        j->part.clear();
    }
    const std::string base = model_base_name(std::filesystem::path(widen_utf8(j->path)).stem().string());
    if (extras && j->files.size() >= 1 && mtp_head_eligible(base)) { set("extras"); fetch_mtp_head(base); }
    set("done");
    std::fprintf(stderr, "[serve] downloaded %s\n", j->path.c_str());
}

std::string downloads_json() {
    std::lock_guard<std::mutex> lk(g_dl_mu);
    std::string out = "[";
    for (size_t i = 0; i < g_dl.size(); ++i) {
        const DlJob& j = *g_dl[i];
        double done = j.done_before;
        std::error_code ec;
        if (!j.part.empty() && j.state == "downloading") { // a stopped job's .part may already belong to a new try
            const auto n = std::filesystem::file_size(widen_utf8(j.part), ec);
            if (!ec) done += static_cast<double>(n);
        }
        out += (i ? "," : "") + std::string("{\"id\":") + std::to_string(j.id) + ",\"repo\":\"" + json_escape(j.repo) +
               "\",\"file\":\"" + json_escape(j.file) + "\",\"state\":\"" + j.state + "\",\"error\":\"" +
               json_escape(j.error) + "\",\"total\":" + std::to_string(j.total) + ",\"done\":" + std::to_string(done) +
               ",\"path\":\"" + json_escape(j.path) + "\"}";
    }
    return out + "]";
}

// A request made by this server's own page (or by a program such as curl, which sends no Origin), not by another
// web site the browser happens to have open: the /ramyainfer/ endpoints below can open windows and load files.
bool same_origin(const HttpRequest& req) {
    if (!req.fetch_site.empty() && req.fetch_site != "same-origin" && req.fetch_site != "none") return false;
    if (req.origin.empty()) return true;
    return req.origin == "http://" + req.host;
}

// The Models panel of the web page (src/app/webui/models_panel.js): every model on this computer, the model library,
// the system file picker and "show in folder". Returns false if `path` is not one of these endpoints.
bool handle_models_api(SOCKET s, ServerState& st, const HttpRequest& req, const std::string& path) {
    if (path.rfind("/ramyainfer/", 0) != 0 || path == "/ramyainfer/models.js") return false;
    namespace fs = std::filesystem;
    const bool manage = st.local_only && st.allow_switch;
    if (path == "/ramyainfer/downloads" && req.method == "GET") {
        send_response(s, 200, "OK", downloads_json());
        return true;
    }
    // Hugging Face with the user's token: only for this computer's own page (the token stays on this computer).
    if (path == "/ramyainfer/hf-account" && req.method == "GET") {
        if (!manage || !same_origin(req)) { send_error(s, 403, "Forbidden", "only from this computer's own page"); return true; }
        std::string src;
        const bool has = !hf_token(&src).empty();
        const std::string who = has ? hf_whoami() : std::string();
        send_response(s, 200, "OK", std::string("{\"token\":") + (has ? "true" : "false") + ",\"source\":\"" + src +
                                        "\",\"user\":\"" + json_escape(who) + "\"}");
        return true;
    }
    if (path == "/ramyainfer/hf" && req.method == "GET") { // ?p=/api/models...: the Hugging Face API, signed in
        if (!manage || !same_origin(req)) { send_error(s, 403, "Forbidden", "only from this computer's own page"); return true; }
        const size_t q = req.path.find("?p=");
        const std::string api = q == std::string::npos ? std::string() : req.path.substr(q + 3);
        bool safe = api.rfind("/api/models", 0) == 0;
        for (char c : api)
            if (!std::isalnum(static_cast<unsigned char>(c)) && !std::strchr("/_.-?=&%,+:[]", c)) safe = false;
        if (!safe) { send_error(s, 400, "Bad Request", "only /api/models queries"); return true; }
        long code = 0;
        // The panel URL-encodes the API path once; undo the encoding of the separators it needs.
        std::string dec;
        for (size_t i = 0; i < api.size(); ++i) {
            if (api[i] == '%' && i + 2 < api.size()) {
                const std::string h = api.substr(i + 1, 2);
                if (h == "3F" || h == "3f") { dec += '?'; i += 2; continue; }
                if (h == "26") { dec += '&'; i += 2; continue; }
                if (h == "3D" || h == "3d") { dec += '='; i += 2; continue; }
                if (h == "2F" || h == "2f") { dec += '/'; i += 2; continue; }
            }
            dec += api[i];
        }
        const std::string body = hf_api_get(dec, &code);
        if (body.empty()) send_error(s, code ? static_cast<int>(code) : 502, "Bad Gateway", "Hugging Face did not answer");
        else send_response(s, 200, "OK", body);
        return true;
    }
    if (path == "/ramyainfer/library" && req.method == "GET") {
        std::string loaded;
        { std::shared_lock<std::shared_mutex> lk(st.model_mu); loaded = narrow_utf8(st.engine_opts.model_path); }
        std::error_code ec;
        const fs::path loaded_abs = fs::absolute(widen_utf8(loaded), ec);
        const ModelLibrary lib = load_model_library();
        std::string j = "{\"loaded\":\"" + json_escape(manage ? narrow_utf8(loaded_abs.wstring()) : st.model_id) +
                        "\",\"loaded_id\":\"" + json_escape(st.model_id) + "\",\"can_manage\":" + (manage ? "true" : "false") +
#ifdef _WIN32
                        ",\"can_browse\":" + (manage ? "true" : "false") +
#else
                        ",\"can_browse\":false" +
#endif
                        // What the Hugging Face browser marks as runnable (see load_chat_engine in engine.cpp).
                        ",\"archs\":[\"qwen3\",\"qwen35\",\"qwen3moe\",\"qwen35moe\",\"qwen4exp\",\"nanbeige\",\"inkling2\","
                        "\"inkling2_loop\"],\"ram_gb\":" + std::to_string(total_ram_gb()) +
                        ",\"models\":[";
        bool first = true;
        for (const LocalModel& m : find_local_models()) {
            const fs::path p = widen_utf8(m.path);
            const bool is_loaded = fs::equivalent(p, loaded_abs, ec);
            const bool in_lib = std::find(lib.files.begin(), lib.files.end(), m.path) != lib.files.end();
            j += std::string(first ? "" : ",") + "{\"id\":\"" + json_escape(model_stem(m.name)) + "\",\"name\":\"" +
                 json_escape(m.name) + "\",\"size_gb\":" + std::to_string(m.size_gb) + ",\"source\":\"" + m.source +
                 "\",\"loaded\":" + (is_loaded ? "true" : "false") + ",\"in_library\":" + (in_lib ? "true" : "false");
            if (manage) j += ",\"path\":\"" + json_escape(m.path) + "\",\"folder\":\"" +
                             json_escape(narrow_utf8(p.parent_path().wstring())) + "\"";
            j += "}";
            first = false;
        }
        j += "],\"folders\":[";
        if (manage)
            for (size_t i = 0; i < lib.folders.size(); ++i) j += (i ? ",\"" : "\"") + json_escape(lib.folders[i]) + "\"";
        j += "]}";
        send_response(s, 200, "OK", j);
        return true;
    }
    if (req.method != "POST") { send_error(s, 405, "Method Not Allowed", "use POST"); return true; }
    if (!manage) {
        send_error(s, 403, "Forbidden", st.allow_switch ? "the server is open to the network (--host): models can be "
                   "managed only from this computer's own server (127.0.0.1)" : "model switching is off (--no-switch)");
        return true;
    }
    if (!same_origin(req)) { send_error(s, 403, "Forbidden", "not from this server's page"); return true; }
    auto jr = parse_json(req.body.empty() ? "{}" : req.body);
    if (!jr) { send_error(s, 400, "Bad Request", "invalid JSON body"); return true; }
    const std::string arg = get_str(*jr, "path");
    auto ok = [&](const std::string& extra) { send_response(s, 200, "OK", "{\"ok\":true" + extra + "}"); };
    if (path == "/ramyainfer/browse") {
        const std::string picked = pick_model_path_dialog(get_str(*jr, "kind") == "folder");
        if (!picked.empty()) {
            const std::string err = model_library_add(picked);
            if (!err.empty()) { send_error(s, 400, "Bad Request", err); return true; }
        }
        ok(",\"path\":\"" + json_escape(picked) + "\"");
    } else if (path == "/ramyainfer/add") {
        const std::string err = model_library_add(arg);
        if (!err.empty()) send_error(s, 400, "Bad Request", err);
        else ok("");
    } else if (path == "/ramyainfer/remove") {
        if (!model_library_remove(arg)) send_error(s, 404, "Not Found", "not in the model list: " + arg);
        else ok("");
    } else if (path == "/ramyainfer/reveal") {
        std::string target = arg;
        if (target.empty()) { // the models folder
            std::error_code ec;
            fs::create_directories("models", ec);
            target = narrow_utf8(fs::absolute("models", ec).wstring());
        }
        if (!reveal_in_file_manager(target)) send_error(s, 404, "Not Found", "cannot open " + target);
        else ok("");
    } else if (path == "/ramyainfer/download") {
        auto j = std::make_shared<DlJob>();
        j->repo = get_str(*jr, "repo");
        j->file = get_str(*jr, "file");
        const JsonValue* ex = jr->get("extras");
        const bool extras = !(ex && ex->as_bool() && !*ex->as_bool());
        {
            std::lock_guard<std::mutex> lk(g_dl_mu);
            for (const auto& o : g_dl)
                if (o->repo == j->repo && o->file == j->file && (o->state == "starting" || o->state == "downloading" || o->state == "extras")) {
                    send_error(s, 409, "Conflict", "already downloading " + j->file);
                    return true;
                }
            j->id = static_cast<int>(g_dl.size()) + 1;
            g_dl.push_back(j);
        }
        std::thread([j, extras] { run_download(j, extras); }).detach();
        ok(",\"id\":" + std::to_string(j->id));
    } else if (path == "/ramyainfer/download/cancel") {
        const JsonValue* idv = jr->get("id");
        const int id = idv && idv->as_double() ? static_cast<int>(*idv->as_double()) : 0;
        std::lock_guard<std::mutex> lk(g_dl_mu);
        bool hit = false;
        for (auto& o : g_dl) if (o->id == id) { o->cancel = true; hit = true; }
        if (hit) ok(""); else send_error(s, 404, "Not Found", "no such download");
    } else if (path == "/ramyainfer/hf-token") {
        const std::string err = hf_token_save(get_str(*jr, "token"));
        if (!err.empty()) { send_error(s, 400, "Bad Request", err); return true; }
        std::string src;
        const bool has = !hf_token(&src).empty();
        long code = 0;
        const std::string who = has ? hf_whoami(&code) : std::string();
        if (!get_str(*jr, "token").empty() && who.empty() && code == 401 && src == "saved") {
            hf_token_save("");
            send_error(s, 400, "Bad Request", "Hugging Face did not accept this token");
            return true;
        }
        ok(std::string(",\"token\":") + (has ? "true" : "false") + ",\"source\":\"" + src + "\",\"user\":\"" +
           json_escape(who) + "\"");
    } else if (path == "/ramyainfer/use") {
        std::error_code ec;
        if (!is_model_file_path(arg) || !fs::is_regular_file(widen_utf8(arg), ec)) {
            send_error(s, 400, "Bad Request", "not a model file (.gguf or .packed): " + arg);
            return true;
        }
        Result<void> r;
        st.model_thread.run([&] { r = ensure_model(st, arg); });
        if (!r) send_error(s, 409, "Conflict", r.error().message);
        else ok(",\"model\":\"" + json_escape(st.model_id) + "\"");
    } else {
        send_error(s, 404, "Not Found", "unknown endpoint");
    }
    return true;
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
    } else if (handle_models_api(s, st, req, path)) {
    } else if (req.method == "GET" && (path == "/lite" || path == "/lite/")) {
        send_response(s, 200, "OK", std::string_view(reinterpret_cast<const char*>(kWebUiHtml), sizeof(kWebUiHtml) - 1),
                      "text/html; charset=utf-8");
    } else if (req.method == "GET" && (path == "/health" || path == "/v1/health")) {
        send_response(s, 200, "OK", "{\"status\":\"ok\"}");
    } else if (req.method == "GET" && (path == "/v1/models" || path == "/models")) {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        if (st.engine) send_response(s, 200, "OK", models_json(st));
        else send_error(s, 503, "Service Unavailable", "no model is loaded");
    } else if (req.method == "GET" && path == "/props") {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        if (st.engine) send_response(s, 200, "OK", props_json(st));
        else send_error(s, 503, "Service Unavailable", "no model is loaded");
    } else if (req.method == "GET" && path == "/slots") {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        send_response(s, 200, "OK", "[{\"id\":0,\"n_ctx\":" + std::to_string(st.engine ? st.engine->context() : 0) +
                                    ",\"speculative\":false,\"is_processing\":" + (st.busy > 0 ? "true" : "false") + "}]");
    } else if (req.method == "POST" && (path == "/v1/completions" || path == "/completions" || path == "/completion")) {
        with_json(s, req, [&](const JsonValue& b) { handle_generate(s, st, b, false); });
    } else if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
        with_json(s, req, [&](const JsonValue& b) { handle_generate(s, st, b, true); });
    } else if (req.method == "POST" && (path == "/slots/0" || path == "/slots/0/")) {
        const size_t a = req.path.find("action=");
        const std::string action = a == std::string::npos ? "" : req.path.substr(a + 7, req.path.find('&', a) - a - 7);
        auto jr = parse_json(req.body.empty() ? "{}" : req.body);
        if (!jr) send_error(s, 400, "Bad Request", "invalid JSON body");
        else st.model_thread.run([&] { handle_slot_action(s, st, action, *jr); });
    } else if (req.method == "POST" && (path == "/v1/embeddings" || path == "/embeddings" || path == "/embedding" ||
                                        path == "/api/embed" || path == "/api/embeddings")) {
        const int kind = path == "/api/embed" ? 1 : path == "/api/embeddings" ? 2 : 0;
        auto jr = parse_json(req.body);
        if (!jr) {
            if (kind) send_ollama_error(s, 400, "Bad Request", "invalid JSON body");
            else send_error(s, 400, "Bad Request", "invalid JSON body");
        } else {
            st.model_thread.run([&] { handle_embeddings(s, st, *jr, kind); });
        }
    } else if (req.method == "POST" && path == "/apply-template") {
        with_json(s, req, [&](const JsonValue& b) { handle_generate(s, st, b, true, Api::OpenAI, true); });
    } else if (req.method == "POST" && (path == "/api/chat" || path == "/api/generate")) {
        auto jr = parse_json(req.body);
        if (!jr) {
            send_ollama_error(s, 400, "Bad Request", "invalid JSON body");
        } else {
            const bool is_chat = path == "/api/chat";
            bool as_chat = true;
            const JsonValue body = ollama_to_openai(*jr, is_chat, as_chat);
            handle_generate(s, st, body, as_chat, is_chat ? Api::OllamaChat : Api::OllamaGenerate);
        }
    } else if (req.method == "POST" && (path == "/v1/messages" || path == "/v1/messages/count_tokens")) {
        auto jr = parse_json(req.body);
        auto body = jr ? anthropic_to_openai(*jr) : Result<JsonValue>(fail("invalid JSON body"));
        if (!body) {
            send_response(s, 400, "Bad Request", alt_error_json(AltApi::Anthropic, 400, body.error().message));
        } else {
            const bool count = path == "/v1/messages/count_tokens";
            handle_generate(s, st, *body, true, Api::Anthropic, count);
        }
    } else if (req.method == "POST" && path == "/v1/responses") {
        auto jr = parse_json(req.body);
        Result<JsonValue> body = fail("invalid JSON body");
        if (jr) {
            JsonArray history;
            const std::string prev = get_str(*jr, "previous_response_id");
            bool found = prev.empty();
            if (!prev.empty()) {
                std::lock_guard<std::mutex> lk(st.responses_mu);
                if (auto it = st.responses.find(prev); it != st.responses.end()) { history = it->second; found = true; }
            }
            body = found ? responses_to_openai(*jr, prev.empty() ? nullptr : &history)
                         : Result<JsonValue>(fail("previous response '" + prev + "' not found (the server keeps the last 256)"));
        }
        if (!body) send_response(s, 400, "Bad Request", alt_error_json(AltApi::Responses, 400, body.error().message));
        else handle_generate(s, st, *body, true, Api::Responses);
    } else if (req.method == "GET" && (path == "/api/tags" || path == "/api/ps")) {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        if (st.engine) send_response(s, 200, "OK", "{\"models\":[" + ollama_models_json(st, path == "/api/ps") + "]}");
        else send_ollama_error(s, 503, "Service Unavailable", "no model is loaded");
    } else if (req.method == "GET" && path == "/api/version") {
        send_response(s, 200, "OK", "{\"version\":\"0.13.0\"}");
    } else if (req.method == "POST" && path == "/api/show") {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        if (st.engine) send_response(s, 200, "OK", ollama_show_json(st));
        else send_ollama_error(s, 503, "Service Unavailable", "no model is loaded");
    } else if (path.rfind("/api/", 0) == 0) {
        send_ollama_error(s, 501, "Not Implemented", "this Ollama endpoint is not supported by ramyainfer");
    } else if (req.method == "POST" && path == "/tokenize") {
        handle_tokenize(s, st, req);
    } else if (req.method == "POST" && path == "/detokenize") {
        handle_detokenize(s, st, req);
    } else if (req.method == "POST" && path == "/v1/chat/completions/control") {
        auto jr = parse_json(req.body);
        if (!jr || get_str(*jr, "action") != "reasoning_end") {
            send_error(s, 400, "Bad Request", "unknown control action (supported: reasoning_end)");
        } else if (st.busy == 0) {
            send_response(s, 200, "OK", "{\"success\":false,\"message\":\"no active completion\"}");
        } else {
            st.end_reasoning = true;
            send_response(s, 200, "OK", "{\"success\":true}");
        }
    } else if (req.method == "DELETE" && path == "/v1/stream") {
        std::shared_lock<std::shared_mutex> lk(st.model_mu);
        if (st.busy > 0 && st.engine) st.engine->request_stop();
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
    eo.draft = opt.draft;
    eo.mtp_head = opt.mtp_head;
    eo.dflash = opt.dflash;
    eo.cache_ram_mb = opt.cache_ram_mb;
    eo.mmproj = opt.mmproj;
    eo.cache_type = opt.cache_type;
    eo.prompt_cache = opt.prompt_cache;
    eo.prompt_cache_mb = opt.prompt_cache_mb;
    eo.loras = opt.loras;
    if (opt.parallel > 1 && eo.draft == "auto") eo.draft = "off"; // a draft model works one request at a time
    if (opt.parallel > 1 && eo.mtp_head == "auto") eo.mtp_head = "off"; // so does the draft head
    if (opt.parallel > 1 && eo.dflash == "auto") eo.dflash = "off";     // and DFlash
    std::fprintf(stderr, "Loading the model ...\n");
    auto er = load_chat_engine(eo);
    if (!er) {
        std::fprintf(stderr, "Load failed: %s\n", er.error().message.c_str());
        return 1;
    }
    ServerState st;
    st.owned = std::move(*er);
    st.engine = st.owned.get();
    st.engine_opts = eo;
    st.allow_switch = opt.allow_switch;
    st.local_only = opt.host == "127.0.0.1" || opt.host == "localhost" || opt.host == "::1";
    st.slot_save_path = opt.slot_save_path;
    st.model_id = opt.model_id;
    st.parallel = opt.parallel;
    st.pooling_last = opt.pooling_last;
    st.model_thread.set_idle([&st] { return st.engine && st.engine->pump(); });
    setup_parallel(st);
    ChatEngine* engine = st.engine;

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
        else if (a == "--draft" || a == "-md") o.draft = next();
        else if (a == "--no-draft") o.draft = "off";
        else if (a == "--cache-ram" || a == "-cram") o.cache_ram_mb = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--mmproj" || a == "-mm") o.mmproj = next();
        else if (a == "--no-mmproj") o.mmproj = "off";
        else if (a == "--cache-type" || a == "-ctk" || a == "-ctv" || a == "--cache-type-k" || a == "--cache-type-v") o.cache_type = next();
        else if (a == "--lora") o.loras.push_back(next());
        else if (a == "--lora-scaled") { std::string f = next(); o.loras.push_back(f + "=" + next()); }
        else if (a == "--parallel" || a == "-np") o.parallel = std::atoi(next());
        else if (a == "--prompt-cache") o.prompt_cache = next();
        else if (a == "--mtp-head") o.mtp_head = next();
        else if (a == "--dflash") o.dflash = next();
        else if (a == "--prompt-cache-mb") o.prompt_cache_mb = std::strtoull(next(), nullptr, 10);
        else if (a == "--pooling") {
            const std::string v = next();
            if (v != "mean" && v != "last") { std::fprintf(stderr, "--pooling takes mean or last\n"); return 1; }
            o.pooling_last = v == "last";
        }
        else if (a == "--alias") o.model_id = next();
        else if (a == "--open") o.open_browser = true;
        else if (a == "--no-open") o.open_browser = false;
        else if (a == "--no-switch") o.allow_switch = false;
        else if (a == "--slot-save-path") o.slot_save_path = next();
        else if (a == "-h" || a == "--help") {
            std::printf("ramyainfer %s [-m model] [--host 127.0.0.1] [--port 8080] [--ctx 4096] [-t threads]\n"
                        "               [--gpu auto|cuda|vk|off] [--speculate] [--draft auto|off|PATH] [--cache-ram MB] [--mmproj auto|off|FILE] [--cache-type bf16|q8_0|q4_0] [--lora FILE[:scale]] [--prompt-cache DIR] [--mtp-head auto|off|FILE] [--dflash auto|off|PATH] [--parallel N] [--pooling mean|last] [--alias name] [--%s] [--no-switch]\n"
                        "Without -m it uses the model in the 'models' folder (or asks which one).\n"
                        "A request naming another model in the 'models' folder (\"model\": \"Qwen3.5-2B-Q8_0\" or\n"
                        "\"qwen3.5-2b\") loads it in place of the current one; --no-switch keeps the first model.\n"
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
