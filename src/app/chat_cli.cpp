// Interactive chat in the terminal (like llama-cli's conversation mode).
//
//   ramyainfer chat [-m model] [--think off|low|medium|high] [--system "..."] [--temp 0.7] [-n 2048] [--ctx 4096]
//
// The conversation is kept as the exact token history, so each new turn only computes the new tokens.
// Ctrl+C stops the current reply; Ctrl+C at the prompt (or /exit) quits.

#include "app/chat_cli.hpp"

#include "app/engine.hpp"
#include "app/model_store.hpp"
#include "platform/os.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace winfer {

namespace {

std::atomic<ChatEngine*> g_engine{nullptr};
std::atomic<bool> g_generating{false};

#ifdef _WIN32
BOOL WINAPI on_ctrl(DWORD type) {
    if ((type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) && g_generating.load()) {
        if (ChatEngine* e = g_engine.load()) e->request_stop();
        return TRUE; // keep running: only the reply stops
    }
    return FALSE;
}
#else
void on_sigint(int) {
    if (g_generating.load()) {
        if (ChatEngine* e = g_engine.load()) e->request_stop();
        return;
    }
    std::_Exit(130);
}
#endif

struct Term {
    bool color = false;
    const char* dim() const { return color ? "\x1b[90m" : ""; }
    const char* green() const { return color ? "\x1b[32m" : ""; }
    const char* bold() const { return color ? "\x1b[1m" : ""; }
    const char* reset() const { return color ? "\x1b[0m" : ""; }
};

Term setup_terminal(bool want_color) {
    Term t;
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (want_color && GetConsoleMode(out, &mode) &&
        SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING | ENABLE_PROCESSED_OUTPUT)) {
        t.color = true;
    }
    SetConsoleCtrlHandler(on_ctrl, TRUE);
#else
    t.color = want_color && isatty(1);
    std::signal(SIGINT, on_sigint);
#endif
    return t;
}

// One line of UTF-8 from the keyboard (or a pipe). nullopt at end of input.
std::optional<std::string> read_line() {
#ifdef _WIN32
    HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode = 0;
    if (GetConsoleMode(in, &mode)) {
        std::wstring w;
        wchar_t buf[512];
        for (;;) {
            DWORD n = 0;
            if (!ReadConsoleW(in, buf, 512, &n, nullptr)) return std::nullopt;
            if (n == 0) return std::nullopt;
            w.append(buf, n);
            if (!w.empty() && w.back() == L'\n') break;
            if (w.size() == 1 && w[0] == 26) return std::nullopt; // Ctrl+Z
        }
        while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
        if (w.empty()) return std::string();
        const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
        std::string s(static_cast<size_t>(len), '\0');
        WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), len, nullptr, nullptr);
        return s;
    }
#endif
    std::string s;
    if (!std::getline(std::cin, s)) return std::nullopt;
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    if (s.starts_with("\xEF\xBB\xBF")) s.erase(0, 3); // byte-order mark some shells put at the start of a pipe
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
    return s.substr(a, b - a);
}

std::wstring widen(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

void print_help(const Term& t) {
    std::printf("%sType a message and press Enter. Commands:%s\n"
                "  /think off|low|medium|high   let the model think before answering (slower, often smarter)\n"
                "  /system <text>               set instructions for the assistant and start over\n"
                "  /reset                       forget the conversation\n"
                "  /image <file>                show the model a picture (jpg, png, bmp, gif); then ask about it\n"
                "  /save <name>  /load <name>   keep the conversation in the 'sessions' folder / continue it later\n"
                "  /stats                       show or hide speed after each answer\n"
                "  /exit                        quit (Ctrl+C at this prompt also quits)\n"
                "  End a line with \\ to keep typing on the next line. Ctrl+C while it answers stops the answer.\n",
                t.bold(), t.reset());
}

} // namespace

bool launched_from_explorer() {
#ifdef _WIN32
    // A console that only this process uses was created for it: the .exe was double-clicked.
    DWORD ids[4];
    return GetConsoleProcessList(ids, 4) == 1;
#else
    return false;
#endif
}

int run_chat(const ChatOptions& co) {
    Term term = setup_terminal(co.color);

    std::string model_path = co.model_path;
    if (model_path.empty()) {
        model_path = choose_model_interactively(!co.offer_download);
        if (model_path.empty()) {
            if (!co.offer_download || !find_local_models().empty()) return 1;
            const double ram = total_ram_gb();
            const char* pick = (ram >= 7.5) ? "qwen3.5-4b" : "qwen3.5-0.8b";
            const CatalogModel* cm = find_catalog_model(pick);
            if (!cm) return 1;
            std::printf("Welcome! There is no AI model on this computer yet.\n"
                        "A model is the AI's \"brain\": one big file, downloaded once, then everything works offline.\n\n"
                        "Download %s now (%.1f GB; %s)?\nType y and press Enter: ", pick, cm->size_gb, cm->about);
            std::fflush(stdout);
            auto ans = read_line();
            if (!ans || (trim(*ans) != "y" && trim(*ans) != "Y" && trim(*ans) != "yes")) return 1;
            char a0[] = "ramyainfer", a1[] = "pull";
            std::string a2s = pick;
            char* av[] = {a0, a1, a2s.data(), nullptr};
            if (cmd_pull(3, av) != 0) return 1;
            model_path = choose_model_interactively();
            if (model_path.empty()) return 1;
        }
    }

    std::printf("%sLoading %s ...%s\n", term.dim(), model_path.c_str(), term.reset());
    std::fflush(stdout);
    EngineOptions eo = co.engine;
    eo.model_path = widen(model_path);
    auto er = load_chat_engine(eo);
    if (!er) {
        std::fprintf(stderr, "Could not load the model: %s\n", er.error().message.c_str());
        return 1;
    }
    std::unique_ptr<ChatEngine> engine = std::move(*er);
    g_engine.store(engine.get());
    const Tokenizer& tok = engine->tokenizer();
    const ChatStyle style = engine->style();

    std::printf("%s%s%s\n", term.dim(), engine->description().c_str(), term.reset());
    print_help(term);

    Reasoning reasoning = co.reasoning;
    std::string system_text = co.system_prompt;
    bool show_stats = co.show_stats;
    std::vector<int32_t> history;           // the conversation so far; each image is one <|image_pad|> here
    bool first_turn = true;
    std::vector<VisionImage> conv_images;    // the images in `history`, in order
    std::vector<VisionImage> pending_images; // added with /image, sent with the next message
    auto reset = [&] {
        std::string head = style == ChatStyle::Qwen4 ? qwen4_effort_system(reasoning) : std::string();
        if (!system_text.empty()) head += render_system(style, system_text);
        history = head.empty() ? std::vector<int32_t>{} : tok.encode(head, true);
        first_turn = true;
        conv_images.clear();
    };
    reset();
    SamplerParams sp = co.sampling;
    uint64_t turn_counter = 0;

    for (;;) {
        std::printf("\n%s> %s", term.green(), term.reset());
        std::fflush(stdout);
        std::string text;
        bool eof = false;
        for (;;) {
            auto line = read_line();
            if (!line) { eof = true; break; }
            if (!line->empty() && line->back() == '\\') {
                line->pop_back();
                text += *line + "\n";
                std::printf("%s. %s", term.green(), term.reset());
                std::fflush(stdout);
                continue;
            }
            text += *line;
            break;
        }
        if (eof && text.empty()) break;
        const std::string t = trim(text);
        if (t.empty()) continue;

        if (t[0] == '/') {
            if (t == "/exit" || t == "/quit" || t == "/bye") break;
            if (t == "/help" || t == "/?") { print_help(term); continue; }
            if (t == "/reset" || t == "/clear") { reset(); std::printf("(conversation cleared)\n"); continue; }
            if (t == "/stats") { show_stats = !show_stats; std::printf("(speed display %s)\n", show_stats ? "on" : "off"); continue; }
            if (t.starts_with("/think")) {
                Reasoning r;
                const std::string arg = trim(t.substr(6));
                if (arg.empty()) { std::printf("(thinking is %s)\n", reasoning_name(reasoning)); continue; }
                if (!parse_reasoning(arg, r)) { std::printf("Use /think off, /think low, /think medium or /think high\n"); continue; }
                reasoning = r;
                std::printf("(thinking %s)\n", reasoning_name(reasoning));
                continue;
            }
            if (t.starts_with("/save") || t.starts_with("/load")) {
                const bool save = t.starts_with("/save");
                std::string name = trim(t.substr(5));
                if (name.empty() || name.find_first_of("/\\:") != std::string::npos || name.find("..") != std::string::npos) {
                    std::printf("Use %s <name>, for example %s trip-plan\n", save ? "/save" : "/load", save ? "/save" : "/load");
                    continue;
                }
                if (name.find('.') == std::string::npos) name += ".ristate";
                std::error_code ec;
                std::filesystem::create_directories("sessions", ec);
                const std::wstring file = (std::filesystem::path("sessions") / widen(name)).wstring();
                if (save) {
                    auto r = engine->save_state(file);
                    if (!r) std::printf("Could not save: %s\n", r.error().message.c_str());
                    else std::printf("(saved %zu tokens to sessions\\%s)\n", *r, name.c_str());
                } else {
                    auto r = engine->load_state(file);
                    if (!r) { std::printf("Could not load: %s\n", r.error().message.c_str()); continue; }
                    // The saved state ends with the model's last reply; close that turn the way the template does.
                    history = *r;
                    conv_images.clear();
                    const std::vector<int32_t> end = tok.encode(assistant_turn_end(style), true);
                    history.insert(history.end(), end.begin(), end.end());
                    first_turn = false;
                    std::printf("(continuing the saved conversation: %zu tokens, nothing recomputed)\n", r->size());
                }
                continue;
            }
            if (t.starts_with("/image")) {
                std::string path = trim(t.substr(6));
                if (path.size() >= 2 && path.front() == '"' && path.back() == '"') path = path.substr(1, path.size() - 2);
                if (path.empty()) { std::printf("Use /image <file>, for example /image photo.jpg\n"); continue; }
                if (!engine->can_see_images()) {
                    std::printf("This model cannot see images. It needs its vision file (mmproj-<model>-F16.gguf) in the\n"
                                "models folder; 'ramyainfer pull <model>' downloads it for the models that have one.\n");
                    continue;
                }
                std::ifstream f(std::filesystem::path(widen(path)), std::ios::binary);
                if (!f) { std::printf("Could not open %s\n", path.c_str()); continue; }
                const std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                auto r = engine->encode_image(bytes);
                if (!r) { std::printf("Could not read the image: %s\n", r.error().message.c_str()); continue; }
                std::printf("%s(image added: %u pieces, looked at in %.0f ms; now type your question)%s\n", term.dim(),
                            r->gw * r->gh, r->encode_ms, term.reset());
                pending_images.push_back(std::move(*r));
                continue;
            }
            if (t.starts_with("/system")) {
                system_text = trim(t.substr(7));
                reset();
                std::printf("(new instructions set; conversation cleared)\n");
                continue;
            }
            std::printf("Unknown command. Type /help for the list.\n");
            continue;
        }

        std::string user_text = t;
        if (!pending_images.empty()) {
            std::string marks;
            for (size_t i = 0; i < pending_images.size(); ++i) marks += kImageMarker;
            user_text = marks + "\n" + t;
        }
        // The prompt with every image of the conversation expanded to its pieces.
        auto expand = [&](const std::vector<int32_t>& raw) -> Result<std::vector<int32_t>> {
            if (conv_images.empty() && pending_images.empty()) return raw;
            std::vector<VisionImage> all = conv_images;
            all.insert(all.end(), pending_images.begin(), pending_images.end());
            return engine->place_images(raw, std::move(all));
        };
        std::vector<int32_t> raw = history;
        const std::vector<int32_t> turn = tok.encode(render_user_turn(style, user_text, reasoning, first_turn), true);
        raw.insert(raw.end(), turn.begin(), turn.end());
        auto ex = expand(raw);
        if (!ex) { std::printf("Could not use the image: %s\n", ex.error().message.c_str()); pending_images.clear(); continue; }
        std::vector<int32_t> ids = std::move(*ex);
        const uint32_t ctx = engine->context();
        if (ids.size() + 64 > ctx) {
            // Too long: start over, keeping the instructions and this question.
            reset();
            raw = history;
            const std::vector<int32_t> t2 = tok.encode(render_user_turn(style, user_text, reasoning, true), true);
            raw.insert(raw.end(), t2.begin(), t2.end());
            ex = expand(raw);
            if (!ex) { std::printf("Could not use the image: %s\n", ex.error().message.c_str()); pending_images.clear(); continue; }
            ids = std::move(*ex);
            std::printf("%s(the conversation filled the memory window of %u tokens; older messages were dropped)%s\n",
                        term.dim(), ctx, term.reset());
            if (ids.size() + 64 > ctx) {
                std::printf("That message is too long for a context of %u tokens. Start with a larger --ctx.\n", ctx);
                continue;
            }
        }
        const size_t max_new = (std::min)(static_cast<size_t>(co.max_tokens), static_cast<size_t>(ctx) - ids.size() - 1);

        // With a grammar, the thinking stays free text; the grammar starts with the answer.
        if (sp.grammar)
            sp.grammar_trigger = reasoning == Reasoning::Off
                                     ? std::vector<int32_t>{}
                                     : tok.encode(style == ChatStyle::Inkling ? "<|content_text|>" : "</think>", true);
        ReplyParser parser(style, reasoning);
        std::vector<int32_t> generated;
        bool in_think_shown = false;
        if (!sp.greedy() && !co.seed_given) sp.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) + (++turn_counter);
        auto emit = [&](const ReplyParser::Delta& d) {
            if (!d.thinking.empty()) {
                if (!in_think_shown) { std::printf("%s(thinking) ", term.dim()); in_think_shown = true; }
                std::printf("%s%s", term.dim(), d.thinking.c_str());
            }
            if (!d.content.empty()) {
                if (in_think_shown) { std::printf("%s\n\n", term.reset()); in_think_shown = false; }
                std::fwrite(d.content.data(), 1, d.content.size(), stdout);
            }
            std::fflush(stdout);
        };
        std::printf("\n");
        g_generating.store(true);
        auto gr = engine->generate(ids, max_new, sp, [&](int32_t id) {
            generated.push_back(id);
            emit(parser.feed(tok, id));
        });
        g_generating.store(false);
        emit(parser.flush());
        std::printf("%s\n", term.reset());
        if (!gr) {
            std::fprintf(stderr, "Error: %s\n", gr.error().message.c_str());
            reset();
            continue;
        }
        if (gr->ended_turn && parser.in_thinking())
            std::printf("%s(the model stopped while still thinking and gave no final answer; ask again or try /think off)%s\n",
                        term.dim(), term.reset());
        if (!gr->ended_turn && generated.size() >= max_new)
            std::printf("%s(stopped at the %zu-token answer limit; raise it with -n)%s\n", term.dim(), max_new, term.reset());
        if (show_stats) {
            std::printf("%s[%zu tokens, %.1f tokens/s | read %zu new prompt tokens at %.1f tokens/s]%s\n", term.dim(),
                        gr->generated_tokens, gr->decode_tps,
                        gr->prompt_tokens - gr->reused_tokens, gr->prefill_tps, term.reset());
        }
        history = std::move(raw);
        history.insert(history.end(), generated.begin(), generated.end());
        for (VisionImage& im : pending_images) conv_images.push_back(std::move(im));
        pending_images.clear();
        const std::vector<int32_t> end = tok.encode(assistant_turn_end(style), true);
        history.insert(history.end(), end.begin(), end.end());
        first_turn = false;
    }
    g_engine.store(nullptr);
    return 0;
}

int cmd_chat(int argc, char** argv, ChatOptions co) {
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "-m" || a == "--model") co.model_path = next();
        else if (a == "--system" || a == "-sys") co.system_prompt = next();
        else if (a == "--think" || a == "--reasoning") {
            if (!parse_reasoning(next(), co.reasoning)) { std::fprintf(stderr, "--think takes off|low|medium|high\n"); return 1; }
        }
        else if (a == "-n" || a == "--n-predict") co.max_tokens = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--ctx" || a == "-c") co.engine.max_context = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "-t" || a == "--threads") co.engine.threads = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--temp") co.sampling.temperature = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") co.sampling.top_k = static_cast<uint32_t>(std::atoi(next()));
        else if (a == "--top-p") co.sampling.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--min-p") co.sampling.min_p = static_cast<float>(std::atof(next()));
        else if (a == "--seed") { co.sampling.seed = std::strtoull(next(), nullptr, 10); co.seed_given = true; }
        else if (a.rfind("--", 0) == 0 && i + 1 < argc && apply_sampling_flag(a, argv[i + 1], co.sampling)) ++i;
        else if (std::string gerr; const int gr = apply_grammar_flag(a, i + 1 < argc ? argv[i + 1] : nullptr, co.sampling, gerr)) {
            if (gr < 0) { std::fprintf(stderr, "%s\n", gerr.c_str()); return 1; }
            ++i;
        }
        else if (a == "--speculate") co.engine.speculate = true;
        else if ((a == "--draft" || a == "-md") && i + 1 < argc) co.engine.draft = argv[++i];
        else if (a == "--no-draft") co.engine.draft = "off";
        else if ((a == "--mmproj" || a == "-mm") && i + 1 < argc) co.engine.mmproj = argv[++i];
        else if ((a == "--cache-type" || a == "-ctk" || a == "-ctv") && i + 1 < argc) co.engine.cache_type = argv[++i];
        else if (a == "--prompt-cache" && i + 1 < argc) co.engine.prompt_cache = argv[++i];
        else if (a == "--mtp-head" && i + 1 < argc) co.engine.mtp_head = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) co.engine.dflash = argv[++i];
        else if (a == "--prompt-cache-mb" && i + 1 < argc) co.engine.prompt_cache_mb = std::strtoull(argv[++i], nullptr, 10);
        else if (a == "--lora" && i + 1 < argc) co.engine.loras.push_back(argv[++i]);
        else if (a == "--lora-scaled" && i + 2 < argc) { std::string f = argv[++i]; co.engine.loras.push_back(f + "=" + argv[++i]); }
        else if (a == "--no-color") co.color = false;
        else if (a == "--stats") co.show_stats = true;
        else if (a == "--gpu") { if (!vk::parse_gpu_mode(next(), co.engine.gpu_mode)) { std::fprintf(stderr, "--gpu takes auto|cuda|vk|off\n"); return 1; } }
        else if (a == "-h" || a == "--help") {
            std::printf("ramyainfer chat [-m model] [--think off|low|medium|high] [--system \"instructions\"]\n"
                        "                [--temp 0.7] [--top-p 0.8] [--top-k 20] [--min-p 0] [--seed N] [-n 2048]\n"
                        "                [--ctx 4096] [-t threads] [--gpu auto|cuda|vk|off] [--stats] [--no-color]\n"
                        "                [--draft auto|off|FILE] [--mmproj auto|off|FILE] [--cache-type bf16|q8_0|q4_0] [--prompt-cache DIR] [--mtp-head auto|off|FILE] [--dflash auto|off|PATH]\n"
                        "                [--lora FILE[:scale]] (repeat for several adapters)\n"
                        "Without -m it uses the model in the 'models' folder (or asks which one).\n"
                        "Repetition control:\n%s"
                        "Every reply as JSON: --json-schema JSON | --json-schema-file F | --grammar GBNF | --grammar-file F\n",
                        kSamplingFlagsHelp);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option '%s' (see: ramyainfer chat --help)\n", a.c_str());
            return 1;
        }
    }
    return run_chat(co);
}

} // namespace winfer
