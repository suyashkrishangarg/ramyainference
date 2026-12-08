#include "app/engine.hpp"

#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "models/inkling2.hpp"
#include "models/qwen35.hpp"

#include <cstdio>
#include <filesystem>
#include <string_view>

namespace winfer {

namespace {

std::string narrow_name(const std::wstring& path) {
    size_t s = path.find_last_of(L"/\\");
    std::wstring base = (s == std::wstring::npos) ? path : path.substr(s + 1);
    std::string out;
    for (wchar_t c : base) out.push_back((c >= 32 && c < 127) ? static_cast<char>(c) : '?');
    return out;
}

struct ModelHeader {
    std::string arch = "qwen3";
    std::string chat_template;
};

Result<ModelHeader> read_header(const std::wstring& path) {
    uint64_t hdr = 0;
    if (path.ends_with(L".packed")) {
        auto pf = PackedFile::open(path);
        if (!pf) return pf.error();
        hdr = pf->footer.hdr_copy_off;
    }
    auto gf = GGUFFile::open(path, hdr);
    if (!gf) return gf.error();
    ModelHeader h;
    h.arch = gf->get_str("general.architecture").value_or("qwen3");
    h.chat_template = gf->get_str("tokenizer.chat_template").value_or("");
    return h;
}

class QwenEngine final : public ChatEngine {
public:
    Result<void> load(const EngineOptions& o, const std::string& arch, const std::string& tmpl) {
        Qwen35RunConfig rc;
        rc.max_context = o.max_context;
        rc.threads = o.threads;
        rc.max_isa = o.max_isa;
        rc.mem_mode = o.mem_mode;
        rc.gpu_mode = o.gpu_mode;
        if (auto r = model_.load(o.model_path, rc); !r) return r.error();
        speculate_ = o.speculate;
        arch_ = arch;
        set_file_info(o.model_path, tmpl);
        // Qwen3.5-style templates prefill "<think>\n" when thinking is on; Qwen3 lets the model open it.
        style_ = (tmpl.find("enable_thinking is defined and enable_thinking is true") != std::string::npos)
                     ? ChatStyle::Qwen35 : ChatStyle::Qwen3;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (%s, context %u) loaded in %.1f s",
                      narrow_name(o.model_path).c_str(), arch.c_str(), o.max_context, model_.load_stats().load_ms / 1000.0);
        desc_ = buf;
        return {};
    }
    const Tokenizer& tokenizer() const override { return model_.tokenizer(); }
    uint32_t context() const override { return model_.run_config().max_context; }
    std::string description() const override { return desc_; }
    void request_stop() override { model_.request_stop(); }
    Result<EngineResult> generate(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                  const std::function<void(int32_t)>& on_token) override {
        EngineResult er;
        auto gr = model_.generate(ids, max_new, speculate_, sp, [&](int32_t t) {
            if (is_end_token(t)) { er.ended_turn = true; return; }
            ++er.generated_tokens;
            if (on_token) on_token(t);
        });
        if (!gr) return gr.error();
        er.prompt_tokens = gr->prompt_tokens;
        er.reused_tokens = gr->reused_prompt_tokens;
        er.prefill_ms = gr->prefill_ms;
        er.prefill_tps = gr->prefill_tps;
        er.decode_ms = gr->decode_ms;
        er.decode_tps = gr->decode_tps;
        return er;
    }

private:
    Qwen35Model model_;
    bool speculate_ = false;
    std::string desc_;
};

class InklingEngine final : public ChatEngine {
public:
    Result<void> load(const EngineOptions& o, const std::string& arch, const std::string& tmpl) {
        Inkling2RunConfig rc;
        rc.max_context = o.max_context;
        rc.threads = o.threads;
        rc.max_isa = o.max_isa;
        rc.gpu_mode = o.gpu_mode;
        if (auto r = model_.load(o.model_path, rc); !r) return r.error();
        arch_ = arch;
        set_file_info(o.model_path, tmpl);
        style_ = ChatStyle::Inkling;
        ctx_ = o.max_context;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s (%s, context %u) loaded in %.1f s",
                      narrow_name(o.model_path).c_str(), arch.c_str(), o.max_context, model_.load_stats().load_ms / 1000.0);
        desc_ = buf;
        return {};
    }
    const Tokenizer& tokenizer() const override { return model_.tokenizer(); }
    uint32_t context() const override { return ctx_; }
    std::string description() const override { return desc_; }
    void request_stop() override { model_.request_stop(); }
    Result<EngineResult> generate(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                  const std::function<void(int32_t)>& on_token) override {
        EngineResult er;
        // Inkling2Model::generate stops at its EOS without reporting it; a reply shorter than max_new
        // therefore ended the turn (unless request_stop() cut it short - callers know when they did that).
        auto gr = model_.generate(ids, max_new, sp, [&](int32_t t) {
            if (is_end_token(t)) { er.ended_turn = true; return; }
            ++er.generated_tokens;
            if (on_token) on_token(t);
        });
        if (!gr) return gr.error();
        if (gr->generated_tokens < max_new) er.ended_turn = true;
        er.reused_tokens = gr->reused_prompt_tokens;
        er.prompt_tokens = gr->prompt_tokens;
        er.prefill_ms = gr->prefill_ms;
        er.prefill_tps = gr->prefill_tps;
        er.decode_ms = gr->decode_ms;
        er.decode_tps = gr->decode_tps;
        return er;
    }

private:
    Inkling2Model model_;
    uint32_t ctx_ = 4096;
    std::string desc_;
};

} // namespace

void ChatEngine::set_file_info(const std::wstring& path, const std::string& tmpl) {
    chat_template_ = tmpl;
    std::error_code ec;
    const auto n = std::filesystem::file_size(std::filesystem::path(path), ec);
    file_bytes_ = ec ? 0 : static_cast<uint64_t>(n);
}

bool ChatEngine::is_end_token(int32_t id) const {
    const Tokenizer& t = tokenizer();
    return id == t.eos_id() || (t.im_end_id() >= 0 && id == t.im_end_id());
}

Result<std::unique_ptr<ChatEngine>> load_chat_engine(const EngineOptions& opt) {
    auto h = read_header(opt.model_path);
    if (!h) return h.error();
    if (h->arch == "inkling2" || h->arch == "inkling2_loop") {
        auto e = std::make_unique<InklingEngine>();
        if (auto r = e->load(opt, h->arch, h->chat_template); !r) return r.error();
        return std::unique_ptr<ChatEngine>(std::move(e));
    }
    if (h->arch == "qwen3" || h->arch == "qwen35" || h->arch == "qwen3moe" || h->arch == "qwen35moe") {
        auto e = std::make_unique<QwenEngine>();
        if (auto r = e->load(opt, h->arch, h->chat_template); !r) return r.error();
        return std::unique_ptr<ChatEngine>(std::move(e));
    }
    return fail("Unsupported model architecture '" + h->arch + "' (supported: qwen3, qwen35, qwen3moe, qwen35moe, inkling2)");
}

// ---------------------------------------------------------------------------------------------------------
// Chat formats

bool parse_reasoning(std::string_view s, Reasoning& out) {
    if (s == "off" || s == "none" || s == "0" || s == "false" || s == "no") { out = Reasoning::Off; return true; }
    if (s == "low" || s == "on" || s == "1" || s == "true" || s == "yes") { out = Reasoning::Low; return true; }
    if (s == "medium") { out = Reasoning::Medium; return true; }
    if (s == "high" || s == "xhigh" || s == "max") { out = Reasoning::High; return true; }
    return false;
}

const char* reasoning_name(Reasoning r) {
    switch (r) {
    case Reasoning::Off: return "off";
    case Reasoning::Low: return "low";
    case Reasoning::Medium: return "medium";
    case Reasoning::High: return "high";
    }
    return "off";
}

namespace {

// Inkling's template: effort map none 0, low 0.2, medium 0.7, high 0.9 (its default when unset).
const char* inkling_effort(Reasoning r) {
    switch (r) {
    case Reasoning::Off: return "0";
    case Reasoning::Low: return "0.2";
    case Reasoning::Medium: return "0.7";
    case Reasoning::High: return "0.9";
    }
    return "0";
}

std::string assistant_opener(ChatStyle style, Reasoning reasoning) {
    switch (style) {
    case ChatStyle::Qwen3:
        return reasoning == Reasoning::Off ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n";
    case ChatStyle::Qwen35:
        return reasoning == Reasoning::Off ? "<|im_start|>assistant\n<think>\n\n</think>\n\n" : "<|im_start|>assistant\n<think>\n";
    case ChatStyle::Inkling:
        // Without thinking, open the visible-text channel directly (as Strata does); with thinking the model
        // opens its own turn with <|message_model|><|content_thinking|>.
        return reasoning == Reasoning::Off ? "<|message_model|><|content_text|>" : "";
    }
    return {};
}

} // namespace

std::string render_system(ChatStyle style, const std::string& system_text) {
    if (system_text.empty()) return {};
    if (style == ChatStyle::Inkling) return "<|message_system|><|content_text|>" + system_text + "<|end_message|>";
    return "<|im_start|>system\n" + system_text + "<|im_end|>\n";
}

std::string render_user_turn(ChatStyle style, const std::string& user_text, Reasoning reasoning, bool first_turn) {
    std::string p;
    if (style == ChatStyle::Inkling) {
        if (first_turn) p += std::string("<|message_system|><|content_text|>Thinking effort level: ") + inkling_effort(reasoning) + "<|end_message|>";
        p += "<|message_user|><|content_text|>" + user_text + "<|end_message|>";
    } else {
        p += "<|im_start|>user\n" + user_text + "<|im_end|>\n";
    }
    return p + assistant_opener(style, reasoning);
}

std::string assistant_turn_end(ChatStyle style) {
    // The end-of-turn token the model emitted (not part of the generated ids) plus the template's separator.
    return style == ChatStyle::Inkling ? "<|content_model_end_sampling|>" : "<|im_end|>\n";
}

std::string render_chat(ChatStyle style, const std::vector<ChatMessage>& msgs, Reasoning reasoning) {
    std::string p;
    bool any_user = false;
    for (size_t i = 0; i < msgs.size(); ++i) {
        const ChatMessage& m = msgs[i];
        const bool last = (i + 1 == msgs.size());
        if (m.role == "system") {
            p += render_system(style, m.content);
        } else if (m.role == "assistant") {
            if (style == ChatStyle::Inkling) {
                if (!m.reasoning.empty()) p += "<|message_model|><|content_thinking|>" + m.reasoning + "<|end_message|>";
                p += "<|message_model|><|content_text|>" + m.content + "<|end_message|><|content_model_end_sampling|>";
            } else {
                // Qwen templates drop earlier turns' thinking; keep an empty think block like the no-think path.
                p += "<|im_start|>assistant\n" + m.content + "<|im_end|>\n";
            }
        } else { // user (and anything else)
            if (last) {
                p += render_user_turn(style, m.content, reasoning, !any_user);
                return p;
            }
            if (style == ChatStyle::Inkling) {
                if (!any_user) p += std::string("<|message_system|><|content_text|>Thinking effort level: ") + inkling_effort(reasoning) + "<|end_message|>";
                p += "<|message_user|><|content_text|>" + m.content + "<|end_message|>";
            } else {
                p += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
            }
            any_user = true;
        }
    }
    // Conversation does not end with a user message: still open an assistant reply.
    if (style == ChatStyle::Inkling && !any_user)
        p += std::string("<|message_system|><|content_text|>Thinking effort level: ") + inkling_effort(reasoning) + "<|end_message|>";
    return p + assistant_opener(style, reasoning);
}

// ---------------------------------------------------------------------------------------------------------
// Reply parser

ReplyParser::ReplyParser(ChatStyle style, Reasoning reasoning) : style_(style) {
    // Qwen3.5 with thinking: the prompt already opened <think>.
    thinking_ = (style == ChatStyle::Qwen35 && reasoning != Reasoning::Off);
}

std::string ReplyParser::take_complete_utf8(std::string& buf) {
    // Keep back a trailing incomplete UTF-8 sequence.
    size_t n = buf.size();
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = static_cast<unsigned char>(buf[i - 1]);
        if ((c & 0xC0) != 0x80) { // lead byte (or ASCII)
            size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            if (n - (i - 1) < need) n = i - 1;
            break;
        }
        --i; ++back;
    }
    std::string out = buf.substr(0, n);
    buf.erase(0, n);
    return out;
}

ReplyParser::Delta ReplyParser::feed(const Tokenizer& tok, int32_t id) {
    Delta d;
    const std::string piece = tok.decode_token(id);
    if (style_ == ChatStyle::Inkling) {
        if (piece == "<|content_thinking|>") { thinking_ = true; return d; }
        if (piece == "<|content_text|>") { thinking_ = false; return d; }
        if (piece.size() > 4 && piece.starts_with("<|") && piece.ends_with("|>")) return d; // role / end markers
    } else {
        if (piece == "<think>") { thinking_ = true; return d; }
        if (piece == "</think>") { thinking_ = false; strip_lead_ = true; return d; }
        if (piece == "<|im_start|>" || piece == "<|im_end|>" || piece == "<|endoftext|>") return d;
    }
    auto strip_newlines = [](std::string& s, bool& strip) {
        if (!strip) return;
        size_t k = 0;
        while (k < s.size() && (s[k] == '\n' || s[k] == '\r')) ++k;
        s.erase(0, k);
        if (!s.empty()) strip = false;
    };
    if (thinking_) {
        pend_think_ += piece;
        strip_newlines(pend_think_, think_lead_);
        d.thinking = take_complete_utf8(pend_think_);
    } else {
        pend_text_ += piece;
        strip_newlines(pend_text_, strip_lead_);
        d.content = take_complete_utf8(pend_text_);
    }
    return d;
}

ReplyParser::Delta ReplyParser::flush() {
    Delta d;
    d.thinking.swap(pend_think_);
    d.content.swap(pend_text_);
    return d;
}

} // namespace winfer
