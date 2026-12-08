#pragma once
// One front end for every model family, used by `chat`, `serve` and the web UI.
//
//   ChatEngine     loads any supported model (Qwen3 / Qwen3.5 / Qwen3 MoE / Qwen3.6 MoE / Bonsai / Inkling 2)
//                  and generates from token ids.
//   ChatFormat     turns chat messages into the model's own prompt format (ChatML or Inkling's tokens).
//   ReplyParser    splits the streamed reply into "thinking" and "answer" text, holding back half-finished
//                  UTF-8 characters so every piece it returns is valid UTF-8.

#include "core/sampling.hpp"
#include "core/types.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "models/qwen35.hpp"
#include "tokenizer/tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace winfer {

enum class ChatStyle {
    Qwen3,   // ChatML; with thinking on the model opens <think> itself
    Qwen35,  // ChatML; with thinking on the prompt ends in "<think>\n" (Qwen3.5 / Bonsai template)
    Inkling, // <|message_user|><|content_text|>...<|end_message|>
};

struct EngineOptions {
    std::wstring  model_path;
    uint32_t      max_context = 4096;
    uint32_t      threads = 0;
    IsaTier       max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    vk::GpuMode   gpu_mode = vk::GpuMode::Auto;
    bool          speculate = false;
};

struct EngineResult {
    size_t prompt_tokens = 0;
    size_t reused_tokens = 0;    // prompt prefix that was already in the KV cache
    size_t generated_tokens = 0; // not counting the end-of-turn token
    double prefill_ms = 0.0, prefill_tps = 0.0;
    double decode_ms = 0.0, decode_tps = 0.0;
    bool   ended_turn = false;   // the model ended its turn (vs. hitting max tokens or a stop request)
};

class ChatEngine {
public:
    virtual ~ChatEngine() = default;
    virtual const Tokenizer& tokenizer() const = 0;
    virtual uint32_t context() const = 0;
    virtual std::string description() const = 0; // one line: family, load time, memory mode
    // Generates up to max_new tokens after `ids`. on_token gets every new token except end-of-turn tokens.
    virtual Result<EngineResult> generate(const std::vector<int32_t>& ids, size_t max_new, const SamplerParams& sp,
                                          const std::function<void(int32_t)>& on_token) = 0;
    // Ends the current generate() after the token being reported. Safe to call from on_token.
    virtual void request_stop() = 0;

    ChatStyle style() const { return style_; }
    const std::string& arch() const { return arch_; }
    const std::string& chat_template() const { return chat_template_; } // the GGUF's Jinja template (for clients)
    uint64_t file_bytes() const { return file_bytes_; }
    bool is_end_token(int32_t id) const;

protected:
    ChatStyle style_ = ChatStyle::Qwen3;
    std::string arch_;
    std::string chat_template_;
    uint64_t file_bytes_ = 0;
    void set_file_info(const std::wstring& path, const std::string& tmpl);
};

Result<std::unique_ptr<ChatEngine>> load_chat_engine(const EngineOptions& opt);

struct ChatMessage {
    std::string role;    // system | user | assistant
    std::string content; // assistant: the answer only
    std::string reasoning; // assistant: its thinking, if any (kept so the prompt matches what was generated)
};

// Thinking: off = answer directly; low/medium/high = think first (Inkling uses the level as its effort,
// Qwen has a single "on").
enum class Reasoning { Off, Low, Medium, High };
bool parse_reasoning(std::string_view s, Reasoning& out);
const char* reasoning_name(Reasoning r);

// Whole conversation -> prompt text, ending where the assistant's reply starts.
std::string render_chat(ChatStyle style, const std::vector<ChatMessage>& msgs, Reasoning reasoning);

// Text that closes an assistant reply in the prompt (after the generated tokens), so a follow-up turn can
// be appended to the exact token history and reuse the KV cache.
std::string assistant_turn_end(ChatStyle style);
// One user turn plus the assistant opener, for appending to an existing token history.
// `first_turn` = no user message yet (Inkling emits its effort line before the first non-system message).
std::string render_user_turn(ChatStyle style, const std::string& user_text, Reasoning reasoning, bool first_turn);
std::string render_system(ChatStyle style, const std::string& system_text);

// Streaming reply splitter. feed() takes each generated token; it returns the new answer/thinking text.
class ReplyParser {
public:
    ReplyParser(ChatStyle style, Reasoning reasoning);
    struct Delta { std::string thinking, content; };
    Delta feed(const Tokenizer& tok, int32_t id);
    Delta flush(); // any held-back bytes at the end
    bool in_thinking() const { return thinking_; }

private:
    ChatStyle style_;
    bool thinking_ = false;
    bool strip_lead_ = true; // drop newlines at the start of the answer
    bool think_lead_ = true; // ... and of the thinking
    std::string pend_think_, pend_text_;
    static std::string take_complete_utf8(std::string& buf);
};

} // namespace winfer
