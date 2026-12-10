#pragma once
// One front end for every model family, used by `chat`, `serve` and the web UI.
//
//   ChatEngine     loads any supported model (Qwen3 / Qwen3.5 / Qwen3 MoE / Qwen3.6 MoE / Bonsai / Inkling 2)
//                  and generates from token ids.
//   ChatFormat     turns chat messages into the model's own prompt format (ChatML or Inkling's tokens).
//   ReplyParser    splits the streamed reply into "thinking" and "answer" text, holding back half-finished
//                  UTF-8 characters so every piece it returns is valid UTF-8.

#include "core/json_min.hpp"
#include "core/sampling.hpp"
#include "core/types.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "models/qwen35.hpp"
#include "models/vision.hpp"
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
    Qwen4,   // ChatML; a first system turn states the reasoning effort; the prompt ends in "<think>"
};

// How a model's chat template differs within its family, read from the template text (so a new fine-tune with
// the same template rules is rendered exactly as its template would).
struct TemplateTraits {
    bool think_by_default = false;    // thinking is on unless the request turns it off (Qwen3, Qwen3.6, Bonsai)
    bool xml_tool_calls = false;      // <function=NAME><parameter=KEY> calls (Qwen3.5 family); else JSON (Qwen3)
    bool keep_thinking = false;       // earlier assistant turns keep their thinking (Bonsai's preserve_thinking)
    bool effort_instructions = false; // a system line per reasoning effort: low / medium / xhigh (Bonsai)
    bool json_scalar_args = false;    // non-string tool-call values written as JSON (true), not Python (True)
    bool merge_system = false;        // "developer" = system; two leading system messages merged (Qwen3.6)
    bool nanbeige = false;            // Nanbeige4.3: own default system prompts, untrimmed system text, XML tool help
};
bool is_nanbeige_template(const std::string& tmpl);
TemplateTraits detect_template_traits(ChatStyle style, const std::string& tmpl);

struct EngineOptions {
    std::wstring  model_path;
    uint32_t      max_context = 4096;
    uint32_t      threads = 0;
    IsaTier       max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    vk::GpuMode   gpu_mode = vk::GpuMode::Auto;
    bool          speculate = false;
    // Draft model for speculative decoding: "auto" (the smallest Qwen3.5 model next to the main one, used only
    // where it pays off: a dense model at least 5x its size), "off", or a model path.
    std::string   draft = "auto";
    // The model's own draft head (MTP), which GGUF files usually leave out: "auto" uses <base>.mtp.safetensors next
    // to a Qwen3.5 model of 4B or more (`ramyainfer pull` fetches it) unless a draft model 10x smaller is there;
    // "off"; or a path.
    std::string   mtp_head = "auto";
    // DFlash block drafter (z-lab): "auto" uses <base>-DFlash*.gguf or a <base>-DFlash folder next to a Qwen3.5
    // model; "off"; or a path. It drafts up to 16 tokens per check and hands over to the MTP head on prose.
    std::string   dflash = "auto";
    std::string   cache_type = "bf16"; // KV cache: bf16, q8_0 or q4_0 (all models; GPU-held layers stay 16-bit)
    std::string   prompt_cache;          // folder for the persistent prompt cache (empty = off; Qwen3.5 family)
    uint64_t      prompt_cache_mb = 8192;
    std::vector<std::string> loras;    // LoRA adapters, "path" or "path:scale" (Qwen3.5 family)
    // RAM for keeping other conversations' caches (MiB, 0 = off): a request that continues one of them picks
    // it up instead of re-reading the whole conversation (several apps or users talking to one server).
    uint32_t      cache_ram_mb = 2048;
    // Vision projector for image input: "auto" (an mmproj*.gguf next to the model whose name contains the model's
    // base name, e.g. mmproj-Qwen3.5-0.8B-F16.gguf), "off", or a path. Loaded on the first image.
    std::string   mmproj = "auto";
    uint32_t      image_max_pixels = 768 * 768;
};

// Text marking one image in a rendered prompt (Qwen3.5 template); place_images() expands it.
inline constexpr const char* kImageMarker = "<|vision_start|><|image_pad|><|vision_end|>";

struct EngineResult {
    size_t prompt_tokens = 0;
    size_t reused_tokens = 0;    // prompt prefix that was already in the KV cache
    size_t generated_tokens = 0; // not counting the end-of-turn token
    double prefill_ms = 0.0, prefill_tps = 0.0;
    double decode_ms = 0.0, decode_tps = 0.0;
    bool   ended_turn = false;
    size_t draft_n = 0, draft_accepted = 0; // speculative decoding: tokens proposed / kept   // the model ended its turn (vs. hitting max tokens or a stop request)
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
    // Saves / restores the conversation state (processed tokens + KV cache) to a file. After a restore, a
    // generate() whose ids start with the returned tokens continues without recomputing them.
    virtual Result<size_t> save_state(const std::wstring& /*path*/) const {
        return fail("saving the conversation is not supported for this model yet");
    }
    virtual Result<std::vector<int32_t>> load_state(const std::wstring& /*path*/) {
        return fail("restoring a conversation is not supported for this model yet");
    }
    virtual void clear_state() {}

    // Several requests at once (serve --parallel). enable_parallel(n, wake) turns it on for up to n requests
    // (false: this model cannot). From then on generate() may be called on any thread: each call queues its
    // request and waits for its own tokens, and request_stop() from inside on_token ends only that request.
    // The model's own thread does the work: after wake() it calls pump() until pump() returns false.
    virtual bool enable_parallel(size_t /*n*/, std::function<void()> /*wake*/) { return false; }
    virtual size_t parallel() const { return 0; }
    virtual bool pump() { return false; }

    // Text embedding (OpenAI /v1/embeddings): the model's final hidden states averaged over the tokens, or the last
    // token's (last_token), L2-normalized. Leaves the conversations being generated untouched.
    virtual Result<std::vector<float>> embed(const std::vector<int32_t>& /*ids*/, bool /*last_token*/) {
        return fail("embeddings are not supported for this model yet");
    }

    // Image input. can_see_images(): a vision projector was found for this model. encode_image(): decode and
    // encode one image file (PNG/JPEG/...). place_images(): the prompt has one <|image_pad|> per image, in order;
    // returns the prompt with each expanded to the image's size, and the next generate() uses the images.
    virtual bool can_see_images() const { return false; }
    virtual Result<VisionImage> encode_image(const std::string& /*file_bytes*/) {
        return fail("this model cannot see images (it needs its vision projector, an mmproj .gguf file)");
    }
    virtual Result<std::vector<int32_t>> place_images(const std::vector<int32_t>& /*ids*/, std::vector<VisionImage> /*imgs*/) {
        return fail("this model cannot see images");
    }

    ChatStyle style() const { return style_; }
    const std::string& arch() const { return arch_; }
    const std::string& chat_template() const { return chat_template_; } // the GGUF's Jinja template (for clients)
    const TemplateTraits& template_traits() const { return traits_; }
    uint64_t file_bytes() const { return file_bytes_; }
    bool is_end_token(int32_t id) const;

protected:
    ChatStyle style_ = ChatStyle::Qwen3;
    std::string arch_;
    std::string chat_template_;
    TemplateTraits traits_;
    uint64_t file_bytes_ = 0;
    void set_file_info(const std::wstring& path, const std::string& tmpl);
};

Result<std::unique_ptr<ChatEngine>> load_chat_engine(const EngineOptions& opt);

// A function call the model made (OpenAI "tool_calls"): `arguments` is a JSON object as text.
struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct ChatMessage {
    std::string role;    // system | user | assistant | tool
    std::string content; // assistant: the answer only; tool: the function's result
    std::string reasoning; // assistant: its thinking, if any (kept so the prompt matches what was generated)
    std::vector<ToolCall> tool_calls; // assistant: the calls it made
    std::string name;         // tool: the function whose result this is
    std::string tool_call_id; // tool: the call it answers
    std::vector<std::string> images; // image files (PNG/JPEG bytes) marked in `content` by kImageMarker, in order
};

// Thinking: off = answer directly; low/medium/high = think first (Inkling uses the level as its effort,
// Qwen has a single "on").
enum class Reasoning { Off, Low, Medium, High };
bool parse_reasoning(std::string_view s, Reasoning& out);
const char* reasoning_name(Reasoning r);

// Whole conversation -> prompt text, ending where the assistant's reply starts. `tools` are OpenAI tool
// definitions ({"type": "function", "function": {name, description, parameters}}), put in the prompt the way
// each model's chat template does.
// `traits` defaults to the family's (detect_template_traits with no template text).
std::string render_chat(ChatStyle style, const std::vector<ChatMessage>& msgs, Reasoning reasoning,
                        const std::vector<JsonValue>& tools = {}, const TemplateTraits* traits = nullptr);

// A tool call as the model wrote it (ReplyParser::RawToolCall) -> name + JSON arguments. Qwen3.5 writes
// <function=NAME><parameter=KEY>VALUE</parameter></function>: each value is converted with the tool's
// parameter schema (strings stay strings, other types are read as JSON). Qwen3 writes {"name", "arguments"};
// Inkling writes {"name", "args"}.
Result<ToolCall> parse_tool_call(ChatStyle style, const std::string& name, const std::string& body,
                                 const std::vector<JsonValue>& tools);

// Text that closes an assistant reply in the prompt (after the generated tokens), so a follow-up turn can
// be appended to the exact token history and reuse the KV cache.
std::string assistant_turn_end(ChatStyle style);
// One user turn plus the assistant opener, for appending to an existing token history.
// `first_turn` = no user message yet (Inkling emits its effort line before the first non-system message).
std::string render_user_turn(ChatStyle style, const std::string& user_text, Reasoning reasoning, bool first_turn);
std::string render_system(ChatStyle style, const std::string& system_text);
// Qwen4's first system turn ("Reasoning effort is set to high."); chat_cli starts the conversation with it.
std::string qwen4_effort_system(Reasoning reasoning);

// Streaming reply splitter. feed() takes each generated token; it returns the new answer/thinking text.
class ReplyParser {
public:
    ReplyParser(ChatStyle style, Reasoning reasoning);
    // A tool call as written by the model, complete (Qwen: the text between <tool_call> and </tool_call>;
    // Inkling: the function name and the JSON after <|content_invoke_tool_json|>).
    struct RawToolCall { std::string name, body; };
    struct Delta {
        std::string thinking, content;
        std::vector<RawToolCall> calls;
    };
    Delta feed(const Tokenizer& tok, int32_t id);
    Delta flush(); // any held-back bytes at the end
    bool in_thinking() const { return thinking_; }
    bool in_tool_call() const { return tool_ || header_; }

private:
    ChatStyle style_;
    bool thinking_ = false;
    bool strip_lead_ = true; // drop newlines at the start of the answer
    bool think_lead_ = true; // ... and of the thinking
    std::string pend_think_, pend_text_;
    bool tool_ = false;   // inside a tool call
    bool header_ = false; // Inkling: after <|message_model|>, before its content marker (a tool name may follow)
    std::string tool_name_, tool_buf_;
    static std::string take_complete_utf8(std::string& buf);
};

} // namespace winfer
