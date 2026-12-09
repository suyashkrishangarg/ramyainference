#pragma once

// Anthropic Messages API (/v1/messages) and OpenAI Responses API (/v1/responses) on top of the chat engine.
// Requests are translated into the OpenAI chat-completions shape the server already serves; replies are
// written in each API's own format (JSON, or Server-Sent Events with named events when streaming).

#include "app/engine.hpp"
#include "core/json_min.hpp"

#include <functional>
#include <string>
#include <vector>

namespace winfer {

enum class AltApi { Anthropic, Responses };

// Anthropic Messages request -> chat-completions request.
Result<JsonValue> anthropic_to_openai(const JsonValue& in);

// Responses request -> chat-completions request. `history`: the chat messages of the response named by
// previous_response_id (its input and its reply), or null. The result carries the fields the reply echoes back
// under "_echo".
Result<JsonValue> responses_to_openai(const JsonValue& in, const JsonArray* history);

// What a generation produced, for the reply writers.
struct AltReply {
    std::string text, thinking;
    std::vector<ToolCall> calls;
    std::string finish;        // "stop", "length" or "tool_calls"
    std::string stop_sequence; // the stop string that ended the reply, if one did
    size_t input_tokens = 0, cached_tokens = 0, output_tokens = 0, reasoning_tokens = 0;
};

// The whole reply (stream: false).
std::string alt_reply_json(AltApi api, const std::string& id, const std::string& model, long long created,
                           const AltReply& r, const JsonValue* echo);

// An error body in the API's format.
std::string alt_error_json(AltApi api, int code, const std::string& msg);

// The chat message of the reply, to keep for a later previous_response_id.
JsonValue alt_assistant_message(const AltReply& r);

// Streaming writer: turns thinking / answer text / tool calls into the API's events. `send` gets whole
// "event: ...\ndata: ...\n\n" records.
class AltStream {
public:
    AltStream(AltApi api, std::string id, std::string model, long long created, const JsonValue* echo,
              std::function<void(const std::string&)> send);
    void start(size_t input_tokens);
    void thinking(const std::string& delta);
    void text(const std::string& delta);
    void tool_call(const ToolCall& c);
    void finish(const AltReply& r);
    void error(const std::string& msg);

private:
    enum class Block { None, Thinking, Text };
    void event(const std::string& type, const std::string& json);
    void open(Block b);
    void close();

    AltApi api_;
    std::string id_, model_;
    long long created_;
    const JsonValue* echo_;
    std::function<void(const std::string&)> send_;
    Block open_ = Block::None;
    size_t index_ = 0;       // Anthropic content block index / Responses output index of the open item
    size_t next_index_ = 0;  // index of the next block or item
    size_t seq_ = 0;         // Responses sequence_number
    std::string cur_;        // text of the open block
    std::vector<std::string> items_; // Responses: finished output items (JSON)
};

} // namespace winfer
