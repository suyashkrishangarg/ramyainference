#pragma once

#include "app/engine.hpp"

#include <string>

namespace winfer {

struct ChatOptions {
    std::string   model_path; // empty: pick from the models folder
    EngineOptions engine;
    Reasoning     reasoning = Reasoning::Off;
    std::string   system_prompt;
    uint32_t      max_tokens = 2048;
    SamplerParams sampling = default_chat_sampling();
    bool          seed_given = false;
    bool          color = true;
    bool          show_stats = true;
    bool          offer_download = false; // no model: offer to download one (double-click start)

    // Qwen's recommended non-thinking settings; fine for Inkling too.
    static SamplerParams default_chat_sampling() {
        SamplerParams p;
        p.temperature = 0.7f;
        p.top_p = 0.8f;
        p.top_k = 20;
        p.min_p = 0.0f;
        return p;
    }
};

int run_chat(const ChatOptions& co);
int cmd_chat(int argc, char** argv, ChatOptions defaults = {});
bool launched_from_explorer(); // Windows: the .exe was double-clicked (it owns its console)

} // namespace winfer
