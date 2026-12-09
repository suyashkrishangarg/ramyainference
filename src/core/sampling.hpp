#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace winfer {

struct Grammar;
class GrammarMatcher;

// Log-probability of a generated token under the model's own distribution (softmax of the raw logits:
// before penalties, temperature and truncation, as OpenAI reports it), plus the most likely alternatives.
struct TokenLogprob {
    uint64_t pos = 0; // sequence position of the token
    int32_t  token = 0;
    float    logprob = 0.0f;
    std::vector<std::pair<int32_t, float>> top; // best first
};

// Token sampling (ARCHITECTURE.md K12).
//
// The random draw for the token at sequence position `pos` is a pure function of (seed, pos), so
// the same logits always yield the same token. Speculative decoding stays lossless with sampling:
// the verifier runs this exact function on each verify row and accepts a draft token only if it
// equals what sequential decoding would have sampled at that position.
//
// Repetition penalties and DRY read the tokens before `pos`. The model reports every token it evaluates
// with note(pos, token), including speculative draft tokens before they are verified, so the penalty at a
// verify row sees exactly the history sequential decoding would have had there.
struct SamplerParams {
    float    temperature = 0.0f; // <= 0: greedy argmax (bit-identical to the greedy path)
    uint32_t top_k = 40;         // 0 = disabled
    float    top_p = 0.95f;      // >= 1 = disabled
    float    min_p = 0.05f;      // <= 0 = disabled; keeps p >= min_p * p_max
    uint64_t seed = 0;

    // llama.cpp-compatible repetition penalties over the last `repeat_last_n` tokens (prompt included).
    float    repeat_penalty = 1.0f;    // 1 = off; > 1 divides positive logits / multiplies negative ones
    float    presence_penalty = 0.0f;  // subtracted once from every token that appeared
    float    frequency_penalty = 0.0f; // subtracted per occurrence
    int32_t  repeat_last_n = 64;       // 0 = off, -1 = whole context

    // DRY ("don't repeat yourself", llama.cpp semantics): a token that would extend a repeat of an earlier
    // sequence of length L >= dry_allowed_length loses dry_multiplier * dry_base^(L - dry_allowed_length).
    float    dry_multiplier = 0.0f;    // 0 = off
    float    dry_base = 1.75f;
    int32_t  dry_allowed_length = 2;
    int32_t  dry_penalty_last_n = -1;  // 0 = off, -1 = whole context
    std::vector<std::string> dry_sequence_breakers; // empty = llama.cpp's defaults ("\n", ":", "\"", "*")
    // Tokens that end a repeat (their text contains a sequence breaker), indexed by token id; filled from the
    // tokenizer by prepare_dry_breakers().
    std::vector<uint8_t> dry_breaker_tokens;

    // Grammar-constrained output (GBNF; JSON mode and JSON Schema are converted to it). With a trigger, the
    // grammar applies only after the trigger token sequence has been generated (e.g. the end of a model's
    // reasoning), so thinking stays free-form.
    std::shared_ptr<const Grammar> grammar;
    std::vector<int32_t> grammar_trigger;
    // Filled by the model: each token's bytes, which tokens are special (never allowed by a grammar), and
    // the end-of-generation tokens (allowed only when the grammar is complete).
    const std::vector<std::string>* token_bytes = nullptr;
    const std::vector<uint8_t>* special_tokens = nullptr;
    std::vector<int32_t> eog_tokens;

    // When set, every sampled position appends its TokenLogprob here (with `logprobs_top` alternatives, at
    // most 20). A position sampled again (speculative rows after a rejected draft) replaces its old entry,
    // so the vector ends up with exactly one entry per generated position, in order.
    std::vector<TokenLogprob>* logprobs_out = nullptr;
    uint32_t logprobs_top = 0;

    bool penalties() const {
        return (repeat_last_n != 0 && (repeat_penalty != 1.0f || presence_penalty != 0.0f || frequency_penalty != 0.0f)) ||
               (dry_multiplier > 0.0f && dry_penalty_last_n != 0);
    }
    bool greedy() const { return temperature <= 0.0f; }
    // True when no Sampler is needed at all (plain argmax, which the GPU can do on its own).
    bool plain_greedy() const { return greedy() && !penalties() && !grammar && !logprobs_out; }
};

// Fills p.dry_breaker_tokens (when DRY is on and it is empty) by testing each token's text for a breaker.
void prepare_dry_breakers(SamplerParams& p, size_t vocab, const std::function<std::string(int32_t)>& token_text);

// Command-line options shared by run / chat / web / serve (llama.cpp names): --repeat-penalty, --repeat-last-n,
// --presence-penalty, --frequency-penalty, --dry-multiplier, --dry-base, --dry-allowed-length,
// --dry-penalty-last-n, --dry-sequence-breaker (repeatable; "none" clears the defaults).
// Returns true if `flag` is one of them (its value is then consumed).
bool apply_sampling_flag(const std::string& flag, const char* value, SamplerParams& p);
// --grammar GBNF | --grammar-file F | --json-schema JSON | --json-schema-file F -> p.grammar.
// Returns 0 if `f` is not one of these flags, 1 when applied, -1 on error (message in `err`).
int apply_grammar_flag(const std::string& f, const char* v, SamplerParams& p, std::string& err);
extern const char* const kSamplingFlagsHelp;

class Sampler {
public:
    explicit Sampler(const SamplerParams& p = {});
    ~Sampler();
    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    // True while the grammar constrains output (after its trigger, if any).
    bool grammar_active() const { return gm_ && g_active_; }
    const SamplerParams& params() const { return p_; }

    // Sequence history for penalties: set_history() with the prompt, then note() each evaluated token.
    void set_history(const int32_t* tokens, size_t n) { hist_.assign(tokens, tokens + n); }
    void note(uint64_t pos, int32_t token) {
        if (hist_.size() <= pos) hist_.resize(pos + 1, -1);
        hist_[pos] = token;
    }

    // Samples the token for sequence position `pos` from `logits[0..n)`. With a grammar, the chosen token is
    // also appended to the grammar state, so call it exactly once per generated position.
    uint32_t sample(const float* logits, size_t n, uint64_t pos);

    // Uniform double in [0, 1) derived only from (seed, pos).
    static double uniform(uint64_t seed, uint64_t pos);

private:
    // Writes penalized logits into pen_ and returns them (history = hist_[0..pos)).
    const float* apply_penalties(const float* logits, size_t n, uint64_t pos);
    // Temperature / min-p / top-p draw from cand_ (sorted, best first).
    uint32_t draw(uint64_t pos);
    uint32_t sample_grammar(const float* logits, size_t n, uint64_t pos);
    bool grammar_allows(uint32_t t) const;
    void record_logprob(const float* logits, size_t n, uint64_t pos, uint32_t tok);
    bool is_eog(uint32_t t) const;

    std::unique_ptr<GrammarMatcher> gm_;
    bool g_active_ = false;
    std::vector<int32_t> generated_;

    SamplerParams p_;
    std::vector<std::pair<float, uint32_t>> cand_;
    std::vector<double> prob_;
    std::vector<int32_t> hist_;
    std::vector<float> pen_;
    std::vector<uint32_t> counts_;
    std::vector<int32_t> touched_;
    std::vector<int32_t> dry_len_;
};

} // namespace winfer
