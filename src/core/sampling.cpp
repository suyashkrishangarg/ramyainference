#include "core/sampling.hpp"

#include "core/grammar.hpp"
#include "kernels/ref_kernels.hpp" // sample_argmax_f32

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace winfer {

namespace {

uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Total order: higher logit first, lower token id breaks ties (deterministic across runs/threads).
bool cand_before(const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

} // namespace

const char* const kSamplingFlagsHelp =
    "  --repeat-penalty 1.1  --repeat-last-n 64  --presence-penalty 0  --frequency-penalty 0\n"
    "  --dry-multiplier 0.8  --dry-base 1.75  --dry-allowed-length 2  --dry-penalty-last-n -1\n"
    "  --dry-sequence-breaker STR (repeatable; 'none' = no breakers)\n";

int apply_grammar_flag(const std::string& f, const char* v, SamplerParams& p, std::string& err) {
    const bool file = f == "--grammar-file" || f == "--json-schema-file";
    const bool schema = f == "--json-schema" || f == "--json-schema-file";
    if (!file && !schema && f != "--grammar") return 0;
    if (!v) { err = f + " needs a value"; return -1; }
    std::string text = v;
    if (file) {
        std::ifstream in(text, std::ios::binary);
        if (!in) { err = "Cannot read " + text; return -1; }
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    if (schema) {
        auto conv = json_schema_to_gbnf(text);
        if (!conv) { err = conv.error().message; return -1; }
        text = *conv;
    }
    auto g = parse_gbnf(text);
    if (!g) { err = g.error().message; return -1; }
    p.grammar = *g;
    return 1;
}

bool apply_sampling_flag(const std::string& f, const char* v, SamplerParams& p) {
    if (!v) return false;
    if (f == "--repeat-penalty") p.repeat_penalty = static_cast<float>(std::atof(v));
    else if (f == "--repeat-last-n") p.repeat_last_n = std::atoi(v);
    else if (f == "--presence-penalty") p.presence_penalty = static_cast<float>(std::atof(v));
    else if (f == "--frequency-penalty") p.frequency_penalty = static_cast<float>(std::atof(v));
    else if (f == "--dry-multiplier") p.dry_multiplier = static_cast<float>(std::atof(v));
    else if (f == "--dry-base") p.dry_base = static_cast<float>(std::atof(v));
    else if (f == "--dry-allowed-length") p.dry_allowed_length = std::atoi(v);
    else if (f == "--dry-penalty-last-n") p.dry_penalty_last_n = std::atoi(v);
    else if (f == "--dry-sequence-breaker") {
        if (std::string(v) == "none") { p.dry_sequence_breakers = {std::string()}; } // one empty breaker = none
        else {
            if (p.dry_sequence_breakers.size() == 1 && p.dry_sequence_breakers[0].empty()) p.dry_sequence_breakers.clear();
            p.dry_sequence_breakers.push_back(v);
        }
    }
    else return false;
    return true;
}

void prepare_dry_breakers(SamplerParams& p, size_t vocab, const std::function<std::string(int32_t)>& token_text) {
    if (p.dry_multiplier <= 0.0f || !p.dry_breaker_tokens.empty()) return;
    std::vector<std::string> brk = p.dry_sequence_breakers;
    if (brk.empty()) brk = {"\n", ":", "\"", "*"};
    p.dry_breaker_tokens.assign(vocab, 0);
    for (size_t t = 0; t < vocab; ++t) {
        const std::string s = token_text(static_cast<int32_t>(t));
        for (const std::string& b : brk) {
            if (!b.empty() && s.find(b) != std::string::npos) { p.dry_breaker_tokens[t] = 1; break; }
        }
    }
}

const float* Sampler::apply_penalties(const float* logits, size_t n, uint64_t pos) {
    pen_.assign(logits, logits + n);
    const size_t hend = static_cast<size_t>((std::min<uint64_t>)(pos, hist_.size()));

    // Repetition / presence / frequency penalties (llama.cpp order: repeat, then frequency + presence).
    if (p_.repeat_last_n != 0 &&
        (p_.repeat_penalty != 1.0f || p_.presence_penalty != 0.0f || p_.frequency_penalty != 0.0f)) {
        const size_t ws = (p_.repeat_last_n < 0 || size_t(p_.repeat_last_n) >= hend) ? 0 : hend - size_t(p_.repeat_last_n);
        if (counts_.size() < n) counts_.assign(n, 0);
        touched_.clear();
        for (size_t i = ws; i < hend; ++i) {
            const int32_t t = hist_[i];
            if (t < 0 || size_t(t) >= n) continue;
            if (counts_[t]++ == 0) touched_.push_back(t);
        }
        for (int32_t t : touched_) {
            float& l = pen_[t];
            if (p_.repeat_penalty != 1.0f) l = l <= 0.0f ? l * p_.repeat_penalty : l / p_.repeat_penalty;
            l -= float(counts_[t]) * p_.frequency_penalty + p_.presence_penalty;
            counts_[t] = 0;
        }
    }

    // DRY: penalize tokens that would continue a sequence already seen earlier in the window.
    if (p_.dry_multiplier > 0.0f && p_.dry_penalty_last_n != 0 && hend >= 2 && p_.dry_base > 1.0f) {
        const size_t ws = (p_.dry_penalty_last_n < 0 || size_t(p_.dry_penalty_last_n) >= hend) ? 0 : hend - size_t(p_.dry_penalty_last_n);
        const auto& brk = p_.dry_breaker_tokens;
        auto is_breaker = [&](int32_t t) { return t < 0 || (size_t(t) < brk.size() && brk[t]); };
        const size_t e = hend - 1;
        if (!is_breaker(hist_[e])) {
            // Longest usable suffix stops at the most recent breaker inside the window.
            size_t max_suffix = e - ws + 1;
            for (size_t i = e + 1; i-- > ws;) {
                if (is_breaker(hist_[i])) { max_suffix = e - i; break; }
            }
            // Penalty saturates once base^(L - allowed) overflows a float, which bounds the match length.
            const int32_t allowed = (std::max)(p_.dry_allowed_length, 1);
            const size_t max_len = size_t(allowed) + size_t(88.0 / std::log(double(p_.dry_base)));
            const size_t lim = (std::min)(max_suffix, max_len);
            touched_.clear();
            if (dry_len_.size() < n) dry_len_.assign(n, 0);
            for (size_t j = e; j-- > ws;) {
                if (hist_[j] != hist_[e]) continue;
                const int32_t next = hist_[j + 1];
                if (next < 0 || size_t(next) >= n) continue;
                size_t m = 0;
                while (m < lim && j >= ws + m && hist_[j - m] == hist_[e - m] && !is_breaker(hist_[j - m])) ++m;
                if (int32_t(m) > dry_len_[next]) {
                    if (dry_len_[next] == 0) touched_.push_back(next);
                    dry_len_[next] = int32_t(m);
                }
            }
            for (int32_t t : touched_) {
                const int32_t L = dry_len_[t];
                if (L >= allowed) pen_[t] -= p_.dry_multiplier * float(std::pow(double(p_.dry_base), double(L - allowed)));
                dry_len_[t] = 0;
            }
        }
    }
    return pen_.data();
}

Sampler::Sampler(const SamplerParams& p) : p_(p) {
    if (p_.grammar && p_.token_bytes) {
        gm_ = std::make_unique<GrammarMatcher>(p_.grammar);
        g_active_ = p_.grammar_trigger.empty();
    }
}

Sampler::~Sampler() = default;

bool Sampler::is_eog(uint32_t t) const {
    return std::find(p_.eog_tokens.begin(), p_.eog_tokens.end(), int32_t(t)) != p_.eog_tokens.end();
}

bool Sampler::grammar_allows(uint32_t t) const {
    if (is_eog(t)) return gm_->can_end();
    if (p_.special_tokens && t < p_.special_tokens->size() && (*p_.special_tokens)[t]) return false;
    if (t >= p_.token_bytes->size()) return false;
    const std::string& b = (*p_.token_bytes)[t];
    return !b.empty() && gm_->allows(b);
}

uint32_t Sampler::sample_grammar(const float* logits, size_t n, uint64_t pos) {
    // Only end-of-generation can follow a finished sentence: take the likeliest end token.
    if (gm_->must_end() && !p_.eog_tokens.empty()) {
        int32_t best = p_.eog_tokens[0];
        for (int32_t t : p_.eog_tokens) if (size_t(t) < n && logits[t] > logits[best]) best = t;
        return uint32_t(best);
    }
    // Fast paths (the usual case: the model's own choice fits the grammar).
    const size_t k = (p_.greedy() || p_.top_k == 0 || p_.top_k >= n) ? n : p_.top_k;
    if (p_.greedy()) {
        const uint32_t t = sample_argmax_f32(logits, n);
        if (grammar_allows(t)) return t;
    } else if (k < n) {
        cand_.resize(n);
        for (size_t i = 0; i < n; ++i) cand_[i] = {logits[i], static_cast<uint32_t>(i)};
        std::nth_element(cand_.begin(), cand_.begin() + static_cast<ptrdiff_t>(k), cand_.end(), cand_before);
        cand_.resize(k);
        std::sort(cand_.begin(), cand_.end(), cand_before);
        std::vector<std::pair<float, uint32_t>> ok;
        for (const auto& c : cand_) if (grammar_allows(c.second)) ok.push_back(c);
        if (!ok.empty()) {
            cand_ = std::move(ok);
            return draw(pos);
        }
    }
    cand_.resize(n);
    for (size_t i = 0; i < n; ++i) cand_[i] = {logits[i], static_cast<uint32_t>(i)};
    // Check candidates best-first: the top 256 by logit, then the rest only if none of those fits.
    const size_t head = (std::min)(n, size_t(256));
    std::partial_sort(cand_.begin(), cand_.begin() + static_cast<ptrdiff_t>(head), cand_.end(), cand_before);
    std::vector<std::pair<float, uint32_t>> ok;
    for (size_t i = 0; i < head && ok.size() < k; ++i) {
        if (grammar_allows(cand_[i].second)) {
            ok.push_back(cand_[i]);
            if (p_.greedy()) return cand_[i].second;
        }
    }
    if (ok.empty()) {
        std::sort(cand_.begin() + static_cast<ptrdiff_t>(head), cand_.end(), cand_before);
        for (size_t i = head; i < n && ok.size() < k; ++i) {
            if (grammar_allows(cand_[i].second)) {
                ok.push_back(cand_[i]);
                if (p_.greedy()) return cand_[i].second;
            }
        }
    }
    if (ok.empty()) return p_.eog_tokens.empty() ? 0u : uint32_t(p_.eog_tokens[0]); // grammar dead end
    cand_ = std::move(ok);
    return draw(pos);
}

double Sampler::uniform(uint64_t seed, uint64_t pos) {
    const uint64_t r = splitmix64(splitmix64(seed) ^ (pos * 0xD1B54A32D192ED03ull));
    return static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0); // 53 bits
}

void Sampler::record_logprob(const float* logits, size_t n, uint64_t pos, uint32_t tok) {
    std::vector<TokenLogprob>& out = *p_.logprobs_out;
    while (!out.empty() && out.back().pos >= pos) out.pop_back(); // re-sampled after a rejected draft
    float mx = logits[0];
    for (size_t i = 1; i < n; ++i) mx = (std::max)(mx, logits[i]);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += std::exp(static_cast<double>(logits[i] - mx));
    const float lse = mx + static_cast<float>(std::log(sum));
    TokenLogprob e;
    e.pos = pos;
    e.token = static_cast<int32_t>(tok);
    e.logprob = logits[tok] - lse;
    const size_t k = (std::min<size_t>)((std::min<uint32_t>)(p_.logprobs_top, 20u), n);
    if (k > 0) {
        // Min-heap of the k best (logit, id); ties go to the lower id like the argmax.
        auto worse = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        std::vector<std::pair<float, int32_t>> heap;
        heap.reserve(k + 1);
        for (size_t i = 0; i < n; ++i) {
            const std::pair<float, int32_t> c{logits[i], static_cast<int32_t>(i)};
            if (heap.size() < k) {
                heap.push_back(c);
                std::push_heap(heap.begin(), heap.end(), worse);
            } else if (worse(c, heap.front())) {
                std::pop_heap(heap.begin(), heap.end(), worse);
                heap.back() = c;
                std::push_heap(heap.begin(), heap.end(), worse);
            }
        }
        std::sort_heap(heap.begin(), heap.end(), worse);
        for (const auto& [l, id] : heap) e.top.emplace_back(id, l - lse);
    }
    out.push_back(std::move(e));
}

uint32_t Sampler::sample(const float* logits, size_t n, uint64_t pos) {
    if (n == 0) return 0;
    const float* raw = logits;
    if (p_.penalties()) logits = apply_penalties(logits, n, pos);
    uint32_t tok = 0;
    if (gm_ && g_active_) {
        tok = sample_grammar(logits, n, pos);
    } else if (p_.greedy()) {
        tok = sample_argmax_f32(logits, n);
    } else {
        // 1. Candidate set: top-k (or all tokens) by logit.
        const size_t k = (p_.top_k == 0 || p_.top_k >= n) ? n : p_.top_k;
        cand_.resize(n);
        for (size_t i = 0; i < n; ++i) cand_[i] = {logits[i], static_cast<uint32_t>(i)};
        if (k < n) {
            std::nth_element(cand_.begin(), cand_.begin() + static_cast<ptrdiff_t>(k), cand_.end(), cand_before);
            cand_.resize(k);
        }
        std::sort(cand_.begin(), cand_.end(), cand_before);
        tok = draw(pos);
    }
    if (gm_) {
        if (g_active_) {
            if (!is_eog(tok) && tok < p_.token_bytes->size()) gm_->accept((*p_.token_bytes)[tok]);
        } else {
            generated_.push_back(int32_t(tok));
            const auto& tr = p_.grammar_trigger;
            if (generated_.size() >= tr.size() &&
                std::equal(tr.begin(), tr.end(), generated_.end() - static_cast<ptrdiff_t>(tr.size())))
                g_active_ = true;
        }
    }
    if (p_.logprobs_out) record_logprob(raw, n, pos, tok);
    return tok;
}

uint32_t Sampler::draw(uint64_t pos) {

    // 2. Temperature softmax over candidates (double precision; max-subtracted).
    const double inv_t = 1.0 / static_cast<double>(p_.temperature);
    const double mx = static_cast<double>(cand_[0].first);
    prob_.resize(cand_.size());
    double sum = 0.0;
    for (size_t i = 0; i < cand_.size(); ++i) {
        prob_[i] = std::exp((static_cast<double>(cand_[i].first) - mx) * inv_t);
        sum += prob_[i];
    }
    for (double& v : prob_) v /= sum;

    // 3. min-p then top-p truncation (candidates are sorted by descending probability).
    size_t keep = prob_.size();
    if (p_.min_p > 0.0f) {
        const double thr = static_cast<double>(p_.min_p) * prob_[0];
        while (keep > 1 && prob_[keep - 1] < thr) --keep;
    }
    if (p_.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            cum += prob_[i];
            if (cum >= static_cast<double>(p_.top_p)) { keep = i + 1; break; }
        }
    }

    // 4. Inverse CDF with the position-keyed uniform.
    double total = 0.0;
    for (size_t i = 0; i < keep; ++i) total += prob_[i];
    const double u = uniform(p_.seed, pos) * total;
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += prob_[i];
        if (u < acc) return cand_[i].second;
    }
    return cand_[keep - 1].second;
}

} // namespace winfer
