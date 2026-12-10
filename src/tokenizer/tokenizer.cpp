#include "tokenizer/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <queue>

namespace winfer {

namespace {

std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

uint32_t next_utf8(std::string_view s, size_t& pos, size_t& len) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) { len = 1; pos += 1; return b0; }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        len = 2;
        uint32_t cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        len = 3;
        uint32_t cp = ((b0 & 0x0F) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        len = 4;
        uint32_t cp = ((b0 & 0x07) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    len = 1;
    pos += 1;
    return b0;
}

bool is_digit_cp(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x2000 || cp == 0x2001 || cp == 0x2002 || cp == 0x2003 ||
           cp == 0x2009 || cp == 0x200A || cp == 0x202F || cp == 0x3000;
}

bool is_mark_cp(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F) ||
           (cp >= 0x1AB0 && cp <= 0x1AFF) ||
           (cp >= 0x1DC0 && cp <= 0x1DFF) ||
           (cp >= 0x20D0 && cp <= 0x20FF) ||
           (cp >= 0xFE20 && cp <= 0xFE2F);
}

bool is_letter_cp(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp >= 0xC0 && cp <= 0x02AF && cp != 0xD7 && cp != 0xF7) return true;
    if (cp >= 0x0370 && cp <= 0x1FFF) return true;
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs
    if (cp >= 0x3040 && cp <= 0x30FF) return true; // Hiragana/Katakana
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true; // Hangul
    return false;
}

bool is_letter_or_mark_cp(uint32_t cp) {
    return is_letter_cp(cp) || is_mark_cp(cp);
}

size_t match_contraction(std::string_view s, size_t pos) {
    if (pos + 1 >= s.size() || s[pos] != '\'') return 0;
    auto eq_ci = [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) == b;
    };
    if (pos + 2 < s.size()) {
        if ((eq_ci(s[pos + 1], 'r') && eq_ci(s[pos + 2], 'e')) ||
            (eq_ci(s[pos + 1], 'v') && eq_ci(s[pos + 2], 'e')) ||
            (eq_ci(s[pos + 1], 'l') && eq_ci(s[pos + 2], 'l'))) {
            return 3;
        }
    }
    char c1 = static_cast<char>(std::tolower(static_cast<unsigned char>(s[pos + 1])));
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

} // namespace

void Tokenizer::init_byte_tables() {
    bool is_direct[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) is_direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) is_direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) is_direct[b] = true;

    uint32_t n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
        std::string u8 = codepoint_to_utf8(cp);
        byte_to_utf8_[b] = u8;
        utf8_to_byte_[u8] = static_cast<uint8_t>(b);
    }
}

Result<void> Tokenizer::load_from_gguf(const GGUFFile& gf) {
    init_byte_tables();

    const GGUFValue* tokens_v = gf.find_kv("tokenizer.ggml.tokens");
    if (!tokens_v || tokens_v->type != GGUFValType::ARRAY || tokens_v->arr.empty()) {
        return fail("Missing tokenizer.ggml.tokens in GGUF");
    }

    const size_t V = tokens_v->arr.size();
    id_to_token_.resize(V);
    token_types_.assign(V, 1);
    token_to_id_.clear();
    token_to_id_.reserve(V * 2);
    special_tokens_.clear();

    const GGUFValue* ttypes_v = gf.find_kv("tokenizer.ggml.token_type");
    for (size_t i = 0; i < V; ++i) {
        id_to_token_[i] = tokens_v->arr[i].str;
        token_to_id_.emplace(id_to_token_[i], static_cast<int32_t>(i));
        if (ttypes_v && ttypes_v->type == GGUFValType::ARRAY && i < ttypes_v->arr.size()) {
            token_types_[i] = static_cast<uint8_t>(ttypes_v->arr[i].as_u64().value_or(1));
        }
        // Control (3) or user_defined (4) tokens, plus any <|...|> special token
        if (token_types_[i] == 3 || token_types_[i] == 4 ||
            (id_to_token_[i].size() >= 4 && id_to_token_[i].rfind("<|", 0) == 0)) {
            if (!id_to_token_[i].empty()) {
                special_tokens_.emplace_back(id_to_token_[i], static_cast<int32_t>(i));
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    bpe_ranks_.clear();
    if (const GGUFValue* merges_v = gf.find_kv("tokenizer.ggml.merges");
        merges_v && merges_v->type == GGUFValType::ARRAY) {
        bpe_ranks_.reserve(merges_v->arr.size() * 2);
        for (size_t i = 0; i < merges_v->arr.size(); ++i) {
            const std::string& m = merges_v->arr[i].str;
            size_t sp = m.find(' ');
            if (sp != std::string::npos) {
                std::string key;
                key.reserve(m.size());
                key.append(m.data(), sp);
                key.push_back('\x01');
                key.append(m.data() + sp + 1, m.size() - sp - 1);
                bpe_ranks_.emplace(std::move(key), static_cast<uint32_t>(i));
            }
        }
    }

    pre_flavor_ = PreFlavor::Qwen2;
    ignore_merges_ = false;
    add_bos_token_ = false;
    eos_id_ = 151645;
    bos_id_ = 151643;
    pad_id_ = 151643;
    im_start_id_ = -1;
    im_end_id_ = -1;

    if (auto pre = gf.get_str("tokenizer.ggml.pre")) {
        if (*pre == "inkling2") {
            pre_flavor_ = PreFlavor::Gpt4o;
            ignore_merges_ = true;
            bos_id_ = -1;
            pad_id_ = -1;
        } else if (*pre == "gpt-4o" || *pre == "llama4" || *pre == "kanana2" || *pre == "talkie") {
            pre_flavor_ = PreFlavor::Gpt4o;
        }
    }
    if (const GGUFValue* ab = gf.find_kv("tokenizer.ggml.add_bos_token")) {
        if (auto b = ab->as_bool()) add_bos_token_ = *b;
    }

    spm_ = (gf.get_str("tokenizer.ggml.model").value_or("") == "llama");
    scores_.clear();
    if (spm_) {
        bos_id_ = 1;
        eos_id_ = 2;
        pad_id_ = -1;
        scores_.assign(V, 0.0f);
        if (const GGUFValue* sc = gf.find_kv("tokenizer.ggml.scores"); sc && sc->type == GGUFValType::ARRAY) {
            for (size_t i = 0; i < V && i < sc->arr.size(); ++i) scores_[i] = static_cast<float>(sc->arr[i].as_f64().value_or(0.0));
        }
        spm_add_space_prefix_ = true;
        if (const GGUFValue* sp = gf.find_kv("tokenizer.ggml.add_space_prefix")) {
            if (auto b = sp->as_bool()) spm_add_space_prefix_ = *b;
        }
        spm_prepend_first_ = (gf.get_str("tokenizer.ggml.metaspace.prepend_scheme").value_or("") == "first");
        for (int b = 0; b < 256; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            auto it = token_to_id_.find(buf);
            if (it == token_to_id_.end()) it = token_to_id_.find(std::string(1, static_cast<char>(b)));
            spm_byte_ids_[b] = (it != token_to_id_.end()) ? it->second : -1;
        }
    }
    if (auto v = gf.get_u64("tokenizer.ggml.eos_token_id")) eos_id_ = static_cast<int32_t>(*v);
    if (auto v = gf.get_u64("tokenizer.ggml.bos_token_id")) bos_id_ = static_cast<int32_t>(*v);
    if (auto v = gf.get_u64("tokenizer.ggml.padding_token_id")) pad_id_ = static_cast<int32_t>(*v);
    if (auto it = token_to_id_.find("<|im_start|>"); it != token_to_id_.end()) im_start_id_ = it->second;
    if (auto it = token_to_id_.find("<|im_end|>"); it != token_to_id_.end()) im_end_id_ = it->second;

    return {};
}

// Unified BPE pre-tokenizer covering Qwen2 and GPT-4o / Inkling-2 patterns.
// Qwen2: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// GPT4O: [^\r\n\p{L}\p{N}]?U*L+contr?|[^\r\n\p{L}\p{N}]?U+L*contr?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> Tokenizer::pretokenize(std::string_view text) const {
    const bool is_gpt4o = (pre_flavor_ == PreFlavor::Gpt4o);
    std::vector<std::string> out;
    size_t pos = 0;
    const size_t n = text.size();

    auto scan_gpt4o_letters = [&](size_t lp) -> size_t {
        // Matches U* L+ (taking longest prefix ending in !A..Z with no a..z before A..Z) or U+ L*.
        size_t scan = lp;
        bool seen_az = false;
        size_t last_l_end = 0;
        while (scan < n) {
            size_t nxt = scan, cl = 0;
            uint32_t c = next_utf8(text, nxt, cl);
            if (!is_letter_or_mark_cp(c)) break;
            const bool is_uc = (c >= 'A' && c <= 'Z');
            const bool is_lc = (c >= 'a' && c <= 'z');
            if (seen_az && is_uc) break;
            if (is_lc) seen_az = true;
            if (!is_uc) last_l_end = nxt;
            scan = nxt;
        }
        size_t end = (last_l_end > lp) ? last_l_end : scan;
        if (size_t clen = match_contraction(text, end); clen > 0) end += clen;
        return end;
    };

    auto scan_letter_run = [&](size_t lp) -> size_t {
        if (is_gpt4o) return scan_gpt4o_letters(lp);
        size_t end = lp;
        while (end < n) {
            size_t tmp = end, cl = 0;
            uint32_t c = next_utf8(text, tmp, cl);
            if (!is_letter_cp(c)) break;
            end = tmp;
        }
        return end;
    };

    while (pos < n) {
        // 1. Standalone English contractions (Qwen2 puts this before letters; GPT4O attaches after letters)
        if (!is_gpt4o) {
            if (size_t clen = match_contraction(text, pos); clen > 0) {
                out.emplace_back(text.substr(pos, clen));
                pos += clen;
                continue;
            }
        }

        size_t p_next = pos;
        size_t len0 = 0;
        uint32_t cp0 = next_utf8(text, p_next, len0);

        // 2. Optional single non-[\r\n\p{L}\p{N}] followed by letter run
        if (is_letter_cp(cp0) || (is_gpt4o && is_mark_cp(cp0))) {
            size_t end = scan_letter_run(pos);
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_digit_cp(cp0) && p_next < n) {
            size_t p2 = p_next, l2 = 0;
            uint32_t cp1 = next_utf8(text, p2, l2);
            if (is_letter_cp(cp1) || (is_gpt4o && is_mark_cp(cp1))) {
                size_t end = scan_letter_run(p_next);
                out.emplace_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
        }

        // 3. Numbers: \p{N} for Qwen2, \p{N}{1,3} for GPT4O
        if (is_digit_cp(cp0)) {
            size_t end = p_next;
            if (is_gpt4o) {
                for (int k = 1; k < 3 && end < n; ++k) {
                    size_t tmp = end, cl = 0;
                    uint32_t c = next_utf8(text, tmp, cl);
                    if (!is_digit_cp(c)) break;
                    end = tmp;
                }
            }
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // 4. Optional single space followed by [^\s\p{L}\p{N}]+ followed by [\r\n]* (or [\r\n/]* for GPT4O)
        auto is_punct = [](uint32_t cp) {
            return !is_space_cp(cp) && !is_letter_cp(cp) && !is_digit_cp(cp);
        };
        auto consume_punct_tail = [&](size_t start) {
            size_t end = start;
            while (end < n) {
                size_t tmp = end, cl = 0;
                uint32_t c = next_utf8(text, tmp, cl);
                if (!is_punct(c)) break;
                end = tmp;
            }
            while (end < n && (text[end] == '\r' || text[end] == '\n' || (is_gpt4o && text[end] == '/'))) {
                ++end;
            }
            return end;
        };
        if (is_punct(cp0)) {
            size_t end = consume_punct_tail(p_next);
            out.emplace_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cp0 == ' ' && p_next < n) {
            size_t p2 = p_next, l2 = 0;
            uint32_t cp1 = next_utf8(text, p2, l2);
            if (is_punct(cp1)) {
                size_t end = consume_punct_tail(p2);
                out.emplace_back(text.substr(pos, end - pos));
                pos = end;
                continue;
            }
        }

        // 5. Whitespace runs: \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_space_cp(cp0)) {
            size_t end = p_next;
            size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? p_next : std::string::npos;
            while (end < n) {
                size_t tmp = end, cl = 0;
                uint32_t c = next_utf8(text, tmp, cl);
                if (!is_space_cp(c)) break;
                if (c == '\r' || c == '\n') last_nl_end = tmp;
                end = tmp;
            }
            if (last_nl_end != std::string::npos) {
                out.emplace_back(text.substr(pos, last_nl_end - pos));
                pos = last_nl_end;
            } else if (end < n && end - pos > 1) {
                // \s+(?!\S): keep trailing space for the next non-space token!
                size_t prev = pos;
                size_t scan = pos;
                while (scan < end) {
                    size_t nxt = scan, cl = 0;
                    next_utf8(text, nxt, cl);
                    if (nxt == end) break;
                    prev = nxt;
                    scan = nxt;
                }
                if (prev > pos) {
                    out.emplace_back(text.substr(pos, prev - pos));
                    pos = prev;
                } else {
                    out.emplace_back(text.substr(pos, end - pos));
                    pos = end;
                }
            } else {
                out.emplace_back(text.substr(pos, end - pos));
                pos = end;
            }
            continue;
        }

        out.emplace_back(text.substr(pos, len0));
        pos += len0;
    }
    return out;
}

void Tokenizer::bpe_encode_chunk(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (ignore_merges_) {
        std::string bpe_word;
        bpe_word.reserve(piece.size() * 2);
        for (unsigned char b : piece) bpe_word.append(byte_to_utf8_[b]);
        if (auto it = token_to_id_.find(bpe_word); it != token_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    std::vector<std::string> syms;
    syms.reserve(piece.size());
    for (unsigned char b : piece) {
        syms.push_back(byte_to_utf8_[b]);
    }
    if (syms.size() == 1) {
        auto it = token_to_id_.find(syms[0]);
        if (it != token_to_id_.end()) out.push_back(it->second);
        return;
    }

    std::string key;
    while (syms.size() > 1) {
        uint32_t best_rank = (std::numeric_limits<uint32_t>::max)();
        size_t best_idx = syms.size();
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            key.clear();
            key.append(syms[i]);
            key.push_back('\x01');
            key.append(syms[i + 1]);
            auto it = bpe_ranks_.find(key);
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == syms.size()) break;

        std::string merged = syms[best_idx] + syms[best_idx + 1];
        syms[best_idx] = std::move(merged);
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& s : syms) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

namespace {
constexpr std::string_view kSpmSpace = "\xE2\x96\x81"; // U+2581, SentencePiece's escaped space
} // namespace

// llama.cpp llm_tokenizer_spm_session: split into UTF-8 chars, repeatedly merge the adjacent pair whose joined
// text is a token with the highest score (leftmost on ties), then re-split pieces that are not tokens through
// the recorded merges, falling back to <0xXX> byte tokens.
void Tokenizer::spm_encode_fragment(std::string_view text, std::vector<int32_t>& out) const {
    struct Sym { int prev, next; size_t off, n; };
    struct Bigram { int left, right; float score; size_t size; };
    struct Cmp {
        bool operator()(const Bigram& l, const Bigram& r) const {
            return (l.score < r.score) || (l.score == r.score && l.left > r.left);
        }
    };
    std::vector<Sym> syms;
    syms.reserve(text.size());
    for (size_t offs = 0; offs < text.size();) {
        const uint8_t b = static_cast<uint8_t>(text[offs]);
        const size_t len = (b < 0x80) ? 1 : ((b >> 5) == 0x6) ? 2 : ((b >> 4) == 0xE) ? 3 : ((b >> 3) == 0x1E) ? 4 : 1;
        const size_t n = (std::min)(len, text.size() - offs);
        const int idx = static_cast<int>(syms.size());
        syms.push_back(Sym{idx - 1, (offs + n == text.size()) ? -1 : idx + 1, offs, n});
        offs += n;
    }
    std::priority_queue<Bigram, std::vector<Bigram>, Cmp> work;
    std::map<std::string, std::pair<int, int>, std::less<>> rev_merge;
    auto try_add = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const std::string t(text.substr(syms[left].off, syms[left].n + syms[right].n));
        auto it = token_to_id_.find(t);
        if (it == token_to_id_.end() || static_cast<size_t>(it->second) >= scores_.size()) return;
        work.push(Bigram{left, right, scores_[it->second], t.size()});
        rev_merge[t] = {left, right};
    };
    for (int i = 1; i < static_cast<int>(syms.size()); ++i) try_add(i - 1, i);
    while (!work.empty()) {
        const Bigram bg = work.top();
        work.pop();
        Sym& l = syms[bg.left];
        Sym& r = syms[bg.right];
        if (l.n == 0 || r.n == 0 || l.n + r.n != bg.size) continue;
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) syms[r.next].prev = bg.left;
        try_add(l.prev, bg.left);
        try_add(bg.left, l.next);
    }
    if (syms.empty()) return;
    for (int i = 0; i != -1; i = syms[i].next) {
        std::vector<const Sym*> todo{&syms[i]};
        while (!todo.empty()) {
            const Sym& cur = *todo.back();
            todo.pop_back();
            const std::string_view t = text.substr(cur.off, cur.n);
            if (auto it = token_to_id_.find(std::string(t)); it != token_to_id_.end()) {
                out.push_back(it->second);
                continue;
            }
            auto p = rev_merge.find(t);
            if (p == rev_merge.end()) {
                for (unsigned char b : t) if (spm_byte_ids_[b] >= 0) out.push_back(spm_byte_ids_[b]);
                continue;
            }
            todo.push_back(&syms[p->second.second]);
            todo.push_back(&syms[p->second.first]);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> ids;
    if (spm_) {
        // Fragments as llama.cpp: raw text is space-escaped; a space is prepended to the first fragment (and, unless
        // the prepend scheme is "first", to each fragment that follows a special token).
        bool prepend = spm_add_space_prefix_;
        auto raw = [&](std::string_view frag) {
            std::string t;
            t.reserve(frag.size() * 3 + 3);
            for (char c : frag) {
                if (c == ' ') t.append(kSpmSpace);
                else t.push_back(c);
            }
            if (prepend && (!spm_prepend_first_ || t.rfind(kSpmSpace, 0) != 0)) t.insert(0, kSpmSpace);
            spm_encode_fragment(t, ids);
            prepend = false;
        };
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_sp = text.size();
            const std::pair<std::string, int32_t>* matched = nullptr;
            if (parse_special) {
                for (const auto& sp : special_tokens_) {
                    size_t f = text.find(sp.first, pos);
                    if (f != std::string::npos && (f < next_sp || (f == next_sp && matched && sp.first.size() > matched->first.size()))) {
                        next_sp = f;
                        matched = &sp;
                    }
                }
            }
            if (next_sp > pos) raw(text.substr(pos, next_sp - pos));
            if (!matched) break;
            ids.push_back(matched->second);
            prepend = spm_add_space_prefix_ && !spm_prepend_first_;
            pos = next_sp + matched->first.size();
        }
        return ids;
    }
    size_t pos = 0;
    while (pos < text.size()) {
        if (parse_special) {
            size_t next_sp = text.size();
            const std::pair<std::string, int32_t>* matched = nullptr;
            for (const auto& sp : special_tokens_) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && (f < next_sp || (f == next_sp && matched && sp.first.size() > matched->first.size()))) {
                    next_sp = f;
                    matched = &sp;
                }
            }
            if (matched && next_sp == pos) {
                ids.push_back(matched->second);
                pos += matched->first.size();
                continue;
            }
            if (matched) {
                for (const auto& chunk : pretokenize(text.substr(pos, next_sp - pos))) {
                    bpe_encode_chunk(chunk, ids);
                }
                ids.push_back(matched->second);
                pos = next_sp + matched->first.size();
                continue;
            }
        }
        for (const auto& chunk : pretokenize(text.substr(pos))) {
            bpe_encode_chunk(chunk, ids);
        }
        break;
    }
    return ids;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return {};
    if (token_types_[id] == 3 || token_types_[id] == 4) {
        return id_to_token_[id];
    }
    const std::string& tok = id_to_token_[id];
    if (spm_) {
        if (token_types_[id] == 6 && tok.size() == 6 && tok.rfind("<0x", 0) == 0) { // byte token <0xXX>
            return std::string(1, static_cast<char>(std::strtoul(tok.substr(3, 2).c_str(), nullptr, 16)));
        }
        std::string s;
        s.reserve(tok.size());
        for (size_t i = 0; i < tok.size();) {
            if (tok.compare(i, kSpmSpace.size(), kSpmSpace) == 0) { s.push_back(' '); i += kSpmSpace.size(); }
            else s.push_back(tok[i++]);
        }
        return s;
    }
    std::string bytes;
    bytes.reserve(tok.size());
    size_t pos = 0;
    while (pos < tok.size()) {
        size_t nxt = pos, len = 0;
        next_utf8(tok, nxt, len);
        auto it = utf8_to_byte_.find(tok.substr(pos, len));
        if (it != utf8_to_byte_.end()) {
            bytes.push_back(static_cast<char>(it->second));
        } else {
            bytes.append(tok.substr(pos, len));
        }
        pos = nxt;
    }
    return bytes;
}

void Tokenizer::build_tables() const {
    std::call_once(tables_once_, [this] {
        const size_t n = id_to_token_.size();
        token_bytes_.resize(n);
        special_mask_.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            token_bytes_[i] = decode_token(static_cast<int32_t>(i));
            special_mask_[i] = is_special(static_cast<int32_t>(i)) ? 1 : 0;
        }
    });
}

const std::vector<std::string>& Tokenizer::token_bytes() const { build_tables(); return token_bytes_; }
const std::vector<uint8_t>& Tokenizer::special_mask() const { build_tables(); return special_mask_; }

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

} // namespace winfer
