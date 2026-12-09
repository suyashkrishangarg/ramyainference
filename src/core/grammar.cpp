#include "core/grammar.hpp"

#include "core/json_min.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <unordered_map>

namespace winfer {

// ----------------------------------------------------------------------------------------------------------
// GBNF parser
// ----------------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t kInf = 0xFFFFFFFFu;

bool is_word_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_';
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Decodes one UTF-8 code point at s[i]; returns false on malformed input.
bool decode_utf8(std::string_view s, size_t& i, uint32_t& cp) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int n = 0;
    if (c < 0x80) { cp = c; n = 1; }
    else if ((c >> 5) == 0x6) { cp = c & 0x1F; n = 2; }
    else if ((c >> 4) == 0xE) { cp = c & 0x0F; n = 3; }
    else if ((c >> 3) == 0x1E) { cp = c & 0x07; n = 4; }
    else return false;
    if (i + n > s.size()) return false;
    for (int k = 1; k < n; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc >> 6) != 0x2) return false;
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += n;
    return true;
}

class GbnfParser {
public:
    explicit GbnfParser(std::string_view src) : s_(src) {}

    Result<std::shared_ptr<const Grammar>> run() {
        auto g = std::make_shared<Grammar>();
        g_ = g.get();
        skip_space(true);
        while (p_ < s_.size()) {
            const size_t name_start = p_;
            while (p_ < s_.size() && is_word_char(s_[p_])) ++p_;
            if (p_ == name_start) return err("expected a rule name");
            const std::string name(s_.substr(name_start, p_ - name_start));
            skip_space(false);
            if (s_.substr(p_, 3) != "::=") return err("expected ::= after rule '" + name + "'");
            p_ += 3;
            skip_space(true);
            const uint32_t id = symbol(name);
            if (defined_.count(id)) return err("rule '" + name + "' defined twice");
            std::vector<GElem> body;
            if (auto r = parse_alternates(name, body, false); !r) return r.error();
            set_rule(id, std::move(body));
            if (p_ < s_.size() && s_[p_] != '\n' && s_[p_] != '\r') return err("unexpected character");
            skip_space(true);
        }
        auto it = ids_.find("root");
        if (it == ids_.end()) return fail("grammar: no 'root' rule");
        g_->root = it->second;
        for (const auto& [n, id] : ids_) {
            if (!defined_.count(id)) return fail("grammar: rule '" + n + "' is used but not defined");
        }
        if (auto r = check_left_recursion(); !r) return r.error();
        return std::shared_ptr<const Grammar>(g);
    }

private:
    Error err(const std::string& what) const {
        size_t line = 1;
        for (size_t i = 0; i < p_ && i < s_.size(); ++i) line += s_[i] == '\n';
        return fail("grammar: " + what + " (line " + std::to_string(line) + ")");
    }

    void skip_space(bool newline_ok) {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == '#') {
                while (p_ < s_.size() && s_[p_] != '\n') ++p_;
            } else if (c == ' ' || c == '\t' || ((c == '\n' || c == '\r') && newline_ok)) {
                ++p_;
            } else {
                break;
            }
        }
    }

    uint32_t symbol(const std::string& name) {
        auto it = ids_.find(name);
        if (it != ids_.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(g_->rules.size());
        ids_[name] = id;
        g_->rules.emplace_back();
        g_->rule_names.push_back(name);
        return id;
    }

    uint32_t new_symbol(const std::string& base) {
        for (uint32_t k = static_cast<uint32_t>(g_->rules.size());; ++k) {
            const std::string n = base + "_" + std::to_string(k);
            if (!ids_.count(n)) return symbol(n);
        }
    }

    void set_rule(uint32_t id, std::vector<GElem> body) {
        g_->rules[id] = std::move(body);
        defined_.insert(id);
    }

    // One character of a literal or class: plain UTF-8 or an escape.
    Result<uint32_t> parse_char() {
        if (p_ >= s_.size()) return err("unexpected end of grammar");
        if (s_[p_] == '\\') {
            if (p_ + 1 >= s_.size()) return err("unfinished escape");
            const char e = s_[p_ + 1];
            p_ += 2;
            switch (e) {
                case 'n': return uint32_t('\n');
                case 'r': return uint32_t('\r');
                case 't': return uint32_t('\t');
                case '\\': case '"': case '[': case ']': case '-': case '^': return uint32_t(e);
                case 'x': case 'u': case 'U': {
                    const int len = e == 'x' ? 2 : e == 'u' ? 4 : 8;
                    uint32_t v = 0;
                    for (int k = 0; k < len; ++k) {
                        if (p_ >= s_.size() || hex_val(s_[p_]) < 0) return err("bad hex escape");
                        v = v * 16 + uint32_t(hex_val(s_[p_++]));
                    }
                    return v;
                }
                default: return err(std::string("unknown escape \\") + e);
            }
        }
        uint32_t cp = 0;
        if (!decode_utf8(s_, p_, cp)) return err("invalid UTF-8");
        return cp;
    }

    Result<void> parse_alternates(const std::string& rule_name, std::vector<GElem>& out, bool nested) {
        if (auto r = parse_sequence(rule_name, out, nested); !r) return r;
        while (p_ < s_.size() && s_[p_] == '|') {
            out.push_back({GType::ALT, 0});
            ++p_;
            skip_space(true);
            if (auto r = parse_sequence(rule_name, out, nested); !r) return r;
        }
        out.push_back({GType::END, 0});
        return {};
    }

    Result<void> parse_sequence(const std::string& rule_name, std::vector<GElem>& out, bool nested) {
        size_t last_sym_start = out.size();
        const size_t seq_start = out.size();
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == '"') {
                ++p_;
                last_sym_start = out.size();
                while (p_ < s_.size() && s_[p_] != '"') {
                    auto ch = parse_char();
                    if (!ch) return ch.error();
                    out.push_back({GType::CHAR, *ch});
                }
                if (p_ >= s_.size()) return err("unterminated string literal");
                ++p_;
            } else if (c == '[') {
                ++p_;
                last_sym_start = out.size();
                GType first = GType::CHAR;
                if (p_ < s_.size() && s_[p_] == '^') { first = GType::CHAR_NOT; ++p_; }
                bool any = false;
                while (p_ < s_.size() && s_[p_] != ']') {
                    auto lo = parse_char();
                    if (!lo) return lo.error();
                    out.push_back({any ? GType::CHAR_ALT : first, *lo});
                    any = true;
                    if (p_ + 1 < s_.size() && s_[p_] == '-' && s_[p_ + 1] != ']') {
                        ++p_;
                        auto hi = parse_char();
                        if (!hi) return hi.error();
                        out.push_back({GType::CHAR_RNG_UPPER, *hi});
                    }
                }
                if (p_ >= s_.size()) return err("unterminated character class");
                if (!any) return err("empty character class");
                ++p_;
            } else if (is_word_char(c)) {
                const size_t st = p_;
                while (p_ < s_.size() && is_word_char(s_[p_])) ++p_;
                last_sym_start = out.size();
                out.push_back({GType::RULE_REF, symbol(std::string(s_.substr(st, p_ - st)))});
            } else if (c == '(') {
                ++p_;
                skip_space(true);
                const uint32_t sub = new_symbol(rule_name);
                std::vector<GElem> body;
                if (auto r = parse_alternates(rule_name, body, true); !r) return r;
                set_rule(sub, std::move(body));
                last_sym_start = out.size();
                out.push_back({GType::RULE_REF, sub});
                if (p_ >= s_.size() || s_[p_] != ')') return err("expected )");
                ++p_;
            } else if (c == '.') {
                ++p_;
                last_sym_start = out.size();
                out.push_back({GType::CHAR_ANY, 0});
            } else if (c == '*' || c == '+' || c == '?' || c == '{') {
                if (last_sym_start == out.size()) return err("repetition without anything to repeat");
                uint32_t mn = 0, mx = kInf;
                ++p_;
                if (c == '+') mn = 1;
                else if (c == '?') mx = 1;
                else if (c == '{') {
                    skip_space(false);
                    auto num = [&](uint32_t& v) {
                        const size_t st = p_;
                        v = 0;
                        while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') v = v * 10 + uint32_t(s_[p_++] - '0');
                        return p_ > st;
                    };
                    if (!num(mn)) return err("expected a number in {}");
                    skip_space(false);
                    if (p_ < s_.size() && s_[p_] == ',') {
                        ++p_;
                        skip_space(false);
                        if (!num(mx)) mx = kInf;
                        skip_space(false);
                    } else {
                        mx = mn;
                    }
                    if (p_ >= s_.size() || s_[p_] != '}') return err("expected }");
                    ++p_;
                    if (mx < mn) return err("{m,n} with n < m");
                }
                repeat(rule_name, out, last_sym_start, mn, mx);
            } else {
                break;
            }
            skip_space(nested);
        }
        (void)seq_start;
        return {};
    }

    // Rewrites out[start..] (one item) as that item repeated min..max times, via generated rules.
    void repeat(const std::string& rule_name, std::vector<GElem>& out, size_t start, uint32_t mn, uint32_t mx) {
        const std::vector<GElem> item(out.begin() + static_cast<ptrdiff_t>(start), out.end());
        out.resize(start);
        for (uint32_t i = 0; i < mn; ++i) out.insert(out.end(), item.begin(), item.end());
        if (mx == kInf) {
            // R ::= item R |
            const uint32_t r = new_symbol(rule_name);
            std::vector<GElem> body = item;
            body.push_back({GType::RULE_REF, r});
            body.push_back({GType::ALT, 0});
            body.push_back({GType::END, 0});
            set_rule(r, std::move(body));
            out.push_back({GType::RULE_REF, r});
        } else if (mx > mn) {
            // Nested optionals: R_1 ::= item | ; R_k ::= item R_{k-1} |
            uint32_t prev = kInf;
            for (uint32_t k = 0; k < mx - mn; ++k) {
                const uint32_t r = new_symbol(rule_name);
                std::vector<GElem> body = item;
                if (prev != kInf) body.push_back({GType::RULE_REF, prev});
                body.push_back({GType::ALT, 0});
                body.push_back({GType::END, 0});
                set_rule(r, std::move(body));
                prev = r;
            }
            out.push_back({GType::RULE_REF, prev});
        }
    }

    Result<void> check_left_recursion() const {
        const auto& rules = g_->rules;
        const size_t n = rules.size();
        // nullable[r]: the rule can match the empty string.
        std::vector<char> nullable(n, 0);
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t r = 0; r < n; ++r) {
                if (nullable[r]) continue;
                bool alt_nullable = true;
                for (const GElem& e : rules[r]) {
                    if (e.type == GType::ALT || e.type == GType::END) {
                        if (alt_nullable) { nullable[r] = 1; changed = true; break; }
                        alt_nullable = true;
                        continue;
                    }
                    if (!alt_nullable) continue;
                    if (e.type == GType::RULE_REF) { if (!nullable[e.value]) alt_nullable = false; }
                    else if (e.type != GType::CHAR_RNG_UPPER && e.type != GType::CHAR_ALT) alt_nullable = false;
                }
            }
        }
        // Edges r -> s when s can be the first thing r matches.
        std::vector<std::vector<uint32_t>> first(n);
        for (size_t r = 0; r < n; ++r) {
            bool at_start = true;
            for (const GElem& e : rules[r]) {
                if (e.type == GType::ALT || e.type == GType::END) { at_start = true; continue; }
                if (!at_start) continue;
                if (e.type == GType::RULE_REF) {
                    first[r].push_back(e.value);
                    if (!nullable[e.value]) at_start = false;
                } else if (e.type != GType::CHAR_RNG_UPPER && e.type != GType::CHAR_ALT) {
                    at_start = false;
                }
            }
        }
        std::vector<int> color(n, 0);
        std::function<bool(uint32_t)> dfs = [&](uint32_t r) {
            color[r] = 1;
            for (uint32_t s : first[r]) {
                if (color[s] == 1) return true;
                if (color[s] == 0 && dfs(s)) return true;
            }
            color[r] = 2;
            return false;
        };
        for (uint32_t r = 0; r < n; ++r) {
            if (color[r] == 0 && dfs(r)) return fail("grammar: left recursion involving rule '" + g_->rule_names[r] + "'");
        }
        return {};
    }

    std::string_view s_;
    size_t p_ = 0;
    Grammar* g_ = nullptr;
    std::map<std::string, uint32_t> ids_;
    std::set<uint32_t> defined_;
};

bool is_end_of_seq(const GElem* p) { return p->type == GType::END || p->type == GType::ALT; }

// Matches one code point against the character class at `pos`; `after` gets the element following it.
bool match_char(const GElem* pos, uint32_t cp, const GElem*& after) {
    if (pos->type == GType::CHAR_ANY) { after = pos + 1; return true; }
    const bool positive = pos->type == GType::CHAR;
    bool found = false;
    do {
        if (pos[1].type == GType::CHAR_RNG_UPPER) {
            found = found || (pos->value <= cp && cp <= pos[1].value);
            pos += 2;
        } else {
            found = found || pos->value == cp;
            pos += 1;
        }
    } while (pos->type == GType::CHAR_ALT);
    after = pos;
    return found == positive;
}

// True if the character class at `pos` accepts at least one code point in [lo, hi].
bool class_intersects(const GElem* pos, uint32_t lo, uint32_t hi) {
    if (pos->type == GType::CHAR_ANY) return true;
    const bool positive = pos->type == GType::CHAR;
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    do {
        if (pos[1].type == GType::CHAR_RNG_UPPER) { ranges.push_back({pos->value, pos[1].value}); pos += 2; }
        else { ranges.push_back({pos->value, pos->value}); pos += 1; }
    } while (pos->type == GType::CHAR_ALT);
    if (positive) {
        for (const auto& [a, b] : ranges) if (a <= hi && b >= lo) return true;
        return false;
    }
    // Negated: some point of [lo, hi] lies outside every range.
    std::sort(ranges.begin(), ranges.end());
    uint32_t x = lo;
    for (const auto& [a, b] : ranges) {
        if (a > x) break;
        if (b >= x) { if (b >= hi) return false; x = b + 1; }
    }
    return x <= hi;
}

} // namespace

Result<std::shared_ptr<const Grammar>> parse_gbnf(std::string_view text) {
    return GbnfParser(text).run();
}

// ----------------------------------------------------------------------------------------------------------
// Matcher
// ----------------------------------------------------------------------------------------------------------
GrammarMatcher::GrammarMatcher(std::shared_ptr<const Grammar> g) : g_(std::move(g)) {
    Stack start;
    start.push_back(nullptr); // placeholder replaced below
    const auto& root = g_->rules[g_->root];
    const GElem* p = root.data();
    while (true) {
        Stack s;
        if (!is_end_of_seq(p)) s.push_back(p);
        expand(s, st_.stacks, 0);
        while (!is_end_of_seq(p)) ++p;
        if (p->type == GType::END) break;
        ++p;
    }
}

void GrammarMatcher::expand(const Stack& s, std::vector<Stack>& out, int depth) const {
    if (s.empty() || s.back()->type != GType::RULE_REF) {
        if (std::find(out.begin(), out.end(), s) == out.end()) out.push_back(s);
        return;
    }
    if (depth > 512) return; // pathological nesting; such a branch is dropped
    const GElem* top = s.back();
    const auto& rule = g_->rules[top->value];
    const GElem* sub = rule.data();
    while (true) {
        Stack ns(s.begin(), s.end() - 1);
        if (!is_end_of_seq(top + 1)) ns.push_back(top + 1);
        if (!is_end_of_seq(sub)) ns.push_back(sub);
        expand(ns, out, depth + 1);
        while (!is_end_of_seq(sub)) ++sub;
        if (sub->type == GType::END) break;
        ++sub;
    }
}

void GrammarMatcher::accept_cp(const std::vector<Stack>& in, uint32_t cp, std::vector<Stack>& out) const {
    out.clear();
    for (const Stack& s : in) {
        if (s.empty()) continue;
        const GElem* after = nullptr;
        if (!match_char(s.back(), cp, after)) continue;
        Stack ns(s.begin(), s.end() - 1);
        if (!is_end_of_seq(after)) ns.push_back(after);
        expand(ns, out, 0);
    }
}

bool GrammarMatcher::advance(const State& in, std::string_view bytes, State& out) const {
    std::string buf = in.partial;
    buf.append(bytes.data(), bytes.size());
    std::vector<Stack> cur = in.stacks, next;
    size_t i = 0;
    while (i < buf.size()) {
        const size_t i0 = i;
        uint32_t cp = 0;
        if (!decode_utf8(buf, i, cp)) {
            // An incomplete (not malformed) trailing sequence waits for the next token.
            const unsigned char c = static_cast<unsigned char>(buf[i0]);
            const size_t need = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
            if (need == 0 || i0 + need <= buf.size()) return false;
            for (size_t k = i0 + 1; k < buf.size(); ++k)
                if ((static_cast<unsigned char>(buf[k]) >> 6) != 0x2) return false;
            // Code points this prefix can still become: [lo, hi]. Some stack must accept one of them.
            uint32_t lo = c & (need == 2 ? 0x1F : need == 3 ? 0x0F : 0x07);
            for (size_t k = i0 + 1; k < buf.size(); ++k) lo = (lo << 6) | (static_cast<unsigned char>(buf[k]) & 0x3F);
            uint32_t hi = lo;
            for (size_t k = buf.size() - i0; k < need; ++k) { lo <<= 6; hi = (hi << 6) | 0x3F; }
            bool alive = false;
            for (const Stack& s : cur) alive = alive || (!s.empty() && class_intersects(s.back(), lo, hi));
            if (!alive) return false;
            out.stacks = std::move(cur);
            out.partial = buf.substr(i0);
            return true;
        }
        accept_cp(cur, cp, next);
        if (next.empty()) return false;
        cur.swap(next);
    }
    out.stacks = std::move(cur);
    out.partial.clear();
    return true;
}

bool GrammarMatcher::allows(std::string_view bytes) const {
    State tmp;
    return advance(st_, bytes, tmp);
}

bool GrammarMatcher::accept(std::string_view bytes) {
    State tmp;
    if (!advance(st_, bytes, tmp)) return false;
    st_ = std::move(tmp);
    return true;
}

bool GrammarMatcher::can_end() const {
    if (!st_.partial.empty()) return false;
    for (const Stack& s : st_.stacks) if (s.empty()) return true;
    return false;
}

bool GrammarMatcher::must_end() const {
    if (!st_.partial.empty()) return false;
    for (const Stack& s : st_.stacks) if (!s.empty()) return false;
    return true;
}

// ----------------------------------------------------------------------------------------------------------
// JSON Schema -> GBNF
// ----------------------------------------------------------------------------------------------------------
namespace {

const char* const kJsonPrimitives =
    "space ::= | \" \" | \"\\n\" [ \\t]{0,20}\n"
    "boolean ::= (\"true\" | \"false\") space\n"
    "null ::= \"null\" space\n"
    "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\/bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
    "string ::= \"\\\"\" char* \"\\\"\" space\n"
    "integral-part ::= [0] | [1-9] [0-9]{0,15}\n"
    "decimal-part ::= [0-9]{1,16}\n"
    "integer ::= (\"-\"? integral-part) space\n"
    "number ::= (\"-\"? integral-part) (\".\" decimal-part)? ([eE] [-+]? integral-part)? space\n"
    "value ::= object | array | string | number | boolean | null\n"
    "object ::= \"{\" space ( string \":\" space value (\",\" space string \":\" space value)* )? \"}\" space\n"
    "array ::= \"[\" space ( value (\",\" space value)* )? \"]\" space\n";

std::string gbnf_literal(std::string_view s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\x%02X", c); out += b; }
        else out += char(c);
    }
    return out + "\"";
}

class SchemaConverter {
public:
    explicit SchemaConverter(const JsonValue& root) : root_(root) {}

    Result<std::string> run() {
        auto top = visit(root_, "root-value");
        if (!top) return top.error();
        std::string out = "root ::= [ \\t\\n]{0,20} " + *top + "\n";
        out += kJsonPrimitives;
        for (const auto& [name, body] : rules_) out += name + " ::= " + body + "\n";
        return out;
    }

private:
    std::string unique(const std::string& base) {
        std::string b;
        for (char c : base) b += is_word_char(c) && c != '_' ? c : '-';
        if (b.empty()) b = "r";
        std::string n = b;
        for (int k = 1; used_.count(n) || reserved(n); ++k) n = b + "-" + std::to_string(k);
        used_.insert(n);
        return n;
    }
    static bool reserved(const std::string& n) {
        static const std::set<std::string> r{"root", "space", "boolean", "null", "char", "string", "integral-part",
                                             "decimal-part", "integer", "number", "value", "object", "array"};
        return r.count(n) > 0;
    }
    std::string add(const std::string& base, const std::string& body) {
        const std::string n = unique(base);
        rules_.emplace_back(n, body);
        return n;
    }

    Result<const JsonValue*> resolve_ref(const std::string& ref) {
        const JsonValue* cur = &root_;
        if (ref.rfind("#/", 0) != 0) return fail("json schema: only local $ref (#/...) is supported: " + ref);
        size_t p = 2;
        while (p <= ref.size()) {
            size_t q = ref.find('/', p);
            if (q == std::string::npos) q = ref.size();
            const std::string key = ref.substr(p, q - p);
            cur = cur->get(key);
            if (!cur) return fail("json schema: unresolved $ref " + ref);
            p = q + 1;
        }
        return cur;
    }

    Result<std::string> visit(const JsonValue& s, const std::string& name) {
        if (auto b = s.as_bool()) {
            if (*b) return std::string("value");
            return fail("json schema: 'false' schema accepts nothing");
        }
        if (!s.as_object()) return fail("json schema: a schema must be an object");
        if (const JsonValue* r = s.get("$ref")) {
            const std::string ref = r->as_string() ? *r->as_string() : "";
            auto it = ref_rules_.find(ref);
            if (it != ref_rules_.end()) return it->second;
            auto target = resolve_ref(ref);
            if (!target) return target.error();
            const std::string rn = unique(ref.substr(ref.rfind('/') + 1));
            ref_rules_[ref] = rn;
            auto body = visit(**target, rn + "-body");
            if (!body) return body.error();
            rules_.emplace_back(rn, *body);
            return rn;
        }
        if (const JsonValue* c = s.get("const")) return add(name, gbnf_literal(dump_json(*c)) + " space");
        if (const JsonValue* e = s.get("enum")) {
            const JsonArray* a = e->as_array();
            if (!a || a->empty()) return fail("json schema: enum must be a non-empty array");
            std::string body;
            for (const JsonValue& v : *a) body += (body.empty() ? "" : " | ") + gbnf_literal(dump_json(v));
            return add(name, "(" + body + ") space");
        }
        for (const char* key : {"anyOf", "oneOf"}) {
            if (const JsonValue* alts = s.get(key)) {
                const JsonArray* a = alts->as_array();
                if (!a || a->empty()) return fail(std::string("json schema: ") + key + " must be a non-empty array");
                std::string body;
                for (size_t i = 0; i < a->size(); ++i) {
                    auto r = visit((*a)[i], name + "-" + std::to_string(i));
                    if (!r) return r.error();
                    body += (body.empty() ? "" : " | ") + *r;
                }
                return add(name, body);
            }
        }
        if (const JsonValue* all = s.get("allOf")) {
            // Merge object parts (the common use); other combinations are not representable here.
            JsonObject props;
            JsonArray req;
            const JsonArray* a = all->as_array();
            if (!a) return fail("json schema: allOf must be an array");
            for (const JsonValue& part : *a) {
                const JsonValue* p = &part;
                if (const JsonValue* r = part.get("$ref")) {
                    auto t = resolve_ref(r->as_string() ? *r->as_string() : "");
                    if (!t) return t.error();
                    p = *t;
                }
                if (const JsonValue* pp = p->get("properties"); pp && pp->as_object())
                    for (const auto& [k, v] : *pp->as_object()) props[k] = v;
                if (const JsonValue* rr = p->get("required"); rr && rr->as_array())
                    for (const JsonValue& v : *rr->as_array()) req.push_back(v);
            }
            JsonObject merged;
            merged["type"] = JsonValue{std::string("object")};
            merged["properties"] = JsonValue{props};
            merged["required"] = JsonValue{req};
            return visit(JsonValue{merged}, name);
        }

        std::vector<std::string> types;
        if (const JsonValue* t = s.get("type")) {
            if (t->as_string()) types.push_back(*t->as_string());
            else if (const JsonArray* ta = t->as_array())
                for (const JsonValue& v : *ta) if (v.as_string()) types.push_back(*v.as_string());
        }
        if (types.empty()) {
            if (s.get("properties")) types.push_back("object");
            else if (s.get("items") || s.get("prefixItems")) types.push_back("array");
            else return std::string("value");
        }
        if (types.size() > 1) {
            std::string body;
            for (const std::string& t : types) {
                JsonObject one = *s.as_object();
                one["type"] = JsonValue{t};
                auto r = visit(JsonValue{one}, name + "-" + t);
                if (!r) return r.error();
                body += (body.empty() ? "" : " | ") + *r;
            }
            return add(name, body);
        }
        const std::string& t = types[0];
        if (t == "boolean" || t == "null" || t == "integer" || t == "number") return t;
        if (t == "string") return visit_string(s, name);
        if (t == "array") return visit_array(s, name);
        if (t == "object") return visit_object(s, name);
        return fail("json schema: unknown type '" + t + "'");
    }

    Result<std::string> visit_string(const JsonValue& s, const std::string& name) {
        if (const JsonValue* f = s.get("format"); f && f->as_string()) {
            const std::string& fmt = *f->as_string();
            const std::string d = "[0-9]{4} \"-\" (\"0\" [1-9] | \"1\" [0-2]) \"-\" (\"0\" [1-9] | [1-2] [0-9] | \"3\" [0-1])";
            const std::string tm = "([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9] \":\" [0-5] [0-9] (\".\" [0-9]{3})? "
                                   "(\"Z\" | [+-] ([01] [0-9] | \"2\" [0-3]) \":\" [0-5] [0-9])";
            const std::string hx = "[0-9a-fA-F]";
            if (fmt == "date") return add(name, "\"\\\"\" " + d + " \"\\\"\" space");
            if (fmt == "time") return add(name, "\"\\\"\" " + tm + " \"\\\"\" space");
            if (fmt == "date-time") return add(name, "\"\\\"\" " + d + " \"T\" " + tm + " \"\\\"\" space");
            if (fmt == "uuid")
                return add(name, "\"\\\"\" " + hx + "{8} \"-\" " + hx + "{4} \"-\" " + hx + "{4} \"-\" " + hx +
                                     "{4} \"-\" " + hx + "{12} \"\\\"\" space");
        }
        const auto mn = s.get("minLength") ? s.get("minLength")->as_int() : std::nullopt;
        const auto mx = s.get("maxLength") ? s.get("maxLength")->as_int() : std::nullopt;
        if (!mn && !mx) return std::string("string");
        const std::string rep = "{" + std::to_string(mn ? (std::max<int64_t>)(*mn, 0) : 0) + "," +
                                (mx ? std::to_string(*mx) : "") + "}";
        return add(name, "\"\\\"\" char" + rep + " \"\\\"\" space");
    }

    Result<std::string> visit_array(const JsonValue& s, const std::string& name) {
        if (const JsonValue* pi = s.get("prefixItems"); pi && pi->as_array()) {
            std::string body = "\"[\" space";
            const JsonArray& a = *pi->as_array();
            for (size_t i = 0; i < a.size(); ++i) {
                auto r = visit(a[i], name + "-" + std::to_string(i));
                if (!r) return r.error();
                body += (i ? " \",\" space " : " ") + *r;
            }
            return add(name, body + " \"]\" space");
        }
        std::string item = "value";
        if (const JsonValue* it = s.get("items")) {
            auto r = visit(*it, name + "-item");
            if (!r) return r.error();
            item = *r;
        }
        const int64_t mn = s.get("minItems") && s.get("minItems")->as_int() ? *s.get("minItems")->as_int() : 0;
        const auto mxo = s.get("maxItems") ? s.get("maxItems")->as_int() : std::nullopt;
        if (mxo && *mxo == 0) return add(name, "\"[\" space \"]\" space");
        const std::string more = "(\",\" space " + item + ")";
        const std::string rep = "{" + std::to_string((std::max<int64_t>)(mn - 1, 0)) + "," +
                                (mxo ? std::to_string(*mxo - 1) : "") + "}";
        const std::string list = item + " " + more + rep;
        return add(name, "\"[\" space " + (mn > 0 ? list : "(" + list + ")?") + " \"]\" space");
    }

    Result<std::string> visit_object(const JsonValue& s, const std::string& name) {
        const JsonValue* props = s.get("properties");
        if (!props || !props->as_object() || props->as_object()->empty()) {
            const JsonValue* ap = s.get("additionalProperties");
            if (ap && ap->as_object()) {
                auto v = visit(*ap, name + "-value");
                if (!v) return v.error();
                const std::string kv = "string \":\" space " + *v;
                return add(name, "\"{\" space (" + kv + " (\",\" space " + kv + ")*)? \"}\" space");
            }
            return std::string("object");
        }
        // Order: required properties in the order listed, then the optional ones (JSON objects have no order,
        // and this parser keeps keys sorted, so "required" is the only order the schema reliably carries).
        std::vector<std::string> req, opt;
        std::set<std::string> req_set;
        if (const JsonValue* r = s.get("required"); r && r->as_array())
            for (const JsonValue& v : *r->as_array())
                if (v.as_string() && props->get(*v.as_string()) && req_set.insert(*v.as_string()).second)
                    req.push_back(*v.as_string());
        for (const auto& [k, v] : *props->as_object()) if (!req_set.count(k)) opt.push_back(k);

        auto kv_rule = [&](const std::string& key) -> Result<std::string> {
            auto v = visit(*props->get(key), name + "-" + key);
            if (!v) return v.error();
            return add(name + "-" + key + "-kv", gbnf_literal(dump_json(JsonValue{key})) + " space \":\" space " + *v);
        };
        std::string body = "\"{\" space";
        for (size_t i = 0; i < req.size(); ++i) {
            auto kv = kv_rule(req[i]);
            if (!kv) return kv.error();
            body += (i ? " \",\" space " : " ") + *kv;
        }
        if (!opt.empty()) {
            // tail_k ::= kv_k ("," space tail_{k+1})? | tail_{k+1}: any subset of the optional keys, in order.
            std::vector<std::string> kvs;
            for (const std::string& k : opt) {
                auto kv = kv_rule(k);
                if (!kv) return kv.error();
                kvs.push_back(*kv);
            }
            std::string next;
            for (size_t k = kvs.size(); k-- > 0;) {
                std::string tb = kvs[k];
                if (!next.empty()) tb += " (\",\" space " + next + ")? | " + next;
                next = add(name + "-rest", tb);
            }
            body += req.empty() ? " (" + next + ")?" : " (\",\" space " + next + ")?";
        }
        return add(name, body + " \"}\" space");
    }

    const JsonValue& root_;
    std::vector<std::pair<std::string, std::string>> rules_;
    std::set<std::string> used_;
    std::map<std::string, std::string> ref_rules_;
};

} // namespace

Result<std::string> json_schema_to_gbnf(std::string_view schema_json) {
    auto v = parse_json(schema_json);
    if (!v) return fail("json schema: " + v.error().message);
    return SchemaConverter(*v).run();
}

std::string json_object_gbnf() {
    return std::string("root ::= [ \\t\\n]{0,20} object\n") + kJsonPrimitives;
}

} // namespace winfer
