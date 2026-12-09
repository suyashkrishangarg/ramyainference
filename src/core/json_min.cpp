#include "core/json_min.hpp"
#include <cmath>

#include <cctype>
#include <charconv>
#include <cstdio>

namespace winfer {
namespace {

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    Result<JsonValue> parse() {
        skip_ws();
        auto v = parse_value();
        if (!v) return v;
        skip_ws();
        if (pos_ != s_.size()) return fail("Trailing characters in JSON");
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    Result<JsonValue> parse_value() {
        skip_ws();
        if (pos_ >= s_.size()) return fail("Unexpected EOF in JSON");
        char c = s_[pos_];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            auto str = parse_string();
            if (!str) return str.error();
            return JsonValue{std::move(*str)};
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") { pos_ += 4; return JsonValue{true}; }
        if (c == 'f' && s_.substr(pos_, 5) == "false") { pos_ += 5; return JsonValue{false}; }
        if (c == 'n' && s_.substr(pos_, 4) == "null") { pos_ += 4; return JsonValue{nullptr}; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        return fail(std::string("Unexpected JSON token at offset ") + std::to_string(pos_));
    }

    Result<std::string> parse_string() {
        if (peek() != '"') return fail("Expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                if (pos_ >= s_.size()) return fail("Unterminated escape in JSON string");
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) return fail("Short \\u escape");
                        uint32_t cp = 0;
                        auto res = std::from_chars(s_.data() + pos_, s_.data() + pos_ + 4, cp, 16);
                        if (res.ec != std::errc{}) return fail("Bad \\u hex");
                        pos_ += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: return fail("Unknown escape in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        return fail("Unterminated JSON string");
    }

    Result<JsonValue> parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (!is_float) {
            int64_t iv = 0;
            auto res = std::from_chars(s_.data() + start, s_.data() + pos_, iv);
            if (res.ec == std::errc{}) return JsonValue{iv};
        }
        double dv = 0.0;
        auto res = std::from_chars(s_.data() + start, s_.data() + pos_, dv);
        if (res.ec != std::errc{}) return fail("Invalid number in JSON");
        return JsonValue{dv};
    }

    Result<JsonValue> parse_array() {
        ++pos_; // '['
        JsonArray arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return JsonValue{std::move(arr)}; }
        while (true) {
            auto v = parse_value();
            if (!v) return v;
            arr.push_back(std::move(*v));
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == ']') { ++pos_; return JsonValue{std::move(arr)}; }
            return fail("Expected ',' or ']' in JSON array");
        }
    }

    Result<JsonValue> parse_object() {
        ++pos_; // '{'
        JsonObject obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return JsonValue{std::move(obj)}; }
        while (true) {
            skip_ws();
            auto key = parse_string();
            if (!key) return key.error();
            skip_ws();
            if (peek() != ':') return fail("Expected ':' in JSON object");
            ++pos_;
            auto val = parse_value();
            if (!val) return val;
            obj.insert_or_assign(std::move(*key), std::move(*val));
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; return JsonValue{std::move(obj)}; }
            return fail("Expected ',' or '}' in JSON object");
        }
    }
};

void dump_into(const JsonValue& v, std::string& out) {
    if (v.is_null()) { out += "null"; return; }
    if (auto b = v.as_bool(); b.has_value()) { out += (*b ? "true" : "false"); return; }
    if (v.is_int()) { out += std::to_string(std::get<int64_t>(v.data)); return; }
    if (v.is_double()) {
        // Shortest text that reads back as the same double (0.1 -> "0.1", not "0.10000000000000001").
        const double d = std::get<double>(v.data);
        if (!std::isfinite(d)) { out += "null"; return; }
        char buf[64];
        const auto r = std::to_chars(buf, buf + sizeof(buf), d);
        out.append(buf, r.ptr);
        return;
    }
    if (auto s = v.as_string()) {
        out.push_back('"');
        out += json_escape(*s);
        out.push_back('"');
        return;
    }
    if (auto arr = v.as_array()) {
        out.push_back('[');
        for (size_t i = 0; i < arr->size(); ++i) {
            if (i) out.push_back(',');
            dump_into((*arr)[i], out);
        }
        out.push_back(']');
        return;
    }
    if (auto obj = v.as_object()) {
        out.push_back('{');
        bool first = true;
        for (const auto& [k, val] : *obj) {
            if (!first) out.push_back(',');
            first = false;
            out.push_back('"');
            out += json_escape(k);
            out += "\":";
            dump_into(val, out);
        }
        out.push_back('}');
    }
}

} // namespace

Result<JsonValue> parse_json(std::string_view input) {
    return JsonParser(input).parse();
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string dump_json(const JsonValue& v) {
    std::string out;
    dump_into(v, out);
    return out;
}

} // namespace winfer
