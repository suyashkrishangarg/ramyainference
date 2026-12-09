#pragma once

// Grammar-constrained generation: llama.cpp-compatible GBNF grammars and a JSON Schema converter.
//
// A grammar is parsed into rules made of elements (llama.cpp's layout): each rule is a list of alternatives
// separated by ALT and terminated by END; character classes are CHAR/CHAR_NOT followed by optional
// CHAR_RNG_UPPER / CHAR_ALT elements. Repetitions (* + ? {m,n}) and groups become generated rules.
//
// Matching keeps a set of stacks (pointers into rule bodies) and advances them one Unicode code point at a
// time, like llama.cpp. A token is allowed when its text keeps at least one stack alive. Left-recursive
// grammars are rejected at parse time.
#include "core/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace winfer {

enum class GType : uint8_t { END, ALT, RULE_REF, CHAR, CHAR_NOT, CHAR_RNG_UPPER, CHAR_ALT, CHAR_ANY };

struct GElem {
    GType type;
    uint32_t value; // code point, or rule id for RULE_REF
};

struct Grammar {
    std::vector<std::vector<GElem>> rules;
    std::vector<std::string> rule_names;
    uint32_t root = 0;
};

// Parses GBNF text (llama.cpp grammar syntax). The start rule is "root".
Result<std::shared_ptr<const Grammar>> parse_gbnf(std::string_view text);

// Converts a JSON Schema (as JSON text) to GBNF. Supports type (object, array, string, number, integer,
// boolean, null, and lists of types), properties / required / additionalProperties, items / prefixItems /
// minItems / maxItems, enum, const, anyOf / oneOf, allOf of objects, $ref into #/$defs and #/definitions,
// string minLength / maxLength and format date / time / date-time / uuid. Unknown keywords are ignored
// (the output is still valid JSON of the right shape).
Result<std::string> json_schema_to_gbnf(std::string_view schema_json);

// GBNF for any JSON value ("json_object" mode); the top level must be an object, as with OpenAI.
std::string json_object_gbnf();

class GrammarMatcher {
public:
    explicit GrammarMatcher(std::shared_ptr<const Grammar> g);

    // True if the bytes can be appended (state unchanged either way).
    bool allows(std::string_view bytes) const;
    // Appends the bytes; returns false (and leaves the state unchanged) if they are not allowed.
    bool accept(std::string_view bytes);
    // True when the text so far is a complete sentence of the grammar (end of generation is allowed).
    bool can_end() const;
    // True when nothing more can be appended (only end of generation is possible).
    bool must_end() const;

private:
    using Stack = std::vector<const GElem*>;
    struct State {
        std::vector<Stack> stacks;
        std::string partial; // bytes of an incomplete UTF-8 code point carried to the next token
    };
    bool advance(const State& in, std::string_view bytes, State& out) const;
    void expand(const Stack& s, std::vector<Stack>& out, int depth) const;
    void accept_cp(const std::vector<Stack>& in, uint32_t cp, std::vector<Stack>& out) const;

    std::shared_ptr<const Grammar> g_;
    State st_;
};

} // namespace winfer
