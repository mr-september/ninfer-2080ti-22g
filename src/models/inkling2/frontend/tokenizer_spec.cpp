#include "models/inkling2/frontend/tokenizer_spec.h"

#include "text/unicode.h"

#include <algorithm>
#include <cstdint>
#include <iterator>

namespace ninfer::models::inkling2::frontend {
namespace {

namespace uni = ninfer::text::unicode_internal;

// Exactly the Split pattern of tokenizer.json; the loader compares this text.
constexpr std::string_view kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

constexpr std::size_t kNone = static_cast<std::size_t>(-1);

// What the pattern distinguishes about a code point. Upper is Lu or Lt, Lower is Ll, Other is Lm
// or Lo, Symbol is everything outside letters, marks, numbers and whitespace.
enum class Class : std::uint8_t { Upper, Lower, Other, Mark, Number, Space, Symbol };

struct ClassRange {
    std::uint32_t first;
    std::uint32_t last;
    Class value;
};

// Code points whose class in the vendored utf8proc (Unicode 17 tables) differs from the one the
// HF tokenizers library splits with. Every range was measured against
// Tokenizer.pre_tokenizer.pre_tokenize_str of tokenizers 0.23.3: the library predates the
// Unicode 17 assignments, so the new letters and marks there are Symbol, and U+0295 is Ll.
// Sorted by first.
constexpr ClassRange kReferenceClasses[] = {
    {0x295, 0x295, Class::Lower},      {0x88F, 0x88F, Class::Symbol},
    {0xC5C, 0xC5C, Class::Symbol},     {0xCDC, 0xCDC, Class::Symbol},
    {0x1ACF, 0x1ADD, Class::Symbol},   {0x1AE0, 0x1AEB, Class::Symbol},
    {0xA7CE, 0xA7CF, Class::Symbol},   {0xA7D2, 0xA7D2, Class::Symbol},
    {0xA7D4, 0xA7D4, Class::Symbol},   {0xA7F1, 0xA7F1, Class::Symbol},
    {0x10940, 0x10959, Class::Symbol}, {0x10EC5, 0x10EC7, Class::Symbol},
    {0x10EFA, 0x10EFB, Class::Symbol}, {0x11B60, 0x11B67, Class::Symbol},
    {0x11DB0, 0x11DDB, Class::Symbol}, {0x11DE0, 0x11DE9, Class::Symbol},
    {0x16EA0, 0x16EB8, Class::Symbol}, {0x16EBB, 0x16ED3, Class::Symbol},
    {0x16FF2, 0x16FF6, Class::Symbol}, {0x187F8, 0x187FF, Class::Symbol},
    {0x18D09, 0x18D1E, Class::Symbol}, {0x18D80, 0x18DF2, Class::Symbol},
    {0x1E6C0, 0x1E6DE, Class::Symbol}, {0x1E6E0, 0x1E6F5, Class::Symbol},
    {0x1E6FE, 0x1E6FF, Class::Symbol}, {0x2B73A, 0x2B73F, Class::Symbol},
    {0x2CEA2, 0x2CEAD, Class::Symbol}, {0x323B0, 0x33479, Class::Symbol},
};

Class classify(std::int32_t cp) noexcept {
    if (static_cast<std::uint32_t>(cp) >= 0x80U) {
        const auto after = std::upper_bound(
            std::begin(kReferenceClasses), std::end(kReferenceClasses),
            static_cast<std::uint32_t>(cp),
            [](std::uint32_t value, const ClassRange& range) { return value < range.first; });
        if (after != std::begin(kReferenceClasses) &&
            static_cast<std::uint32_t>(cp) <= std::prev(after)->last) {
            return std::prev(after)->value;
        }
    }
    // \s is the Unicode White_Space property; U+0085 is the one member outside the Z categories.
    if (uni::is_whitespace(cp) || cp == 0x85) { return Class::Space; }
    switch (uni::letter_case(cp)) {
    case uni::LetterCase::Upper:
        return Class::Upper;
    case uni::LetterCase::Lower:
        return Class::Lower;
    case uni::LetterCase::Other:
        return Class::Other;
    case uni::LetterCase::None:
        break;
    }
    if (uni::is_mark(cp)) { return Class::Mark; }
    if (uni::is_number(cp)) { return Class::Number; }
    return Class::Symbol;
}

// A code point at a byte offset; length is 0 at the end of the text.
struct Cp {
    std::int32_t value = -1;
    std::size_t length = 0;
    Class cls          = Class::Symbol;

    [[nodiscard]] bool valid() const noexcept { return length != 0; }
};

Cp cp_at(std::string_view text, std::size_t offset) {
    if (offset >= text.size()) { return {}; }
    const uni::CodepointSpan span = uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
    return {span.value, span.length, classify(span.value)};
}

bool is_newline(Cp c) noexcept { return c.value == '\r' || c.value == '\n'; }
bool is_letter(Cp c) noexcept {
    return c.valid() && (c.cls == Class::Upper || c.cls == Class::Lower || c.cls == Class::Other);
}
bool is_number(Cp c) noexcept { return c.valid() && c.cls == Class::Number; }
bool is_space(Cp c) noexcept { return c.valid() && c.cls == Class::Space; }
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
bool is_upper_class(Cp c) noexcept {
    return c.valid() && (c.cls == Class::Upper || c.cls == Class::Other || c.cls == Class::Mark);
}
// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
bool is_lower_class(Cp c) noexcept {
    return c.valid() && (c.cls == Class::Lower || c.cls == Class::Other || c.cls == Class::Mark);
}
// [^\r\n\p{L}\p{N}]
bool is_word_lead(Cp c) noexcept {
    return c.valid() && !is_newline(c) && !is_letter(c) && !is_number(c);
}
// [^\s\p{L}\p{N}]
bool is_symbol(Cp c) noexcept {
    return c.valid() && !is_space(c) && !is_letter(c) && !is_number(c);
}
// [\r\n/]
bool is_line_end_or_slash(Cp c) noexcept { return is_newline(c) || c.value == '/'; }

std::size_t skip_while(std::string_view text, std::size_t offset, bool (*member)(Cp) noexcept) {
    for (Cp c = cp_at(text, offset); member(c); c = cp_at(text, offset)) { offset += c.length; }
    return offset;
}

// The pattern is case-insensitive here: the regex engine folds the ASCII capitals and U+017F (long
// s) onto the contraction letters; no other character folds onto one of them.
std::int32_t fold_contraction_letter(Cp c) noexcept {
    if (c.value >= 'A' && c.value <= 'Z') { return c.value + ('a' - 'A'); }
    return c.value == 0x17F ? 's' : c.value;
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d)? at `offset`: the offset after the contraction, or `offset`.
std::size_t contraction_end(std::string_view text, std::size_t offset) {
    const Cp quote = cp_at(text, offset);
    if (quote.value != '\'') { return offset; }
    const std::size_t first_at = offset + quote.length;
    const Cp first             = cp_at(text, first_at);
    if (!first.valid()) { return offset; }
    const std::int32_t a = fold_contraction_letter(first);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') { return first_at + first.length; }
    if (a == 'r' || a == 'v' || a == 'l') {
        const std::size_t second_at = first_at + first.length;
        const Cp second             = cp_at(text, second_at);
        const std::int32_t b        = second.valid() ? fold_contraction_letter(second) : -1;
        if ((a == 'l' && b == 'l') || ((a == 'r' || a == 'v') && b == 'e')) {
            return second_at + second.length;
        }
    }
    return offset;
}

// [A]*[B]+ from `start` with A the upper class and B the lower class: A* is greedy and gives back
// characters until B+ can start. The longest A run whose next character is in B is chosen, which is
// the end of the run when B follows it and otherwise the last run member that is also in B.
std::size_t upper_star_lower_plus(std::string_view text, std::size_t start) {
    std::size_t offset      = start;
    std::size_t lower_start = kNone;
    Cp c                    = cp_at(text, offset);
    while (is_upper_class(c)) {
        if (is_lower_class(c)) { lower_start = offset; }
        offset += c.length;
        c = cp_at(text, offset);
    }
    if (is_lower_class(c)) { lower_start = offset; }
    if (lower_start == kNone) { return kNone; }
    return skip_while(text, lower_start, is_lower_class);
}

// [A]+[B]*
std::size_t upper_plus_lower_star(std::string_view text, std::size_t start) {
    const std::size_t upper_end = skip_while(text, start, is_upper_class);
    if (upper_end == start) { return kNone; }
    return skip_while(text, upper_end, is_lower_class);
}

// The two word alternatives: optional lead character, the class runs, optional contraction. The
// lead is tried first and dropped when the rest fails.
std::size_t word_end(std::string_view text, std::size_t begin) {
    using Body = std::size_t (*)(std::string_view, std::size_t);
    for (const Body body : {&upper_star_lower_plus, &upper_plus_lower_star}) {
        const Cp lead = cp_at(text, begin);
        if (is_word_lead(lead)) {
            const std::size_t end = body(text, begin + lead.length);
            if (end != kNone) { return contraction_end(text, end); }
        }
        const std::size_t end = body(text, begin);
        if (end != kNone) { return contraction_end(text, end); }
    }
    return kNone;
}

// \p{N}{1,3}
std::size_t number_end(std::string_view text, std::size_t begin) {
    std::size_t offset = begin;
    for (int count = 0; count < 3; ++count) {
        const Cp c = cp_at(text, offset);
        if (!is_number(c)) { break; }
        offset += c.length;
    }
    return offset == begin ? kNone : offset;
}

//  ?[^\s\p{L}\p{N}]+[\r\n/]*
std::size_t symbol_end(std::string_view text, std::size_t begin) {
    std::size_t offset = begin;
    const Cp first     = cp_at(text, offset);
    if (first.value == ' ' && is_symbol(cp_at(text, offset + first.length))) {
        offset += first.length;
    }
    if (!is_symbol(cp_at(text, offset))) { return kNone; }
    offset = skip_while(text, offset, is_symbol);
    return skip_while(text, offset, is_line_end_or_slash);
}

// \s*[\r\n]+ | \s+(?!\S) | \s+ over the whitespace run that starts at `begin`.
std::size_t space_end(std::string_view text, std::size_t begin) {
    std::size_t offset       = begin;
    std::size_t last_begin   = begin;
    std::size_t last_newline = kNone;
    std::size_t count        = 0;
    for (Cp c = cp_at(text, offset); is_space(c); c = cp_at(text, offset)) {
        last_begin = offset;
        offset += c.length;
        ++count;
        if (is_newline(c)) { last_newline = offset; }
    }
    if (count == 0) { return kNone; }
    if (last_newline != kNone) { return last_newline; }
    if (offset == text.size()) { return offset; }
    return count >= 2 ? last_begin : offset;
}

} // namespace

std::size_t pre_token_end(std::string_view text, std::size_t begin) {
    if (const std::size_t end = word_end(text, begin); end != kNone) { return end; }
    if (const std::size_t end = number_end(text, begin); end != kNone) { return end; }
    if (const std::size_t end = symbol_end(text, begin); end != kNone) { return end; }
    if (const std::size_t end = space_end(text, begin); end != kNone) { return end; }
    return begin + cp_at(text, begin).length;
}

const qwen::frontend::TokenizerSpec& tokenizer_spec() noexcept {
    static const qwen::frontend::TokenizerSpec spec{.split_pattern = kSplitPattern,
                                                    .pre_token_end = pre_token_end,
                                                    .nfc           = false,
                                                    .ignore_merges = true};
    return spec;
}

} // namespace ninfer::models::inkling2::frontend
