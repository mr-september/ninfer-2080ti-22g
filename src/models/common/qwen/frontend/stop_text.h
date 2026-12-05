#pragma once

// Text handling of generated output shared by the Qwen and Inkling-2 frontends: the decoded-byte
// stream (UTF-8 with replacement), the hold-back of text that may begin a stop string, the order
// in which simultaneous stop matches are resolved, and the stop policy a request is merged into.

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::models::qwen::frontend {

class Tokenizer;

inline constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

[[nodiscard]] constexpr std::size_t channel_index(OutputChannel channel) noexcept {
    return channel == OutputChannel::Reasoning ? 0 : 1;
}

// Valid UTF-8 prefix of `pending`, malformed maximal subparts replaced; an incomplete trailing
// sequence stays pending.
[[nodiscard]] std::string consume_generated_utf8(std::string& pending);

// Length of the longest proper prefix of `marker` (the whole marker with `allow_complete`) that
// ends `text`.
[[nodiscard]] std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                                bool allow_complete = false);

// Bytes at the end of `text` that may begin a stop string of `channel`.
[[nodiscard]] std::size_t stop_hold_size(std::string_view text, OutputChannel channel,
                                         const StopPolicy& policy);

// The earliest stop match so far in a call: fewest committed tokens, then the smallest byte cut,
// then the earliest declaration. `Output` is the events published up to the match.
template <typename Output>
struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    Output output;
};

template <typename Output>
[[nodiscard]] bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                                       std::uint32_t declaration_order,
                                       const StopMatch<Output>& current) noexcept {
    if (!current.found) { return true; }
    if (committed_tokens != current.committed_tokens) {
        return committed_tokens < current.committed_tokens;
    }
    if (byte_cut != current.byte_cut) { return byte_cut < current.byte_cut; }
    return declaration_order < current.declaration_order;
}

// The caller's stop policy with the tokenizer's default stop tokens (when asked for), duplicates
// removed and every token and string validated.
[[nodiscard]] StopPolicy merge_stop_policy(const Tokenizer& tokenizer, const StopPolicy& caller);

} // namespace ninfer::models::qwen::frontend
