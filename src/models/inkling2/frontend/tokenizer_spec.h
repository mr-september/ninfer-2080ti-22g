#pragma once

#include "models/common/qwen/frontend/tokenizer.h"

#include <cstddef>
#include <string_view>

namespace ninfer::models::inkling2::frontend {

// Pre-tokenizer of Inkling-2-Mini's tokenizer.json: the o200k-style Split followed by ByteLevel,
// no normalizer, model.ignore_merges set.
[[nodiscard]] const qwen::frontend::TokenizerSpec& tokenizer_spec() noexcept;

// Hand-written equivalent of the Split regex: the offset one past the pre-token that starts at
// `begin`, with the leftmost-first alternative order and backtracking of the regex engine.
[[nodiscard]] std::size_t pre_token_end(std::string_view text, std::size_t begin);

} // namespace ninfer::models::inkling2::frontend
