#pragma once

#include <string_view>

namespace ninfer::models::qwen::frontend {

// What the Engine writes into a model's open thinking message when its thinking budget is spent,
// before the family's own close of the message. Qwen continues it with `</think>` and a blank
// line, Inkling-2-Mini with `<|end_message|>`.
inline constexpr std::string_view kEarlyCloseGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n";

} // namespace ninfer::models::qwen::frontend
