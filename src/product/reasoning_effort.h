#pragma once

#include "ninfer/types.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

// Inkling-2-Mini's thinking effort: a level in [0, 0.99] that the chat template writes into the
// prompt, given either as one of the template's names or as a number.
inline constexpr double kMaximumReasoningEffortLevel = 0.99;

// The level the model's chat template maps each name to (its `effort_map`).
[[nodiscard]] constexpr double reasoning_effort_level(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return 0.0;
    case ReasoningEffort::Minimal:
        return 0.1;
    case ReasoningEffort::Low:
        return 0.2;
    case ReasoningEffort::Medium:
        return 0.7;
    case ReasoningEffort::High:
        return 0.9;
    case ReasoningEffort::XHigh:
    case ReasoningEffort::Max:
        return 0.99;
    }
    return 0.0;
}

// The effort an Inkling-2-Mini request gets when it names none and the server or CLI was given no
// other: below the template's own default of 0.9, to cut reasoning length.
inline constexpr ReasoningEffort kDefaultInklingReasoningEffort = ReasoningEffort::Medium;

// A `--reasoning-effort` value: exactly one of a name or a number.
struct ReasoningEffortSetting {
    std::optional<ReasoningEffort> name;
    double number = 0.0; // meaningful when `name` is empty

    [[nodiscard]] double level() const noexcept {
        return name ? reasoning_effort_level(*name) : number;
    }

    // Level zero is the template's thinking-off setting, however it was spelled.
    [[nodiscard]] bool disables_thinking() const noexcept { return level() == 0.0; }

    [[nodiscard]] static ReasoningEffortSetting named(ReasoningEffort effort) noexcept {
        return {.name = effort, .number = 0.0};
    }
};

[[nodiscard]] inline std::optional<ReasoningEffort>
parse_reasoning_effort_name(std::string_view text) noexcept {
    if (text == "none") { return ReasoningEffort::None; }
    if (text == "minimal") { return ReasoningEffort::Minimal; }
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    if (text == "max") { return ReasoningEffort::Max; }
    return std::nullopt;
}

// A name, or a decimal number in [0, 0.99] (the template's range). `label` names the option in
// the error.
[[nodiscard]] inline ReasoningEffortSetting
parse_reasoning_effort_setting(std::string_view text, std::string_view label) {
    if (const auto name = parse_reasoning_effort_name(text)) {
        return ReasoningEffortSetting::named(*name);
    }
    const std::string owned(text);
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(owned.c_str(), &end);
    if (owned.empty() || errno == ERANGE || end == owned.c_str() || *end != '\0' ||
        !std::isfinite(value) || value < 0.0 || value > kMaximumReasoningEffortLevel) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + owned +
                                    " (a name, or a number in [0, 0.99])");
    }
    return {.name = std::nullopt, .number = value};
}

} // namespace ninfer::product
