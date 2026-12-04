#pragma once

#include "models/inkling2/port_config.h"
#include "models/load_options.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::inkling2 {
class LoadPlan;
class Model;

namespace execution {

// Immutable execution geometry. Contains no allocation or execution addresses.
struct ModelProfile {
    Config config;
    models::LoadOptions options;
    std::uint32_t public_tokens; // rows the head scores
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const LoadPlan&);
[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const Model&);

} // namespace execution
} // namespace ninfer::models::inkling2
