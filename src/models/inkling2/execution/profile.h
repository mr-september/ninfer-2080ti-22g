#pragma once

#include "models/inkling2/port_config.h"
#include "models/load_options.h"

#include <cstddef>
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
    // Device bytes of the vision tower's weights, which are not part of the Model's backing but
    // loaded by the Program (0: the tower is not selected).
    std::size_t vision_weight_bytes = 0;
    // Device bytes of the drafter with the embedding table and head it reads, loaded by the Program on
    // the drafter's device (0: the drafter is local, part of the Model's backing, or not selected).
    std::size_t drafter_component_bytes = 0;
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const LoadPlan&);
[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const Model&);

} // namespace execution
} // namespace ninfer::models::inkling2
