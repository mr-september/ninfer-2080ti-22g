#pragma once

#include "models/common/startup.h"
#include "models/inkling2/execution/profile.h"
#include "models/inkling2/load.h"
#include "ninfer/types.h"

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::artifact {
class Reader;
} // namespace ninfer::artifact

namespace ninfer::models::inkling2 {

// Sequence planning is owned by the Program stage; these stay empty until then.
struct SequencePlan {};
struct ExecutionPreparation {};

// Native loading and execution planning for the single-lane, no-graph, no-offload family.
class Startup {
public:
    static constexpr bool supports_graph = false;
    using ExecutionPlan = models::ExecutionPlan<SequencePlan, ExecutionPreparation>;

    // Rejects options the family does not serve: concurrency above 1, vision, speculative decoding.
    Startup(const artifact::Reader&, const EngineOptions&, Device);

    [[nodiscard]] Architecture architecture() const noexcept { return Architecture::Inkling2; }

    // Not implemented until the Program stage supplies the sequence planner; throws.
    [[nodiscard]] std::optional<ExecutionPlan> plan(DeviceContext&, const EngineOptions&,
                                                    WeightPlacement, std::size_t available) const;
    [[nodiscard]] std::unique_ptr<Model> materialize(DeviceContext&, WeightPlacement,
                                                     const StartupObserver&);

    [[nodiscard]] std::span<const WeightCandidate> placements() const { return placements_; }

    std::shared_ptr<const execution::ModelProfile> profile;

private:
    std::vector<WeightCandidate> placements_;
    const artifact::Reader& reader_;
    LoadOptions selection_;
    std::optional<LoadPlan> source_;
};

} // namespace ninfer::models::inkling2
