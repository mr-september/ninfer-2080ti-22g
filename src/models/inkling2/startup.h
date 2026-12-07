#pragma once

#include "models/common/startup.h"
#include "models/inkling2/execution/profile.h"
#include "models/inkling2/load.h"
#include "core/device.h"
#include "core/device_link.h"
#include "models/inkling2/program/runtime_types.h"
#include "ninfer/types.h"
#include "runtime/engine/startup_memory.h"

#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::artifact {
class Reader;
} // namespace ninfer::artifact

namespace ninfer::models::inkling2 {

struct ExecutionPreparation {};

// Native loading and execution planning for the single-lane family: one resident weight
// placement, one sequence, no Engine-calibrated graphs (the Executor captures its own decode
// graph, so the Engine's graph options do not apply).
class Startup {
public:
    static constexpr bool supports_graph = false;
    using Types                          = RuntimeTypes;
    using ExecutionPlan = models::ExecutionPlan<SequencePlan, ExecutionPreparation>;

    // Rejects what the family does not serve: causal scoring, concurrency above 1 and any
    // speculative backend but its DSpark drafter. The drafter and, with `enable_vision`, the vision
    // tower must be components of the artifact.
    Startup(const artifact::Reader&, const EngineOptions&, Device);

    [[nodiscard]] Architecture architecture() const noexcept { return Architecture::Inkling2; }

    // The single sequence at `max_context` tokens, or nothing when `available` Device bytes cannot
    // hold its KV and the executor's scratch. KV capacity is fixed by max_context: an explicit
    // `kv_capacity` must lie between max_context and its page-rounded size.
    [[nodiscard]] std::optional<ExecutionPlan> plan(DeviceContext&, const EngineOptions&,
                                                    WeightPlacement, std::size_t available) const;
    [[nodiscard]] std::unique_ptr<Model> materialize(DeviceContext&, WeightPlacement,
                                                     const StartupObserver&);
    [[nodiscard]] Frontend frontend(const Model&, const EngineOptions&) const;

    [[nodiscard]] std::span<const WeightCandidate> placements() const { return placements_; }

    [[nodiscard]] std::string prefill_signature(const Model&, const ExecutionPreparation&,
                                                std::uint32_t chunk) const;

    std::shared_ptr<const execution::ModelProfile> profile;

private:
    // A device besides the main one that holds a component: its description, its context (created
    // here, before anything else touches the device) and its own budget.
    struct Sidecar {
        DeviceDescription description;
        std::shared_ptr<SidecarDevice> context;
        runtime::StartupMemoryBudget budget;
    };
    Sidecar& sidecar_for(int ordinal, const char* role, std::size_t headroom);
    // The plans of the devices that hold the vision tower and the drafter, and the link probe.
    [[nodiscard]] std::vector<detail::SidecarPlan> sidecar_plans(DeviceContext& primary,
                                                               const EngineOptions&,
                                                               std::uint32_t chunk) const;

    std::vector<WeightCandidate> placements_;
    std::map<int, std::unique_ptr<Sidecar>> sidecars_;
    bool drafter_off_device_ = false;
    mutable std::optional<DeviceLinkProbe> link_probe_;
    const artifact::Reader& reader_;
    LoadOptions selection_;
    std::optional<LoadPlan> source_;
};

} // namespace ninfer::models::inkling2
