#include "models/inkling2/startup.h"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::models::inkling2 {

Startup::Startup(const artifact::Reader& reader, const EngineOptions& options, Device device)
    : reader_(reader), selection_(load_options(options)) {
    if (options.max_concurrency > 1)
        throw std::invalid_argument("Inkling-2 serves one sequence at a time; max_concurrency must be 1");
    if (options.enable_vision) throw std::invalid_argument("Inkling-2 does not support vision input");
    if (options.speculative.backend != SpeculativeBackend::None)
        throw std::invalid_argument("Inkling-2 does not support speculative decoding");
    source_.emplace(plan_load(reader_, selection_));
    profile = execution::describe_model(*source_);
    placements_.push_back(
        {WeightPlacement::Resident, source_->placement(device).device_capacity_bytes});
}

std::optional<Startup::ExecutionPlan> Startup::plan(DeviceContext&, const EngineOptions&,
                                                    WeightPlacement, std::size_t) const {
    throw std::logic_error("Inkling-2 sequence planning is not implemented");
}

std::unique_ptr<Model> Startup::materialize(DeviceContext& device, WeightPlacement placement,
                                            const StartupObserver& observer) {
    if (placement != WeightPlacement::Resident)
        throw std::invalid_argument("Inkling-2 weights are resident only");
    if (!source_) source_.emplace(plan_load(reader_, selection_));
    auto resolved = resolve_load(std::move(*source_), device.device());
    source_.reset();
    return materialize_model(std::move(resolved), device, &observer);
}

} // namespace ninfer::models::inkling2
