#include "models/inkling2/startup.h"

#include "core/device.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/program/internal.h"
#include "runtime/engine/kv_capacity.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {

Startup::Startup(const artifact::Reader& reader, const EngineOptions& options, Device device)
    : reader_(reader), selection_(load_options(options)) {
    if (options.purpose != EnginePurpose::Generation)
        throw std::invalid_argument("Inkling-2 supports Generation engines only");
    if (options.max_concurrency > 1)
        throw std::invalid_argument("Inkling-2 serves one sequence at a time; max_concurrency must be 1");
    const SpeculativeOptions& speculative = options.speculative;
    if (speculative.backend != SpeculativeBackend::None &&
        speculative.backend != SpeculativeBackend::DSpark)
        throw std::invalid_argument("Inkling-2 drafts with its DSpark drafter only (--spec dspark)");
    if (speculative.backend == SpeculativeBackend::None && speculative.draft_tokens != 0)
        throw std::invalid_argument("draft_tokens requires the DSpark drafter");
    source_.emplace(plan_load(reader_, selection_));
    profile = execution::describe_model(*source_);
    if (speculative.backend == SpeculativeBackend::DSpark) {
        const std::uint32_t chunk = options.prefill_chunk ? options.prefill_chunk : execution::kPrefillChunk;
        const std::uint32_t most  = profile->config.dspark->block_size - 1;
        if (speculative.draft_tokens == 0 || speculative.draft_tokens > most)
            throw std::invalid_argument("DSpark draft_tokens must be in [1," + std::to_string(most) +
                                        "]");
        if (speculative.proposal_head != ProposalHead::Full)
            throw std::invalid_argument("DSpark has no optimized proposal head");
        if (chunk < speculative.draft_tokens + 1)
            throw std::invalid_argument("prefill_chunk must hold the anchor and the drafts");
    }
    placements_.push_back(
        {WeightPlacement::Resident, source_->placement(device).device_capacity_bytes});
}

std::optional<Startup::ExecutionPlan> Startup::plan(DeviceContext&, const EngineOptions& options,
                                                    WeightPlacement placement,
                                                    std::size_t available) const {
    if (placement != WeightPlacement::Resident) return {};
    const std::uint32_t chunk = options.prefill_chunk ? options.prefill_chunk : execution::kPrefillChunk;
    auto planner              = make_sequence_planner(profile, options, chunk);
    const auto curve          = planner.capacity_curve();
    auto policy                     = options.kv_capacity;
    policy.automatic_headroom_bytes = 0;
    if (policy.mode == KvCapacityMode::Explicit) {
        if (policy.explicit_tokens < options.max_context)
            throw std::invalid_argument("kv_capacity must be at least max_context");
        if (detail::kv_page_groups(policy.explicit_tokens) > curve.maximum_primary_page_groups)
            throw std::invalid_argument(
                "kv_capacity exceeds max_context: Inkling-2 holds one sequence of max_context tokens");
    }
    if (curve.minimum_device_reservation_bytes > available) return std::nullopt;
    const auto resolution = runtime::resolve_kv_capacity(policy, curve, available);
    return ExecutionPlan{std::move(planner).finalize(resolution.primary_page_groups), resolution,
                         placement, chunk, {}};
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

Frontend Startup::frontend(const Model& model, const EngineOptions& options) const {
    return make_frontend(model.resources(),
                         {.chat_template_path        = options.chat_template_path,
                          .chat_template_source      = options.chat_template_source,
                          .chat_template_source_name = options.chat_template_source_name,
                          .max_context               = options.max_context,
                          .image_token = model.config().vision ? model.config().vision->image_token
                                                               : std::string(),
                          .image_cells = model.config().vision
                                             ? detail::image_cell_budget(options, *model.config().vision)
                                             : 0},
                         sampling_defaults(model.resources().generation_config_json));
}

std::string Startup::prefill_signature(const Model&, const ExecutionPreparation&,
                                       std::uint32_t chunk) const {
    return "inkling2-prefill-rows-" + std::to_string(chunk);
}

} // namespace ninfer::models::inkling2
