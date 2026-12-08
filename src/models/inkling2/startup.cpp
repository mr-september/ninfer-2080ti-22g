#include "models/inkling2/startup.h"

#include "core/device.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/program/internal.h"
#include "runtime/engine/kv_capacity.h"

#include "ninfer/memory_errors.h"

#include <algorithm>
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
    drafter_off_device_ = detail::drafter_off_device(options);
    source_.emplace(plan_load(reader_, selection_, drafter_off_device_));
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
    const std::size_t headroom =
        std::max(kDefaultKvCapacityHeadroomBytes, options.kv_capacity.automatic_headroom_bytes);
    if (detail::vision_off_device(options)) {
        sidecar_for(*options.vision_device, "--vision-device", headroom);
    }
    if (drafter_off_device_) { sidecar_for(*options.dspark_device, "--dspark-device", headroom); }
    placements_.push_back(
        {WeightPlacement::Resident, source_->placement(device).device_capacity_bytes});
}

Startup::Sidecar& Startup::sidecar_for(int ordinal, const char* role, std::size_t headroom) {
    auto& slot = sidecars_[ordinal];
    if (slot) { return *slot; }
    const DeviceDescription description = describe_device(ordinal, role);
    // The context first: its scheduling flags can be set only before anything touches the device.
    auto context = std::make_shared<SidecarDevice>(ordinal);
    slot.reset(new Sidecar{description, std::move(context),
                           runtime::sidecar_budget(Device::cuda(ordinal), headroom)});
    return *slot;
}

std::vector<detail::SidecarPlan> Startup::sidecar_plans(DeviceContext& primary,
                                                        const EngineOptions& options,
                                                        std::uint32_t chunk) const {
    std::map<int, detail::SidecarPlan> plans;
    const auto plan_for = [&](int ordinal) -> detail::SidecarPlan& {
        auto it = plans.find(ordinal);
        if (it != plans.end()) { return it->second; }
        const Sidecar& side = *sidecars_.at(ordinal);
        detail::SidecarPlan p;
        p.device         = side.description;
        p.context        = side.context;
        p.initial        = device_memory_snapshot(Device::cuda(ordinal));
        p.budget_bytes   = side.budget.limit();
        p.headroom_bytes = side.budget.headroom();
        return plans.emplace(ordinal, std::move(p)).first->second;
    };
    std::map<int, std::string> detail_text;
    if (detail::vision_off_device(options)) {
        detail::SidecarPlan& p = plan_for(*options.vision_device);
        const detail::VisionPlanBytes bytes = detail::vision_plan_bytes(*profile, options, chunk);
        p.vision = true;
        p.on_demand_bytes += bytes.weights + bytes.scratch;
        if (bytes.pinned) { p.reserved_bytes += bytes.weights + bytes.scratch; }
        detail_text[p.device.ordinal] += (detail_text[p.device.ordinal].empty() ? "" : ", ") +
                                         std::string("the pinned vision tower needs ") +
                                         std::to_string(bytes.pinned ? bytes.weights + bytes.scratch : 0);
    }
    if (drafter_off_device_) {
        detail::SidecarPlan& p = plan_for(*options.dspark_device);
        const std::uint32_t kv = detail::kv_page_groups(options.max_context) * kKvPageTokens;
        const auto remote = execution::remote_drafter_plan(profile->config, kv, chunk);
        const std::size_t drafter = profile->drafter_component_bytes + remote.drafter_device_bytes();
        p.drafter = true;
        p.reserved_bytes += drafter;
        detail_text[p.device.ordinal] += (detail_text[p.device.ordinal].empty() ? "" : ", ") +
            std::string("the drafter needs ") + std::to_string(drafter) + " bytes (weights, embedding and head " +
            std::to_string(profile->drafter_component_bytes) + ", folded head " + std::to_string(remote.tables) +
            ", context K/V " + std::to_string(remote.session) + ", workspace " + std::to_string(remote.workspace) +
            ", tap slots " + std::to_string(remote.receive) + ", other " + std::to_string(remote.other) + ")";
    }
    std::vector<detail::SidecarPlan> out;
    for (auto& [ordinal, p] : plans) {
        p.components = std::string(p.drafter ? "dspark" : "") + (p.drafter && p.vision ? ", " : "") +
                       (p.vision ? "vision" : "");
        const std::size_t available = sidecars_.at(ordinal)->budget.available(
            device_memory_snapshot(Device::cuda(ordinal)));
        if (p.reserved_bytes > available) {
            const char* flag = p.drafter && p.vision ? "--dspark-device and --vision-device"
                               : p.drafter           ? "--dspark-device"
                                                     : "--vision-device";
            throw DeviceMemoryError(
                std::string(flag) + " " + std::to_string(ordinal) + " (" + p.device.name + ", " +
                p.device.pci_bus_id + "): " + std::to_string(p.reserved_bytes) +
                " bytes are needed at startup (" + detail_text[ordinal] + "), the device budget of " +
                std::to_string(p.budget_bytes) + " bytes leaves " + std::to_string(available) +
                " after " + std::to_string(p.headroom_bytes) + " bytes of headroom");
        }
        p.planned_slack_bytes = p.budget_bytes - p.headroom_bytes - p.reserved_bytes;
        out.push_back(std::move(p));
    }
    if (drafter_off_device_ && !link_probe_) {
        const Sidecar& side = *sidecars_.at(*options.dspark_device);
        link_probe_ = probe_device_link({primary.device(), primary.stream()},
                                        {side.context->context().device(), side.context->context().stream()},
                                        options.device_link);
    }
    return out;
}

std::optional<Startup::ExecutionPlan> Startup::plan(DeviceContext& primary, const EngineOptions& options,
                                                    WeightPlacement placement,
                                                    std::size_t available) const {
    if (placement != WeightPlacement::Resident) return {};
    const std::uint32_t chunk = options.prefill_chunk ? options.prefill_chunk : execution::kPrefillChunk;
    auto planner              = make_sequence_planner(profile, options, chunk);
    if (!sidecars_.empty()) {
        auto plans = sidecar_plans(primary, options, chunk);
        planner.place_sidecars(std::move(plans), link_probe_);
    }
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
    if (curve.minimum_device_reservation_bytes > available) {
        // Name the shortfall and the nearest configuration that fits (smaller chunk, then smaller context).
        const auto mib = [](std::size_t bytes) { return std::to_string((bytes + (1u << 20) - 1) >> 20) + " MiB"; };
        const auto fits = [&](std::uint32_t try_chunk, std::uint32_t try_context) {
            EngineOptions trial = options;
            trial.max_context   = try_context;
            try {
                auto trial_planner = make_sequence_planner(profile, trial, try_chunk);
                if (!sidecars_.empty())
                    trial_planner.place_sidecars(sidecar_plans(primary, trial, try_chunk), link_probe_);
                return trial_planner.capacity_curve().minimum_device_reservation_bytes <= available;
            } catch (const std::exception&) { return false; }
        };
        std::string hint;
        const std::uint32_t floor_chunk = std::max<std::uint32_t>(
            128, options.speculative.backend == SpeculativeBackend::DSpark ? options.speculative.draft_tokens + 1 : 1);
        for (std::uint32_t c = chunk / 2; c >= floor_chunk && hint.empty(); c /= 2)
            if (fits(c, options.max_context)) hint = "--prefill-chunk " + std::to_string(c);
        for (std::uint32_t t = options.max_context / 2; t >= 4096 && hint.empty(); t /= 2)
            if (fits(chunk, t)) hint = "--max-context " + std::to_string(t);
        throw DeviceMemoryError(
            "the model's weights fit, but --max-context " + std::to_string(options.max_context) +
            " with --prefill-chunk " + std::to_string(chunk) + " needs " +
            mib(curve.minimum_device_reservation_bytes) + " for execution resources and KV and " +
            mib(available) + " is available after the weights (short by " +
            mib(curve.minimum_device_reservation_bytes - available) + ")" +
            (hint.empty() ? "; no smaller chunk or context fits" : "; try " + hint));
    }
    const auto resolution = runtime::resolve_kv_capacity(policy, curve, available);
    return ExecutionPlan{std::move(planner).finalize(resolution.primary_page_groups), resolution,
                         placement, chunk, {}};
}

std::unique_ptr<Model> Startup::materialize(DeviceContext& device, WeightPlacement placement,
                                            const StartupObserver& observer) {
    if (placement != WeightPlacement::Resident)
        throw std::invalid_argument("Inkling-2 weights are resident only");
    if (!source_) source_.emplace(plan_load(reader_, selection_, drafter_off_device_));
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
