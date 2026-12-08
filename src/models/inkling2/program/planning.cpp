#include "models/inkling2/execution/executor.h"
#include "models/inkling2/program/internal.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::inkling2 {
namespace {

[[nodiscard]] constexpr std::size_t round_up(std::size_t value, std::size_t to) noexcept {
    return (value + to - 1) / to * to;
}

} // namespace

namespace detail {

VisionPlanBytes vision_plan_bytes(const execution::ModelProfile& profile, const EngineOptions& options,
                                  std::uint32_t chunk) {
    const auto& vision = profile.config.vision;
    if (!vision) { throw std::invalid_argument("vision is enabled but the model has no tower"); }
    VisionPlanBytes out;
    out.max_patches =
        image_cell_budget(options, *vision) * vision->merge_size * vision->merge_size;
    out.pinned = options.vision_idle_timeout_ms.value_or(kDefaultVisionIdleTimeoutMs) == 0;
    out.weights = profile.vision_weight_bytes;
    out.scratch = execution::vision_scratch_bytes(*vision, out.max_patches);
    out.stage   = execution::vision_stage_bytes(*vision, chunk);
    return out;
}

SamplingLayout sampling_layout(std::uint32_t token_domain) {
    constexpr std::size_t kAlign = 256;
    SamplingLayout out;
    out.config_offset    = 0;
    out.position_offset  = round_up(sizeof(ops::SamplingConfig), kAlign);
    out.token_offset     = out.position_offset + kAlign;
    out.workspace_offset = out.token_offset + kAlign;
    out.workspace_bytes  = ops::sampling_workspace_capacity_bytes(
        static_cast<std::int32_t>(token_domain), 1, 1);
    out.counts_offset = out.workspace_offset + round_up(out.workspace_bytes, kAlign);
    out.mask_offset   = out.counts_offset + round_up(std::size_t(token_domain) * 4, kAlign);
    out.forced_offset = out.mask_offset + round_up(std::size_t(mask_words(token_domain)) * 4, kAlign);
    out.total_bytes   = out.forced_offset + round_up(kMaxForcedTokens * 4, kAlign);
    return out;
}

} // namespace detail

SequencePlan::SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlan::SequencePlan(SequencePlan&&) noexcept            = default;
SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;
SequencePlan::~SequencePlan()                                  = default;

std::uint32_t SequencePlan::capacity() const noexcept { return impl_ ? impl_->capacity : 0; }

std::uint32_t SequencePlan::kv_capacity() const noexcept { return impl_ ? impl_->kv_capacity : 0; }

std::uint32_t SequencePlan::prefill_chunk() const noexcept { return impl_ ? impl_->chunk : 0; }

std::size_t SequencePlan::device_reservation_bytes() const noexcept {
    return impl_ ? impl_->device_reservation_bytes : 0;
}

std::size_t SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_ ? impl_->scratch_bytes : 0;
}

std::size_t SequencePlan::host_capacity_bytes() const noexcept {
    return impl_ ? impl_->link_host_bytes + impl_->checkpoint_host_bytes + impl_->spill_bytes : 0;
}

SequencePlanner::SequencePlanner(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept            = default;
SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;
SequencePlanner::~SequencePlanner()                                     = default;

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ ? impl_->curve : empty;
}

void SequencePlanner::place_sidecars(std::vector<detail::SidecarPlan> plans,
                                     std::optional<DeviceLinkProbe> link) {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    bool vision = false, drafter = false;
    for (const detail::SidecarPlan& plan : plans) {
        vision  = vision || plan.vision;
        drafter = drafter || plan.drafter;
    }
    if (vision != impl_->vision_off_device || drafter != impl_->drafter_off_device) {
        throw std::logic_error("the sidecar plans do not match the components placed off the main device");
    }
    if (drafter) {
        if (!link) { throw std::logic_error("a drafter on another device needs its link probe"); }
        impl_->link_host_bytes = DeviceLink::host_bytes_for(
            link->backend, impl_->drafter_slot_bytes, execution::kTapSlots);
    }
    impl_->link     = std::move(link);
    impl_->sidecars = std::move(plans);
}

SequencePlan SequencePlanner::finalize(std::uint32_t page_groups) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    if (page_groups != impl_->curve.minimum_primary_page_groups) {
        throw std::invalid_argument("Inkling-2 KV capacity is fixed by max_context");
    }
    return SequencePlan(std::move(impl_));
}

SequencePlanner make_sequence_planner(std::shared_ptr<const execution::ModelProfile> profile,
                                      const EngineOptions& options, std::uint32_t chunk) {
    if (profile == nullptr) { throw std::invalid_argument("sequence plan has no model profile"); }
    if (options.max_context == 0 ||
        options.max_context > profile->config.max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (chunk == 0 || chunk > execution::kPrefillChunk) {
        throw std::invalid_argument("Inkling-2 prefill chunk must be in [1," +
                                    std::to_string(execution::kPrefillChunk) + "]");
    }
    auto impl         = std::make_unique<detail::SequencePlanImpl>();
    impl->profile     = std::move(profile);
    impl->capacity    = options.max_context;
    const auto pages  = detail::kv_page_groups(impl->capacity);
    impl->kv_capacity = pages * kKvPageTokens;
    impl->chunk       = chunk;
    impl->kv_encoding = detail::kv_encoding(options);
    impl->draft_tokens = options.speculative.backend == SpeculativeBackend::DSpark
                             ? options.speculative.draft_tokens
                             : 0;
    if (!options.residual_edit.empty()) {
        impl->residual_edit = std::make_shared<const ResidualEdit>(
            read_residual_edit(options.residual_edit, impl->profile->config));
    }
    impl->drafter_off_device = detail::drafter_off_device(options);
    if (impl->drafter_off_device && !impl->profile->config.dspark) {
        throw std::invalid_argument("the artifact carries no DSpark drafter to place on another device");
    }
    impl->session_bytes = execution::session_device_bytes(impl->profile->config, impl->kv_capacity,
                                                          impl->kv_encoding, chunk, !impl->drafter_off_device);
    impl->prefix_reuse     = detail::prefix_reuse(options);
    impl->spill_bytes      = impl->prefix_reuse ? detail::spill_capacity(options) : 0;
    impl->checkpoint_host_bytes = impl->prefix_reuse
        ? execution::kCheckpointSlots * execution::checkpoint_host_bytes(impl->profile->config, chunk)
        : 0;
    impl->scratch_bytes = detail::executor_scratch_estimate_bytes(chunk) +
                          detail::sampling_layout(impl->profile->public_tokens).total_bytes;
    if (impl->drafter_off_device) {
        // The estimate was measured with the drafter on the same device; its injection and draft
        // workspace now sits on the drafter's device, and the taps are exported into slots here.
        const std::size_t drafter_scratch =
            execution::local_drafter_workspace_bytes(impl->profile->config, chunk);
        impl->scratch_bytes -= std::min(impl->scratch_bytes, drafter_scratch);
        const auto remote = execution::remote_drafter_plan(impl->profile->config, impl->kv_capacity, chunk);
        impl->export_bytes        = remote.export_bytes;
        impl->drafter_slot_bytes  = remote.slot_bytes;
        impl->scratch_bytes      += remote.export_bytes;
    }
    if (options.enable_vision) {
        const detail::VisionPlanBytes bytes = detail::vision_plan_bytes(*impl->profile, options, chunk);
        impl->vision_max_patches   = bytes.max_patches;
        impl->vision_pinned        = bytes.pinned;
        impl->vision_weight_bytes  = bytes.weights;
        impl->vision_scratch_bytes = bytes.scratch;
        impl->vision_stage_bytes   = bytes.stage;
        impl->vision_off_device    = detail::vision_off_device(options);
        // What the plan holds while no image is being encoded: the staging of image rows into a
        // chunk, and with a zero idle timeout the whole tower unless it sits on another device.
        // Otherwise the weights and the scratch are loaded on the first request with an image and
        // are not reserved.
        impl->scratch_bytes += impl->vision_stage_bytes;
        if (impl->vision_pinned && !impl->vision_off_device) {
            impl->scratch_bytes += impl->vision_weight_bytes + impl->vision_scratch_bytes;
        }
    }
    impl->device_reservation_bytes = impl->session_bytes + impl->scratch_bytes;
    impl->curve = runtime::SequenceCapacityCurve{
        .primary_page_tokens                   = kKvPageTokens,
        .minimum_primary_page_groups           = pages,
        .maximum_primary_page_groups           = pages,
        .minimum_device_reservation_bytes      = impl->device_reservation_bytes,
        .bytes_per_additional_primary_page_group = 0,
    };
    return SequencePlanner(std::move(impl));
}

} // namespace ninfer::models::inkling2
