#pragma once

#include "core/device.h"
#include "core/device_link.h"
#include "core/os.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/execution/profile.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/program/program.h"
#include "models/inkling2/residual_edit.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::inkling2::detail {

// Device bytes the executor allocates besides the Session, for a model of this family and a
// prefill chunk of `chunk` rows (the Session is sized exactly; see session_device_bytes): its
// scratch, its prefill workspace and its ggml/cuBLAS state. The workspace is linear in the rows
// (measured with DSpark loaded, context 4096: 392, 470, 628, 942 and 1,566 MiB at chunks of 128,
// 256, 512, 1024 and 2048 including the sampler's operands), the rest fixed. Program::memory_summary
// reports the measured value, and an estimate that falls short is caught by the Engine's
// post-construction budget check.
inline constexpr std::size_t kExecutorScratchBaseBytes   = std::size_t(320) << 20;
inline constexpr std::size_t kExecutorScratchPerRowBytes = std::size_t(640) << 10;

[[nodiscard]] constexpr std::size_t executor_scratch_estimate_bytes(std::uint32_t chunk) noexcept {
    return kExecutorScratchBaseBytes + std::size_t(chunk) * kExecutorScratchPerRowBytes;
}

// A device besides the main one that holds the vision tower, the DSpark drafter or both, with its own
// budget. Numbers are those of the plan: `reserved_bytes` is held from startup (the drafter, a pinned
// tower), `on_demand_bytes` is what the first request with an image loads (weights and the largest
// image's scratch).
struct SidecarPlan {
    DeviceDescription device;
    std::string components;   // "vision", "dspark" or "dspark, vision"
    bool vision  = false;
    bool drafter = false;
    DeviceMemorySnapshot initial; // the device's memory when its budget was taken
    // The device's context, created at startup before anything else touches the device (its
    // scheduling flags can be set only then) and shared with the Program that runs on it.
    std::shared_ptr<SidecarDevice> context;
    std::size_t budget_bytes        = 0;
    std::size_t headroom_bytes      = 0;
    std::size_t reserved_bytes      = 0;
    std::size_t on_demand_bytes     = 0;
    std::size_t planned_slack_bytes = 0;
};

// What the vision tower takes on the device that holds it: the weights, the scratch of an image of
// `max_patches` patches, and the staging of image rows into a prefill chunk, which always stays on
// the main device.
struct VisionPlanBytes {
    std::uint32_t max_patches = 0;
    bool pinned               = false;
    std::size_t weights       = 0;
    std::size_t scratch       = 0;
    std::size_t stage         = 0;
};

// Requires `options.enable_vision` and a model with the tower.
[[nodiscard]] VisionPlanBytes vision_plan_bytes(const execution::ModelProfile&,
                                                const EngineOptions&, std::uint32_t chunk);

// Whether the options put the DSpark drafter on a device other than the main one.
[[nodiscard]] inline bool drafter_off_device(const EngineOptions& options) noexcept {
    return options.speculative.backend == SpeculativeBackend::DSpark && options.dspark_device &&
           *options.dspark_device != options.device;
}

// Whether the options put the vision tower on a device other than the main one.
[[nodiscard]] inline bool vision_off_device(const EngineOptions& options) noexcept {
    return options.enable_vision && options.vision_device &&
           *options.vision_device != options.device;
}

// The executor encoding of the options' KV storage: MXFP8 or INT8 (Engine construction normalizes
// the options to one of the two).
[[nodiscard]] inline execution::KvEncoding kv_encoding(const EngineOptions& options) {
    switch (options.kv_cache) {
    case KvCacheStorage::Mxfp8: return execution::KvEncoding::Mxfp8;
    case KvCacheStorage::Int8Group64: return execution::KvEncoding::Int8;
    default: break;
    }
    throw std::invalid_argument("Inkling-2 stores KV as mxfp8 or int8");
}

// Host memory for the prefixes a Program spills when another prompt takes the lane: --host-context-mib, or
// 8 GiB halved while the pinned memory would not fit the machine (pinning needs about twice the pinned
// bytes free; the link slots, the embedding and the weight staging take about 2 GiB besides).
inline constexpr std::size_t kDefaultSpillBytes = std::size_t(8) << 30;
[[nodiscard]] inline std::size_t spill_capacity(const EngineOptions& options) {
    if (options.context_cache.host_capacity_bytes) { return *options.context_cache.host_capacity_bytes; }
    std::size_t bytes          = kDefaultSpillBytes;
    const std::uint64_t available = os::available_physical_bytes();
    while (available != 0 && bytes > (std::size_t(512) << 20) && 2 * (bytes + (std::size_t(2) << 30)) > available) {
        bytes /= 2;
    }
    return bytes;
}

// Whether the Program keeps a prefix checkpoint: the options enable history, so that a later prompt can
// continue from the sequence that last ran (the Program's KV is always quantized; see Executor::make_checkpoint).
[[nodiscard]] inline bool prefix_reuse(const EngineOptions& options) noexcept {
    return options.context_cache.enabled;
}

struct SequencePlanImpl {
    std::shared_ptr<const execution::ModelProfile> profile;
    runtime::SequenceCapacityCurve curve;
    std::uint32_t capacity    = 0;
    std::uint32_t kv_capacity = 0;
    std::uint32_t chunk       = 0;
    std::uint32_t draft_tokens = 0; // DSpark drafts per round; 0: plain decoding
    execution::KvEncoding kv_encoding = execution::KvEncoding::Mxfp8; // full-attention visits' K/V
    std::uint32_t vision_max_patches = 0; // the tower's capacity; 0: no vision
    bool vision_pinned = false; // idle timeout zero: tower and scratch are loaded at startup, kept
    std::size_t vision_weight_bytes  = 0; // the tower's weights, loaded by the Program
    std::size_t vision_scratch_bytes = 0; // for an image of vision_max_patches patches
    std::size_t vision_stage_bytes   = 0; // always held while the engine takes images
    // The tower's weights and scratch are on a sidecar (never on the main device), whose plan Startup
    // supplies through SequencePlanner::place_sidecars; otherwise they are the main device's.
    bool vision_off_device = false;
    // The drafter's weights, caches and scratch are on a sidecar, its taps cross `link`: the main
    // device's session and scratch leave out what the drafter held and gain the tap export slots.
    bool drafter_off_device = false;
    std::size_t export_bytes    = 0; // the tap export slots on the main device
    std::size_t drafter_slot_bytes = 0; // one tap slot of the link
    std::size_t link_host_bytes = 0; // pinned host memory of the link (host-staged)
    std::optional<DeviceLinkProbe> link;
    std::vector<SidecarPlan> sidecars;
    std::shared_ptr<const ResidualEdit> residual_edit; // null: no edit
    bool prefix_reuse = false;     // the Program keeps a checkpoint of the last prompt
    std::size_t checkpoint_host_bytes = 0; // pinned host bytes of the checkpoints
    std::size_t spill_bytes = 0;      // pinned host memory for spilled prefixes (0: no spilling)
    std::size_t session_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t device_reservation_bytes = 0;
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    std::vector<std::uint32_t> prompt;
    std::vector<PreparedImage> images; // their cells are runs of `prompt`
    std::vector<std::uint64_t> image_hashes; // of each image's patches, for the prefix identity
    bool allow_reuse = true;           // the request may continue from the Program's checkpoint
    std::uint32_t marker = 0;          // a position inside the prompt where a later prompt may branch (0: none)
    ops::SamplingConfig sampling;
};

// The device sampler's operands: parameters, position, token, the Op's workspace, the penalty
// occurrence counts, the vocabulary mask and the forced span.
struct SamplingLayout {
    std::size_t config_offset    = 0;
    std::size_t position_offset  = 0;
    std::size_t token_offset     = 0;
    std::size_t workspace_offset = 0;
    std::size_t workspace_bytes  = 0;
    std::size_t counts_offset    = 0;
    std::size_t mask_offset      = 0; // packed vocabulary mask of a masked round
    std::size_t forced_offset    = 0; // the ids of a forced span, for the penalty counts
    std::size_t total_bytes      = 0;
};

// Words of a packed mask over the token domain.
[[nodiscard]] constexpr std::uint32_t mask_words(std::uint32_t token_domain) noexcept {
    return (token_domain + 31U) / 32U;
}

// The most tokens one forced span carries.
inline constexpr std::size_t kMaxForcedTokens = 256;

[[nodiscard]] SamplingLayout sampling_layout(std::uint32_t token_domain);

// The most cells (prompt tokens) one image may take: the request's item limit, the release's, and
// the context.
[[nodiscard]] inline std::uint32_t image_cell_budget(const EngineOptions& options,
                                                     const VisionConfig& vision) noexcept {
    return std::min({options.vision_max_item_tokens, vision.max_image_tokens, options.max_context});
}

[[nodiscard]] constexpr std::uint32_t kv_page_groups(std::uint32_t tokens) noexcept {
    return (tokens + kKvPageTokens - 1) / kKvPageTokens;
}

} // namespace ninfer::models::inkling2::detail
