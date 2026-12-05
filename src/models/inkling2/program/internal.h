#pragma once

#include "models/inkling2/execution/profile.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/program/program.h"
#include "models/inkling2/residual_edit.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::inkling2::detail {

// Device bytes the executor allocates besides the Session, for a model of this family at the
// widest prefill chunk (the Session is sized exactly; see session_device_bytes). The estimate
// bounds the sum of the executor's scratch, its prefill workspace and its ggml/cuBLAS state, as
// measured at startup: Program::memory_summary reports the measured value, and an estimate that
// falls short is caught by the Engine's post-construction budget check.
inline constexpr std::size_t kExecutorScratchEstimateBytes = std::size_t(512) << 20;

struct SequencePlanImpl {
    std::shared_ptr<const execution::ModelProfile> profile;
    runtime::SequenceCapacityCurve curve;
    std::uint32_t capacity    = 0;
    std::uint32_t kv_capacity = 0;
    std::uint32_t chunk       = 0;
    std::uint32_t draft_tokens = 0; // DSpark drafts per round; 0: plain decoding
    std::uint32_t vision_max_patches = 0; // the tower's capacity; 0: no vision
    bool vision_pinned = false; // idle timeout zero: tower and scratch are loaded at startup, kept
    std::size_t vision_weight_bytes  = 0; // the tower's weights, loaded by the Program
    std::size_t vision_scratch_bytes = 0; // for an image of vision_max_patches patches
    std::size_t vision_stage_bytes   = 0; // always held while the engine takes images
    std::shared_ptr<const ResidualEdit> residual_edit; // null: no edit
    std::size_t session_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t device_reservation_bytes = 0;
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    std::vector<std::uint32_t> prompt;
    std::vector<PreparedImage> images; // their cells are runs of `prompt`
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
