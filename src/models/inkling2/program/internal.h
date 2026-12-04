#pragma once

#include "models/inkling2/execution/profile.h"
#include "models/inkling2/program/program.h"
#include "ninfer/ops/sampling.h"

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
    std::size_t session_bytes = 0;
    std::size_t scratch_bytes = 0;
    std::size_t device_reservation_bytes = 0;
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    std::vector<std::uint32_t> prompt;
    ops::SamplingConfig sampling;
};

// The device sampler's operands: parameters, position, token, the Op's workspace and the
// penalty occurrence counts.
struct SamplingLayout {
    std::size_t config_offset    = 0;
    std::size_t position_offset  = 0;
    std::size_t token_offset     = 0;
    std::size_t workspace_offset = 0;
    std::size_t workspace_bytes  = 0;
    std::size_t counts_offset    = 0;
    std::size_t total_bytes      = 0;
};

[[nodiscard]] SamplingLayout sampling_layout(std::uint32_t token_domain);

[[nodiscard]] constexpr std::uint32_t kv_page_groups(std::uint32_t tokens) noexcept {
    return (tokens + kKvPageTokens - 1) / kKvPageTokens;
}

} // namespace ninfer::models::inkling2::detail
