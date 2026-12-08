#pragma once

// Inkling-2-Mini Program: one sequence on one lane, fixed linear KV, no context cache.
//
// The contract EngineCore requires of a model family whose RuntimeTypes::kContextCache is false:
// plan a request, bind it to the lane synchronously, advance its prefill in chunks, decode a round
// (one token, or with the DSpark drafter the accepted drafts and one more), commit or abort, finish. There is no checkpoint, reclaim, pause, capture or
// replay, and a unit never fails to reserve (the Session holds every context position).
//
// Prefix reuse (EngineOptions::context_cache.enabled) lives behind that contract: the planes of the lane
// keep the K/V of the last prompt, two SessionCheckpoints (host memory) keep what exists only at the end of it
// and at its message marker, and bind() continues a prompt that starts with those tokens (and the same images)
// from one of them; the Engine reads the count through bound_prefix_tokens() and prefills only the rest. A
// prompt that takes the lane moves the old prefix to a host arena (spill) and brings it back when continued.

#include "core/device_link.h"
#include "models/inkling2/frontend/frontend.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ninfer {
struct DeviceContext;
}

namespace ninfer::models::inkling2 {

namespace execution {
class Parameters;
struct ModelProfile;
} // namespace execution

using ContextResources    = runtime::ContextResources<1>;
using ResourceReservation = runtime::ResourceReservation<ContextResources>;

namespace detail {
struct ProgramImpl;
struct RequestBasePlanImpl;
struct SequencePlanImpl;
struct SidecarPlan;
} // namespace detail

class Program;

// KV rows are allocated per page group of this many tokens; the Session holds the page-rounded
// capacity. The curve is fixed (minimum equals maximum): one sequence needs max_context tokens.
inline constexpr std::uint32_t kKvPageTokens = 128;

class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();
    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    // Longest context of one request; equals the Engine's max_context.
    [[nodiscard]] std::uint32_t capacity() const noexcept;
    // Token positions the Session allocates: capacity rounded up to whole KV pages.
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept { return 1; }
    [[nodiscard]] std::uint32_t prefill_chunk() const noexcept;
    // Explicit Device bytes of the Session plus the executor's scratch estimate.
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    // Pinned host memory of the drafter link (zero unless the drafter is on another device).
    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept;

private:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend class SequencePlanner;
    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();
    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    [[nodiscard]] SequencePlan finalize(std::uint32_t page_groups) &&;

    // The devices besides the main one that hold the vision tower or the drafter (the options placed
    // them there), with their plans; `link` is the probe that chose how the drafter's taps reach
    // its device. The plan then keeps those components off the main device and the Program runs
    // them on the plans' contexts. Throws std::logic_error when the plans do not match the
    // components the options placed off the main device.
    void place_sidecars(std::vector<detail::SidecarPlan>, std::optional<DeviceLinkProbe> link = {});

private:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend SequencePlanner make_sequence_planner(std::shared_ptr<const execution::ModelProfile>,
                                                 const EngineOptions&, std::uint32_t chunk);
};

class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();
    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

private:
    explicit RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept;
    std::shared_ptr<detail::RequestBasePlanImpl> impl_;

    friend struct detail::ProgramImpl;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_   = nullptr;
    std::uint64_t epoch_ = 0;

    friend struct detail::ProgramImpl;
};

enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    // Decode: remaining output budget. Control: forced span. Other kinds: zero.
    std::uint32_t tokens = 0;
};

// Most tokens one round yields: an anchor-and-drafts verification of 8 rows (execution::kVerifyRows)
// yields up to 8 (the accepted drafts and the token after them); a plain decode round yields 1.
inline constexpr std::uint32_t kMaxRoundTokens = 8;

// The tokens one round produced, awaiting the Engine's commit decision.
class PendingBatch {
public:
    PendingBatch() noexcept = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), epoch_(other.epoch_),
          tokens_(other.tokens_), count_(other.count_), timing_(other.timing_) {}

    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return owner_ != nullptr ? 1 : 0; }

    [[nodiscard]] std::span<const TokenId> tokens() const noexcept {
        return owner_ != nullptr ? std::span<const TokenId>(tokens_) : std::span<const TokenId>{};
    }

    // The round's token count: the licensed prefix of the row's `row_stride()` slots.
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept {
        return owner_ != nullptr ? std::span<const std::int32_t>(&count_, 1)
                                 : std::span<const std::int32_t>{};
    }

    [[nodiscard]] std::uint32_t row_stride() const noexcept { return kMaxRoundTokens; }

    [[nodiscard]] bool constraint_failed(std::size_t) const noexcept { return false; }

    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    const void* owner_   = nullptr;
    std::uint64_t epoch_ = 0;
    std::array<TokenId, kMaxRoundTokens> tokens_{};
    std::int32_t count_ = 0;
    runtime::ExecutionTiming timing_;

    friend struct detail::ProgramImpl;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    bool capture_ready = false; // never set: no context cache
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::array<bool, kMaximumConcurrency> capture_ready{}; // never set: no context cache
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct PhysicalUsageSnapshot {
    ContextResources occupied;
    ContextResources capacity;
    std::size_t host_reserved_bytes      = 0;
    std::size_t host_peak_occupied_bytes = 0;
    std::uint32_t host_state_slots       = 0;
    std::size_t host_kv_bytes            = 0;
};

class Program {
public:
    using ContextResources = inkling2::ContextResources;

    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;

    // One pool-free Program: the KV lives in the Session, outside the paged-pool contract.
    [[nodiscard]] std::span<const runtime::KvPoolDescriptor> kv_pools() const noexcept { return {}; }

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    // Takes the lane for the request, or returns nothing while another sequence holds it.
    [[nodiscard]] std::optional<SequenceHandle> bind(const RequestBasePlan& base,
                                                     runtime::LaneId lane);
    // The prompt tokens at the front of the bound request that the lane already holds (its prefix checkpoint
    // restored at bind); the Engine skips them.
    [[nodiscard]] std::uint32_t bound_prefix_tokens(SequenceHandle sequence) const noexcept;
    [[nodiscard]] ResourceReservation reserve_units(std::span<const ExecutionUnit> units);
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    // Thinking control: the newest token and all but the last of the forced tokens go through the
    // model in one call, and the last forced token becomes the newest. Nothing is sampled.
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult
    commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
           runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
           runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;

    // Vision tower residency. The tower's weights load from the artifact when a request with an image
    // first needs them (a failed load is runtime::RequestScopedFailure out of advance_prefill, the
    // lane still abortable) and stay until the Engine, finding no request with an image queued or
    // running, releases them after its idle timeout. `vision_idle_since` is the time the weights
    // were last used, empty while they are not loaded or are held for good (idle timeout zero).
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point>
    vision_idle_since() const noexcept;
    // Releases the weights and the tower; false when there was nothing to release.
    bool release_vision();

private:
    explicit Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl> impl_;

    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&);
};

[[nodiscard]] SequencePlanner make_sequence_planner(std::shared_ptr<const execution::ModelProfile>,
                                                    const EngineOptions&, std::uint32_t chunk);
[[nodiscard]] std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                      DeviceContext&, const StartupObserver&);

} // namespace ninfer::models::inkling2
