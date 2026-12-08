// Compile-only. A model contract with kContextCache = false must instantiate EngineCore without
// any checkpoint, snapshot, capture, replay or asynchronous-binding Program method. MockProgram
// declares exactly the Program surface that contract leaves; nothing here runs or links.
#include "models/inkling2/program/runtime_types.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "runtime/contract/request.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/model_instance.h"

#include <optional>
#include <span>
#include <vector>

namespace {

namespace q  = ninfer::models::qwen3_5;
namespace rt = ninfer::runtime;

class MockProgram {
public:
    using ContextResources = q::ContextResources;

    [[nodiscard]] std::span<const rt::KvPoolDescriptor> kv_pools() const noexcept;
    [[nodiscard]] q::RequestBasePlan plan_request(ninfer::models::qwen::PreparedPrompt&& prompt,
                                                  const rt::ResolvedExecutionOptions& options);
    [[nodiscard]] std::optional<q::SequenceHandle> bind(const q::RequestBasePlan& base,
                                                        rt::LaneId lane);
    [[nodiscard]] std::uint32_t bound_prefix_tokens(q::SequenceHandle sequence) const noexcept;
    [[nodiscard]] q::ResourceReservation reserve_units(std::span<const q::ExecutionUnit> units);
    [[nodiscard]] q::PrefillProgress advance_prefill(q::SequenceHandle sequence,
                                                     rt::ExecutionTiming* failed_timing,
                                                     rt::TokenMaskProvider* masks);
    [[nodiscard]] q::PendingBatch decode(std::span<const q::SequenceHandle> sequences,
                                         std::span<const rt::RoundBudget> budgets,
                                         rt::ExecutionTiming* failed_timing,
                                         rt::TokenMaskProvider* masks);
    [[nodiscard]] rt::ExecutionTiming
    append_forced_tokens(std::span<const q::SequenceHandle> sequences,
                         std::span<const ninfer::TokenId> row_major_tokens,
                         std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         rt::ExecutionTiming* failed_timing);
    [[nodiscard]] q::CommitResult commit(q::PendingBatch&& pending,
                                         std::span<const rt::CommitDecision> decisions,
                                         rt::CommitObservation observation,
                                         rt::ExecutionTiming* failed_timing);
    [[nodiscard]] q::DiscardResult abort_pending(q::PendingBatch&& pending) noexcept;
    [[nodiscard]] q::FinishResult finish(q::SequenceHandle sequence) noexcept;
    [[nodiscard]] q::AbortResult abort(q::SequenceHandle sequence) noexcept;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] q::PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] ninfer::MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
};

struct MockTypes {
    using Base = q::RuntimeTypes;

    static constexpr bool kContextCache = false;

    using Model             = Base::Model;
    using Parameters        = Base::Parameters;
    using Profile           = Base::Profile;
    using Frontend          = Base::Frontend;
    using PreparedPrompt    = Base::PreparedPrompt;
    using OutputSession     = Base::OutputSession;
    using PublishedOutput   = Base::PublishedOutput;
    using RequestBasePlan   = Base::RequestBasePlan;
    using SequenceHandle    = Base::SequenceHandle;
    using ExecutionUnit     = Base::ExecutionUnit;
    using ExecutionUnitKind = Base::ExecutionUnitKind;
    using PendingBatch      = Base::PendingBatch;
    using PrefillProgress   = Base::PrefillProgress;
    using CommitResult      = Base::CommitResult;
    using DiscardResult     = Base::DiscardResult;
    using FinishResult      = Base::FinishResult;
    using AbortResult       = Base::AbortResult;
    using Program           = MockProgram;
};

using MockInstance = rt::ModelInstance<MockTypes>;
using MockCore     = rt::EngineCore<MockInstance>;

static_assert(!MockCore::kContextCache);
static_assert(rt::EngineCore<rt::ModelInstance<q::RuntimeTypes>>::kContextCache);
// Only a Program that answers when its vision tower was last used and releases it takes part in the
// Engine's idle release; the Qwen Programs have neither method.
static_assert(!MockCore::kVisionResidency);
static_assert(!rt::EngineCore<rt::ModelInstance<q::RuntimeTypes>>::kVisionResidency);
static_assert(rt::EngineCore<rt::ModelInstance<ninfer::models::inkling2::RuntimeTypes>>::kVisionResidency);

// Calls the Engine-facing API so that every member reachable from it is instantiated.
[[maybe_unused]] void instantiate(MockInstance& instance, ninfer::DeviceContext& device,
                                  const ninfer::EngineOptions& options,
                                  ninfer::models::qwen::PreparedPrompt prompt) {
    MockCore core(instance, device, options, rt::ContextMachineCostModel{});
    auto submission =
        core.submit(std::move(prompt), ninfer::PromptSummary{}, 0.0, rt::ResolvedRequestOptions{},
                    ninfer::OutputConsumerMode::Aggregate, ninfer::GenerationObservationOptions{});
    (void)submission;
    (void)core.memory_summary();
    (void)core.runtime_stats();
    (void)core.is_available();
    core.reset_memory_peaks();
}

} // namespace
