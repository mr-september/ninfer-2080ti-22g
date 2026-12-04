#pragma once

#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program/program.h"

namespace ninfer::models::inkling2 {

// The model contract EngineCore instantiates for this family: no context cache (the Program
// binds a request synchronously and the Engine never pauses, reclaims or captures) and no causal
// scoring (the perplexity apps drive the Executor directly).
struct RuntimeTypes {
    static constexpr bool kContextCache  = false;
    static constexpr bool kCausalScoring = false;

    using Model             = inkling2::Model;
    using Parameters        = execution::Parameters;
    using Profile           = execution::ModelProfile;
    using Frontend          = inkling2::Frontend;
    using PreparedPrompt    = inkling2::PreparedPrompt;
    using OutputSession     = inkling2::OutputSession;
    using PublishedOutput   = inkling2::PublishedOutput;
    using SequencePlanner   = inkling2::SequencePlanner;
    using SequencePlan      = inkling2::SequencePlan;
    using RequestBasePlan   = inkling2::RequestBasePlan;
    using SequenceHandle    = inkling2::SequenceHandle;
    using ExecutionUnit     = inkling2::ExecutionUnit;
    using ExecutionUnitKind = inkling2::ExecutionUnitKind;
    using PendingBatch      = inkling2::PendingBatch;
    using PrefillProgress   = inkling2::PrefillProgress;
    using CommitResult      = inkling2::CommitResult;
    using DiscardResult     = inkling2::DiscardResult;
    using FinishResult      = inkling2::FinishResult;
    using AbortResult       = inkling2::AbortResult;
    using Program           = inkling2::Program;
};

} // namespace ninfer::models::inkling2
