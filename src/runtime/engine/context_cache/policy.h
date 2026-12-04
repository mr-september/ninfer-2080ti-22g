#pragma once

#include "runtime/engine/context_cache/context_cost.h"

namespace ninfer::runtime {

template <class Model>
class ResourceManager;

// A model contract sets `kContextCache` to say whether its Program owns checkpoints, reclaim,
// pause/snapshot, capture and replay. A family without them neither declares those Program
// methods nor the types below, and EngineCore compiles every use of them out. Its Program binds
// a request to a lane synchronously instead (`bind`), and the Engine never pauses or reclaims.
struct NoContextCache {};

template <class Contract, bool = Contract::kContextCache>
struct ContextCacheTypes {
    using Resources       = ResourceManager<Contract>;
    using Checkpoint      = typename Contract::CheckpointHandle;
    using ResumeState     = typename Contract::ResumeState;
    using ContextProgress = typename Contract::ContextProgress;
};

template <class Contract>
struct ContextCacheTypes<Contract, false> {
    struct Resources {
        struct SourceChoice {};

        struct ReclaimCursor {};

        Resources(bool, ContextMachineCostModel) {}
    };

    using Checkpoint      = NoContextCache;
    using ResumeState     = NoContextCache;
    using ContextProgress = NoContextCache;
};

} // namespace ninfer::runtime
