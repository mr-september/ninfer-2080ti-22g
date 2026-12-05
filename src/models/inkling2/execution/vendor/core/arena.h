#pragma once

// Forwards to the bridge's arena header (engine MemoryArena plus the donor's owning
// DeviceArena/WorkspaceArena in one view), so the executor passes ggml-reader scratch through the
// include path the bridge's translation units bind against. The engine still owns the shared
// types; this file adds none.
#include "../../bridge/include/core/arena.h"
