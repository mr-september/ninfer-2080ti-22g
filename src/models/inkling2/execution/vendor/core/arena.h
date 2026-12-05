#pragma once

// M5 graft gguf backend: forward to the graft union arena header (engine MemoryArena plus the
// donor's owning DeviceArena/WorkspaceArena in one view), so the executor can pass donor-reader
// scratch through the same include path the donor translation units bind against. The engine
// still owns the shared types; this file adds none.
#include "../../bridge/include/core/arena.h"
