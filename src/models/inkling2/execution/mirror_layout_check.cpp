// Compile-time check of the engine's side of the bridge's mirrored layouts; see
// bridge/include/core/mirror_layout.h. No code is generated.

#include "core/buffer.h"
#include "core/device.h"
#include "core/mirror_layout.h"
#include "core/tensor.h"

NINFER_BRIDGE_MIRROR_LAYOUT_ASSERTS();
