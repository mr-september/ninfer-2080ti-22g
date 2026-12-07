#pragma once

// Layout contract for the classes the bridge mirrors from src/core. The bridge's translation units
// see the mirrored headers in this directory, the engine's Ops and the executor see src/core's; a
// class that diverges is an ODR violation the linker does not report. This header holds the
// agreed numbers and is included once from each side (support/device_bridge.cpp for the mirrors,
// execution/mirror_layout_check.cpp for the engine), so either side drifting fails to compile.
// The values hold for LP64 and LLP64 targets alike (no long or wchar_t members).

#include <cstddef>

#define NINFER_BRIDGE_MIRROR_LAYOUT_ASSERTS()                                                       \
    static_assert(sizeof(::ninfer::Device) == 8 && alignof(::ninfer::Device) == 4);                 \
    static_assert(sizeof(::ninfer::Tensor) == 72 && alignof(::ninfer::Tensor) == 8);                \
    static_assert(offsetof(::ninfer::Tensor, data) == 0);                                           \
    static_assert(offsetof(::ninfer::Tensor, dtype) == 8);                                          \
    static_assert(offsetof(::ninfer::Tensor, device) == 12);                                        \
    static_assert(offsetof(::ninfer::Tensor, ne) == 20);                                            \
    static_assert(offsetof(::ninfer::Tensor, nb) == 40);                                            \
    static_assert(sizeof(::ninfer::HostBuffer) == 24 && alignof(::ninfer::HostBuffer) == 8);        \
    static_assert(sizeof(::ninfer::CudaHostRegistration) == 48 &&                                   \
                  alignof(::ninfer::CudaHostRegistration) == 8);                                    \
    static_assert(sizeof(::ninfer::CudaExecutionView) == 24 &&                                      \
                  alignof(::ninfer::CudaExecutionView) == 8)
