#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// Integer-activation (A8Int) contract for the groupwise-integer weight formats.
//
// A BF16 activation row of K values (K a multiple of 64) is cut into groups of 64 along K. Per
// (token, group): scale = amax / 127, code = clamp(rint(value * (127 / amax)), -127, 127), and the
// integer sum of the group's codes. The tensor-core GEMM accumulates each weight group's integer dot
// product exactly in int32 and applies scale_weight * scale_activation in FP32, group by group in
// increasing K, so the only error beyond the weight format is the activation rounding. A zero group
// has scale 0.
//
// Layout (private to the integer routes): codes [T][K] int8 with the 8 lanes of every aligned word
// ordered 0 2 4 6 1 3 5 7, so the Q4 unpack of a weight word needs no interleave; scales [T][K/64]
// float; sums [T][K/64] int32.

namespace ninfer::ops::detail {

struct I8Activations {
    std::int8_t* codes;
    float* scales;
    std::int32_t* sums;
};

[[nodiscard]] constexpr std::size_t i8_activation_bytes(std::int32_t tokens, std::int32_t k) {
    const std::size_t align = 256;
    const auto up           = [&](std::size_t v) { return (v + align - 1) / align * align; };
    const std::size_t groups = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k / 64);
    return up(static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k)) + up(groups * 4) +
           up(groups * 4);
}

template <class Arena>
I8Activations alloc_i8_activations(Arena& arena, std::int32_t tokens, std::int32_t k) {
    const std::size_t groups = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k / 64);
    auto codes               = arena.alloc_bytes(static_cast<std::size_t>(tokens) * k, 256);
    auto scales              = arena.alloc_bytes(groups * 4, 256);
    auto sums                = arena.alloc_bytes(groups * 4, 256);
    return {static_cast<std::int8_t*>(codes.data), static_cast<float*>(scales.data),
            static_cast<std::int32_t*>(sums.data)};
}

// x: BF16 [T][K], 16-byte aligned, K % 64 == 0.
void launch_quantize_activations_g64(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                     I8Activations out, cudaStream_t stream);

} // namespace ninfer::ops::detail
