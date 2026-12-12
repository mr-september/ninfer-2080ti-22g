#pragma once

// Folded gate/up SwiGLU with integer-quantized activations: a CTA tile of 128 weight rows is 64 gate rows
// and their 64 up rows, arranged so that each warp holds 16 gate rows and the matching 16 up rows and the
// SiLU product pairs in registers.

#include "ops/linear/kernels/i8/i8_mma.cuh"

#include "ops/common/numeric/math.cuh"

namespace ninfer::ops::detail {

struct Q4I8SwiGluRows {
    std::int32_t intermediate;
    __device__ __forceinline__ int weight_row(int by, int r) const {
        const int base = by * 64 + 16 * (r >> 5);
        const int c    = r & 31;
        return c < 16 ? base + c : intermediate + base + (c - 16);
    }
};

__global__ void __launch_bounds__(I8Config::THREADS, 1)
    q4_i8_swiglu_kernel(I8Args a, __nv_bfloat16* __restrict__ out, std::int32_t intermediate) {
    using C = I8Config;
    const int m0 = static_cast<int>(blockIdx.x) * C::BM, by = static_cast<int>(blockIdx.y);
    float acc[C::MI][C::NI][2];
    i8_mainloop(a, Q4I8Format{}, Q4I8SwiGluRows{intermediate}, m0, by, acc);

    const int lane = threadIdx.x & 31, gid = lane >> 2, tid4 = lane & 3, warp = threadIdx.x >> 5;
    const int wm0 = (warp / C::WARPS_N) * (C::BM / C::WARPS_M), wn = warp % C::WARPS_N;
#pragma unroll
    for (int i = 0; i < C::MI; ++i) {
        const int token = m0 + wm0 + i * 8 + gid;
        if (token >= a.tokens) { continue; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = by * 64 + 16 * wn + 8 * j + 2 * tid4;
            const __nv_bfloat162 v = __floats2bfloat162_rn(common::silu(acc[i][j][0]) * acc[i][j + 2][0],
                                                           common::silu(acc[i][j][1]) * acc[i][j + 2][1]);
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(token) * intermediate + row) = v;
        }
    }
}

} // namespace ninfer::ops::detail
