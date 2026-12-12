#include "ops/linear/kernels/i8/i8_activation.h"

#include "core/device.h"

#include <algorithm>

namespace ninfer::ops::detail {
namespace {

// Eight consecutive lanes quantize one (token, group) of 64 values, eight values each.
__global__ void __launch_bounds__(256)
    quantize_g64_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t tokens, std::int32_t k,
                        std::int8_t* __restrict__ codes, float* __restrict__ scales,
                        std::int32_t* __restrict__ sums) {
    const std::int64_t groups = static_cast<std::int64_t>(tokens) * (k >> 6);
    const std::int64_t item   = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int word            = static_cast<int>(threadIdx.x) & 7;
    const bool active         = item < groups;

    uint4 raw = make_uint4(0, 0, 0, 0);
    if (active) { raw = *reinterpret_cast<const uint4*>(x + item * 64 + word * 8); }
    const unsigned w[4] = {raw.x, raw.y, raw.z, raw.w};
    float v[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float(w[i] << 16);
        v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(v[i])); }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o)); }
    const float rcp = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q[8];
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * rcp)));
        sum += q[i];
    }
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, o); }
    if (!active) { return; }
    const unsigned lo = (q[0] & 0xff) | ((q[2] & 0xff) << 8) | ((q[4] & 0xff) << 16) | ((q[6] & 0xff) << 24);
    const unsigned hi = (q[1] & 0xff) | ((q[3] & 0xff) << 8) | ((q[5] & 0xff) << 16) | ((q[7] & 0xff) << 24);
    *reinterpret_cast<uint2*>(codes + item * 64 + word * 8) = make_uint2(lo, hi);
    if (word == 0) {
        scales[item] = amax / 127.0f;
        sums[item]   = sum;
    }
}

} // namespace

void launch_quantize_activations_g64(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                     I8Activations out, cudaStream_t stream) {
    const std::int64_t threads = static_cast<std::int64_t>(tokens) * (k >> 6) * 8;
    const unsigned blocks      = static_cast<unsigned>((threads + 255) / 256);
    quantize_g64_kernel<<<blocks, 256, 0, stream>>>(x, tokens, k, out.codes, out.scales, out.sums);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
