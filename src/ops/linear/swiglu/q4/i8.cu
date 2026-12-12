#include "ops/linear/swiglu/q4/launch.h"

#include "ops/linear/swiglu/q4/i8_swiglu.cuh"

#include "core/device.h"

namespace ninfer::ops::detail {

void launch_q4_swiglu_i8(const Tensor& x, const Weight& w, Tensor& out, const I8Activations& act,
                         cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1], k = x.ne[0], intermediate = out.ne[0];
    launch_quantize_activations_g64(static_cast<const __nv_bfloat16*>(x.data), tokens, k, act, stream);
    const I8Args args{static_cast<const std::uint8_t*>(w.qdata), nullptr, static_cast<const std::uint8_t*>(w.scales), act,
                        tokens, k, w.padded_shape[1] >> 6};
    const dim3 grid(static_cast<unsigned>((tokens + I8Config::BM - 1) / I8Config::BM),
                    static_cast<unsigned>(intermediate / 64));
    q4_i8_swiglu_kernel<<<grid, I8Config::THREADS, I8Config::kSharedBytes, stream>>>(args, static_cast<__nv_bfloat16*>(out.data),
                                                                   intermediate);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
