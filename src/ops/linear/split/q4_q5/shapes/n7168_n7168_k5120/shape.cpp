#include "ops/linear/split/q4_q5/shapes/n7168_n7168_k5120/launch.h"
#include "ops/linear/kernels/i8/i8_linear.h"

namespace ninfer::ops::detail::linear_split::q4_q5_n7168_n7168_k5120 {
namespace {
// The integer-activation route: the call's arena holds the quantized activations.
bool i8_route(const Tensor& x, const Weights& weights) {
    return weights.policy == LinearPolicy::AllowA8Int && x.ne[1] >= kI8MinTokens &&
           weights.first.plane_slot == nullptr && weights.second->plane_slot == nullptr;
}

void launch(const Tensor& x, Weights weights, std::span<const Tensor> outputs, MemoryArena* arena,
            cudaStream_t stream) {
    if (arena != nullptr && i8_route(x, weights)) {
        const Weight& q4 = weights.first;
        const Weight& q5 = *weights.second;
        const I8GroupedJob jobs[]{make_i8_job(q4, 0, 6144, outputs[0]), make_i8_job(q4, 6144, 1024, outputs[1]),
                                  make_i8_job(q5, 0, 6144, outputs[2]), make_i8_job(q5, 6144, 1024, outputs[3])};
        auto scope     = arena->scope();
        const auto act = alloc_i8_activations(*arena, x.ne[1], x.ne[0]);
        launch_i8_grouped(x, jobs, weights.first.padded_shape[1] >> 6, act, stream);
        return;
    }
    if (x.ne[1] <= 12)
        launch_small(x, weights.first, *weights.second, outputs, stream);
    else
        launch_matrix(x, weights.first, *weights.second, outputs, stream);
}

std::size_t capacity(LinearPolicy policy, std::int32_t, std::int32_t last) {
    return policy == LinearPolicy::AllowA8Int && last >= kI8MinTokens ? i8_linear_workspace_bytes(last, 5120) : 0;
}
} // namespace
} // namespace ninfer::ops::detail::linear_split::q4_q5_n7168_n7168_k5120

namespace ninfer::ops::detail::linear_split {
const SplitShape kQ4Q5SplitN7168N7168K5120{
    7168, 5120, kSplitRows<6144, 1024, 6144, 1024>, q4_q5_n7168_n7168_k5120::launch, q4_q5_n7168_n7168_k5120::capacity, 7168};
} // namespace ninfer::ops::detail::linear_split
