#pragma once

#include "ops/linear_attention/gated_delta_net/input_conv/fp8/launch.h"
#include "ops/linear_attention/gated_delta_net/input_conv/plan.h"
#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/linear/kernels/i8/i8_activation.h"

namespace ninfer::ops::detail::gdn_input {

struct Scratch {
    Tensor projected;
    Fp8A8Workspace fp8;
    I8Activations i8{};
};

// The same allocation recipe runs on WorkspaceLayoutBuilder and on the call-local arena.
template <class Allocator>
Scratch allocate_workspace(Allocator& allocator, const WeightProfile& weights, ProjectionPlan plan,
                           std::int32_t columns, bool materialized_snapshot = false) {
    Scratch out;
    if (materialized_snapshot)
        out.projected = allocator.alloc(DType::BF16, {weights.geometry.channels(), columns}, 256);
    if (plan.compute == Compute::A8Int)
        out.i8 = alloc_i8_activations(allocator, columns, weights.geometry.input_rows);
    if (plan.compute == Compute::A8)
        out.fp8 = allocate_fp8_a8_workspace(allocator, columns, weights.geometry.input_rows,
                                            fp8_gdn_input_partial_capacity_bytes(columns));
    return out;
}

inline std::size_t workspace_bytes(const WeightProfile& weights, ProjectionPlan plan,
                                   std::int32_t columns, bool materialized_snapshot = false) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_workspace(layout, weights, plan, columns, materialized_snapshot);
    return layout.peak_bytes(1);
}

} // namespace ninfer::ops::detail::gdn_input
