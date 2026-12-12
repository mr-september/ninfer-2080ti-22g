#include "ops/linear/swiglu/dispatch.h"
#include "ops/linear/swiglu/q4/launch.h"
#include "ops/linear/kernels/i8/i8_linear.h"
#include "core/layout.h"
#include "ninfer/ops/silu_mul.h"

#include <array>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct Plan {
    int last_tokens;
    LinearSwiGluLaunch launch;
    bool materialized = false;
};

constexpr std::array<Plan, 4> kPlans{{
    // Turing: gate/up through the tuned Linear routes (FP16-mantissa GEMV at T=1, SIMT up to T=4)
    // plus an elementwise SwiGLU beats the fused kernels at these widths.
    {4, launch_q4_swiglu_materialized_projection, true},
    {32, launch_q4_swiglu_small_t_tiled},
    {128, launch_q4_swiglu_materialized_projection, true},
    // Prefill: single-stage 128-token folded tiles, two resident per SM, so one tile's MMA
    // overlaps the other's loads (cp.async is unavailable). Faster than the 5090 table's tiles and
    // than the materialized route from 129 columns up, measured on the 2080 Ti.
    {std::numeric_limits<int>::max(), launch_q4_swiglu_mma_turing_prefill},
}};

const Plan& select_plan(int rows, int k, int tokens) {
    if (rows != 34816 || k != 5120 || tokens <= 0)
        throw std::invalid_argument("q4 linear_swiglu: unsupported shape or token extent");
    for (const auto& plan : kPlans)
        if (tokens <= plan.last_tokens) return plan;
    throw std::logic_error("q4 linear_swiglu: missing token route");
}

template <class Arena>
Tensor allocate_projection(Arena& arena, int tokens) {
    return arena.alloc(DType::BF16, {34816, tokens});
}

std::size_t materialized_bytes(int tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_projection(layout, tokens);
    return layout.peak_bytes(1);
}

bool uses_i8(LinearPolicy policy, int tokens) {
    return policy == LinearPolicy::AllowA8Int && tokens >= kI8MinTokens;
}

std::size_t i8_bytes(int tokens, int k) {
    WorkspaceLayoutBuilder layout;
    (void)alloc_i8_activations(layout, tokens, k);
    return layout.peak_bytes(1);
}
} // namespace

std::size_t q4_linear_swiglu_capacity_workspace_bytes(int rows, int k, LinearPolicy policy, int first,
                                                      int last) {
    if (first <= 0 || last < first)
        throw std::invalid_argument("q4 linear_swiglu: invalid token interval");
    (void)select_plan(rows, k, first);
    (void)select_plan(rows, k, last);
    std::size_t bytes = 0;
    int begin         = 1;
    for (const auto& plan : kPlans) {
        if (plan.materialized && plan.last_tokens >= first && begin <= last)
            bytes = std::max(bytes, materialized_bytes(std::min(plan.last_tokens, last)));
        if (plan.last_tokens >= last) break;
        begin = plan.last_tokens + 1;
    }
    if (policy == LinearPolicy::AllowA8Int && last >= kI8MinTokens)
        bytes = std::max(bytes, i8_bytes(last, k));
    return bytes;
}

void q4_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                               MemoryArena& workspace, CudaExecutionView execution) {
    if (uses_i8(policy, x.ne[1]) && w.plane_slot == nullptr) {
        auto scope = workspace.scope();
        const auto act = alloc_i8_activations(workspace, x.ne[1], x.ne[0]);
        return launch_q4_swiglu_i8(x, w, out, act, execution.stream());
    }
    const auto& plan = select_plan(w.n, w.k, x.ne[1]);
    if (!plan.materialized) return plan.launch(x, w, out, execution.stream());
    auto scope   = workspace.scope();
    auto gate_up = allocate_projection(workspace, x.ne[1]);
    plan.launch(x, w, gate_up, execution.stream());
    silu_mul(gate_up.slice(0, 0, out.ne[0]), gate_up.slice(0, out.ne[0], out.ne[0]), out,
             execution);
}
} // namespace ninfer::ops::detail
