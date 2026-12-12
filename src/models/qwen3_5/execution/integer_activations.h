#pragma once

#include "models/load_options.h"
#include "ninfer/ops/weight_input.h"

namespace ninfer::models::qwen3_5::execution {

// Under `integer_activations` the projections that have an INT8-activation route widen their A16-only
// permission to A8Int: the dense MLP (gate/up and down), the attention and GDN input projections, and
// the attention and GDN output projections. The profile (workspace planning) and the parameters
// (execution) must both apply it.
[[nodiscard]] inline ops::WeightInput with_integer_activations(const LoadOptions& options,
                                                               ops::WeightInput input) {
    if (options.integer_activations && input.policy == ops::LinearPolicy::A16Only) {
        input.policy = ops::LinearPolicy::AllowA8Int;
    }
    return input;
}

} // namespace ninfer::models::qwen3_5::execution
