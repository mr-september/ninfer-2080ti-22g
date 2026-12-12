#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/kernels/i8/i8_activation.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

// The integer-activation route of the plain projection and the residual-adding projection (Q4 and Q5
// weights, A8Int policy). SwiGLU has its own fold (ops/linear/swiglu/q4/i8.cu).

namespace ninfer::ops::detail {

// Token widths from which the integer route replaces the FP16 tensor-core routes: below a few
// 128-token tiles the tile edge and the quantization pass outweigh the faster main loop.
inline constexpr int kI8MinTokens = 256;

[[nodiscard]] bool i8_linear_eligible(const Weight& w, int tokens, LinearPolicy policy);

// Eligibility by shape alone, for the workspace capacity query.
[[nodiscard]] bool i8_linear_shape_supported(QType qtype, int rows, int k);

[[nodiscard]] std::size_t i8_linear_workspace_bytes(int tokens, int k);

// out = W x (add = false) or out += W x with the product rounded to BF16 first (add = true).
void launch_i8_linear(const Tensor& x, const Weight& w, Tensor& out, bool add, const I8Activations& act,
                      cudaStream_t stream);

// Several projections of one activation in one launch (the Q4/Q5 attention and GDN input projections). A
// job is a row range of a Q4 or Q5 weight and the tensor it writes: `rows` weight rows (a multiple of 128)
// to output rows [out_row_offset, out_row_offset + rows) of a contiguous BF16 [ld, T] tensor.
struct I8GroupedJob {
    const std::uint8_t* codes;
    const std::uint8_t* high; // null for Q4
    const std::uint8_t* scales;
    __nv_bfloat16* out;
    std::int32_t rows;
    std::int32_t ld;
    std::int32_t out_row_offset;
};

inline constexpr int kI8MaxGroupedJobs = 4;

// Weight rows [row_begin, row_begin + rows) of a Q4 or Q5 row-split weight, written to rows
// [out_row_offset, ...) of `out` ([ld, T], contiguous BF16).
inline I8GroupedJob make_i8_job(const Weight& w, std::int32_t row_begin, std::int32_t rows, const Tensor& out,
                                std::int32_t out_row_offset = 0) {
    const std::int64_t groups = w.padded_shape[1] / 64;
    const bool q5             = w.qtype == QType::Q5_G64_FP16;
    return {static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::int64_t>(row_begin) * groups * 32,
            q5 ? static_cast<const std::uint8_t*>(w.qhigh) + static_cast<std::int64_t>(row_begin) * groups * 8
               : nullptr,
            static_cast<const std::uint8_t*>(w.scales) + static_cast<std::int64_t>(row_begin) * groups * 2,
            static_cast<__nv_bfloat16*>(out.data), rows, out.ne[0], out_row_offset};
}

// The widths and shapes the grouped launch accepts.
[[nodiscard]] bool i8_grouped_supported(std::span<const I8GroupedJob> jobs, int k, int tokens, LinearPolicy policy);

// `weight_groups`: groups per weight row (padded K / 64), common to the jobs.
void launch_i8_grouped(const Tensor& x, std::span<const I8GroupedJob> jobs, std::int32_t weight_groups,
                       const I8Activations& act, cudaStream_t stream);

} // namespace ninfer::ops::detail
