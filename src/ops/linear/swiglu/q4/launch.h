#pragma once

#include "core/weight.h"
#include "core/tensor.h"

#include "ops/linear/kernels/i8/i8_activation.h"

#include <cuda_runtime.h>

namespace ninfer::ops::detail {

// Turing: single-stage 128-token folded tiles, two resident per SM.
void launch_q4_swiglu_mma_turing_prefill(const Tensor& x, const Weight& w, Tensor& out,
                                         cudaStream_t stream);
void launch_q4_swiglu_small_t_tiled(const Tensor& x, const Weight& w, Tensor& out,
                                    cudaStream_t stream);

void launch_q4_swiglu_materialized_projection(const Tensor&, const Weight&, Tensor&, cudaStream_t);

// Integer-quantized activations (A8Int): quantizes x into `act`, then the INT8 tensor-core GEMM.
void launch_q4_swiglu_i8(const Tensor& x, const Weight& w, Tensor& out, const I8Activations& act,
                         cudaStream_t stream);
} // namespace ninfer::ops::detail
