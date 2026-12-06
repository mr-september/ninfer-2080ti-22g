#pragma once

// Inkling-2-Mini's vision tower on the device: an image's patches in, its prompt rows out.
//
// The patch projection (no bias) plus the learned position rows resized to the grid, after the class
// row (its embedding plus its position row); the pre-LayerNorm; then every block adds to the FP32
// residual the attention of its LayerNormed input (Q, K and V with biases, the 2D RoPE of Q and K,
// softmax attention with scale 1/sqrt(D) over every row, the output projection with bias) times its
// learned scale, and its erf-GELU MLP (biases) times its learned scale. The class row is dropped,
// each 2 x 2 cell of patches becomes one row of four hidden rows, and the projector (two matrices
// without biases, the erf GELU between) takes it to the text model's width. The semantics are
// llama.cpp's inkling2v graph (the release ships no modeling code). Matrices are BF16, multiplied
// with BF16 inputs into FP32 results (cuBLAS); everything between is FP32.
//
// The tower borrows its weights (the caller keeps them resident while it exists) and owns no device
// memory but its cuBLAS handle: its scratch comes from the workspace the caller sized with
// workspace_bytes(), and cuBLAS works in `blas_workspace`, a region of that workspace the caller
// names.

#include "core/arena.h"
#include "core/weight.h"
#include "models/common/weights.h"
#include "models/inkling2/execution/vision_kernels.h"
#include "models/inkling2/port_config.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::inkling2::execution {

class VisionTower {
public:
    // Resolves the weights by name in `bound`. `max_patches` is the most patches one image may have.
    VisionTower(const VisionConfig& config, std::span<const BoundWeight> bound,
                std::uint32_t max_patches);
    ~VisionTower();
    VisionTower(const VisionTower&)            = delete;
    VisionTower& operator=(const VisionTower&) = delete;

    [[nodiscard]] const VisionConfig& config() const noexcept { return config_; }
    [[nodiscard]] std::uint32_t max_patches() const noexcept { return max_patches_; }

    // Bytes of workspace one encode() of up to `max_patches` patches takes, cuBLAS's included.
    [[nodiscard]] static std::size_t workspace_bytes(const VisionConfig& config,
                                                     std::uint32_t max_patches);
    // The rows of an image of grid_w x grid_h patches (both even): one per 2 x 2 cell.
    [[nodiscard]] static std::uint32_t span_rows(int grid_w, int grid_h) noexcept {
        return std::uint32_t(grid_w / 2) * std::uint32_t(grid_h / 2);
    }

    // The patches (BF16 [grid_h * grid_w][patch^2 * 3]: each patch's values by row, column, channel,
    // the patches row by row; on the device) to the rows, BF16 [span_rows][text width] in `out` on
    // the device.
    void encode(const __nv_bfloat16* patches, int grid_w, int grid_h, __nv_bfloat16* out,
                WorkspaceArena& workspace, cudaStream_t stream) const;

private:
    struct Matrix {
        const __nv_bfloat16* data = nullptr; // [n][k]
        int n = 0, k = 0;
    };
    struct Layer {
        Matrix query, key, value, output, up, down;
        const float *attention_norm = nullptr, *attention_norm_bias = nullptr, *query_bias = nullptr,
                    *key_bias = nullptr, *value_bias = nullptr, *output_bias = nullptr,
                    *attention_scale = nullptr, *mlp_norm = nullptr, *mlp_norm_bias = nullptr,
                    *up_bias = nullptr, *down_bias = nullptr, *mlp_scale = nullptr;
    };

    // out[t][j] = sum_k w[j][k] x[t][k] (FP32, row stride ldc) for the w rows.
    void gemm(const __nv_bfloat16* x, int tokens, const Matrix& w, float* out, int ldc,
              cudaStream_t stream) const;

    VisionConfig config_;
    std::uint32_t max_patches_ = 0;
    Matrix patch_embedding_, projector_up_, projector_out_;
    const float *class_embedding_ = nullptr, *class_position_ = nullptr, *positions_ = nullptr,
                *pre_norm_ = nullptr, *pre_norm_bias_ = nullptr;
    std::vector<Layer> layers_;
    vision_kernels::RopeFrequencies rope_;
    cublasHandle_t blas_ = nullptr;
};

} // namespace ninfer::models::inkling2::execution
