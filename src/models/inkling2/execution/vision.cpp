#include "models/inkling2/execution/vision.h"

#include "core/device.h"
#include "core/tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::inkling2::execution {
namespace {

namespace vk = vision_kernels;

constexpr std::size_t kAlign = 256;
// cuBLAS's own scratch (it would otherwise allocate it on first use).
constexpr std::size_t kBlasWorkspaceBytes = std::size_t(32) << 20;
// The attention's scores and probabilities of a slice of query rows, all heads at once.
constexpr std::size_t kAttentionBytes = std::size_t(128) << 20;

std::size_t round_up(std::size_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

void check_blas(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("inkling2 vision: ") + what + " failed (" +
                                 std::to_string(int(status)) + ")");
    }
}

const BoundWeight& find(std::span<const BoundWeight> bound, const std::string& name) {
    for (const BoundWeight& weight : bound) {
        if (weight.name == name) { return weight; }
    }
    throw std::invalid_argument("inkling2 vision: missing weight " + name);
}

const float* vector(std::span<const BoundWeight> bound, const std::string& name, std::int64_t count) {
    const Tensor tensor = parameter_tensor(find(bound, name));
    if (tensor.dtype != DType::FP32 || tensor.numel() != count) {
        throw std::invalid_argument(name + " must be FP32 with " + std::to_string(count) + " values");
    }
    return static_cast<const float*>(tensor.data);
}

// Query rows per attention slice over n rows.
int attention_rows(std::size_t n, std::size_t heads) {
    return int(std::clamp<std::size_t>(kAttentionBytes / (heads * n * 6), 1, n));
}

// The scratch of one encode of up to `patches` patches, as encode() allocates it: the residual and
// a block's input, then the largest of its phases (each in its own scope).
std::size_t scratch_bytes(const VisionConfig& c, std::size_t patches) {
    const std::size_t n = patches + 1;
    const std::size_t h = c.hidden_size, w = c.intermediate_size, heads = c.num_attention_heads;
    const std::size_t cells = patches / (c.merge_size * c.merge_size);
    const std::size_t rows  = std::size_t(attention_rows(n, heads));
    const std::size_t embed = round_up(patches * h * 4);
    const std::size_t attention = round_up(n * 3 * h * 4) + round_up(n * 3 * h * 2) +
                                  round_up(n * h * 2) + round_up(heads * rows * n * 4) +
                                  round_up(heads * rows * n * 2);
    const std::size_t mlp = round_up(n * w * 4) + round_up(n * w * 2);
    const std::size_t big = c.projection_hidden;
    const std::size_t projector =
        round_up(cells * c.merged_features() * 2) +
        round_up(cells * std::max<std::size_t>(big, c.text_hidden_size) * 4) + round_up(cells * big * 2);
    return round_up(n * h * 4) + round_up(n * h * 2) + std::max({embed, attention, mlp, projector});
}

} // namespace

VisionTower::VisionTower(const VisionConfig& config, std::span<const BoundWeight> bound,
                         std::uint32_t max_patches)
    : config_(config), max_patches_(max_patches) {
    if (max_patches == 0) { throw std::invalid_argument("inkling2 vision: no patch capacity"); }
    const int h = int(config_.hidden_size), width = int(config_.intermediate_size);
    const int big = int(config_.projection_hidden), text = int(config_.text_hidden_size);
    const auto matrix = [&](const std::string& name, int n, int k) {
        const Tensor tensor = parameter_tensor(find(bound, name));
        if (tensor.dtype != DType::BF16 || tensor.numel() != std::int64_t(n) * k) {
            throw std::invalid_argument(name + " must be BF16 [" + std::to_string(n) + "][" +
                                        std::to_string(k) + "]");
        }
        return Matrix{static_cast<const __nv_bfloat16*>(tensor.data), n, k};
    };
    patch_embedding_ = matrix("vision/patch_embedding", h, int(config_.patch_features()));
    projector_up_    = matrix("vision/projector/up", big, int(config_.merged_features()));
    projector_out_   = matrix("vision/projector/out", text, big);
    class_embedding_ = vector(bound, "vision/class_embedding", h);
    class_position_  = vector(bound, "vision/class_position", h);
    positions_ = vector(bound, "vision/positions",
                        std::int64_t(config_.posemb_grid) * config_.posemb_grid * h);
    pre_norm_      = vector(bound, "vision/pre_norm", h);
    pre_norm_bias_ = vector(bound, "vision/pre_norm_bias", h);
    for (std::uint32_t i = 0; i < config_.num_hidden_layers; ++i) {
        const std::string p = "vision/layers/" + std::to_string(i) + "/";
        const std::string a = p + "attention/";
        Layer layer;
        layer.query               = matrix(a + "query", h, h);
        layer.key                 = matrix(a + "key", h, h);
        layer.value               = matrix(a + "value", h, h);
        layer.output              = matrix(a + "output", h, h);
        layer.up                  = matrix(p + "mlp/up", width, h);
        layer.down                = matrix(p + "mlp/down", h, width);
        layer.attention_norm      = vector(bound, p + "attention_norm", h);
        layer.attention_norm_bias = vector(bound, p + "attention_norm_bias", h);
        layer.query_bias          = vector(bound, a + "query_bias", h);
        layer.key_bias            = vector(bound, a + "key_bias", h);
        layer.value_bias          = vector(bound, a + "value_bias", h);
        layer.output_bias         = vector(bound, a + "output_bias", h);
        layer.attention_scale     = vector(bound, p + "attention_scale", h);
        layer.mlp_norm            = vector(bound, p + "mlp_norm", h);
        layer.mlp_norm_bias       = vector(bound, p + "mlp_norm_bias", h);
        layer.up_bias             = vector(bound, p + "mlp/up_bias", width);
        layer.down_bias           = vector(bound, p + "mlp/down_bias", h);
        layer.mlp_scale           = vector(bound, p + "mlp_scale", h);
        layers_.push_back(layer);
    }
    // The RoPE frequencies of each half of a head: theta^(-2i / (D/2)), i < D/4.
    const double rotated = double(config_.head_dim() / 2);
    for (std::uint32_t i = 0; i < config_.head_dim() / 4; ++i) {
        rope_.value[i] = float(1.0 / std::pow(double(config_.rope_theta), double(2 * i) / rotated));
    }
    const cublasStatus_t created = cublasCreate(&blas_);
    if (created == CUBLAS_STATUS_ALLOC_FAILED) { throw DeviceAllocationError("cublasCreate"); }
    check_blas(created, "cublasCreate");
}

VisionTower::~VisionTower() {
    if (blas_ != nullptr) { cublasDestroy(blas_); }
}

std::size_t VisionTower::workspace_bytes(const VisionConfig& config, std::uint32_t max_patches) {
    return kBlasWorkspaceBytes + scratch_bytes(config, max_patches) + kAlign;
}

void VisionTower::gemm(const __nv_bfloat16* x, int tokens, const Matrix& w, float* out, int ldc,
                       cudaStream_t stream) const {
    check_blas(cublasSetStream(blas_, stream), "cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    check_blas(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, w.n, tokens, w.k, &alpha, w.data,
                            CUDA_R_16BF, w.k, x, CUDA_R_16BF, w.k, &beta, out, CUDA_R_32F, ldc,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
               "cublasGemmEx");
}

void VisionTower::encode(const __nv_bfloat16* patches, int grid_w, int grid_h, __nv_bfloat16* out,
                         WorkspaceArena& workspace, cudaStream_t stream) const {
    const int patches_n = grid_w * grid_h, n = patches_n + 1;
    if (grid_w <= 0 || grid_h <= 0 || grid_w % 2 != 0 || grid_h % 2 != 0 ||
        std::uint32_t(patches_n) > max_patches_ ||
        span_rows(grid_w, grid_h) > config_.max_image_tokens) {
        throw std::invalid_argument("inkling2 vision: invalid image grid");
    }
    const int h = int(config_.hidden_size), width = int(config_.intermediate_size);
    const int heads = int(config_.num_attention_heads), d = int(config_.head_dim());
    const int big = int(config_.projection_hidden), text = int(config_.text_hidden_size);
    const int cells = int(span_rows(grid_w, grid_h));
    const float eps = config_.layer_norm_eps;
    auto scope = workspace.scope();
    const auto bf16 = [&](std::size_t count) {
        return static_cast<__nv_bfloat16*>(workspace.alloc_bytes(count * 2).data);
    };
    const auto f32 = [&](std::size_t count) {
        return static_cast<float*>(workspace.alloc_bytes(count * 4).data);
    };
    // cuBLAS's scratch first, so that it does not move with the image.
    const DeviceSpan blas_workspace = workspace.alloc_bytes(kBlasWorkspaceBytes);
    check_blas(cublasSetWorkspace(blas_, blas_workspace.data, blas_workspace.bytes),
               "cublasSetWorkspace");
    float* residual  = f32(std::size_t(n) * h);
    __nv_bfloat16* x = bf16(std::size_t(n) * h);
    {
        auto embed_scope = workspace.scope();
        float* projected = f32(std::size_t(patches_n) * h);
        gemm(patches, patches_n, patch_embedding_, projected, h, stream);
        vk::embed(projected, positions_, int(config_.posemb_grid), grid_w, grid_h, class_embedding_,
                  class_position_, h, residual, stream);
    }
    vk::layer_norm(residual, pre_norm_, pre_norm_bias_, n, h, eps, nullptr, stream, residual);
    const int slice   = attention_rows(std::size_t(n), std::size_t(heads));
    const float scale = 1.0f / std::sqrt(float(d));
    const float one = 1.0f, zero = 0.0f;
    for (const Layer& layer : layers_) {
        {
            auto attention_scope = workspace.scope();
            vk::layer_norm(residual, layer.attention_norm, layer.attention_norm_bias, n, h, eps, x,
                           stream);
            float* qkv = f32(std::size_t(n) * 3 * h);
            gemm(x, n, layer.query, qkv, 3 * h, stream);
            gemm(x, n, layer.key, qkv + h, 3 * h, stream);
            gemm(x, n, layer.value, qkv + 2 * h, 3 * h, stream);
            __nv_bfloat16* rotated = bf16(std::size_t(n) * 3 * h);
            vk::rotate_qkv(qkv, layer.query_bias, layer.key_bias, layer.value_bias, n, grid_w, h, d,
                           rope_, rotated, stream);
            __nv_bfloat16* attended = bf16(std::size_t(n) * h);
            float* scores           = f32(std::size_t(heads) * slice * n);
            __nv_bfloat16* p        = bf16(std::size_t(heads) * slice * n);
            check_blas(cublasSetStream(blas_, stream), "cublasSetStream");
            for (int first = 0; first < n; first += slice) {
                const int m = std::min(slice, n - first);
                // scores[head][i][j] = scale q_i . k_j over the head's D values.
                check_blas(cublasGemmStridedBatchedEx(
                               blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, m, d, &scale, rotated + h,
                               CUDA_R_16BF, 3 * h, d, rotated + std::size_t(first) * 3 * h,
                               CUDA_R_16BF, 3 * h, d, &zero, scores, CUDA_R_32F, n,
                               std::int64_t(m) * n, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                           "cublasGemmStridedBatchedEx (scores)");
                vk::softmax_rows(scores, heads * m, n, p, stream);
                // attended[first + i][head * D + c] = sum_j p[head][i][j] v_j[c].
                check_blas(cublasGemmStridedBatchedEx(
                               blas_, CUBLAS_OP_N, CUBLAS_OP_N, d, m, n, &one, rotated + 2 * h,
                               CUDA_R_16BF, 3 * h, d, p, CUDA_R_16BF, n, std::int64_t(m) * n, &zero,
                               attended + std::size_t(first) * h, CUDA_R_16BF, h, d, heads,
                               CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                           "cublasGemmStridedBatchedEx (values)");
            }
            gemm(attended, n, layer.output, qkv, h, stream);
            vk::residual(residual, qkv, layer.output_bias, layer.attention_scale, n, h, stream);
        }
        {
            auto mlp_scope = workspace.scope();
            vk::layer_norm(residual, layer.mlp_norm, layer.mlp_norm_bias, n, h, eps, x, stream);
            float* up = f32(std::size_t(n) * width);
            gemm(x, n, layer.up, up, width, stream);
            __nv_bfloat16* mid = bf16(std::size_t(n) * width);
            vk::gelu(up, layer.up_bias, n, width, mid, stream);
            gemm(mid, n, layer.down, up, h, stream);
            vk::residual(residual, up, layer.down_bias, layer.mlp_scale, n, h, stream);
        }
    }
    // The projector over the merged cells of the output, the class row left out.
    __nv_bfloat16* merged = bf16(std::size_t(cells) * config_.merged_features());
    vk::merge(residual, grid_w, grid_h, h, merged, stream);
    float* up          = f32(std::size_t(cells) * std::max(big, text));
    __nv_bfloat16* mid = bf16(std::size_t(cells) * big);
    gemm(merged, cells, projector_up_, up, big, stream);
    vk::gelu(up, nullptr, cells, big, mid, stream);
    gemm(mid, cells, projector_out_, up, text, stream);
    vk::f32_to_bf16(up, std::int64_t(cells) * text, out, stream);
}

} // namespace ninfer::models::inkling2::execution
