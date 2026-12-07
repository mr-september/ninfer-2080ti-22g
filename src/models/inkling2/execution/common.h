#pragma once

// Shared by the executor and the drafter: the weight table, the GGUF-block matrix handle and the
// layout constants of the per-sequence state. Internal to the execution target.

#include "core/weight_view.h"
#include "models/common/bindings.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/kernels.h"  // vendored (vendor/ is first on this target's include path)
#include "ninfer/ops/weight_input.h"
#include "ops/linear/gguf/gguf_linear.h"  // the ggml-derived block-quant reader (bridge/)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::inkling2::execution {

namespace kern = kernels;

inline constexpr int kHistory = int(kVerifyRows) + 3;  // conv-history slots per site (see executor.h)
inline constexpr int kHead    = 128;

[[nodiscard]] inline std::size_t round_up(std::size_t value, std::size_t to) {
    return (value + to - 1) / to * to;
}

// Bytes of one row of a GGUF block weight.
[[nodiscard]] inline std::int64_t block_row_bytes(const Weight& w) {
    const auto blk = gguf_block_shape(w.qtype);
    return std::int64_t(w.k / blk.elements) * blk.bytes;
}

// One prepared matrix: a donor-shaped Weight over a GGUF block-format parent, read through the
// vendored ggml vector kernels. Fill recipe mirrors the donor's calibration/device_calibration.cu
// (block geometry from gguf_block_shape).
struct Mat {
    Weight block{};

    Mat() = default;
    explicit Mat(const ops::WeightInput& input) {
        const auto& wv = input.weight;
        if (wv.parts.size() != 1 ||
            wv.parts[0].parent->geometry.layout != QuantLayout::GgufBlocks) {
            throw std::invalid_argument("inkling2: a matrix must be one GGUF block weight");
        }
        const auto& g   = wv.parts[0].parent->geometry;
        const auto  blk = gguf_block_shape(g.format);
        block.device          = wv.parts[0].parent->device;
        block.qtype           = g.format;
        block.shape[0]        = static_cast<std::int32_t>(wv.shape[0]);
        block.shape[1]        = static_cast<std::int32_t>(wv.shape[1]);
        block.padded_shape[0] = block.shape[0];
        block.padded_shape[1] = block.shape[1];
        block.ndim            = 2;
        // Part ranges are logical element spans; block bytes scale linearly with whole
        // blocks, so the device byte offset is (elements / block.elements) * block.bytes.
        // Row-aligned expert slices (1152 rows = 72 q4_k blocks) are exact.
        if (wv.parts[0].begin % blk.elements || wv.parts[0].end % blk.elements) {
            throw std::invalid_argument("GgufBlocks part is not block-aligned");
        }
        block.qdata = wv.parts[0].parent->data +
                      (wv.parts[0].begin / blk.elements) * std::uint64_t(blk.bytes);
        block.n               = block.shape[0];
        block.k               = block.shape[1];
        block.group           = static_cast<std::int32_t>(blk.elements);
        block.layout          = QuantLayout::GgufBlocks;
        block.scale_dtype     = DType::FP16;
    }
};

// The bound weights of a model, by name.
struct WeightTable {
    std::span<const BoundWeight> bound;

    [[nodiscard]] const BoundWeight& find(std::string_view name) const {
        for (const auto& bw : bound) { if (bw.name == name) { return bw; } }
        throw std::invalid_argument(std::string("inkling2: missing weight ") + std::string(name));
    }

    // The binder records one mathematical use per binding; adopt its policy verbatim.
    [[nodiscard]] static ops::WeightInput winput(const BoundWeight& bw) {
        const auto& use = bw.uses.at(0);
        return {bw.view, use.policy, use.activation_input_divisor};
    }

    // Direct FP32 tensor payload (norms, biases, small f32 tensors).
    [[nodiscard]] const float* f32(std::string_view name) const {
        const Tensor t = parameter_tensor(find(name));
        if (t.dtype != DType::FP32) {
            throw std::invalid_argument(std::string("inkling2: not fp32: ") + std::string(name));
        }
        return static_cast<const float*>(t.data);
    }

    [[nodiscard]] Mat mat(std::string_view name) const { return Mat{winput(find(name))}; }
};

[[nodiscard]] inline kern::Q8Rows q8_columns(void* base, int k, int columns) {
    auto* b = static_cast<std::uint8_t*>(base);
    return {reinterpret_cast<std::int8_t*>(b),
            reinterpret_cast<half2*>(b + ops::gguf::vector_activation_scales_offset(k, columns))};
}

// out[:, c] = W x_c for `columns` (at most eight) q8_1 columns x: FP32 columns `column_stride`
// apart from row `row`; `rows` rows of the matrix (0: all).
inline void vector_product_f32(const Mat& m, const void* xq, int columns, float* out,
                               int column_stride, cudaStream_t stream, int row = 0, int rows = 0) {
    ops::gguf::VectorOutput o;
    o.f32           = out + row;
    o.column_stride = column_stride;
    ops::gguf::vector_product(ops::detail::gguf_type(m.block.qtype), m.block.qdata,
                              block_row_bytes(m.block), rows != 0 ? rows : m.block.n,
                              m.block.k, xq, columns, o, stream);
}

[[nodiscard]] inline ops::detail::GgufProduct plane_product(const Weight& w, float* out,
                                                            int plane_rows, int row = 0) {
    ops::detail::GgufProduct p;
    p.weight   = &w;
    p.f32      = out;
    p.f32_rows = plane_rows;
    p.row      = row;
    return p;
}

} // namespace ninfer::models::inkling2::execution
