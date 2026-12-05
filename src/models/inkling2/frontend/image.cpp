#include "models/inkling2/frontend/image.h"

#include "media/decode/resize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::inkling2::frontend {
namespace {

constexpr int kAlign = kImagePatch * kImageMerge;

int ceil_div(int a, int b) { return (a + b - 1) / b; }

std::uint16_t to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

// (x - 127.5) / 127.5 in FP32: the release's fused rescale and normalization as llama.cpp computes it.
const std::array<std::uint16_t, 256>& normalization() {
    static const std::array<std::uint16_t, 256> values = [] {
        std::array<std::uint16_t, 256> out{};
        for (std::size_t v = 0; v < out.size(); ++v) {
            out[v] = to_bf16((static_cast<float>(v) - 127.5f) / 127.5f);
        }
        return out;
    }();
    return values;
}

} // namespace

ImagePlan plan_image(int width, int height, std::uint32_t budget) {
    if (width <= 0 || height <= 0 || budget == 0) {
        throw std::invalid_argument("Inkling-2-Mini image plan: empty image or budget");
    }
    ImagePlan plan{width, height, ceil_div(width, kAlign) * kImageMerge,
                   ceil_div(height, kAlign) * kImageMerge};
    if (plan.cells() <= budget) { return plan; }
    // llama.cpp's calc_size_preserved_ratio at this alignment and budget, in its FP32 arithmetic.
    const auto round_cells = [](int side) {
        return std::max(kAlign, int(std::round(float(side) / float(kAlign))) * kAlign);
    };
    const auto floor_cells = [](float side) {
        return std::max(kAlign, int(std::floor(side / float(kAlign))) * kAlign);
    };
    const std::int64_t max_pixels = std::int64_t(budget) * kAlign * kAlign;
    int w = round_cells(width), h = round_cells(height);
    if (std::int64_t(w) * h > max_pixels) {
        const float beta = std::sqrt(float(height) * float(width) / float(max_pixels));
        h                = floor_cells(float(height) / beta);
        w                = floor_cells(float(width) / beta);
    }
    plan = {w, h, w / kImagePatch, h / kImagePatch};
    if (plan.cells() > budget) {
        throw std::invalid_argument("Inkling-2-Mini image does not fit its token budget");
    }
    return plan;
}

std::vector<std::uint16_t> image_patches(media::decode::Image image, const ImagePlan& plan,
                                         const std::function<void()>& checkpoint) {
    if (image.rgb.size() != std::size_t(image.width) * image.height * 3) {
        throw std::invalid_argument("image_patches: invalid sizes");
    }
    if (plan.width != image.width || plan.height != image.height) {
        media::decode::resize_bicubic(image, plan.width, plan.height, checkpoint);
    }
    const auto& lut         = normalization();
    const std::uint16_t pad = to_bf16((-1.0f - 127.5f) / 127.5f);
    std::vector<std::uint16_t> out(std::size_t(plan.grid_h) * plan.grid_w * 3 * kImagePatch * kImagePatch);
    std::uint16_t* destination = out.data();
    for (int gy = 0; gy < plan.grid_h; ++gy) {
        if (checkpoint) { checkpoint(); }
        for (int gx = 0; gx < plan.grid_w; ++gx) {
            for (int py = 0; py < kImagePatch; ++py) {
                const int y = gy * kImagePatch + py;
                for (int px = 0; px < kImagePatch; ++px) {
                    const int x = gx * kImagePatch + px;
                    for (int c = 0; c < 3; ++c) {
                        *destination++ =
                            y < plan.height && x < plan.width
                                ? lut[image.rgb[(std::size_t(y) * plan.width + x) * 3 + c]]
                                : pad;
                    }
                }
            }
        }
    }
    return out;
}

} // namespace ninfer::models::inkling2::frontend
