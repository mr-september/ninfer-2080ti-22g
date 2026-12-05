#pragma once

#include "media/decode/decode.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace ninfer::models::inkling2::frontend {

// Inkling-2-Mini's image geometry (llama.cpp's inkling2v preprocessor; the release ships no
// processor code). An image keeps its own size, padded on its right and bottom to whole 40 x 40
// pixel cells (2 x 2 patches of 20 x 20) with the raw value -1; one prompt token per cell. An image
// of more cells than the budget is first resized, aspect kept, to the cell-aligned size
// calc_size_preserved_ratio gives (sides rounded to whole cells; past the budget each scaled by the
// same factor, rounded down to whole cells).
inline constexpr int kImagePatch = 20;
inline constexpr int kImageMerge = 2;

struct ImagePlan {
    int width = 0, height = 0;     // pixels after any resize
    int grid_w = 0, grid_h = 0;    // patches, both even; the padding included
    [[nodiscard]] std::uint32_t cells() const noexcept {
        return std::uint32_t(grid_w / kImageMerge) * std::uint32_t(grid_h / kImageMerge);
    }
    [[nodiscard]] bool operator==(const ImagePlan&) const noexcept = default;
};

// The plan of a width x height image under a budget of `budget` cells; whether it is resized is
// whether plan.width differs from width. Throws std::invalid_argument when no size fits.
[[nodiscard]] ImagePlan plan_image(int width, int height, std::uint32_t budget);

// BF16 words [grid_h * grid_w][patch^2 * 3]: the image (resized to the plan when it differs) as
// (x - 127.5) / 127.5, each patch's values by row, column, channel (the order of the checkpoint's
// patch projection), the patches row by row, the padding the value of a raw -1.
[[nodiscard]] std::vector<std::uint16_t>
image_patches(media::decode::Image image, const ImagePlan& plan,
              const std::function<void()>& checkpoint = {});

} // namespace ninfer::models::inkling2::frontend
