// Inkling-2-Mini image geometry: the plan under a cell budget and the patch layout the vision tower
// reads (llama.cpp's inkling2v preprocessor; values checked against hand-derived expectations).
#include "models/inkling2/frontend/image.h"

#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace ink = ninfer::models::inkling2::frontend;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

std::uint16_t bf16(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::string show(const ink::ImagePlan& plan) {
    return std::to_string(plan.width) + "x" + std::to_string(plan.height) + " grid " +
           std::to_string(plan.grid_w) + "x" + std::to_string(plan.grid_h);
}

} // namespace

int main() {
    // An image keeps its size and is padded to whole 40 x 40 pixel cells (2 x 2 patches of 20).
    expect(ink::plan_image(40, 40, 4096) == ink::ImagePlan{40, 40, 2, 2}, "40x40 is one cell");
    expect(ink::plan_image(41, 40, 4096) == ink::ImagePlan{41, 40, 4, 2}, "41x40 pads to two cells");
    expect(ink::plan_image(800, 600, 4096) == ink::ImagePlan{800, 600, 40, 30}, "800x600");
    expect(ink::plan_image(1, 1, 4096).cells() == 1, "a one-pixel image is one cell");
    expect(ink::plan_image(800, 600, 4096).cells() == 20 * 15, "800x600 is 300 cells");

    // Past the budget: sides rounded to whole cells, then scaled by one factor and floored. A
    // 4096 x 4096 image under 4096 cells is 2560 x 2560 (64 x 64 cells).
    const auto big = ink::plan_image(4096, 4096, 4096);
    expect(big == ink::ImagePlan{2560, 2560, 128, 128}, "4096x4096 under 4096 cells: " + show(big));
    expect(big.cells() == 4096, "4096x4096 fills the budget");
    // Within the budget a wide image keeps its own size (padded), past it the aspect.
    const auto wide = ink::plan_image(4096, 1024, 4096);
    expect(wide == ink::ImagePlan{4096, 1024, 206, 52}, "4096x1024 is within the budget: " + show(wide));
    const auto wider = ink::plan_image(8192, 2048, 4096);
    expect(wider == ink::ImagePlan{5120, 1280, 256, 64}, "8192x2048 under 4096 cells: " + show(wider));
    const auto small = ink::plan_image(400, 400, 25);
    expect(small == ink::ImagePlan{200, 200, 10, 10}, "400x400 under 25 cells: " + show(small));
    bool threw = false;
    try {
        (void)ink::plan_image(0, 10, 4096);
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "an empty image is refused");

    // Patch layout: each patch is (row, column, channel) with the channel fastest, patches row by
    // row; values (x - 127.5) / 127.5 as BF16; the padding the value of a raw -1.
    ninfer::media::decode::Image image;
    image.width  = 3;
    image.height = 2;
    image.rgb    = {10, 20, 30, 40, 50, 60, 70, 80, 90,      // row 0: three pixels
                    100, 110, 120, 130, 140, 150, 160, 170, 180}; // row 1
    const auto plan    = ink::plan_image(3, 2, 4096);
    const auto patches = ink::image_patches(image, plan);
    expect(plan == ink::ImagePlan{3, 2, 2, 2}, "3x2 is one cell: " + show(plan));
    expect(patches.size() == 4u * 3 * 20 * 20, "four patches of 1200 values");
    const auto value = [](int raw) { return bf16((float(raw) - 127.5f) / 127.5f); };
    const std::uint16_t pad = bf16((-1.0f - 127.5f) / 127.5f);
    const auto at = [&](int patch, int c, int y, int x) {
        return patches[std::size_t(patch) * 1200 + (std::size_t(y) * 20 + x) * 3 + c];
    };
    expect(at(0, 0, 0, 0) == value(10) && at(0, 1, 0, 0) == value(20) && at(0, 2, 0, 0) == value(30),
           "patch 0 pixel (0,0) by channel");
    expect(at(0, 0, 0, 1) == value(40) && at(0, 0, 0, 2) == value(70), "the next pixel is the next column");
    expect(at(0, 0, 1, 0) == value(100) && at(0, 2, 1, 2) == value(180), "row 1");
    expect(at(0, 0, 0, 3) == pad && at(0, 1, 2, 0) == pad && at(0, 2, 19, 19) == pad,
           "past the image is the padding");
    expect(at(1, 0, 0, 0) == pad && at(2, 1, 5, 5) == pad && at(3, 2, 0, 0) == pad,
           "the other patches are padding");
    // 255 and 0 are the extremes of (x - 127.5) / 127.5.
    ninfer::media::decode::Image extremes;
    extremes.width = extremes.height = 1;
    extremes.rgb                     = {0, 255, 128};
    const auto ep = ink::image_patches(extremes, ink::plan_image(1, 1, 4096));
    expect(ep[0] == bf16(-1.0f) && ep[1] == bf16(1.0f) && ep[2] == value(128),
           "the extremes of the normalization");
    // An oversized image is resized to its plan: the patches fill the plan's grid, padding-free.
    ninfer::media::decode::Image flat;
    flat.width = flat.height = 160;
    flat.rgb.assign(std::size_t(160) * 160 * 3, 200);
    const auto fplan    = ink::plan_image(160, 160, 4);
    const auto fpatches = ink::image_patches(flat, fplan);
    expect(fplan == ink::ImagePlan{80, 80, 4, 4}, "160x160 under 4 cells: " + show(fplan));
    bool uniform = true;
    for (const std::uint16_t v : fpatches) { uniform = uniform && v == value(200); }
    expect(uniform, "a uniform image stays uniform through the resize");

    std::cout << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
