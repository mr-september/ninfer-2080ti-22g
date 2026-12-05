#pragma once

#include "media/decode/decode.h"

#include <functional>

namespace ninfer::media::decode {

// Bicubic resize of an RGB image to width x height in two separable passes (horizontal, then
// vertical; each rounds to 8 bits), with Pillow's Keys filter (a = -0.5) and its support scaling when
// shrinking. `checkpoint` is called every few rows so that a caller can cancel it.
void resize_bicubic(Image& image, int width, int height,
                    const std::function<void()>& checkpoint = {});

} // namespace ninfer::media::decode
