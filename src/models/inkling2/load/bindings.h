#pragma once

#include "models/common/bindings.h"
#include "models/common/component_weights.h"
#include "models/common/qwen/frontend/resources.h"
#include "models/inkling2/port_config.h"
#include "models/inkling2/weights.h"

#include <string>

namespace ninfer::models::inkling2::loading {

// Names and conditional presence mirror the artifact `bindings` table exactly (port/m3/
// binding-shapes.md); the Binder resolves per-expert / qkv-gate row-ranges itself.
[[nodiscard]] AttentionLayerWeights bind_layer(Bindings& bindings, const Config& config,
                                               std::uint32_t layer);
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const Config& config);

// The DSpark drafter's weights; `dspark` is the component's config.
[[nodiscard]] DSparkWeights bind_dspark(Bindings& bindings, const Config& config,
                                        const DSparkConfig& dspark);

// Zero bytes after every GGUF block weight: the integer matrix kernels read whole 256-value steps,
// so rows whose width is not one (the experts' 1152-wide down rows) read up to 128 values past
// their end; the last row of an object reads into this tail instead of its neighbour.
inline constexpr std::size_t kGgufRowTailBytes = 512;

// The drafter's component on the device it runs on: its weights, the target's embedding table and norm
// and the LM head it reads (bound as the text component binds them, with the same tails).
[[nodiscard]] ComponentBinder drafter_binder(const Config& config, const DSparkConfig& dspark);
[[nodiscard]] ComponentTail drafter_tail(const Config& config);

// The vision tower's weights (BF16 matrices, FP32 vectors); the tower resolves them by name. They are
// a releasable component: the Program loads them through ComponentWeights with this binder.
void bind_vision(Bindings& bindings, const VisionConfig& vision);
[[nodiscard]] ComponentBinder vision_binder(const VisionConfig& vision);

// The tokenizer, chat template and generation config stored with the text component.
[[nodiscard]] qwen::FrontendResources bind_resources(artifact::Binder& binder, const Config& config);

} // namespace ninfer::models::inkling2::loading
