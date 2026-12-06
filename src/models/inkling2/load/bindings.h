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

// The vision tower's weights (BF16 matrices, FP32 vectors); the tower resolves them by name. They are
// a releasable component: the Program loads them through ComponentWeights with this binder.
void bind_vision(Bindings& bindings, const VisionConfig& vision);
[[nodiscard]] ComponentBinder vision_binder(const VisionConfig& vision);

// The tokenizer, chat template and generation config stored with the text component.
[[nodiscard]] qwen::FrontendResources bind_resources(artifact::Binder& binder, const Config& config);

} // namespace ninfer::models::inkling2::loading
