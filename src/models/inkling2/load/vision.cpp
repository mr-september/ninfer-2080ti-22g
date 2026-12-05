#include "models/inkling2/load/bindings.h"

namespace ninfer::models::inkling2::loading {

void bind_vision(Bindings& b, const VisionConfig& vc) {
    const auto h      = std::uint64_t(vc.hidden_size);
    const auto width  = std::uint64_t(vc.intermediate_size);
    const auto grid   = std::uint64_t(vc.posemb_grid);
    const auto matrix = [&](const std::string& name, std::uint64_t n, std::uint64_t k) {
        (void)b.direct(name, {n, k}, QType::BF16);
    };
    const auto vector = [&](const std::string& name, std::uint64_t n) {
        (void)b.direct(name, {n}, QType::FP32);
    };
    matrix("vision/patch_embedding", h, vc.patch_features());
    vector("vision/class_embedding", h);
    vector("vision/class_position", h);
    (void)b.direct("vision/positions", {grid * grid, h}, QType::FP32);
    vector("vision/pre_norm", h);
    vector("vision/pre_norm_bias", h);
    for (std::uint32_t i = 0; i < vc.num_hidden_layers; ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        const auto a = p + "attention/";
        vector(p + "attention_norm", h);
        vector(p + "attention_norm_bias", h);
        for (const char* role : {"query", "key", "value", "output"}) {
            matrix(a + role, h, h);
            vector(a + role + std::string("_bias"), h);
        }
        vector(p + "attention_scale", h);
        vector(p + "mlp_norm", h);
        vector(p + "mlp_norm_bias", h);
        matrix(p + "mlp/up", width, h);
        vector(p + "mlp/up_bias", width);
        matrix(p + "mlp/down", h, width);
        vector(p + "mlp/down_bias", h);
        vector(p + "mlp_scale", h);
    }
    matrix("vision/projector/up", vc.projection_hidden, vc.merged_features());
    matrix("vision/projector/out", vc.text_hidden_size, vc.projection_hidden);
}

ComponentBinder vision_binder(const VisionConfig& vision) {
    return [vision](Bindings& bindings) { bind_vision(bindings, vision); };
}

} // namespace ninfer::models::inkling2::loading
