#include "models/inkling2/frontend/resources.h"

#include "artifact/schema.h"
#include "models/inkling2/frontend/tokenizer_spec.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {

void parse_resources(qwen::FrontendResources& resources, std::uint32_t embedding_rows) {
    resources.tokenizer = std::make_shared<const qwen::frontend::Tokenizer>(
        qwen::frontend::TokenizerResources{resources.tokenizer_json,
                                           resources.tokenizer_config_json,
                                           resources.generation_config_json},
        frontend::tokenizer_spec());
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > embedding_rows || !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within the head's rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : resources.tokenizer->default_stop_token_ids()) {
        if (!resources.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
}

ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json) {
    const auto config = nlohmann::json::parse(generation_config_json, nullptr, false);
    if (!config.is_object()) {
        throw std::invalid_argument("generation_config.json must be a JSON object");
    }
    const auto number = [&](const char* name, double fallback) {
        if (!config.contains(name)) { return fallback; }
        if (!config.at(name).is_number()) {
            throw std::invalid_argument(std::string("generation_config.json ") + name +
                                        " must be a number");
        }
        return config.at(name).get<double>();
    };
    const bool sample = config.contains("do_sample") && config.at("do_sample").is_boolean()
                            ? config.at("do_sample").get<bool>()
                            : true;
    SamplingPreset preset;
    preset.temperature = sample ? static_cast<float>(number("temperature", 1.0)) : 0.0F;
    preset.top_p       = static_cast<float>(number("top_p", 1.0));
    const double top_k = number("top_k", 0.0);
    if (!std::isfinite(preset.temperature) || preset.temperature < 0.0F ||
        preset.temperature > 2.0F || !(preset.top_p > 0.0F && preset.top_p <= 1.0F) ||
        top_k != std::floor(top_k) || top_k < 0.0 || top_k > 20.0) {
        throw std::invalid_argument(
            "generation_config.json sampling values are outside the engine's sampler domain");
    }
    preset.top_k = static_cast<std::int32_t>(top_k);
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset};
}

} // namespace ninfer::models::inkling2
