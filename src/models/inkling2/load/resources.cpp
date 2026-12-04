#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/load/bindings.h"

namespace ninfer::models::inkling2::loading {

qwen::FrontendResources bind_resources(artifact::Binder& binder, const Config& config) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.resource_bytes(binder.resource("text", role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    qwen::FrontendResources out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    parse_resources(out, config.unpadded_vocab_size);
    return out;
}

} // namespace ninfer::models::inkling2::loading
