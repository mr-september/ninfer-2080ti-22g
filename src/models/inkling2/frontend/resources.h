#pragma once

#include "models/common/qwen/frontend/resources.h"
#include "ninfer/types.h"

#include <cstdint>
#include <string_view>

namespace ninfer::models::inkling2 {

// Builds resources.tokenizer from the stored tokenizer.json, tokenizer_config.json and
// generation_config.json with Inkling-2-Mini's pre-tokenizer, and checks that its public token
// domain is contiguous, within the head's rows, and holds every default stop token. The text
// resources borrow the model's Host backing. Vision processor resources stay empty.
void parse_resources(qwen::FrontendResources& resources, std::uint32_t embedding_rows);

// generation_config.json: do_sample (default true; false is temperature 0), temperature (default
// 1), top_p (default 1) and top_k (default 0, the sampler's own 20-candidate domain), for
// thinking and non-thinking requests alike.
[[nodiscard]] ModelSamplingDefaults sampling_defaults(std::string_view generation_config_json);

} // namespace ninfer::models::inkling2
