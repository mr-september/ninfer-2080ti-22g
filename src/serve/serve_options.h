#pragma once

#include "ninfer/types.h"
#include "product/defaults.h"
#include "product/logging/logging.h"
#include "product/reasoning_effort.h"
#include "serve/tray.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Protocol default when the client omits max_tokens. Engine independently
// clamps the request to its effective context capacity.
inline constexpr int kDefaultMaxTokens                    = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

struct ServeOptions {
    bool help_requested = false;
    std::string artifact_path;
    std::filesystem::path chat_template_path;
    bool artifact_chat_template = false;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;                          // empty => no auth
    std::optional<std::string> model_id_override; // unset => artifact metadata.name
    std::string request_log_jsonl;                // empty => structured request logging disabled
    std::uint32_t max_context          = product::kDefaultServeMaxContext;
    bool max_context_explicit          = false; // --max-context was given; never lowered to fit
    bool kv_capacity_explicit          = false; // --kv-capacity was given
    KvCapacityPolicy kv_capacity =
        KvCapacityPolicy::explicit_capacity(product::kDefaultServeMaxContext);
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 0;
    std::filesystem::path context_cost_presets;
    std::uint32_t log_stats_interval_ms    = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    KvCacheStorage kv_cache                = product::default_kv_cache();
    bool kv_cache_explicit                 = false;
    SpeculativeOptions speculative         = product::default_speculative();
    std::filesystem::path residual_edit; // --residual-edit FILE (Inkling-2-Mini)
    bool speculative_explicit              = false; // --spec, --draft-tokens or --lm-head-draft given
    ContextCacheOptions context_cache;
    bool enable_vision      = false;
    bool integer_activations = true;  // --no-int8-activations clears it (Qwen families)
    std::optional<int> vision_device; // --vision-device N (Inkling-2-Mini; needs --vision)
    std::optional<int> dspark_device; // --dspark-device N (Inkling-2-Mini)
    DeviceLinkMode device_link = DeviceLinkMode::Auto; // --device-link auto|host|peer (needs --dspark-device)
    std::uint32_t vision_max_item_tokens = kMaximumVisionItemTokens;
    // --vision-idle-seconds (Inkling-2-Mini): unset is the Engine's default for the family.
    std::optional<std::uint32_t> vision_idle_timeout_ms;
    bool use_cuda_graph     = true;
    bool allow_prefix_reuse = true;
    std::optional<bool> enable_thinking;
    std::optional<bool> preserve_thinking;
    std::optional<std::uint32_t> default_thinking_budget;
    // Inkling-2-Mini: the effort of a request that names none (--reasoning-effort). The service
    // fills in medium for that family when unset; other families refuse the flag.
    std::optional<product::ReasoningEffortSetting> default_reasoning_effort;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    bool tray              = Tray::supported; // notification-area icon linking to /dashboard
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    bool greedy                 = false; // --greedy: force temperature 0 (exact argmax)
    product::LogLevel log_level = product::LogLevel::Info;

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name);
std::string serve_usage_text(const char* argv0);

} // namespace ninfer::serve
