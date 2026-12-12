#include "runtime/engine/model_construction.h"
#include "core/platform.h"
#include "runtime/engine/model_startup.h"
#include "models/inkling2/startup.h"
#include "models/qwen3_5/startup.h"
#include "models/qwen3_5/measurement.h"
#include "models/qwen4_exp/startup.h"

#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.enable_vision && (options.vision_max_item_tokens < kMinimumVisionItemTokens ||
                                  options.vision_max_item_tokens > kMaximumVisionItemTokens)) {
        throw std::invalid_argument("Engine vision_max_item_tokens must be in [256,16384]");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

std::size_t device_budget(std::size_t available) {
    return limit_from_environment("NINFER_VRAM_BUDGET_MIB", available);
}

} // namespace

void resolve_component_devices(EngineOptions& options, models::Architecture architecture) {
    if (!options.vision_device && !options.dspark_device) {
        if (options.device_link != DeviceLinkMode::Auto) {
            throw std::invalid_argument(
                "--device-link host|peer requires --dspark-device N with N other than --device");
        }
        return;
    }
    if (architecture != models::Architecture::Inkling2) {
        throw std::invalid_argument(
            "--vision-device and --dspark-device apply to Inkling-2-Mini artifacts only");
    }
    if (options.vision_device && !options.enable_vision) {
        throw std::invalid_argument("--vision-device requires --vision");
    }
    if (options.dspark_device && options.speculative.backend != SpeculativeBackend::DSpark) {
        throw std::invalid_argument(
            "--dspark-device requires --spec dspark (the default when the artifact carries the "
            "drafter)");
    }
    const auto resolve = [&](std::optional<int>& device, const char* role) {
        if (!device) return;
        const DeviceDescription description = describe_device(*device, role);
        if (description.compute_major != 7 || description.compute_minor != 5) {
            throw std::invalid_argument(
                std::string(role) + " " + std::to_string(*device) + ": " + description.name + " (" +
                description.pci_bus_id + ") has compute capability " +
                std::to_string(description.compute_major) + "." +
                std::to_string(description.compute_minor) + "; this build targets sm_75 only");
        }
        if (*device == options.device) device.reset(); // the main device: local placement
    };
    resolve(options.vision_device, "--vision-device");
    resolve(options.dspark_device, "--dspark-device");
    if (options.device_link != DeviceLinkMode::Auto && !options.dspark_device) {
        throw std::invalid_argument(
            "--device-link host|peer requires --dspark-device N with N other than --device");
    }
}

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.kv_capacity          = KvCapacityPolicy::explicit_capacity(options.max_context);
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        options.context_cache        = ContextCacheOptions{
                   .enabled = false, .device_state_slots = 0, .host_capacity_bytes = 0};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,8]");
    }

    ContextCacheOptions& cache = options.context_cache;
    const std::uint32_t concurrency = options.max_concurrency;
    cache.device_state_slots        = cache.device_state_slots.value_or(concurrency);
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
    return options;
}

ConstructedModel construct_model(EngineOptions& options, DeviceContext& device) {
    validate_options(options);
    const auto start   = Clock::now();
    const auto initial = device_memory_snapshot(device.device());
    const auto limit   = device_budget(initial.free_bytes);
    const auto headroom =
        std::max(kDefaultKvCapacityHeadroomBytes, options.kv_capacity.automatic_headroom_bytes);
    StartupMemoryBudget budget(initial, limit, headroom);
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path);
    if (options.speculative.proposal_head == ProposalHead::Auto) {
        const bool available = options.purpose == EnginePurpose::Generation &&
                               options.speculative.backend != SpeculativeBackend::None &&
                               reader.directory().component("text").proposal.has_value();
        options.speculative.proposal_head =
            available ? ProposalHead::Optimized : ProposalHead::Full;
    }
    inspect.complete();
    const auto architecture = models::resolve_architecture(reader.directory());
    if (!options.residual_edit.empty() && architecture != models::Architecture::Inkling2) {
        throw std::invalid_argument("--residual-edit applies to Inkling-2-Mini artifacts only");
    }
    if (options.integer_activations && architecture == models::Architecture::Inkling2) {
        throw std::invalid_argument("integer activations apply to the Qwen families only");
    }
    if (options.kv_cache == KvCacheStorage::Mxfp8 && architecture != models::Architecture::Inkling2) {
        throw std::invalid_argument("--kv-dtype mxfp8 applies to Inkling-2-Mini artifacts only");
    }
    resolve_component_devices(options, architecture);
    // Only Inkling-2-Mini can put its vision tower off the device; the Qwen families keep theirs.
    if (architecture == models::Architecture::Inkling2) {
        options.vision_idle_timeout_ms =
            options.vision_idle_timeout_ms.value_or(kDefaultVisionIdleTimeoutMs);
    } else {
        if (options.vision_idle_timeout_ms.value_or(0) != 0) {
            throw std::invalid_argument(
                "a vision idle timeout applies to Inkling-2-Mini artifacts only: the Qwen families "
                "keep the vision tower on the device");
        }
        options.vision_idle_timeout_ms = 0;
    }
    switch (architecture) {
    case models::Architecture::Qwen4Exp: {
        auto built =
            detail::build_model<models::qwen4_exp::Startup>(reader, options, device, budget, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Inkling2: {
        // The family has no context cache: its Program binds one sequence synchronously and keeps
        // no Host context, snapshot or extra state. The cache capacities normalized above are for
        // families that own one, so they are cleared here, before anything is sized from them. What
        // `enabled` selects is the Program's own prefix checkpoint (the sequence that last ran, which a
        // prompt that starts with it continues from). The host capacity, when given,
        // sizes the host memory it spills prefixes into (unset: 8 GiB reduced to fit the machine).
        options.context_cache = ContextCacheOptions{.enabled             = options.context_cache.enabled,
                                                    .device_state_slots  = 0,
                                                    .host_capacity_bytes = options.context_cache.host_capacity_bytes};
        // Full-attention visits store KV as MXFP8 (the default) or INT8 (--kv-dtype int8), and the
        // decode graph is the executor's own (off only under its INK2_NO_GRAPHS): the normalized
        // options state what runs.
        if (options.kv_cache_explicit) {
            if (options.kv_cache != KvCacheStorage::Mxfp8 &&
                options.kv_cache != KvCacheStorage::Int8Group64) {
                throw std::invalid_argument(
                    "Inkling-2-Mini supports --kv-dtype mxfp8 or int8");
            }
        } else {
            options.kv_cache = KvCacheStorage::Mxfp8;
        }
        options.use_cuda_graph = std::getenv("INK2_NO_GRAPHS") == nullptr;
        auto built =
            detail::build_model<models::inkling2::Startup>(reader, options, device, budget, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Qwen3_5:
    case models::Architecture::Qwen3_5Moe: {
        auto built =
            detail::build_model<models::qwen3_5::Startup>(reader, options, device, budget, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    }
    throw std::logic_error("architecture has no Engine construction route");
}

} // namespace ninfer::runtime
