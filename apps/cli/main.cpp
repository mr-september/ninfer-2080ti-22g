#include "core/os.h"
#include "options.h"
#include "product/artifact_family.h"
#include "product/context_fit.h"
#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"
#include "product/logging/startup_log.h"
#include "product/prompt_input/prompt_input.h"
#include "product/reasoning_effort.h"
#include "product/speculative_options.h"

#include "ninfer/engine.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>

#include <spdlog/logger.h>

namespace {

std::string format_seconds(double seconds) {
    return ninfer::product::format_pretty_duration(seconds);
}

std::string format_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) { return "n/a"; }
    return ninfer::product::format_pretty_rate(tokens / seconds, "tok");
}

std::string format_percent(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) { return "n/a"; }
    return ninfer::product::format_pretty_percent(static_cast<double>(numerator) /
                                                  static_cast<double>(denominator));
}

std::string format_bytes(std::uint64_t bytes) {
    return ninfer::product::format_pretty_bytes(bytes);
}

std::string format_arena_used(const ninfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_arena_peak(const ninfer::ArenaMemorySummary& arena) {
    return format_bytes(arena.peak_used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_sampling(const ninfer::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0F) { return "greedy (temperature 0)"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << "temp=" << sampling.temperature
           << " top_p=" << sampling.top_p << " top_k=" << sampling.top_k
           << " min_p=" << sampling.min_p << " presence=" << sampling.presence_penalty
           << " freq=" << sampling.frequency_penalty << " seed=" << sampling.seed;
    return output.str();
}

std::string format_finish(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::None:
        return "none";
    case ninfer::FinishReason::OutputLimit:
        return "output-limit";
    case ninfer::FinishReason::ContextCapacity:
        return "context-capacity";
    case ninfer::FinishReason::StopToken:
        return "stop-token";
    case ninfer::FinishReason::StopString:
        return "stop-string";
    case ninfer::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

std::string format_kv_cache(ninfer::KvCacheStorage storage) {
    switch (storage) {
    case ninfer::KvCacheStorage::BFloat16:
        return "bf16";
    case ninfer::KvCacheStorage::Int8Group64:
        return "int8-group64";
    case ninfer::KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-row256";
    case ninfer::KvCacheStorage::Mxfp8:
        return "mxfp8";
    }
    return "unknown";
}

std::string format_kv_capacity_mode(ninfer::KvCapacityMode mode) {
    return mode == ninfer::KvCapacityMode::Automatic ? "auto" : "explicit";
}

void print_stage(std::string_view group, std::string_view detail, double seconds) {
    std::cerr << std::left << std::setw(12) << group << std::setw(26) << detail << std::right
              << std::setw(12) << format_seconds(seconds) << '\n';
}

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(12) << "summary" << std::setw(26) << label << value << '\n';
}

class StreamingSink final : public ninfer::OutputSink {
public:
    void start(ninfer::GenerationStart) override {}

    void progress(ninfer::PromptProgress) override {}

    void timing(ninfer::GenerationTimingObservation) override {}

    void publish(ninfer::OutputEvent event) override {
        if (const auto* call = std::get_if<ninfer::ToolCallStart>(&event)) {
            if (content_seen_ && !content_ends_in_newline_) std::cout << '\n';
            std::cout << "{\"name\":\"" << call->name << "\",\"arguments\":";
            content_seen_            = true;
            content_ends_in_newline_ = false;
        } else if (const auto* args = std::get_if<ninfer::ToolArgumentsDelta>(&event)) {
            std::cout << args->text;
        } else if (const auto* end = std::get_if<ninfer::ToolCallEnd>(&event)) {
            if (end->status == ninfer::ToolCallStatus::Complete)
                std::cout << '}';
            else
                std::cerr << "\nTool call interrupted; arguments are incomplete.\n";
            std::cout << '\n';
            content_ends_in_newline_ = true;
        } else {
            publish_text(std::get<ninfer::OutputDelta>(std::move(event)));
        }
        std::cout.flush();
    }

    void publish_text(ninfer::OutputDelta delta) {
        std::ostream& output =
            delta.channel == ninfer::OutputChannel::Reasoning ? std::cerr : std::cout;
        output << delta.text;
        output.flush();
        if (delta.channel == ninfer::OutputChannel::Reasoning) {
            reasoning_seen_ = reasoning_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { reasoning_ends_in_newline_ = delta.text.back() == '\n'; }
        } else {
            content_seen_ = content_seen_ || !delta.text.empty();
            if (!delta.text.empty()) { content_ends_in_newline_ = delta.text.back() == '\n'; }
        }
    }

    void finish_streams(bool successful = true) {
        if (finished_) { return; }
        finished_ = true;
        if ((successful && !content_seen_) || (content_seen_ && !content_ends_in_newline_)) {
            std::cout << '\n';
        }
        std::cout.flush();
        if (reasoning_seen_ && !reasoning_ends_in_newline_) { std::cerr << '\n'; }
    }

private:
    bool content_seen_              = false;
    bool content_ends_in_newline_   = false;
    bool reasoning_seen_            = false;
    bool reasoning_ends_in_newline_ = false;
    bool finished_                  = false;
};

void print_generation_summary(const ninfer::GenerationResult& result,
                              const ninfer::ResolvedSamplingParameters& sampling,
                              const ninfer::MemorySummary& memory) {
    print_stage("prepare", "request preparation", result.timings.prepare_seconds);
    print_stage("generate", "vision", result.timings.vision_seconds);
    print_stage("generate", "text prefill", result.timings.prefill_seconds);
    print_stage("generate", "decode", result.timings.decode_seconds);
    print_stage("generate", "total", result.timings.total_seconds);

    const std::size_t generated = result.generated_token_ids.size();
    const std::size_t decoded   = generated == 0 ? 0 : generated - 1;
    const double model_seconds  = result.timings.vision_seconds + result.timings.prefill_seconds +
                                 result.timings.decode_seconds;
    print_metric("sampling", format_sampling(sampling));
    print_metric("finish reason", format_finish(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("generated tokens", std::to_string(generated));
    if (result.thinking.configured_budget) {
        print_metric("thinking budget", std::to_string(*result.thinking.configured_budget));
        print_metric("model thinking tokens",
                     std::to_string(result.thinking.model_thinking_tokens));
        print_metric("thinking control tokens", std::to_string(result.thinking.injected_tokens));
        print_metric("thinking control", result.thinking.applied ? "applied" : "not applied");
    }
    print_metric("model elapsed", format_seconds(model_seconds));
    print_metric("prefill speed", format_rate(static_cast<double>(result.prompt.prompt_tokens),
                                              result.timings.prefill_seconds));
    print_metric("decode speed",
                 format_rate(static_cast<double>(decoded), result.timings.decode_seconds));
    print_metric("throughput (overall)",
                 format_rate(static_cast<double>(generated), model_seconds));

    const std::uint64_t reserved =
        static_cast<std::uint64_t>(memory.weights.capacity_bytes) +
        memory.runtime_reservation_bytes +
        memory.cuda_graph.value_or(ninfer::GraphMemorySummary{}).rebuild_estimate_bytes +
        static_cast<std::size_t>(std::max<std::int64_t>(0, memory.startup_retained_bytes));
    print_metric("device", std::to_string(memory.device));
    print_metric("max context", std::to_string(memory.max_context));
    print_metric("prefill chunk", std::to_string(memory.prefill_chunk));
    print_metric("device budget", format_bytes(memory.device_budget_bytes));
    print_metric("KV capacity policy", format_kv_capacity_mode(memory.kv_capacity_mode));
    print_metric("KV capacity", std::to_string(memory.kv_capacity));
    print_metric("KV page groups", std::to_string(memory.kv_capacity_page_groups) + " / " +
                                       std::to_string(memory.kv_capacity_max_page_groups));
    print_metric("gpu weights used", format_arena_used(memory.weights));
    if (memory.moe) {
        print_metric("expert Host weights", format_bytes(memory.moe->host_weights_bytes));
        print_metric("expert GPU cache", format_bytes(memory.moe->cache_bytes));
        print_metric("expert fixed", format_bytes(memory.moe->fixed_bytes));
        print_metric("expert windows", format_bytes(memory.moe->window_bytes));
        print_metric("expert cache used", format_bytes(memory.moe->used_bytes));
        print_metric("expert cache target", format_bytes(memory.moe->target_bytes));
        print_metric("expert cache ready", format_bytes(memory.moe->ready_bytes));
        print_metric("expert CPU workers", std::to_string(memory.moe->cpu_workers));
    }
    print_metric("gpu sequence used", format_arena_used(memory.sequence));
    print_metric("kv cache dtype", format_kv_cache(memory.kv_cache));
    print_metric("kv cache payload", format_bytes(memory.kv_payload_bytes));
    print_metric("gpu workspace peak", format_arena_peak(memory.workspace));
    if (memory.vision_residency) {
        const ninfer::VisionResidencySummary& vision = *memory.vision_residency;
        print_metric("vision tower", vision.always_resident ? "resident from startup"
                                     : vision.resident     ? "loaded for this request"
                                                           : "not loaded");
        print_metric("vision weights", format_bytes(vision.weights_bytes));
        print_metric("vision scratch (largest image)", format_bytes(vision.scratch_bytes));
        print_metric("vision reserved at startup", format_bytes(vision.reserved_bytes));
        if (vision.loads != 0) {
            print_metric("vision weights load", format_seconds(vision.last_load_seconds));
        }
    }
    print_metric("runtime reservation", format_bytes(memory.runtime_reservation_bytes));
    print_metric("free after weights", format_bytes(memory.available_after_weights_bytes));
    print_metric("free after startup", format_bytes(memory.available_after_startup_bytes));
    print_metric("KV capacity headroom", format_bytes(memory.kv_capacity_headroom_bytes));
    print_metric("planned slack", format_bytes(memory.planned_slack_bytes));
    if (memory.cuda_graph) {
        print_metric("graph rebuild estimate",
                     format_bytes(memory.cuda_graph->rebuild_estimate_bytes));
        print_metric("graph prepare increment",
                     std::to_string(memory.cuda_graph->preparation_increment_bytes) + " B");
        print_metric("graph calibration growth",
                     std::to_string(memory.cuda_graph->calibration_increment_bytes) + " B");
        print_metric("graph calibration retained",
                     std::to_string(memory.cuda_graph->calibration_retained_bytes) + " B");
    }
    print_metric("startup retained", std::to_string(memory.startup_retained_bytes) + " B");
    print_metric("planned device total", format_bytes(reserved));
    if (!memory.sidecar_devices.empty()) {
        print_metric("main device", std::to_string(memory.device) + " (" + memory.main_device_name +
                                        ", " + memory.main_device_pci_bus_id + ")");
        for (const ninfer::SidecarDeviceSummary& sidecar : memory.sidecar_devices) {
            const std::string tag = "device " + std::to_string(sidecar.device);
            print_metric(tag, sidecar.name + ", " + sidecar.pci_bus_id + ": " + sidecar.components);
            print_metric(tag + " budget", format_bytes(sidecar.device_budget_bytes));
            print_metric(tag + " reserved", format_bytes(sidecar.reserved_bytes));
            print_metric(tag + " on demand", format_bytes(sidecar.on_demand_bytes));
            print_metric(tag + " headroom", format_bytes(sidecar.kv_capacity_headroom_bytes));
            print_metric(tag + " slack", format_bytes(sidecar.planned_slack_bytes));
            print_metric(tag + " free",
                         format_bytes(sidecar.available_after_startup_bytes));
        }
    }
    if (memory.device_link) {
        const ninfer::DeviceLinkSummary& link = *memory.device_link;
        const std::string tag = "link " + std::to_string(link.from_device) + "->" +
                                std::to_string(link.to_device);
        print_metric(tag, link.backend + " (--device-link " + link.requested + "): " + link.reason);
        print_metric(tag + " rtt",
                     "host-staged " + std::to_string(std::llround(link.host_round_trip_us)) + " us, peer " +
                         (link.peer_round_trip_us > 0
                              ? std::to_string(std::llround(link.peer_round_trip_us)) + " us"
                              : std::string("not available")) +
                         ", " + std::to_string(link.probe_bytes) + " B each way");
        print_metric(tag + " per round", format_bytes(link.bytes_per_round));
        print_metric(tag + " slots", format_bytes(link.export_bytes) + " on device " +
                                         std::to_string(link.from_device) + ", " +
                                         format_bytes(link.pinned_host_bytes) + " pinned host");
    }

    const ninfer::SpeculativeStats& speculative = result.speculative;
    if (speculative.enabled) {
        const std::string backend = ninfer::product::speculative_backend_name(speculative.backend);
        print_metric(backend + " draft window", std::to_string(speculative.draft_window));
        print_metric(backend + " rounds", std::to_string(speculative.rounds));
        print_metric(backend + " fallback steps", std::to_string(speculative.fallback_steps));
        print_metric(backend + " drafted tokens", std::to_string(speculative.drafted_tokens));
        print_metric(backend + " accepted tokens", std::to_string(speculative.accepted_tokens));
        print_metric(backend + " acceptance rate",
                     format_percent(speculative.accepted_tokens, speculative.drafted_tokens));
        if (speculative.rounds != 0) {
            std::ostringstream length;
            length << std::fixed << std::setprecision(2)
                   << 1.0 + static_cast<double>(speculative.accepted_tokens) /
                                static_cast<double>(speculative.rounds)
                   << " tok/round";
            print_metric(backend + " acceptance length", length.str());
        }
        if (!speculative.accepted_per_position.empty()) {
            std::ostringstream positions;
            for (std::size_t i = 0; i < speculative.accepted_per_position.size(); ++i) {
                if (i != 0) { positions << ','; }
                positions << speculative.accepted_per_position[i];
            }
            print_metric(backend + " accepted by pos", positions.str());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    ninfer::os::init_console();
    ninfer::cli::Options cli;
    try {
        cli = ninfer::cli::parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << ninfer::cli::usage_text(argv[0]);
        return 1;
    }
    if (cli.help_requested) {
        std::cout << ninfer::cli::usage_text(argv[0]);
        return 0;
    }

    ninfer::product::LoggingRuntime logging(
        {.logger_name  = "ninfer",
         .level        = cli.log_level,
         .presentation = ninfer::product::LogPresentation::Tool});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
    ninfer::product::StartupLogRenderer startup_log(logging);

    try {
        const bool inkling2 = ninfer::product::artifact_architecture(cli.artifact_path) ==
                              ninfer::models::Architecture::Inkling2;

        ninfer::PromptInput input =
            cli.messages_path.empty()
                ? ninfer::product::prompt_from_text(cli.prompt, cli.enable_thinking)
                : ninfer::product::prompt_from_messages(cli.messages_path, cli.enable_thinking,
                                                        cli.enable_vision);
        ninfer::product::attach_images(input, cli.image_sources);
        input.options.reasoning_effort = cli.reasoning_effort;
        if (cli.reasoning_effort_number && *cli.reasoning_effort_number != 0.0) {
            if (!inkling2) {
                throw std::invalid_argument(
                    "a numeric --reasoning-effort applies to Inkling-2-Mini artifacts only");
            }
            std::ostringstream kwargs;
            kwargs << "{\"reasoning_effort\":" << std::setprecision(15)
                   << *cli.reasoning_effort_number << '}';
            input.options.chat_template_kwargs_json = kwargs.str();
        } else if (inkling2 && !cli.reasoning_effort && cli.enable_thinking != false) {
            input.options.reasoning_effort = ninfer::product::kDefaultInklingReasoningEffort;
        }

        ninfer::RequestOptions request;
        if (cli.json_object)
            request.constraint = ninfer::OutputConstraint::json_object();
        else if (cli.regex)
            request.constraint = ninfer::OutputConstraint::regex(*cli.regex);
        else if (!cli.choices.empty())
            request.constraint = ninfer::OutputConstraint::choice(cli.choices);
        else if (!cli.grammar_path.empty() || !cli.json_schema_path.empty()) {
            const auto& path = cli.grammar_path.empty() ? cli.json_schema_path : cli.grammar_path;
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::invalid_argument("cannot open constraint file: " + path.string());
            std::string source(std::istreambuf_iterator<char>(file), {});
            if (file.bad()) throw std::runtime_error("failed to read constraint file");
            request.constraint = cli.grammar_path.empty()
                                     ? ninfer::OutputConstraint::json_schema(std::move(source))
                                     : ninfer::OutputConstraint::grammar(std::move(source));
        }
        request.execution.sampling                = cli.sampling;
        request.execution.requested_output_tokens = cli.max_new;
        request.execution.thinking.budget         = cli.thinking_budget;
        request.stop.token_ids                    = cli.stop_token_ids;
        request.stop.strings                      = cli.stop_strings;
        request.output.raw                        = cli.raw_output;

        ninfer::EngineOptions engine_options;
        engine_options.artifact_path      = cli.artifact_path;
        // Inkling-2 has its own chat template and its own drafter: unless a flag chose otherwise,
        // it takes the artifact's template and speculates with its DSpark drafter when it has one.
        ninfer::product::select_chat_template(
            engine_options, cli.chat_template_path,
            cli.artifact_chat_template || (inkling2 && cli.chat_template_path.empty()));
        engine_options.device             = cli.device;
        engine_options.max_context        = cli.max_context;
        engine_options.kv_capacity        = cli.kv_capacity;
        engine_options.prefill_chunk      = cli.prefill_chunk;
        engine_options.kv_cache           = cli.kv_cache;
        engine_options.kv_cache_explicit  = cli.kv_cache_explicit;
        engine_options.speculative = ninfer::product::resolve_speculative(
            cli.artifact_path, cli.speculative, cli.speculative_explicit);
        engine_options.residual_edit      = cli.residual_edit;
        engine_options.integer_activations = cli.integer_activations;
        engine_options.enable_vision      = cli.enable_vision;
        engine_options.vision_device      = cli.vision_device;
        engine_options.dspark_device      = cli.dspark_device;
        engine_options.device_link        = cli.device_link;
        engine_options.vision_max_item_tokens = cli.vision_max_item_tokens;
        engine_options.use_cuda_graph     = cli.use_cuda_graph;
        // One CLI invocation owns exactly one request and needs neither history nor pause
        // storage, so select those resource capacities explicitly.
        engine_options.context_cache.enabled             = false;
        engine_options.context_cache.device_state_slots  = 0;
        engine_options.context_cache.host_capacity_bytes = 0;
        engine_options.startup_observer                  = startup_log.observer();

        const std::uint32_t requested_context = engine_options.max_context;
        const auto engine_owner               = ninfer::product::start_fitting_context(
            engine_options.max_context, engine_options.kv_capacity, cli.max_context_explicit,
            cli.kv_capacity_explicit, [&] { return std::make_unique<ninfer::Engine>(engine_options); });
        ninfer::Engine& engine = *engine_owner;
        if (engine_options.max_context != requested_context) {
            std::cerr << "max-context reduced to " << engine_options.max_context
                      << " to fit free VRAM (pass --max-context to choose one)\n";
        }
        startup_log.engine_ready(engine.load_summary());
        engine.reset_memory_peaks();

        ninfer::PreparedPrompt prompt = engine.prepare(std::move(input));

        StreamingSink sink;
        ninfer::GenerationHandle generation = engine.submit(std::move(prompt), std::move(request),
                                                            ninfer::OutputConsumerMode::Streaming);
        const ninfer::ResolvedSamplingParameters sampling = generation.resolved_sampling();
        ninfer::GenerationResult result;
        try {
            result = generation.wait(&sink);
            sink.finish_streams();
        } catch (...) {
            sink.finish_streams(false);
            throw;
        }

        std::cerr << "phase       detail                      elapsed/progress\n";
        if (cli.print_token_ids) {
            std::cerr << std::left << std::setw(12) << "tokens" << std::setw(26) << "generated ids";
            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                if (i != 0) { std::cerr << ' '; }
                std::cerr << result.generated_token_ids[i];
            }
            std::cerr << '\n';
        }
        print_generation_summary(result, sampling, engine.memory_summary());
        return 0;
    } catch (const std::exception& error) {
        logger->error("{}", ninfer::product::format_pretty_text(error.what()));
        return 1;
    }
}
