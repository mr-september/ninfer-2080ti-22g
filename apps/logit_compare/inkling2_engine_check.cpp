// inkling2_engine_check: the public Engine on Inkling-2-Mini against the Executor driven directly.
//
//   engine  <artifact> <prompts.json> <out.json> [--max-context N] [--corpus ids] [--repeat N]
//   direct  <artifact> <prompts.json> <out.json> [--max-context N] [--corpus ids] [--repeat N]
//                                                [--decode-only]
//   scenarios <artifact> <out.json> [--max-context N]
//
// engine takes --dspark (the DSpark drafter, 3 drafts; --dspark-device N puts it on device N) and --no-reuse (no prefix checkpoint). A prompt with
// "splits": [N, ...] makes `direct` end a prefill call at each N, as the Engine does when a request continues
// from the checkpoint a request of exactly N tokens left: its output ids equal that Engine request's.
//
// <prompts.json> is an array of {"name", "user", "max_new"} (a one-message chat rendered by the
// artifact's chat template) or {"name", "tokens", "max_new"} (the first `tokens` ids of --corpus).
// Both modes decode greedily and stop after the stop token or `max_new` tokens, so their output
// ids are comparable. `direct` runs Executor::prefill in chunks of the Program's size and then
// decode_step (the Program's sequence); with --decode-only it feeds the prompt through decode_step
// too. Two processes, never two models in one: the weights take most of the card.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/common/qwen/frontend/thinking_guidance.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/resources.h"
#include "models/inkling2/load.h"
#include "models/inkling2/program/program.h"
#include "ninfer/engine.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace ink  = ninfer::models::inkling2;
namespace exec = ink::execution;
using Json     = nlohmann::json;
using Clock    = std::chrono::steady_clock;

constexpr ninfer::TokenId kStopToken = 200006;

struct Prompt {
    std::string name;
    std::string user;
    std::uint32_t tokens  = 0;
    std::uint32_t max_new = 0;
    std::vector<std::uint32_t> splits; // prefill call boundaries in `direct`, besides the chunk size
};

struct Args {
    std::string mode, artifact, input, output, corpus;
    std::uint32_t max_context = 4096;
    int repeat                = 1;
    bool decode_only          = false;
    bool dspark               = false;
    bool no_reuse             = false;
    int dspark_device         = -1;
};

Json read_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return Json::parse(in);
}

void write_json(const std::string& path, const Json& value) {
    std::ofstream out(path);
    out << value.dump(1) << '\n';
}

std::vector<Prompt> read_prompts(const std::string& path) {
    std::vector<Prompt> out;
    for (const auto& item : read_json(path)) {
        Prompt p;
        p.name    = item.at("name");
        p.user    = item.value("user", "");
        p.tokens  = item.value("tokens", 0U);
        p.max_new = item.at("max_new");
        p.splits  = item.value("splits", std::vector<std::uint32_t>{});
        out.push_back(std::move(p));
    }
    return out;
}

std::vector<ninfer::TokenId> read_ids(const std::string& path, std::uint32_t count) {
    std::ifstream in(path);
    std::vector<ninfer::TokenId> ids;
    for (long long id; ids.size() < count && in >> id;) { ids.push_back(ninfer::TokenId(id)); }
    if (ids.size() < count) { throw std::runtime_error("corpus is shorter than the prompt"); }
    return ids;
}

ninfer::PromptInput chat_input(const std::string& user) {
    ninfer::PromptInput input;
    input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = user}}});
    return input;
}

const char* finish_name(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::None: return "none";
    case ninfer::FinishReason::OutputLimit: return "output-limit";
    case ninfer::FinishReason::ContextCapacity: return "context-capacity";
    case ninfer::FinishReason::StopToken: return "stop-token";
    case ninfer::FinishReason::StopString: return "stop-string";
    case ninfer::FinishReason::Cancelled: return "cancelled";
    }
    return "?";
}

// The prompt ids the Engine's own Frontend produces for a chat, from the artifact's resources.
struct PromptIds {
    explicit PromptIds(const std::string& artifact, std::uint32_t max_context)
        : reader(artifact), plan(ink::plan_load(reader)),
          frontend(ink::make_frontend(plan.resources(), {.max_context = max_context},
                                      ink::sampling_defaults(plan.resources().generation_config_json))) {}

    std::vector<ninfer::TokenId> ids(const Prompt& prompt, const std::vector<ninfer::TokenId>& corpus) const {
        if (prompt.tokens != 0) {
            return {corpus.begin(), corpus.begin() + prompt.tokens};
        }
        const auto prepared = frontend.prepare(chat_input(prompt.user));
        return ink::PreparedPromptAccess::view(prepared).token_ids;
    }

    ninfer::artifact::Reader reader;
    ink::LoadPlan plan;
    ink::Frontend frontend;
};

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values.empty() ? 0.0 : values[values.size() / 2];
}

int run_engine(const Args& args) {
    const auto prompts = read_prompts(args.input);
    std::vector<ninfer::TokenId> corpus;
    for (const auto& p : prompts) {
        if (p.tokens != 0 && corpus.size() < p.tokens) { corpus = read_ids(args.corpus, p.tokens); }
    }
    const PromptIds frontend(args.artifact, args.max_context);
    ninfer::EngineOptions options;
    options.artifact_path = args.artifact;
    options.max_context   = args.max_context;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(args.max_context);
    if (args.dspark) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DSpark;
        options.speculative.draft_tokens = 3;
        if (args.dspark_device >= 0) { options.dspark_device = args.dspark_device; }
    }
    options.context_cache.enabled = !args.no_reuse;
    Json report           = Json::array();
    ninfer::Engine engine(options);
    for (const auto& p : prompts) {
        for (int run = 0; run < args.repeat; ++run) {
            ninfer::PreparedPrompt prompt = p.tokens != 0 ? engine.prepare_tokens(frontend.ids(p, corpus), !args.no_reuse)
                                                           : engine.prepare(chat_input(p.user));
            ninfer::RequestOptions request;
            request.execution.sampling.temperature       = 0.0F;
            request.execution.requested_output_tokens    = p.max_new;
            const auto submitted = Clock::now();
            const auto result    = engine.generate(std::move(prompt), request);
            const double wall    = std::chrono::duration<double>(Clock::now() - submitted).count();
            Json item;
            item["name"]            = p.name;
            item["run"]             = run;
            item["prompt_tokens"]   = result.prompt.prompt_tokens;
            item["prompt_ids"]      = frontend.ids(p, corpus);
            item["ids"]             = result.generated_token_ids;
            item["finish"]          = finish_name(result.finish_reason);
            item["reused_prompt_tokens"] = result.reused_prompt_tokens;
            item["computed_prefill_tokens"] = result.computed_prefill_tokens;
            item["speculative_rounds"]   = result.speculative.rounds;
            item["speculative_drafted"]  = result.speculative.drafted_tokens;
            item["speculative_accepted"] = result.speculative.accepted_tokens;
            item["content"]         = result.content;
            item["reasoning"]       = result.reasoning;
            item["prefill_seconds"] = result.timings.prefill_seconds;
            item["decode_seconds"]  = result.timings.decode_seconds;
            item["first_token_seconds"] = result.timings.first_token_seconds;
            item["total_seconds"]   = result.timings.total_seconds;
            item["wall_seconds"]    = wall;
            item["engine_decode_host_exposed"]   = result.engine_timing.decode_host_exposed_seconds;
            item["engine_decode_device_wait"]    = result.engine_timing.decode_device_wait_exposed_seconds;
            item["engine_boundary_exposed"]      = result.engine_timing.engine_boundary_exposed_seconds;
            item["engine_commit_output_exposed"] = result.engine_timing.engine_commit_output_exposed_seconds;
            report.push_back(std::move(item));
            std::fprintf(stderr, "[engine] %s run %d: %zu tokens, %s\n", p.name.c_str(), run,
                         result.generated_token_ids.size(), finish_name(result.finish_reason));
        }
    }
    const auto memory = engine.memory_summary();
    Json out;
    out["runs"]   = std::move(report);
    out["memory"] = {{"max_context", memory.max_context},
                     {"kv_capacity", memory.kv_capacity},
                     {"prefill_chunk", memory.prefill_chunk},
                     {"weights", memory.weights.capacity_bytes},
                     {"sequence", memory.sequence.capacity_bytes},
                     {"workspace", memory.workspace.capacity_bytes},
                     {"runtime_reservation", memory.runtime_reservation_bytes},
                     {"available_after_weights", memory.available_after_weights_bytes},
                     {"available_after_startup", memory.available_after_startup_bytes},
                     {"device_budget", memory.device_budget_bytes},
                     {"planned_slack", memory.planned_slack_bytes}};
    write_json(args.output, out);
    return 0;
}

ninfer::TokenId argmax_logits(const exec::Executor& executor, std::vector<__nv_bfloat16>& host) {
    cudaMemcpy(host.data(), executor.logits(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    int best    = 0;
    float score = -1e30F;
    for (std::size_t i = 0; i < host.size(); ++i) {
        const float value = __bfloat162float(host[i]);
        if (value > score) { score = value; best = int(i); }
    }
    return best;
}

int run_direct(const Args& args) {
    const auto prompts = read_prompts(args.input);
    std::vector<ninfer::TokenId> corpus;
    for (const auto& p : prompts) {
        if (p.tokens != 0 && corpus.size() < p.tokens) { corpus = read_ids(args.corpus, p.tokens); }
    }
    const PromptIds frontend(args.artifact, args.max_context);
    ninfer::DeviceContext device(0);
    device.bind_to_current_thread();
    ninfer::artifact::Reader reader(args.artifact);
    auto plan                   = ink::plan_load(reader);
    const ink::Config config    = plan.config();
    const auto model            = ink::materialize_model(ink::resolve_load(std::move(plan), device.device()), device);
    const std::uint32_t kv      = ((args.max_context + ink::kKvPageTokens - 1) / ink::kKvPageTokens) * ink::kKvPageTokens;
    constexpr std::uint32_t chunk = exec::kPrefillChunk;
    exec::Executor executor(config, model->weight_data(), device, device.stream(), kv, exec::KvEncoding::Mxfp8, chunk);
    std::vector<__nv_bfloat16> host(config.unpadded_vocab_size);
    Json report = Json::array();
    for (const auto& p : prompts) {
        const auto ids = frontend.ids(p, corpus);
        for (int run = 0; run < args.repeat; ++run) {
            auto session = executor.make_session();
            std::vector<std::uint32_t> prompt(ids.begin(), ids.end());
            const auto t0 = Clock::now();
            if (args.decode_only) {
                for (std::size_t i = 0; i < prompt.size(); ++i) { executor.decode_step(*session, prompt[i], std::int64_t(i)); }
            } else {
                for (std::size_t at = 0; at < prompt.size();) {
                    std::size_t end = prompt.size();
                    for (const std::uint32_t split : p.splits) {
                        if (split > at && split < end) { end = split; }
                    }
                    const std::size_t rows = std::min<std::size_t>(chunk, end - at);
                    const bool last        = at + rows == prompt.size();
                    executor.prefill(*session, std::span<const std::uint32_t>(prompt).subspan(at, rows),
                                     std::int64_t(at), last ? exec::kLastRow : rows);
                    device.synchronize();
                    at += rows;
                }
            }
            device.synchronize();
            const double prefill = std::chrono::duration<double>(Clock::now() - t0).count();
            std::vector<ninfer::TokenId> generated;
            std::vector<double> step_ms;
            ninfer::TokenId token = argmax_logits(executor, host);
            generated.push_back(token);
            while (token != kStopToken && generated.size() < p.max_new) {
                const auto s0 = Clock::now();
                executor.decode_step(*session, std::uint32_t(token), std::int64_t(session->length()));
                device.synchronize();
                step_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - s0).count());
                token = argmax_logits(executor, host);
                generated.push_back(token);
            }
            Json item;
            item["name"]            = p.name;
            item["run"]             = run;
            item["prompt_tokens"]   = prompt.size();
            item["prompt_ids"]      = ids;
            item["ids"]             = generated;
            item["prefill_seconds"] = prefill;
            item["decode_ms_median"] = step_ms.size() > 2 ? median({step_ms.begin() + 2, step_ms.end()}) : 0.0;
            item["decode_ms_mean"]   = step_ms.empty() ? 0.0 : [&] { double s = 0; for (double v : step_ms) s += v; return s / double(step_ms.size()); }();
            report.push_back(std::move(item));
            std::fprintf(stderr, "[direct%s] %s run %d: %zu tokens\n", args.decode_only ? " decode-only" : "",
                         p.name.c_str(), run, generated.size());
        }
    }
    Json out;
    out["runs"] = std::move(report);
    write_json(args.output, out);
    return 0;
}

// Stop, truncation, cancellation, reuse, queueing and sampling through the public Engine.
class Collect final : public ninfer::OutputSink {
public:
    explicit Collect(std::atomic<bool>* cancel = nullptr, std::size_t cancel_after = 0)
        : cancel_(cancel), cancel_after_(cancel_after) {}
    void start(ninfer::GenerationStart) override {}
    void progress(ninfer::PromptProgress) override {}
    void timing(ninfer::GenerationTimingObservation) override {}
    void publish(ninfer::OutputEvent event) override {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event)) {
            (delta->channel == ninfer::OutputChannel::Reasoning ? reasoning : content) += delta->text;
            ++deltas;
            if (cancel_ != nullptr && deltas >= cancel_after_) { cancel_->store(true); }
        }
    }
    std::string content, reasoning;
    std::size_t deltas = 0;

private:
    std::atomic<bool>* cancel_;
    std::size_t cancel_after_;
};

int run_scenarios(const Args& args) {
    ninfer::EngineOptions options;
    options.artifact_path = args.artifact;
    options.max_context   = args.max_context;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(args.max_context);
    ninfer::Engine engine(options);
    Json out = Json::object();
    const auto summarize = [](const ninfer::GenerationResult& r) {
        Json j;
        j["finish"]    = finish_name(r.finish_reason);
        j["generated"] = r.generated_token_ids.size();
        j["ids"]       = r.generated_token_ids;
        j["content"]   = r.content;
        j["reasoning_chars"] = r.reasoning.size();
        j["reasoning_tokens"] = r.reasoning_tokens;
        if (r.matched_stop_string) { j["matched_stop_string"] = *r.matched_stop_string; }
        return j;
    };
    const auto request = [](std::uint32_t max_new, float temperature) {
        ninfer::RequestOptions r;
        r.execution.sampling.temperature    = temperature;
        r.execution.requested_output_tokens = max_new;
        return r;
    };
    const std::string count = "Count from 1 to 20, separated by spaces. Output only the numbers.";

    // Greedy twice in one process: the second request reuses the Engine and its Session.
    const auto first  = engine.generate(engine.prepare(chat_input(count)), request(400, 0.0F));
    const auto second = engine.generate(engine.prepare(chat_input(count)), request(400, 0.0F));
    out["greedy_first"]  = summarize(first);
    out["greedy_repeat_equal"] = first.generated_token_ids == second.generated_token_ids;

    // Truncation at the output limit.
    out["truncate_5"] = summarize(engine.generate(engine.prepare(chat_input(count)), request(5, 0.0F)));

    // A stop string on the content channel.
    {
        auto stop = request(400, 0.0F);
        stop.stop.strings.push_back({.text = "10", .channel = ninfer::OutputChannel::Content});
        out["stop_string_10"] = summarize(engine.generate(engine.prepare(chat_input(count)), stop));
    }

    // Cancellation after a few published deltas, streamed; then a normal request in the same Engine.
    {
        std::atomic<bool> cancel{false};
        Collect sink(&cancel, 8);
        const auto cancelled = engine.generate(engine.prepare(chat_input(count)), request(400, 0.0F), &sink,
                                               ninfer::CancellationView([&] { return cancel.load(); }));
        out["cancel_streaming"] = summarize(cancelled);
        out["cancel_streaming"]["deltas_seen"] = sink.deltas;
        const auto after = engine.generate(engine.prepare(chat_input(count)), request(400, 0.0F));
        out["after_cancel_equal_greedy"] = after.generated_token_ids == first.generated_token_ids;
    }
    // Cancellation before admission (handle abandoned) leaves the Engine usable.
    {
        { auto handle = engine.submit(engine.prepare(chat_input(count)), request(400, 0.0F)); }
        const auto after = engine.generate(engine.prepare(chat_input(count)), request(400, 0.0F));
        out["after_abandoned_equal_greedy"] = after.generated_token_ids == first.generated_token_ids;
    }

    // Two submissions queued together: the second waits for the lane.
    {
        auto a = engine.submit(engine.prepare(chat_input(count)), request(400, 0.0F));
        auto b = engine.submit(engine.prepare(chat_input("Say hello in French.")), request(100, 0.0F));
        const auto ra = a.wait();
        const auto rb = b.wait();
        out["queued_a_equal_greedy"] = ra.generated_token_ids == first.generated_token_ids;
        out["queued_b"]              = summarize(rb);
        const auto rb2 = engine.generate(engine.prepare(chat_input("Say hello in French.")), request(100, 0.0F));
        out["queued_b_equal_sequential"] = rb.generated_token_ids == rb2.generated_token_ids;
    }

    // Sampling: the same seed repeats, another seed differs; penalties change a greedy run.
    {
        auto sampled = [&](std::uint64_t seed) {
            auto r = request(60, 0.9F);
            r.execution.sampling.seed = seed;
            return engine.generate(engine.prepare(chat_input("Write one sentence about the sea.")), r);
        };
        const auto s1 = sampled(7), s2 = sampled(7), s3 = sampled(8);
        out["sampling_seed_repeat_equal"] = s1.generated_token_ids == s2.generated_token_ids;
        out["sampling_seed_other_differs"] = s1.generated_token_ids != s3.generated_token_ids;
        auto p = request(60, 0.0F);
        p.execution.sampling.presence_penalty  = 1.5F;
        p.execution.sampling.frequency_penalty = 0.5F;
        const auto plain     = engine.generate(engine.prepare(chat_input("Write one sentence about the sea.")), request(60, 0.0F));
        const auto penalized = engine.generate(engine.prepare(chat_input("Write one sentence about the sea.")), p);
        out["penalty_changes_greedy"] = plain.generated_token_ids != penalized.generated_token_ids;
        auto k = request(60, 0.9F);
        k.execution.sampling.top_k = 1;
        const auto k1 = engine.generate(engine.prepare(chat_input("Write one sentence about the sea.")), k);
        out["top_k_1_equals_greedy"] = k1.generated_token_ids == plain.generated_token_ids;
    }

    // Thinking budgets: the model's thinking is closed with the guidance and `<|end_message|>` once
    // the budget is spent, thinking cannot reopen, and the model answers.
    {
        const auto think = engine.tokenize_text("<|content_thinking|>").at(0);
        const std::string guidance(ninfer::models::qwen::frontend::kEarlyCloseGuidance);
        const auto control = engine.tokenize_text(guidance + "<|end_message|>");
        const std::string question = "Prove that the square root of 2 is irrational.";
        const auto unbudgeted =
            engine.generate(engine.prepare(chat_input(question)), request(300, 0.0F));
        out["budget_none"] = summarize(unbudgeted);
        for (const std::uint32_t budget : {1U, 4U, 24U}) {
            auto r                       = request(300, 0.0F);
            r.execution.thinking.budget  = budget;
            const auto result = engine.generate(engine.prepare(chat_input(question)), r);
            auto j            = summarize(result);
            j.erase("ids");
            const auto& ids = result.generated_token_ids;
            const auto at   = std::search(ids.begin(), ids.end(), control.begin(), control.end());
            j["control_found"] = at != ids.end();
            if (at != ids.end()) {
                const auto first_think = std::find(ids.begin(), ids.end(), think);
                j["model_tokens_before_control"] =
                    first_think == ids.end() ? -1 : (at - first_think) - 1;
                j["thinking_marker_after_control"] =
                    std::find(at + static_cast<std::ptrdiff_t>(control.size()), ids.end(), think) !=
                    ids.end();
            }
            j["stats_budget"]         = result.thinking.configured_budget.value_or(0);
            j["stats_model_tokens"]   = result.thinking.model_thinking_tokens;
            j["stats_injected"]       = result.thinking.injected_tokens;
            j["stats_applied"]        = result.thinking.applied;
            j["control_size"]         = control.size();
            out["budget_" + std::to_string(budget)] = std::move(j);
        }
        // Same budget twice, greedy: identical; and a following unbudgeted request is unchanged.
        auto r                      = request(300, 0.0F);
        r.execution.thinking.budget = 4;
        const auto a = engine.generate(engine.prepare(chat_input(question)), r);
        const auto b = engine.generate(engine.prepare(chat_input(question)), r);
        out["budget_repeat_equal"] = a.generated_token_ids == b.generated_token_ids;
        const auto after = engine.generate(engine.prepare(chat_input(question)), request(300, 0.0F));
        out["budget_after_unbudgeted_equal"] =
            after.generated_token_ids == unbudgeted.generated_token_ids;
        // Penalties count the forced tokens too: the run still completes.
        auto penalized                      = request(300, 0.0F);
        penalized.execution.thinking.budget = 4;
        penalized.execution.sampling.frequency_penalty = 0.3F;
        out["budget_with_penalty"] =
            summarize(engine.generate(engine.prepare(chat_input(question)), penalized));
        // A budget the output limit cannot honor is refused at submission.
        try {
            auto small                  = request(static_cast<std::uint32_t>(control.size()) + 4, 0.0F);
            small.execution.thinking.budget = 4;
            (void)engine.generate(engine.prepare(chat_input(question)), small);
            out["budget_capacity"] = "accepted";
        } catch (const ninfer::RequestError& error) {
            out["budget_capacity"] = error.what();
        }
    }

    // A prompt beyond max_context is refused at preparation, and the Engine stays usable.
    try {
        std::vector<ninfer::TokenId> too_long(args.max_context + 1, 1000);
        (void)engine.prepare_tokens(std::move(too_long), false);
        out["too_long"] = "accepted";
    } catch (const std::exception& error) {
        out["too_long"] = error.what();
    }
    // A prompt that fills the context leaves one output token (effective budget = 1).
    {
        std::vector<ninfer::TokenId> full(args.max_context, 1000);
        const auto r = engine.generate(engine.prepare_tokens(std::move(full), false), request(50, 0.0F));
        out["full_context"] = summarize(r);
    }
    // Unsupported request options are refused with a clear error.
    try {
        auto r = request(10, 0.0F);
        r.constraint = ninfer::OutputConstraint::json_object();
        (void)engine.generate(engine.prepare(chat_input(count)), r);
        out["constraint"] = "accepted";
    } catch (const std::exception& error) {
        out["constraint"] = error.what();
    }
    const auto stats = engine.runtime_stats();
    out["stats"] = {{"generated_tokens", stats.generated_tokens},
                    {"computed_prefill_tokens", stats.computed_prefill_tokens},
                    {"decode_rounds", stats.decode_rounds}};
    write_json(args.output, out);
    return 0;
}

Args parse(int argc, char** argv) {
    if (argc < 4) { throw std::invalid_argument("usage: see the file header"); }
    Args args;
    args.mode     = argv[1];
    args.artifact = argv[2];
    int i         = 3;
    if (args.mode == "scenarios") {
        args.output = argv[i++];
    } else {
        if (argc < 5) { throw std::invalid_argument("usage: see the file header"); }
        args.input  = argv[i++];
        args.output = argv[i++];
    }
    for (; i < argc; ++i) {
        const std::string option = argv[i];
        const auto value         = [&] {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + option); }
            return std::string(argv[++i]);
        };
        if (option == "--max-context") { args.max_context = std::stoul(value()); }
        else if (option == "--corpus") { args.corpus = value(); }
        else if (option == "--repeat") { args.repeat = std::stoi(value()); }
        else if (option == "--decode-only") { args.decode_only = true; }
        else if (option == "--dspark") { args.dspark = true; }
        else if (option == "--no-reuse") { args.no_reuse = true; }
        else if (option == "--dspark-device") { args.dspark_device = std::stoi(value()); }
        else { throw std::invalid_argument("unknown option: " + option); }
    }
    return args;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse(argc, argv);
        if (args.mode == "engine") { return run_engine(args); }
        if (args.mode == "direct") { return run_direct(args); }
        if (args.mode == "scenarios") { return run_scenarios(args); }
        throw std::invalid_argument("mode must be engine, direct or scenarios");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
