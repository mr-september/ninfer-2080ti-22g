// inkling2_ppl: teacher-forced perplexity over a token-id stream through the M3 executor.
//
// Usage: inkling2_ppl <artifact-dir> <ids-file> [--context N] [--stride N] [--output file]
// <ids-file> holds whitespace-separated token ids (no text tokenization here: the pinned
// parity corpus ids are fed directly, so port and donor runs score the identical stream).
// Windowing and scoring mirror apps/perplexity/evaluation.cpp exactly (shared source):
// first window scores tokens[1..context), later windows score only their stride-new suffix,
// each window is an independent sequence scored at LOCAL positions (donor engine.score_tokens
// semantics, ninfer-all apps/perplexity/main.cpp:607).
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/load.h"
#include "../perplexity/evaluation.h"

#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

static void stage(const char* s) { std::fprintf(stderr, "[ppl] %s\n", s); std::fflush(stderr); }

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    try {
    if (argc < 3) {
        std::fprintf(stderr,
                     "usage: inkling2_ppl <artifact-dir> <ids-file> [--context N] [--stride N] "
                     "[--output file]\n");
        return 2;
    }
    const std::filesystem::path artifact = argv[1];
    std::uint32_t context                = 4096;
    std::uint32_t stride                 = 2048;
    std::uint32_t unpadded_override      = 0;
    std::uint64_t cap_targets            = 0;  // 0 = no cap (all windows)
    std::uint64_t trace_targets          = 0;  // print per-target nll for the first N
    std::string output;
    bool mxfp8_kv = false;  // --kv-dtype mxfp8: the release's KV format on full-attention visits
    std::uint64_t fingerprint_steps = 0;  // --fingerprint N: hash the logits of N decode steps, then exit
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        const auto value         = [&] {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + option); }
            return std::string(argv[++i]);
        };
        if (option == "--context") { context = std::stoul(value()); }
        else if (option == "--stride") { stride = std::stoul(value()); }
        else if (option == "--unpadded-vocab") { unpadded_override = std::stoul(value()); }
        else if (option == "--cap-targets") { cap_targets = std::stoull(value()); }
        else if (option == "--trace") { trace_targets = std::stoull(value()); }
        else if (option == "--kv-dtype") {
            const std::string dtype = value();
            if (dtype == "mxfp8") { mxfp8_kv = true; }
            else if (dtype != "f16") { throw std::invalid_argument("--kv-dtype must be f16 or mxfp8"); }
        }
        else if (option == "--fingerprint") { fingerprint_steps = std::stoull(value()); }
        else if (option == "--output") { output = value(); }
        else { throw std::invalid_argument("unknown option: " + option); }
    }

    std::ifstream in(argv[2]);
    std::vector<std::uint32_t> tokens;
    for (long long t; in >> t;) { tokens.push_back(std::uint32_t(t)); }
    if (tokens.size() < 2) { throw std::invalid_argument("ids stream shorter than two tokens"); }
    const auto windows = perplexity::plan_windows(tokens.size(), context, stride);
    std::fprintf(stderr, "[ppl] %zu tokens | %zu windows | context %u stride %u\n",
                 tokens.size(), windows.size(), context, stride);
    std::fflush(stderr);

    stage("device");
    DeviceContext device(0);
    device.bind_to_current_thread();
    stage("reader");
    artifact::Reader reader(artifact);
    stage("binder/bind");
    // Transient shim: the v3 artifacts predate the converter's unpadded_vocab_size member, so
    // the PPL gate may supply the cut until the artifact is re-converted.
    auto plan = models::inkling2::plan_load(reader, {}, unpadded_override);
    const models::inkling2::Config config = plan.config();
    stage("materialize");
    const auto model = models::inkling2::materialize_model(
        models::inkling2::resolve_load(std::move(plan), device.device()), device);
    stage("executor");
    models::inkling2::execution::Executor executor(config, model->weight_data(), device,
                                                   device.stream(), context, mxfp8_kv);

    // The donor head is cut to the unpadded vocabulary; executor.logits() honors that cut.
    std::vector<__nv_bfloat16> logits(std::size_t(config.unpadded_vocab_size));
    if (fingerprint_steps != 0) {
        // Bit-identity probe for the decode path: FNV-1a over the bf16 logits of each step.
        if (fingerprint_steps > tokens.size() || fingerprint_steps > context) {
            throw std::invalid_argument("--fingerprint exceeds the ids stream or --context");
        }
        auto session           = executor.make_session();
        std::uint64_t hash     = 1469598103934665603ull;
        for (std::uint64_t i = 0; i < fingerprint_steps; ++i) {
            executor.decode_step(*session, tokens[i], std::int64_t(i));
            cudaStreamSynchronize(device.stream());
            cudaMemcpy(logits.data(), executor.logits(), logits.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost);
            const auto* bytes = reinterpret_cast<const unsigned char*>(logits.data());
            for (std::size_t b = 0; b < logits.size() * sizeof(__nv_bfloat16); ++b) {
                hash = (hash ^ bytes[b]) * 1099511628211ull;
            }
        }
        std::printf("fingerprint %016llx steps %llu\n", static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(fingerprint_steps));
        return 0;
    }
    std::vector<float> scores;
    perplexity::ScoreAggregate aggregate;
    struct WindowRow {
        std::size_t index; std::uint32_t first_target; std::size_t input_begin, input_end;
        double mean_nll, ppl; std::uint64_t scored;
    };
    std::vector<WindowRow> windows_out;
    const auto started = std::chrono::steady_clock::now();

    for (std::size_t w = 0; w < windows.size(); ++w) {
        const auto& window = windows[w];
        auto session = executor.make_session();  // independent sequence per window
        scores.clear();
        // Step i consumes tokens[input_begin + i] and its logits predict the global token
        // input_begin + i + 1. The last input token's logits are never used.
        for (std::size_t i = window.input_begin; i + 1 < window.input_end; ++i) {
            executor.decode_step(*session, tokens[i], std::int64_t(i - window.input_begin));
            const std::size_t next = i + 1;
            if (next < window.target_begin || next >= window.target_end) { continue; }
            // Order with the non-blocking compute stream before the host copy (the default
            // stream does NOT synchronize with cudaStreamNonBlocking streams — without this,
            // the copy races the head kernel and reads the PREVIOUS step's logits).
            cudaStreamSynchronize(device.stream());
            cudaMemcpy(logits.data(), executor.logits(), logits.size() * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost);
            float max_logit = -1e30f;
            for (const auto l : logits) { max_logit = std::max(max_logit, __bfloat162float(l)); }
            double sum_exp = 0.0;
            for (const auto l : logits) {
                sum_exp += std::exp(double(__bfloat162float(l)) - double(max_logit));
            }
            const double target = double(__bfloat162float(logits[tokens[next]]));
            const double nll    = -(target - double(max_logit) - std::log(sum_exp));
            if (aggregate.scored_tokens + scores.size() < trace_targets) {
                std::fprintf(stderr, "[trace] target %zu nll %.4f", next, nll);
                // Top-5 (id:logit) so the trace can be compared against the donor distribution.
                std::uint32_t top_id[5] = {0, 0, 0, 0, 0};
                float top_v[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    const float v = __bfloat162float(logits[i]);
                    for (int s = 0; s < 5; ++s) {
                        if (v > top_v[s]) {
                            for (int r = 4; r > s; --r) { top_v[r] = top_v[r - 1]; top_id[r] = top_id[r - 1]; }
                            top_v[s] = v; top_id[s] = static_cast<std::uint32_t>(i);
                            break;
                        }
                    }
                }
                for (int s = 0; s < 5; ++s) { std::fprintf(stderr, " | %u:%.2f", top_id[s], top_v[s]); }
                std::fprintf(stderr, "\n");
            }
            // ScoreAggregate consumes logprobs (evaluation.h contract): push -nll.
            scores.push_back(float(-nll));
            if (cap_targets != 0 && aggregate.scored_tokens + scores.size() >= cap_targets) { break; }
        }
        aggregate.add(scores);
        {
            perplexity::ScoreAggregate per_window;
            per_window.add(scores);
            windows_out.push_back({w, window.first_target, window.input_begin, window.input_end,
                                   per_window.mean_nll(), per_window.ppl(),
                                   per_window.scored_tokens});
        }
        const double done_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::fprintf(stderr,
                     "[ppl] window %zu/%zu | scored %llu tokens | running ppl %.4f | %.0f s\n",
                     w + 1, windows.size(), static_cast<unsigned long long>(aggregate.scored_tokens),
                     aggregate.ppl(), done_seconds);
        std::fflush(stderr);
        if (cap_targets != 0 && aggregate.scored_tokens >= cap_targets) { break; }
    }

    const double mean_nll = aggregate.mean_nll();
    const double ppl      = aggregate.ppl();
    std::printf("ppl %.6f  mean_nll %.6f  scored_tokens %llu\n", ppl, mean_nll,
                static_cast<unsigned long long>(aggregate.scored_tokens));
    if (!output.empty()) {
        std::ofstream out(output, std::ios::trunc);
        out << "{\n  \"ppl\": " << ppl << ",\n  \"mean_nll\": " << mean_nll
            << ",\n  \"scored_tokens\": " << aggregate.scored_tokens << ",\n  \"context\": " << context
            << ",\n  \"stride\": " << stride << ",\n  \"windows\": [";
        for (std::size_t i = 0; i < windows_out.size(); ++i) {
            const auto& r = windows_out[i];
            out << (i ? ", " : "\n    ") << "{\"index\": " << r.index
                << ", \"first_target\": " << r.first_target << ", \"input_begin\": " << r.input_begin
                << ", \"input_end\": " << r.input_end << ", \"mean_nll\": " << r.mean_nll
                << ", \"perplexity\": " << r.ppl << ", \"scored_tokens\": " << r.scored << "}";
        }
        out << (windows_out.empty() ? "" : "\n  ") << "]\n}\n";
    }
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ppl] EXCEPTION: %s\n", e.what());
        return 1;
    }
}
