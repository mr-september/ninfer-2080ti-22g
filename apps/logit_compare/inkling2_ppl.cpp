// inkling2_ppl: teacher-forced perplexity over a token-id stream through the Executor.
//
// Usage: inkling2_ppl <artifact-dir> <ids-file> [--context N] [--stride N] [--output file]
//        [--kv-dtype f16|mxfp8|int8]|mxfp8] [--cap-targets N] [--trace N]
//        [--prefill] [--chunk N]   score windows through Executor::prefill (rows per call N)
//        [--fingerprint N]         FNV hash of the logits of N decode steps (decode-path identity)
//        [--fingerprint-mixed P D] FNV hash of the logits of a P-row prefill (every row), then D decode steps
//        [--compare N] [--reference-rows M]   prefill vs decode (or vs M-row prefill calls) logits
//        [--bench N]               prefill timing of N tokens
//        [--residual-edit FILE]    run with the rank-1 residual edit of FILE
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
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace exec = ninfer::models::inkling2::execution;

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
    std::uint64_t cap_targets            = 0;  // 0 = no cap (all windows)
    std::uint64_t trace_targets          = 0;  // print per-target nll for the first N
    std::string output;
    exec::KvEncoding kv_encoding = exec::KvEncoding::F16;  // --kv-dtype: the K/V storage of full-attention visits
    std::uint64_t fingerprint_steps = 0;  // --fingerprint N: hash the logits of N decode steps, then exit
    std::uint64_t mixed_prefill     = 0;  // --fingerprint-mixed P D: hash the logits of a P-row prefill, then D decode steps
    std::uint64_t mixed_decode      = 0;
    std::uint64_t compare_rows      = 0;  // --compare N: prefill vs decode logits of the first N tokens, then exit
    std::uint64_t bench_rows        = 0;  // --bench N: time prefill of the first N tokens (no scoring), then exit
    bool prefill = false;                 // --prefill: score each window through Executor::prefill
    std::uint32_t chunk = 0;              // --chunk N: rows per call (kPrefillChunk with --prefill/--compare)
    std::filesystem::path edit_path;      // --residual-edit FILE
    std::uint32_t reference_rows = 0;     // --reference-rows M: --compare against prefill calls of M rows, not decode
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        const auto value         = [&] {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + option); }
            return std::string(argv[++i]);
        };
        if (option == "--context") { context = std::stoul(value()); }
        else if (option == "--stride") { stride = std::stoul(value()); }
        else if (option == "--cap-targets") { cap_targets = std::stoull(value()); }
        else if (option == "--trace") { trace_targets = std::stoull(value()); }
        else if (option == "--kv-dtype") {
            const std::string dtype = value();
            if (dtype == "mxfp8") { kv_encoding = exec::KvEncoding::Mxfp8; }
            else if (dtype == "int8") { kv_encoding = exec::KvEncoding::Int8; }
            else if (dtype != "f16") { throw std::invalid_argument("--kv-dtype must be f16, mxfp8 or int8"); }
        }
        else if (option == "--fingerprint") { fingerprint_steps = std::stoull(value()); }
        else if (option == "--fingerprint-mixed") {
            mixed_prefill = std::stoull(value());
            mixed_decode  = std::stoull(value());
        }
        else if (option == "--compare") { compare_rows = std::stoull(value()); }
        else if (option == "--prefill") { prefill = true; }
        else if (option == "--bench") { bench_rows = std::stoull(value()); }
        else if (option == "--chunk") { chunk = std::stoul(value()); }
        else if (option == "--reference-rows") { reference_rows = std::stoul(value()); }
        else if (option == "--residual-edit") { edit_path = value(); }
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
    auto plan = models::inkling2::plan_load(reader);
    const models::inkling2::Config config = plan.config();
    stage("materialize");
    const auto model = models::inkling2::materialize_model(
        models::inkling2::resolve_load(std::move(plan), device.device()), device);
    stage("executor");
    const bool uses_prefill = prefill || compare_rows != 0 || bench_rows != 0 || mixed_prefill != 0;
    if (chunk == 0) {
        chunk = uses_prefill ? models::inkling2::execution::kPrefillChunk
                             : models::inkling2::execution::kVerifyRows;
    }
    if (prefill && cap_targets != 0) { throw std::invalid_argument("--prefill does not take --cap-targets"); }
    std::shared_ptr<const models::inkling2::ResidualEdit> edit;
    if (!edit_path.empty()) {
        edit = std::make_shared<const models::inkling2::ResidualEdit>(
            models::inkling2::read_residual_edit(edit_path, config));
    }
    models::inkling2::execution::Executor executor(config, model->weight_data(), device,
                                                   device.stream(), context, kv_encoding, chunk,
                                                   edit);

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
    if (mixed_prefill != 0) {
        // Bit-identity probe for a prefill followed by decode steps on one session.
        if (mixed_prefill + mixed_decode > tokens.size() || mixed_prefill + mixed_decode > context) {
            throw std::invalid_argument("--fingerprint-mixed exceeds the ids stream or --context");
        }
        auto session       = executor.make_session();
        std::uint64_t hash = 1469598103934665603ull;
        const auto fold    = [&](const void* data, std::size_t count) {
            const auto* bytes = static_cast<const unsigned char*>(data);
            for (std::size_t b = 0; b < count; ++b) { hash = (hash ^ bytes[b]) * 1099511628211ull; }
        };
        std::vector<__nv_bfloat16> rows;
        executor.prefill(*session, std::span<const std::uint32_t>(tokens.data(), mixed_prefill), 0, 0,
                         [&](std::size_t, std::size_t count, const void* device_logits) {
                             rows.resize(count * logits.size());
                             cudaMemcpy(rows.data(), device_logits, rows.size() * 2, cudaMemcpyDeviceToHost);
                             fold(rows.data(), rows.size() * 2);
                         });
        for (std::uint64_t i = 0; i < mixed_decode; ++i) {
            executor.decode_step(*session, tokens[mixed_prefill + i], std::int64_t(mixed_prefill + i));
            cudaStreamSynchronize(device.stream());
            cudaMemcpy(logits.data(), executor.logits(), logits.size() * 2, cudaMemcpyDeviceToHost);
            fold(logits.data(), logits.size() * 2);
        }
        std::printf("fingerprint %016llx prefill %llu decode %llu\n", static_cast<unsigned long long>(hash),
                    static_cast<unsigned long long>(mixed_prefill), static_cast<unsigned long long>(mixed_decode));
        return 0;
    }
    // -log p(next) of one row of bf16 logits (the scoring of both paths).
    const auto row_nll = [](const __nv_bfloat16* row, std::size_t width, std::uint32_t next) {
        float max_logit = -1e30f;
        for (std::size_t i = 0; i < width; ++i) { max_logit = std::max(max_logit, __bfloat162float(row[i])); }
        double sum_exp = 0.0;
        for (std::size_t i = 0; i < width; ++i) {
            sum_exp += std::exp(double(__bfloat162float(row[i])) - double(max_logit));
        }
        const double target = double(__bfloat162float(row[next]));
        return -(target - double(max_logit) - std::log(sum_exp));
    };
    if (bench_rows != 0) {
        if (bench_rows > tokens.size() || bench_rows > context) {
            throw std::invalid_argument("--bench exceeds the ids stream or --context");
        }
        // One untimed call (kernel and allocator warm-up), then three timed, each on a fresh session.
        for (int run = 0; run < 4; ++run) {
            auto session = executor.make_session();
            cudaStreamSynchronize(device.stream());
            const auto begin = std::chrono::steady_clock::now();
            executor.prefill(*session, std::span<const std::uint32_t>(tokens.data(), bench_rows), 0);
            cudaStreamSynchronize(device.stream());
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            std::printf("%s prefill %llu tokens chunk %u: %.3f s = %.1f tokens/s\n", run == 0 ? "warmup" : "run",
                        static_cast<unsigned long long>(bench_rows), chunk, seconds, double(bench_rows) / seconds);
        }
        return 0;
    }
    if (compare_rows != 0) {
        // Decode vs prefill on the same tokens: logits per row, then the paired nll.
        const std::size_t n = compare_rows, width = logits.size();
        if (n > tokens.size() || n > context) { throw std::invalid_argument("--compare exceeds the ids stream or --context"); }
        std::vector<__nv_bfloat16> ref(n * width), got(n * width);
        {
            auto session = executor.make_session();
            if (reference_rows != 0) {
                for (std::size_t at = 0; at < n; at += reference_rows) {
                    const std::size_t rows = std::min<std::size_t>(reference_rows, n - at);
                    executor.prefill(*session, std::span<const std::uint32_t>(tokens.data() + at, rows),
                                     std::int64_t(at), 0,
                                     [&](std::size_t first, std::size_t count, const void* device_logits) {
                                         cudaMemcpy(ref.data() + (at + first) * width, device_logits,
                                                    count * width * 2, cudaMemcpyDeviceToHost);
                                     });
                }
            }
            for (std::size_t i = 0; reference_rows == 0 && i < n; ++i) {
                executor.decode_step(*session, tokens[i], std::int64_t(i));
                cudaStreamSynchronize(device.stream());
                cudaMemcpy(ref.data() + i * width, executor.logits(), width * 2, cudaMemcpyDeviceToHost);
            }
        }
        {
            auto session = executor.make_session();
            executor.prefill(*session, std::span<const std::uint32_t>(tokens.data(), n), 0, 0,
                             [&](std::size_t first, std::size_t rows, const void* device_logits) {
                                 cudaMemcpy(got.data() + first * width, device_logits, rows * width * 2,
                                            cudaMemcpyDeviceToHost);
                             });
            cudaStreamSynchronize(device.stream());
            // The last row must also be in logits(), as after a decode step.
            std::vector<__nv_bfloat16> last(width);
            cudaMemcpy(last.data(), executor.logits(), width * 2, cudaMemcpyDeviceToHost);
            if (std::memcmp(last.data(), got.data() + (n - 1) * width, width * 2) != 0) {
                throw std::runtime_error("prefill: logits() differs from the last delivered row");
            }
        }
        double worst_abs = 0, sum_sq = 0, sum_ref_sq = 0, worst_row_rel = 0, sum_dnll = 0, worst_dnll = 0;
        std::size_t top1 = 0, worst_row = 0, first_diff = n;
        for (std::size_t r = 0; r < n; ++r) {
            double row_abs = 0, row_ref_max = 0;
            std::size_t a = 0, b = 0;
            for (std::size_t i = 0; i < width; ++i) {
                const double x = __bfloat162float(ref[r * width + i]), y = __bfloat162float(got[r * width + i]);
                row_abs = std::max(row_abs, std::fabs(x - y));
                row_ref_max = std::max(row_ref_max, std::fabs(x));
                sum_sq += (x - y) * (x - y);
                sum_ref_sq += x * x;
                if (x > __bfloat162float(ref[r * width + a])) { a = i; }
                if (y > __bfloat162float(got[r * width + b])) { b = i; }
            }
            top1 += a == b;
            if (row_abs > 0 && first_diff == n) { first_diff = r; }
            worst_abs = std::max(worst_abs, row_abs);
            if (row_abs / row_ref_max > worst_row_rel) { worst_row_rel = row_abs / row_ref_max; worst_row = r; }
            if (r + 1 < n) {
                const double d = row_nll(got.data() + r * width, width, tokens[r + 1]) -
                                 row_nll(ref.data() + r * width, width, tokens[r + 1]);
                sum_dnll += d;
                worst_dnll = std::fabs(d) > std::fabs(worst_dnll) ? d : worst_dnll;
            }
        }
        std::printf("compare rows %zu chunk %u | max_abs %.4f | rms_diff %.5f rms_logit %.4f | worst row max_abs/max|ref| "
                    "%.5f (row %zu) | top1 agree %zu/%zu | first differing row %zu | dnll mean %+.6f worst %+.5f\n",
                    n, chunk, worst_abs, std::sqrt(sum_sq / double(n * width)),
                    std::sqrt(sum_ref_sq / double(n * width)), worst_row_rel, worst_row, top1, n,
                    first_diff, n > 1 ? sum_dnll / double(n - 1) : 0.0, worst_dnll);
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
        if (prefill) {
            // Rows [target_begin - 1 - input_begin, n) predict the window's targets.
            const std::size_t n = window.input_end - 1 - window.input_begin;
            const std::size_t from = window.target_begin > window.input_begin + 1
                                         ? window.target_begin - 1 - window.input_begin : 0;
            const std::size_t width = logits.size();
            std::vector<__nv_bfloat16> host;
            executor.prefill(*session, std::span<const std::uint32_t>(tokens.data() + window.input_begin, n), 0, from,
                             [&](std::size_t first, std::size_t rows, const void* device_logits) {
                                 host.resize(rows * width);
                                 cudaMemcpy(host.data(), device_logits, rows * width * 2, cudaMemcpyDeviceToHost);
                                 for (std::size_t r = 0; r < rows; ++r) {
                                     const std::size_t next = window.input_begin + first + r + 1;
                                     if (next >= window.target_end) { continue; }
                                     scores.push_back(float(-row_nll(host.data() + r * width, width,
                                                                     tokens[next])));
                                 }
                             });
        }
        for (std::size_t i = window.input_begin; !prefill && i + 1 < window.input_end; ++i) {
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
