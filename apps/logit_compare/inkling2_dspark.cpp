// inkling2_dspark: checks and timing of the DSpark drafter (Executor::draft) on an artifact that
// carries the `dspark` component.
//
// Usage: inkling2_dspark <artifact> [--context N] <mode>
//   --oracle LOG [--rounds N]    drafts at the contexts of a draft log, against the log's drafts. A
//                                log line is "DRAFT position=P anchor=A k=K fed=t,t,.. ids=d,d,..
//                                conf=p,p,..": the donor engine's round (the tokens it had run, the
//                                anchor, the K drafts it proposed and their probabilities).
//   --acceptance LOG [--width W] [--tokens N] [--prompt-round R]
//                                the speculative loop without a verifier: the prompt of the log's
//                                round R is prefilled, N tokens are continued greedily, and each
//                                round the drafts of width W are compared with the greedy tokens
//                                that follow (what a verification accepts).
//   --bench IDS [--tokens N]     draft() timings per width at a context of N tokens of IDS, and the
//                                decode step with and without the drafter's injection.
// --decode-prompt runs the oracle's prompt through decode steps rather than a prefill.
// --no-dspark loads the artifact without the drafter (the decode timing of --bench only).
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/load.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace exec = ninfer::models::inkling2::execution;

namespace {

struct Round {
    std::uint32_t position = 0;
    std::int32_t anchor    = 0;
    std::vector<std::int32_t> fed, ids;
    std::vector<float> conf;
};

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    for (std::string part; std::getline(stream, part, sep);) { out.push_back(part); }
    return out;
}

std::string field(const std::string& line, const std::string& key) {
    const auto at = line.find(" " + key + "=");
    if (at == std::string::npos) { throw std::runtime_error("log line without " + key); }
    const auto begin = at + key.size() + 2;
    return line.substr(begin, line.find(' ', begin) - begin);
}

std::vector<Round> read_log(const std::string& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::vector<Round> rounds;
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("DRAFT ", 0) != 0) { continue; }
        Round r;
        r.position = std::uint32_t(std::stoul(field(line, "position")));
        r.anchor   = std::stoi(field(line, "anchor"));
        for (const auto& t : split(field(line, "fed"), ',')) { r.fed.push_back(std::stoi(t)); }
        for (const auto& t : split(field(line, "ids"), ',')) { r.ids.push_back(std::stoi(t)); }
        for (const auto& t : split(field(line, "conf"), ',')) { r.conf.push_back(std::stof(t)); }
        if (r.fed.size() != r.position || r.ids.size() != r.conf.size()) {
            throw std::runtime_error("log line: position, fed and drafts disagree");
        }
        rounds.push_back(std::move(r));
    }
    return rounds;
}

double seconds(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: inkling2_dspark <artifact> [--context N] --oracle LOG | "
                                 "--acceptance LOG | --bench IDS\n");
            return 2;
        }
        const std::filesystem::path artifact = argv[1];
        std::uint32_t context = 4096, rounds_limit = 16, width = 3, tokens_limit = 300,
                      prompt_round = 0;
        std::string oracle, acceptance, bench;
        bool dspark = true, decode_prompt = false;
        for (int i = 2; i < argc; ++i) {
            const std::string option = argv[i];
            const auto value         = [&] {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + option); }
                return std::string(argv[++i]);
            };
            if (option == "--context") { context = std::stoul(value()); }
            else if (option == "--oracle") { oracle = value(); }
            else if (option == "--acceptance") { acceptance = value(); }
            else if (option == "--bench") { bench = value(); }
            else if (option == "--rounds") { rounds_limit = std::stoul(value()); }
            else if (option == "--width") { width = std::stoul(value()); }
            else if (option == "--tokens") { tokens_limit = std::stoul(value()); }
            else if (option == "--prompt-round") { prompt_round = std::stoul(value()); }
            else if (option == "--no-dspark") { dspark = false; }
            else if (option == "--decode-prompt") { decode_prompt = true; }
            else { throw std::invalid_argument("unknown option: " + option); }
        }

        DeviceContext device(0);
        device.bind_to_current_thread();
        artifact::Reader reader(artifact);
        models::LoadOptions load;
        if (dspark) { load.speculative = SpeculativeBackend::DSpark; }
        auto plan = models::inkling2::plan_load(reader, load);
        const models::inkling2::Config config = plan.config();
        const auto model = models::inkling2::materialize_model(
            models::inkling2::resolve_load(std::move(plan), device.device()), device);
        exec::Executor executor(config, model->weight_data(), device, device.stream(), context,
                                true, exec::kPrefillChunk);
        const std::size_t vocab = config.unpadded_vocab_size;
        std::vector<__nv_bfloat16> logits(vocab);
        const auto greedy = [&] {
            cudaStreamSynchronize(device.stream());
            cudaMemcpy(logits.data(), executor.logits(), vocab * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToHost);
            std::size_t best = 0;
            for (std::size_t v = 1; v < vocab; ++v) {
                if (float(logits[v]) > float(logits[best])) { best = v; }
            }
            return std::int32_t(best);
        };
        const auto as_u32 = [](const std::vector<std::int32_t>& v, std::size_t begin, std::size_t end) {
            return std::vector<std::uint32_t>(v.begin() + std::ptrdiff_t(begin),
                                              v.begin() + std::ptrdiff_t(end));
        };

        if (!oracle.empty()) {
            const std::vector<Round> log = read_log(oracle);
            auto session                 = executor.make_session();
            std::vector<std::int32_t> processed;  // the tokens the session has run
            std::size_t agree = 0, compared = 0, equal_rounds = 0, first_equal = 0, rounds = 0;
            std::vector<std::size_t> agree_at(8), compared_at(8);
            for (const Round& r : log) {
                if (rounds >= rounds_limit) { break; }
                // The contexts the donor had: its first round follows its prompt (a prefill), the
                // later ones its decode and verification rows, which a decode step per token matches.
                if (processed.size() > r.position ||
                    !std::equal(processed.begin(), processed.end(), r.fed.begin())) {
                    executor.reset(*session);
                    processed.clear();
                }
                if (processed.empty() && !decode_prompt) {
                    executor.prefill(*session, as_u32(r.fed, 0, r.position), 0);
                    processed.assign(r.fed.begin(), r.fed.begin() + std::ptrdiff_t(r.position));
                }
                while (processed.size() < r.position) {
                    executor.decode_step(*session, std::uint32_t(r.fed[processed.size()]),
                                         session->length());
                    processed.push_back(r.fed[processed.size()]);
                }
                const std::size_t k = r.ids.size();
                std::vector<std::int32_t> ours(k);
                std::vector<float> conf(k);
                executor.draft(*session, r.anchor, ours, conf);
                std::printf("round %zu position %u anchor %d k %zu\n  donor:", rounds, r.position,
                            r.anchor, k);
                for (std::size_t i = 0; i < k; ++i) { std::printf(" %d(%.3f)", r.ids[i], r.conf[i]); }
                std::printf("\n  ours: ");
                bool all = true, diverged = false;
                for (std::size_t i = 0; i < k; ++i) {
                    const bool same = ours[i] == r.ids[i];
                    std::printf(" %d(%.3f)", ours[i], conf[i]);
                    ++compared;
                    ++compared_at[i];
                    if (same) { ++agree; ++agree_at[i]; }
                    all = all && same;
                    if (!same) { diverged = true; }
                }
                std::printf("\n");
                if (all) { ++equal_rounds; }
                if (ours[0] == r.ids[0]) { ++first_equal; }
                (void)diverged;
                ++rounds;
            }
            std::printf("rounds %zu | draft tokens equal %zu of %zu | rounds fully equal %zu | "
                        "first draft equal %zu\n",
                        rounds, agree, compared, equal_rounds, first_equal);
            for (std::size_t i = 0; i < 8; ++i) {
                if (compared_at[i] != 0) {
                    std::printf("  position %zu: %zu of %zu\n", i, agree_at[i], compared_at[i]);
                }
            }
            return 0;
        }

        if (!acceptance.empty()) {
            const std::vector<Round> log = read_log(acceptance);
            if (prompt_round >= log.size()) { throw std::invalid_argument("--prompt-round beyond the log"); }
            const Round& base = log[prompt_round];
            const std::size_t prompt = base.position;
            if (width < 1 || width > executor.draft_width()) {
                throw std::invalid_argument("--width must be 1 to the drafter's block less one");
            }
            // The plain greedy continuation of the prompt (what every verification accepts a prefix
            // of): the token after the prompt, then after each of those.
            std::vector<std::int32_t> text(base.fed.begin(), base.fed.begin() + std::ptrdiff_t(prompt));
            auto plain = executor.make_session();
            executor.prefill(*plain, as_u32(text, 0, prompt), 0);
            text.push_back(greedy());
            for (std::uint32_t i = 0; i < tokens_limit + width + 2; ++i) {
                executor.decode_step(*plain, std::uint32_t(text.back()), plain->length());
                text.push_back(greedy());
            }
            plain.reset();
            // Rounds: the anchor is text[length]; the drafts are compared with the tokens after it; a
            // round commits 1 + accepted tokens, which run through the session before the next draft.
            auto session = executor.make_session();
            executor.prefill(*session, as_u32(text, 0, prompt), 0);
            std::size_t rounds = 0, accepted_total = 0;
            std::vector<std::size_t> accepted_at(width);
            while (session->length() - prompt < tokens_limit) {
                const std::size_t at = session->length();
                std::vector<std::int32_t> drafts(width);
                std::vector<float> conf(width);
                executor.draft(*session, text[at], drafts, conf);
                std::size_t accepted = 0;
                while (accepted < width && drafts[accepted] == text[at + 1 + accepted]) {
                    ++accepted_at[accepted];
                    ++accepted;
                }
                for (std::size_t t = at; t <= at + accepted; ++t) {
                    executor.decode_step(*session, std::uint32_t(text[t]), session->length());
                }
                accepted_total += accepted;
                ++rounds;
            }
            const std::size_t produced = session->length() - prompt;
            std::printf("width %u | prompt %zu tokens | %zu rounds | %zu tokens | %.3f tokens per "
                        "round (1 + accepted) | accepted by position",
                        width, prompt, rounds, produced, 1.0 + double(accepted_total) / double(rounds));
            for (std::size_t i = 0; i < width; ++i) { std::printf(" %zu", accepted_at[i]); }
            std::printf("\n");
            return 0;
        }

        if (!bench.empty()) {
            std::ifstream in(bench);
            std::vector<std::uint32_t> ids;
            for (long long t; in >> t;) { ids.push_back(std::uint32_t(t)); }
            const std::size_t n = std::min<std::size_t>(tokens_limit, ids.size());
            auto session        = executor.make_session();
            executor.prefill(*session, std::span<const std::uint32_t>(ids.data(), n), 0);
            // Decode steps: the graph is captured by the second call.
            constexpr int kSteps = 100;
            for (int i = 0; i < 3; ++i) {
                executor.decode_step(*session, ids[n + i], session->length());
            }
            cudaStreamSynchronize(device.stream());
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < kSteps; ++i) {
                executor.decode_step(*session, ids[n + 3 + i], session->length());
            }
            cudaStreamSynchronize(device.stream());
            std::printf("decode step (drafter %s): %.3f ms\n", dspark ? "on" : "off",
                        seconds(start) * 1000.0 / kSteps);
            if (executor.draft_width() != 0) {
                for (std::uint32_t k = 1; k <= executor.draft_width(); ++k) {
                    std::vector<std::int32_t> drafts(k);
                    std::vector<float> conf(k);
                    executor.draft(*session, std::int32_t(ids[n + 200]), drafts, conf);  // warm
                    start = std::chrono::steady_clock::now();
                    constexpr int kRepeat = 50;
                    for (int i = 0; i < kRepeat; ++i) {
                        executor.draft(*session, std::int32_t(ids[n + 200]), drafts, conf);
                    }
                    std::printf("draft width %u: %.3f ms\n", k, seconds(start) * 1000.0 / kRepeat);
                }
            }
            return 0;
        }
        throw std::invalid_argument("choose --oracle, --acceptance or --bench");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "inkling2_dspark: %s\n", e.what());
        return 1;
    }
}
