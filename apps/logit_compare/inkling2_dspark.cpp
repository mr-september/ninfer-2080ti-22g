// inkling2_dspark: checks and timing of the DSpark drafter and verifier (Executor::draft, verify) on an artifact that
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
//   --verify-check IDS [--tokens N] [--prefix P] [--seed S] [--width W] [--poison]
//                                Executor::verify and commit against decode steps over the first N
//                                tokens of IDS (after a P-token prefill): random rounds of 1 to 8 rows
//                                with random partial acceptance, every row's logits and greedy token
//                                compared bit for bit with the decode step at its position, and, after
//                                each commit, the drafter's drafts (ids and probabilities) with those of
//                                the decode-only session at the same length.
//   --verify-bench IDS [--tokens N]
//                                verify() timings for 1 to 8 rows at a context of N tokens of IDS, and
//                                decode steps, with and without the drafter's injection (--no-dspark).
//                                --poison also verifies random tokens at the new length after each commit,
//                                without committing: position-indexed writes past the length that the
//                                following rounds must make irrelevant.
// --kv-dtype mxfp8|int8 selects the full-attention K/V storage (default mxfp8).
// --rows N sets the executor's max_rows (default kPrefillChunk).
// --decode-prompt runs the oracle's prompt through decode steps rather than a prefill.
// --no-dspark loads the artifact without the drafter (the decode timing of --bench only).
// --residual-edit FILE runs the executor with that rank-1 residual edit.
// --remote-drafter N runs the drafter on device N (the same device as the executor is allowed: a second
//                    context and stream of it, so everything but the cross-device pieces is exercised),
//                    its inputs travelling over --link host (default) or peer.
// --drafts-out FILE  writes every draft the --verify-check pass computes (position, ids, confidence
//                    bits) to FILE: a local and a remote run of the same seed must give identical files.
#include "artifact/reader.h"
#include "core/device.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/load.h"
#include "models/inkling2/load/bindings.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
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
                      prompt_round = 0, rows = exec::kPrefillChunk, prefix = 0, seed = 1;
        std::string oracle, acceptance, bench, verify_check, verify_bench;
        std::filesystem::path edit_path;
        bool dspark = true, decode_prompt = false, poison = false;
        exec::KvEncoding kv_encoding = exec::KvEncoding::Mxfp8;
        int remote_device = -1;
        DeviceLinkBackend link_backend = DeviceLinkBackend::HostStaged;
        std::string drafts_out_path;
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
            else if (option == "--verify-check") { verify_check = value(); }
            else if (option == "--verify-bench") { verify_bench = value(); }
            else if (option == "--rows") { rows = std::stoul(value()); }
            else if (option == "--prefix") { prefix = std::stoul(value()); }
            else if (option == "--seed") { seed = std::stoul(value()); }
            else if (option == "--rounds") { rounds_limit = std::stoul(value()); }
            else if (option == "--width") { width = std::stoul(value()); }
            else if (option == "--tokens") { tokens_limit = std::stoul(value()); }
            else if (option == "--prompt-round") { prompt_round = std::stoul(value()); }
            else if (option == "--residual-edit") { edit_path = value(); }
            else if (option == "--remote-drafter") { remote_device = std::stoi(value()); }
            else if (option == "--link") { link_backend = value() == "peer" ? DeviceLinkBackend::Peer : DeviceLinkBackend::HostStaged; }
            else if (option == "--drafts-out") { drafts_out_path = value(); }
            else if (option == "--no-dspark") { dspark = false; }
            else if (option == "--poison") { poison = true; }
            else if (option == "--kv-dtype") {
                const std::string dtype = value();
                if (dtype == "int8") { kv_encoding = exec::KvEncoding::Int8; }
                else if (dtype != "mxfp8") { throw std::invalid_argument("--kv-dtype must be mxfp8 or int8"); }
            }
            else if (option == "--decode-prompt") { decode_prompt = true; }
            else { throw std::invalid_argument("unknown option: " + option); }
        }

        DeviceContext device(0);
        device.bind_to_current_thread();
        artifact::Reader reader(artifact);
        models::LoadOptions load;
        if (dspark) { load.speculative = SpeculativeBackend::DSpark; }
        auto plan = models::inkling2::plan_load(reader, load, remote_device >= 0);
        const models::inkling2::Config config = plan.config();
        const auto model = models::inkling2::materialize_model(
            models::inkling2::resolve_load(std::move(plan), device.device()), device);
        std::unique_ptr<SidecarDevice> side;
        std::optional<models::ComponentWeights> drafter_weights;
        std::optional<exec::RemoteDrafter> remote;
        if (remote_device >= 0) {
            side = std::make_unique<SidecarDevice>(remote_device);
            drafter_weights.emplace(*model->drafter_source(),
                                    models::inkling2::loading::drafter_binder(config, *config.dspark),
                                    models::inkling2::loading::drafter_tail(config));
            drafter_weights->load(side->context());
            remote = exec::RemoteDrafter{&side->context(), drafter_weights->weights(), link_backend};
        }
        std::shared_ptr<const models::inkling2::ResidualEdit> edit;
        if (!edit_path.empty()) {
            edit = std::make_shared<const models::inkling2::ResidualEdit>(
                models::inkling2::read_residual_edit(edit_path, config));
        }
        exec::Executor executor(config, model->weight_data(), device, device.stream(), context,
                                kv_encoding, rows, edit, 0, nullptr, remote ? &*remote : nullptr);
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
        const auto read_ids = [](const std::string& path) {
            std::ifstream in(path);
            if (!in) { throw std::runtime_error("cannot open " + path); }
            std::vector<std::uint32_t> ids;
            for (long long t; in >> t;) { ids.push_back(std::uint32_t(t)); }
            return ids;
        };
        // FNV-1a over the bf16 logits of one row, and its first maximum.
        const auto row_hash = [&](const void* device_logits, std::int32_t& best) {
            cudaStreamSynchronize(device.stream());
            cudaMemcpy(logits.data(), device_logits, vocab * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            std::uint64_t hash = 1469598103934665603ull;
            const auto* bytes  = reinterpret_cast<const unsigned char*>(logits.data());
            for (std::size_t b = 0; b < vocab * sizeof(__nv_bfloat16); ++b) {
                hash = (hash ^ bytes[b]) * 1099511628211ull;
            }
            best = 0;
            for (std::size_t v = 1; v < vocab; ++v) {
                if (float(logits[v]) > float(logits[std::size_t(best)])) { best = std::int32_t(v); }
            }
            return hash;
        };

        if (!verify_check.empty()) {
            const std::vector<std::uint32_t> ids = read_ids(verify_check);
            const std::size_t n = tokens_limit;
            if (n + exec::kVerifyRows > ids.size() || n + exec::kVerifyRows > context || prefix >= n) {
                throw std::invalid_argument("--tokens (and --prefix) must fit the ids stream and --context");
            }
            const bool drafts_on = executor.draft_width() != 0;
            if (drafts_on && width > executor.draft_width()) {
                throw std::invalid_argument("--width exceeds the drafter's block");
            }
            struct Reference {
                std::uint64_t hash = 0;
                std::int32_t best  = 0;
                std::vector<std::int32_t> drafts;
                std::vector<float> confidence;
            };
            std::vector<Reference> ref(n + 1);
            std::optional<std::ofstream> drafts_out;
            if (!drafts_out_path.empty()) { drafts_out.emplace(drafts_out_path); }
            const auto draft_at = [&](exec::Session& session, std::size_t at, Reference& out) {
                out.drafts.assign(width, 0);
                out.confidence.assign(width, 0.0f);
                executor.draft(session, std::int32_t(ids[at]), out.drafts, out.confidence);
                if (drafts_out) {
                    *drafts_out << at;
                    for (std::uint32_t i = 0; i < width; ++i) {
                        std::uint32_t bits = 0;
                        std::memcpy(&bits, &out.confidence[i], 4);
                        *drafts_out << ' ' << out.drafts[i] << ':' << std::hex << bits << std::dec;
                    }
                    *drafts_out << '\n';
                }
            };
            {   // the reference: one decode step per position, the drafts at every length
                auto session = executor.make_session();
                if (prefix != 0) {
                    executor.prefill(*session, std::span<const std::uint32_t>(ids.data(), prefix), 0);
                    if (drafts_on) { draft_at(*session, prefix, ref[prefix]); }
                }
                for (std::size_t at = prefix; at < n; ++at) {
                    executor.decode_step(*session, ids[at], std::int64_t(at));
                    ref[at].hash = row_hash(executor.logits(), ref[at].best);
                    if (drafts_on && at + 1 < n) { draft_at(*session, at + 1, ref[at + 1]); }
                }
            }
            // the rounds: verify(k rows) and commit(a of them), or a decode step
            std::uint64_t state = 0x9E3779B97F4A7C15ull * (seed + 1);
            const auto next = [&](std::uint32_t bound) {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                return std::uint32_t(state % bound);
            };
            auto session = executor.make_session();
            if (prefix != 0) {
                executor.prefill(*session, std::span<const std::uint32_t>(ids.data(), prefix), 0);
            }
            std::size_t at = prefix, rounds = 0, rows_checked = 0, row_mismatch = 0, greedy_mismatch = 0,
                        draft_checked = 0, draft_mismatch = 0, steps = 0;
            std::vector<std::size_t> by_rows(exec::kVerifyRows + 1), by_accept(exec::kVerifyRows + 1);
            while (at < n) {
                const std::uint32_t k = std::min<std::uint32_t>(1 + next(std::min(rows, exec::kVerifyRows)),
                                                                std::uint32_t(n - at));
                if (next(5) == 0) {  // a plain step between rounds: decode after a commit
                    executor.decode_step(*session, ids[at], std::int64_t(at));
                    std::int32_t best = 0;
                    const std::uint64_t hash = row_hash(executor.logits(), best);
                    ++rows_checked;
                    ++steps;
                    if (hash != ref[at].hash) { ++row_mismatch; }
                    ++at;
                } else {
                    std::vector<std::int32_t> greedy_ids(k);
                    executor.verify(*session, std::span<const std::uint32_t>(ids.data() + at, k),
                                    std::int64_t(at), greedy_ids);
                    for (std::uint32_t i = 0; i < k; ++i) {
                        std::int32_t best = 0;
                        const std::uint64_t hash = row_hash(executor.logits(i), best);
                        ++rows_checked;
                        if (hash != ref[at + i].hash) { ++row_mismatch; }
                        if (greedy_ids[i] != ref[at + i].best || best != ref[at + i].best) { ++greedy_mismatch; }
                    }
                    const std::uint32_t accepted = 1 + next(k);
                    executor.commit(*session, accepted);
                    ++by_rows[k];
                    ++by_accept[accepted];
                    at += accepted;
                }
                if (poison && at + exec::kVerifyRows <= n && next(2) == 0) {
                    std::vector<std::uint32_t> junk(1 + next(exec::kVerifyRows));
                    for (auto& token : junk) { token = next(std::uint32_t(vocab)); }
                    std::vector<std::int32_t> junk_greedy(junk.size());
                    executor.verify(*session, junk, std::int64_t(at), junk_greedy);
                }
                ++rounds;
                if (drafts_on && at < n) {
                    Reference now;
                    draft_at(*session, at, now);
                    ++draft_checked;
                    if (now.drafts != ref[at].drafts ||
                        std::memcmp(now.confidence.data(), ref[at].confidence.data(),
                                    width * sizeof(float)) != 0) {
                        ++draft_mismatch;
                    }
                }
            }
            std::printf("rows %u prefix %zu tokens %zu seed %u | %zu rounds (%zu decode steps) | %zu rows "
                        "checked: logits mismatches %zu, greedy mismatches %zu | drafts checked %zu: "
                        "mismatches %zu\n  verified rows by width:",
                        rows, std::size_t(prefix), n, seed, rounds, steps, rows_checked, row_mismatch,
                        greedy_mismatch, draft_checked, draft_mismatch);
            for (std::uint32_t k = 1; k <= exec::kVerifyRows; ++k) { std::printf(" %zu", by_rows[k]); }
            std::printf("\n  accepted rows:        ");
            for (std::uint32_t k = 1; k <= exec::kVerifyRows; ++k) { std::printf(" %zu", by_accept[k]); }
            std::printf("\n");
            return row_mismatch + greedy_mismatch + draft_mismatch == 0 ? 0 : 1;
        }

        if (!verify_bench.empty()) {
            const std::vector<std::uint32_t> ids = read_ids(verify_bench);
            const std::size_t n = std::min<std::size_t>(tokens_limit, ids.size());
            auto session        = executor.make_session();
            executor.prefill(*session, std::span<const std::uint32_t>(ids.data(), n), 0);
            cudaStreamSynchronize(device.stream());
            constexpr int kRepeat = 100;
            for (std::uint32_t k = 1; k <= exec::kVerifyRows; ++k) {
                std::vector<std::int32_t> greedy_ids(k);
                const std::span<const std::uint32_t> rows_in(ids.data() + n, k);
                for (int i = 0; i < 3; ++i) { executor.verify(*session, rows_in, std::int64_t(n), greedy_ids); }
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < kRepeat; ++i) {
                    executor.verify(*session, rows_in, std::int64_t(n), greedy_ids);
                }
                std::printf("verify %u rows (drafter %s): %.3f ms per call, synchronized\n", k,
                            dspark ? "on" : "off", seconds(start) * 1000.0 / kRepeat);
            }
            // Decode steps from the same length: pipelined (synchronized once at the end), and one
            // synchronization per step as a verification call has.
            for (int i = 0; i < 3; ++i) {
                executor.decode_step(*session, ids[n + i], session->length());
            }
            cudaStreamSynchronize(device.stream());
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < kRepeat; ++i) {
                executor.decode_step(*session, ids[n + 3 + i], session->length());
            }
            cudaStreamSynchronize(device.stream());
            std::printf("decode step (drafter %s): %.3f ms pipelined", dspark ? "on" : "off",
                        seconds(start) * 1000.0 / kRepeat);
            start = std::chrono::steady_clock::now();
            for (int i = 0; i < kRepeat; ++i) {
                executor.decode_step(*session, ids[n + 103 + i], session->length());
                cudaStreamSynchronize(device.stream());
            }
            std::printf(", %.3f ms synchronized per step\n", seconds(start) * 1000.0 / kRepeat);
            return 0;
        }
        throw std::invalid_argument("choose --oracle, --acceptance, --bench, --verify-check or --verify-bench");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "inkling2_dspark: %s\n", e.what());
        return 1;
    }
}
