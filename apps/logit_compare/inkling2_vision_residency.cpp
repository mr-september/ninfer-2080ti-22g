// inkling2_vision_residency: the vision tower's load, idle release and failure behavior through the
// public Engine on Inkling-2-Mini.
//
//   ninfer-inkling2-vision-residency ARTIFACT IMAGE... [--idle-ms N] [--max-context N]
//                                    [--vision-device N] [--out FILE]
//
// --vision-device N puts the tower on device N (the process must see it: CUDA_VISIBLE_DEVICES), and
// the memory scenario's ballast on that device.
//
// Each IMAGE is a file the product's media acquisition reads. The scenarios run in one Engine whose
// idle timeout is --idle-ms (default 1500), greedy and with the DSpark drafter off:
//   text      a text request loads nothing;
//   cycle     image, repeat (resident, no second load), wait out the timeout (released), image again
//             (reloaded): the generated ids of every run of an image are equal;
//   race      requests submitted at offsets around the moment the timeout expires: every one
//             produces the same ids, whether it found the tower loaded or reloaded it;
//   queued    an image request queued behind a text request that outlasts the timeout does not see
//             the tower released under it;
//   missing   the artifact file moved away: the image request fails with an error, the next text
//             request and, with the file back, the next image request succeed;
//   memory    the card filled to leave too little for the weights, for their pinned staging, and
//             (informational: the driver may page the ballast out) for the scratch alone: each image
//             request that fails does so with an error and leaves the tower unloaded, the next one
//             with the memory freed succeeds.
// The result is a JSON document (counters, ids, errors); the exit code is 1 when a scenario's
// expectation fails.
#include "core/device.h"
#include "ninfer/engine.h"
#include "product/prompt_input/prompt_input.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json  = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct Args {
    std::string artifact, output;
    std::vector<std::string> images;
    std::uint32_t idle_ms     = 1500;
    std::uint32_t max_context = 4096;
    std::optional<int> vision_device;
};

// The device the memory scenario's ballast and free-memory readings are on (-1: the thread's own).
int g_ballast_device = -1;

// Selects g_ballast_device for the scope's duration.
struct BallastDevice {
    int previous = -1;
    BallastDevice() {
        if (g_ballast_device < 0) { return; }
        (void)cudaGetDevice(&previous);
        (void)cudaSetDevice(g_ballast_device);
    }
    ~BallastDevice() {
        if (previous >= 0) { (void)cudaSetDevice(previous); }
    }
};

int failures = 0;

void expect(bool condition, const std::string& what) {
    std::fprintf(stderr, "%s %s\n", condition ? "ok  " : "FAIL", what.c_str());
    if (!condition) { ++failures; }
}

struct Outcome {
    bool ok = false;
    std::vector<ninfer::TokenId> ids;
    std::string error;
    ninfer::RequestErrorKind kind = ninfer::RequestErrorKind::Unavailable;
    double vision_seconds         = 0.0;
};

class Harness {
public:
    explicit Harness(const Args& args) : args_(args) {
        ninfer::EngineOptions options;
        options.artifact_path           = args.artifact;
        options.max_context             = args.max_context;
        options.kv_capacity             = ninfer::KvCapacityPolicy::explicit_capacity(args.max_context);
        options.enable_vision           = true;
        options.vision_idle_timeout_ms  = args.idle_ms;
        options.speculative             = {};
        options.vision_device           = args.vision_device;
        engine_ = std::make_unique<ninfer::Engine>(options);
    }

    [[nodiscard]] ninfer::Engine& engine() { return *engine_; }

    [[nodiscard]] ninfer::VisionResidencySummary residency() {
        const auto summary = engine_->memory_summary();
        if (!summary.vision_residency) { throw std::runtime_error("no vision residency summary"); }
        return *summary.vision_residency;
    }

    // Prepares and submits one greedy request; `images` are files, empty for text only.
    [[nodiscard]] ninfer::GenerationHandle submit(const std::string& text,
                                                  const std::vector<std::string>& images,
                                                  std::uint32_t max_new) {
        ninfer::PromptInput input = ninfer::product::prompt_from_text(text, std::nullopt);
        ninfer::product::attach_images(input, images);
        ninfer::RequestOptions request;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.requested_output_tokens = max_new;
        ninfer::PreparedPrompt prompt             = engine_->prepare(std::move(input));
        return engine_->submit(std::move(prompt), std::move(request),
                               ninfer::OutputConsumerMode::Aggregate);
    }

    [[nodiscard]] static Outcome wait(ninfer::GenerationHandle& handle) {
        Outcome out;
        try {
            const ninfer::GenerationResult result = handle.wait();
            out.ok             = true;
            out.ids            = result.generated_token_ids;
            out.vision_seconds = result.timings.vision_seconds;
        } catch (const ninfer::RequestError& error) {
            out.error = error.what();
            out.kind  = error.kind();
        }
        return out;
    }

    [[nodiscard]] Outcome run(const std::string& text, const std::vector<std::string>& images,
                              std::uint32_t max_new) {
        auto handle = submit(text, images, max_new);
        return wait(handle);
    }

    [[nodiscard]] Outcome image(std::size_t which, std::uint32_t max_new = 48) {
        return run("Describe this image in one sentence.", {args_.images.at(which)}, max_new);
    }

    [[nodiscard]] Outcome text(std::uint32_t max_new = 48) {
        return run("Count from 1 to 10, separated by spaces.", {}, max_new);
    }

    void sleep_ms(std::uint32_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

private:
    const Args& args_;
    std::unique_ptr<ninfer::Engine> engine_;
};

Json counters(const ninfer::VisionResidencySummary& r) {
    return Json{{"resident", r.resident},
                {"loads", r.loads},
                {"unloads", r.unloads},
                {"last_load_seconds", r.last_load_seconds},
                {"weights_bytes", r.weights_bytes},
                {"scratch_bytes", r.scratch_bytes},
                {"reserved_bytes", r.reserved_bytes}};
}

// Takes every byte the driver will give (cudaMemGetInfo's free figure understates it under WDDM,
// which pages other programs' allocations out of the way) and gives back `leave` bytes, so that the
// next allocations of this process have exactly that much to work with.
class Ballast {
public:
    explicit Ballast(std::size_t leave) {
        const BallastDevice scope;
        constexpr std::size_t kChunk = std::size_t(32) << 20;
        for (;;) {
            void* chunk = nullptr;
            if (cudaMalloc(&chunk, kChunk) != cudaSuccess) {
                (void)cudaGetLastError();
                break;
            }
            chunks_.push_back(chunk);
        }
        for (std::size_t given = 0; given < leave && !chunks_.empty(); given += kChunk) {
            (void)cudaFree(chunks_.back());
            chunks_.pop_back();
        }
    }
    ~Ballast() {
        const BallastDevice scope;
        for (void* chunk : chunks_) { (void)cudaFree(chunk); }
    }
    Ballast(const Ballast&)            = delete;
    Ballast& operator=(const Ballast&) = delete;
    [[nodiscard]] std::size_t held() const noexcept { return chunks_.size() * (std::size_t(32) << 20); }

private:
    std::vector<void*> chunks_;
};

std::size_t free_bytes() {
    const BallastDevice scope;
    std::size_t free = 0, total = 0;
    (void)cudaMemGetInfo(&free, &total);
    return free;
}

int run_scenarios(const Args& args) {
    Harness h(args);
    Json out = Json::object();
    out["idle_ms"] = args.idle_ms;
    const auto at_start = h.residency();
    out["startup"]      = counters(at_start);
    expect(!at_start.resident && !at_start.always_resident && at_start.loads == 0,
           "the tower is not loaded at startup");

    // text: nothing loads
    {
        const Outcome text = h.text();
        expect(text.ok, "text request succeeds");
        const auto r = h.residency();
        expect(!r.resident && r.loads == 0, "a text request loads no tower");
        out["text"] = {{"ids", text.ids}, {"counters", counters(r)}};
    }

    // cycle: image, repeat, release, reload
    std::vector<std::vector<ninfer::TokenId>> reference(args.images.size());
    {
        Json cycle = Json::array();
        for (std::size_t i = 0; i < args.images.size(); ++i) {
            const Outcome first = h.image(i);
            expect(first.ok, "image " + std::to_string(i) + " succeeds on the first load or reuse");
            reference[i] = first.ids;
            const Outcome second = h.image(i);
            expect(second.ok && second.ids == first.ids,
                   "image " + std::to_string(i) + " repeats with equal ids while loaded");
            cycle.push_back({{"image", i}, {"ids", first.ids}, {"vision_seconds", first.vision_seconds},
                             {"repeat_vision_seconds", second.vision_seconds}});
        }
        const auto loaded = h.residency();
        expect(loaded.resident && loaded.loads == 1, "one load served all the images");
        out["cycle"]   = cycle;
        out["loaded"]  = counters(loaded);

        h.sleep_ms(args.idle_ms * 2 + 500);
        const auto released = h.residency();
        expect(!released.resident && released.unloads == loaded.unloads + 1,
               "the tower is released after the idle timeout");
        out["released"] = counters(released);

        const Outcome again = h.image(0);
        expect(again.ok && again.ids == reference[0], "image 0 after the reload gives the same ids");
        const auto reloaded = h.residency();
        expect(reloaded.resident && reloaded.loads == released.loads + 1, "the reload is one more load");
        out["reloaded"] = {{"vision_seconds", again.vision_seconds}, {"counters", counters(reloaded)}};
    }

    // race: requests around the expiry
    {
        Json race = Json::array();
        const std::uint32_t offsets[] = {args.idle_ms / 2, args.idle_ms - 120, args.idle_ms - 30,
                                         args.idle_ms,     args.idle_ms + 30,  args.idle_ms + 120,
                                         args.idle_ms + 400};
        for (const std::uint32_t offset : offsets) {
            const Outcome warm = h.image(0, 16); // restarts the idle clock
            expect(warm.ok, "race: warm request");
            const auto before = h.residency();
            h.sleep_ms(offset);
            const Outcome probe = h.image(0);
            const auto after    = h.residency();
            expect(probe.ok && probe.ids == reference[0],
                   "race at +" + std::to_string(offset) + " ms: same ids");
            race.push_back({{"offset_ms", offset},
                            {"reloaded", after.loads > before.loads},
                            {"unloads", after.unloads},
                            {"vision_seconds", probe.vision_seconds}});
        }
        out["race"] = race;
    }

    // queued: an image request queued behind a long text request keeps the tower
    {
        (void)h.image(0, 16);
        const auto before = h.residency();
        auto long_text    = h.submit("Count from 1 to 400, separated by spaces.", {}, 512);
        auto queued       = h.submit("Describe this image in one sentence.", {args.images[0]}, 48);
        const Outcome a   = Harness::wait(long_text);
        const Outcome b   = Harness::wait(queued);
        const auto after  = h.residency();
        expect(a.ok && b.ok && b.ids == reference[0], "queued: both finish, the image ids are equal");
        expect(after.loads == before.loads && after.unloads == before.unloads,
               "queued: no release and no reload while an image request waited");
        out["queued"] = {{"text_tokens", a.ids.size()}, {"before", counters(before)},
                         {"after", counters(after)}};
    }

    // missing: the artifact file moves away
    {
        h.sleep_ms(args.idle_ms * 2 + 500); // released
        const auto before = h.residency();
        expect(!before.resident, "missing: the tower is released first");
        const fs::path moved = fs::path(args.artifact).concat(".away");
        fs::rename(args.artifact, moved);
        Outcome failed;
        try {
            failed = h.image(0);
        } catch (...) {
            fs::rename(moved, args.artifact);
            throw;
        }
        const Outcome after_text = h.text();
        fs::rename(moved, args.artifact);
        expect(!failed.ok && failed.kind == ninfer::RequestErrorKind::Unavailable,
               "missing: the image request fails with an error");
        expect(after_text.ok, "missing: a text request still works");
        const auto mid = h.residency();
        expect(!mid.resident && mid.loads == before.loads, "missing: nothing is left loaded");
        const Outcome recovered = h.image(0);
        expect(recovered.ok && recovered.ids == reference[0],
               "missing: with the file back an image request works again");
        out["missing"] = {{"error", failed.error}, {"counters", counters(h.residency())}};
    }

    // memory: too little for the weights, then too little for the scratch
    {
        h.sleep_ms(args.idle_ms * 2 + 500);
        const auto before = h.residency();
        expect(!before.resident, "memory: the tower is released first");
        Json memory = Json::object();
        const std::size_t weights = before.weights_bytes;
        // Room for half the weights; for the weights but not the pinned staging that reads them in;
        // for the weights and the staging but not the scratch.
        const std::size_t cases[] = {weights / 2, weights + (std::size_t(32) << 20),
                                     weights + (std::size_t(320) << 20)};
        const char* names[]       = {"weights", "staging", "scratch"};
        for (int c = 0; c < 3; ++c) {
            std::optional<Ballast> ballast(cases[c]);
            expect(ballast->held() > 0, std::string("memory: ballast for the ") + names[c] + " case");
            Outcome failed = h.image(0);
            const auto during = h.residency();
            const Outcome text = h.text();
            ballast.reset();
            // The scratch-only case is informational: under WDDM the driver may page the ballast out
            // to make room, so it does not reliably fail. Whatever happens, nothing stays loaded
            // after a failure and the request that follows works.
            if (c < 2 || !failed.ok) {
                expect(!failed.ok && failed.kind == ninfer::RequestErrorKind::Unavailable,
                       std::string("memory: image request fails for too little ") + names[c]);
                expect(!during.resident, std::string("memory: nothing stays loaded after the ") +
                                             names[c] + " failure");
            }
            expect(text.ok, std::string("memory: a text request works after the ") + names[c] +
                                " failure");
            memory[names[c]] = {{"error", failed.error}, {"counters", counters(during)}};
        }
        const std::size_t free_before = free_bytes();
        const Outcome recovered       = h.image(0);
        expect(recovered.ok && recovered.ids == reference[0],
               "memory: with the memory free the image request works");
        memory["recovered_vision_seconds"] = recovered.vision_seconds;
        memory["free_before_recovery"]      = free_before;
        out["memory"]                       = memory;
    }

    out["final"]    = counters(h.residency());
    out["failures"] = failures;
    if (!args.output.empty()) { std::ofstream(args.output) << out.dump(2) << '\n'; }
    std::printf("%s\n", out.dump(2).c_str());
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Args args;
        if (argc < 3) { throw std::invalid_argument("usage: see the file header"); }
        args.artifact = argv[1];
        for (int i = 2; i < argc; ++i) {
            const std::string option = argv[i];
            const auto value         = [&] {
                if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + option); }
                return std::string(argv[++i]);
            };
            if (option == "--idle-ms") { args.idle_ms = std::uint32_t(std::stoul(value())); }
            else if (option == "--max-context") { args.max_context = std::uint32_t(std::stoul(value())); }
            else if (option == "--vision-device") {
                args.vision_device = std::stoi(value());
                g_ballast_device   = *args.vision_device;
            }
            else if (option == "--out") { args.output = value(); }
            else if (option.rfind("--", 0) == 0) { throw std::invalid_argument("unknown option " + option); }
            else { args.images.push_back(option); }
        }
        if (args.images.empty()) { throw std::invalid_argument("give at least one image"); }
        return run_scenarios(args);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
