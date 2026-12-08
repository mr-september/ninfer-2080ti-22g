// ninfer-inkling2-vision: Inkling-2-Mini's vision tower on its own, for qualification.
//
//   ninfer-inkling2-vision ARTIFACT --image FILE [--cells N] [--patches-out FILE] [--rows-out FILE]
//   ninfer-inkling2-vision ARTIFACT --patches FILE --grid W H [--rows-out FILE]
//   ninfer-inkling2-vision ARTIFACT --image FILE --bench N
//
// --image runs the Frontend's preprocessing (decode, plan under a budget of N cells, patches) and
// the tower; --patches takes BF16 words [H * W][20 * 20 * 3] from a file instead. --patches-out and
// --rows-out write the patches and the tower's rows as raw little-endian BF16 words, which the
// reference in tools/reference/ compares against. --bench times N encodes after one warm-up.
#include "artifact/reader.h"
#include "core/device.h"
#include "media/decode/decode.h"
#include "models/inkling2/execution/executor.h"
#include "models/inkling2/frontend/image.h"
#include "models/inkling2/load.h"
#include "models/inkling2/load/bindings.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace ninfer;
namespace inkling = ninfer::models::inkling2;

namespace {

std::vector<std::uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_words(const std::string& path, const std::vector<std::uint16_t>& words) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()), std::streamsize(words.size() * 2));
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: ninfer-inkling2-vision ARTIFACT (--image FILE | --patches FILE "
                                 "--grid W H) [--cells N] [--patches-out FILE] [--rows-out FILE] "
                                 "[--bench N]\n");
            return 2;
        }
        const std::filesystem::path artifact = argv[1];
        std::string image_path, patches_path, patches_out, rows_out;
        int grid_w = 0, grid_h = 0, bench = 0;
        std::uint32_t cells = 4096;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            const auto next       = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--image") image_path = next();
            else if (arg == "--patches") patches_path = next();
            else if (arg == "--grid") { grid_w = std::atoi(next().c_str()); grid_h = std::atoi(next().c_str()); }
            else if (arg == "--cells") cells = std::uint32_t(std::atoi(next().c_str()));
            else if (arg == "--patches-out") patches_out = next();
            else if (arg == "--rows-out") rows_out = next();
            else if (arg == "--bench") bench = std::atoi(next().c_str());
            else throw std::invalid_argument("unknown argument " + arg);
        }

        std::vector<std::uint16_t> patches;
        if (!image_path.empty()) {
            const auto bytes = read_file(image_path);
            auto image       = media::decode::decode_image(bytes, {});
            const auto plan  = inkling::frontend::plan_image(image.width, image.height, cells);
            std::fprintf(stderr, "image %d x %d -> plan %d x %d px, grid %d x %d patches, %u cells\n",
                         image.width, image.height, plan.width, plan.height, plan.grid_w, plan.grid_h,
                         plan.cells());
            patches = inkling::frontend::image_patches(std::move(image), plan);
            grid_w  = plan.grid_w;
            grid_h  = plan.grid_h;
        } else if (!patches_path.empty() && grid_w > 0 && grid_h > 0) {
            const auto bytes = read_file(patches_path);
            patches.resize(bytes.size() / 2);
            std::copy(bytes.begin(), bytes.end(), reinterpret_cast<std::uint8_t*>(patches.data()));
        } else {
            throw std::invalid_argument("give --image, or --patches with --grid");
        }
        if (!patches_out.empty()) { write_words(patches_out, patches); }

        const auto stage = [](const char* what) { std::fprintf(stderr, "[vision] %s\n", what); };
        stage("device");
        DeviceContext device(0);
        device.bind_to_current_thread();
        stage("reader");
        artifact::Reader reader(artifact);
        stage("plan");
        auto load = inkling::plan_load(reader, models::LoadOptions{.vision = true});
        const inkling::Config config = load.config();
        stage("materialize");
        const auto model =
            inkling::materialize_model(inkling::resolve_load(std::move(load), device.device()), device);
        stage("executor");
        const std::uint32_t max_patches = std::uint32_t(grid_w) * std::uint32_t(grid_h);
        inkling::execution::Executor executor(config, model->weight_data(), device, device.stream(),
                                              4096, inkling::execution::KvEncoding::Mxfp8, inkling::execution::kVerifyRows, {},
                                              max_patches);
        // The tower's weights are a component the executor's caller loads (the Program does it on
        // demand); here they stay for the run.
        stage("tower weights");
        models::ComponentWeights tower(*model->vision_source(),
                                       inkling::loading::vision_binder(*config.vision));
        const auto loading = std::chrono::steady_clock::now();
        tower.load(device);
        const double load_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - loading).count();
        const auto& stats = tower.stats();
        std::fprintf(stderr,
                     "tower weights: %.3f s (upload %.3f s, read %llu B, h2d %llu B, staging %llu B, "
                     "%zu objects)\n",
                     load_seconds, stats.upload_seconds,
                     static_cast<unsigned long long>(stats.read_bytes),
                     static_cast<unsigned long long>(stats.h2d_bytes),
                     static_cast<unsigned long long>(stats.peak_staging_bytes),
                     stats.device_object_count);
        executor.bind_vision(tower.weights());
        executor.acquire_vision_scratch(max_patches);
        const std::size_t hidden = config.hidden_size;
        const std::uint32_t span = std::uint32_t(grid_w / 2) * std::uint32_t(grid_h / 2);
        std::vector<std::uint16_t> rows(std::size_t(span) * hidden);
        stage("encode");
        const std::uint32_t made = executor.encode_image(patches, grid_w, grid_h, rows);
        std::fprintf(stderr, "tower rows: %u of %zu values\n", made, hidden);
        if (!rows_out.empty()) { write_words(rows_out, rows); }
        if (bench > 0) {
            const auto started = std::chrono::steady_clock::now();
            for (int i = 0; i < bench; ++i) { (void)executor.encode_image(patches, grid_w, grid_h, rows); }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            std::fprintf(stderr, "encode: %.2f ms per image (%d runs, %u patches)\n",
                         1000.0 * seconds / bench, bench, max_patches);
        }
        executor.unbind_vision();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
