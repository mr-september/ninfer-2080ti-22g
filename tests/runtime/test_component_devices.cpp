// Placement options of Inkling-2-Mini's components (--vision-device, --dspark-device): validation
// against the architecture, the other options and the visible devices. Runs on one GPU; the checks
// that need a second visible device run only when there is one.
#include "runtime/engine/model_construction.h"

#include "core/device.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace rt = ninfer::runtime;
using ninfer::models::Architecture;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

// The message of the invalid_argument `fn` throws, or "<no throw>".
template <class Fn>
std::string message_of(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument& error) { return error.what(); }
    return "<no throw>";
}

bool contains(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

ninfer::EngineOptions inkling_options() {
    ninfer::EngineOptions options;
    options.enable_vision         = true;
    options.speculative.backend   = ninfer::SpeculativeBackend::DSpark;
    options.speculative.draft_tokens = 2;
    return options;
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "no CUDA device: skipped\n";
        return 77;
    }

    // Nothing set: nothing checked, nothing changed (the default placement).
    {
        auto options = inkling_options();
        rt::resolve_component_devices(options, Architecture::Inkling2);
        expect(!options.vision_device && !options.dspark_device, "unset devices stay unset");
        auto qwen = ninfer::EngineOptions{};
        rt::resolve_component_devices(qwen, Architecture::Qwen3_5);
        expect(true, "a Qwen engine without placement options is accepted");
    }

    // The Qwen families refuse both.
    for (const Architecture architecture :
         {Architecture::Qwen3_5, Architecture::Qwen3_5Moe, Architecture::Qwen4Exp}) {
        auto vision = inkling_options();
        vision.vision_device = 0;
        expect(contains(message_of([&] { rt::resolve_component_devices(vision, architecture); }),
                        "Inkling-2-Mini"),
               "a Qwen family refuses --vision-device");
        auto drafter = inkling_options();
        drafter.dspark_device = 0;
        expect(contains(message_of([&] { rt::resolve_component_devices(drafter, architecture); }),
                        "Inkling-2-Mini"),
               "a Qwen family refuses --dspark-device");
    }

    // Each device option needs its component.
    {
        auto options          = inkling_options();
        options.enable_vision = false;
        options.vision_device = 0;
        expect(contains(message_of([&] { rt::resolve_component_devices(options, Architecture::Inkling2); }),
                        "--vision-device requires --vision"),
               "--vision-device without --vision is refused");
        options                     = inkling_options();
        options.speculative.backend = ninfer::SpeculativeBackend::None;
        options.speculative.draft_tokens = 0;
        options.dspark_device       = 0;
        expect(contains(message_of([&] { rt::resolve_component_devices(options, Architecture::Inkling2); }),
                        "--dspark-device requires --spec dspark"),
               "--dspark-device without the drafter is refused");
    }

    // A device equal to the main one is local placement: accepted and cleared.
    {
        auto options          = inkling_options();
        options.device        = 0;
        options.vision_device = 0;
        options.dspark_device = 0;
        rt::resolve_component_devices(options, Architecture::Inkling2);
        expect(!options.vision_device && !options.dspark_device,
               "a placement equal to the main device is cleared");
    }

    // An index outside the visible set names CUDA_VISIBLE_DEVICES and the visible count.
    for (const int bad : {count, count + 3, -1}) {
        auto vision          = inkling_options();
        vision.vision_device = bad;
        const std::string vision_message =
            message_of([&] { rt::resolve_component_devices(vision, Architecture::Inkling2); });
        expect(contains(vision_message, "CUDA_VISIBLE_DEVICES") &&
                   contains(vision_message, "--vision-device") &&
                   contains(vision_message, ("sees " + std::to_string(count)).c_str()),
               "an invalid --vision-device names CUDA_VISIBLE_DEVICES and the visible count");
        auto drafter          = inkling_options();
        drafter.dspark_device = bad;
        const std::string drafter_message =
            message_of([&] { rt::resolve_component_devices(drafter, Architecture::Inkling2); });
        expect(contains(drafter_message, "CUDA_VISIBLE_DEVICES") &&
                   contains(drafter_message, "--dspark-device"),
               "an invalid --dspark-device names CUDA_VISIBLE_DEVICES");
    }

    // --device-link needs a drafter on another device.
    {
        auto options        = inkling_options();
        options.device_link = ninfer::DeviceLinkMode::Host;
        expect(contains(message_of([&] { rt::resolve_component_devices(options, Architecture::Inkling2); }),
                        "--device-link host|peer requires --dspark-device"),
               "a forced link without a drafter device is refused");
        options.dspark_device = 0;
        expect(contains(message_of([&] { rt::resolve_component_devices(options, Architecture::Inkling2); }),
                        "--device-link host|peer requires --dspark-device"),
               "a forced link with the drafter on the main device is refused");
        ninfer::EngineOptions qwen;
        qwen.device_link = ninfer::DeviceLinkMode::Peer;
        expect(contains(message_of([&] { rt::resolve_component_devices(qwen, Architecture::Qwen3_5); }),
                        "--device-link host|peer requires --dspark-device"),
               "a forced link is refused for every family without a drafter device");
        auto automatic = inkling_options();
        rt::resolve_component_devices(automatic, Architecture::Inkling2);
        expect(automatic.device_link == ninfer::DeviceLinkMode::Auto, "auto needs no drafter device");
    }

    // Another existing device: the tower and the drafter may go there.
    if (count >= 2) {
        auto vision          = inkling_options();
        vision.vision_device = 1;
        rt::resolve_component_devices(vision, Architecture::Inkling2);
        expect(vision.vision_device == 1, "a vision device other than the main one is kept");
        auto drafter          = inkling_options();
        drafter.dspark_device = 1;
        rt::resolve_component_devices(drafter, Architecture::Inkling2);
        expect(drafter.dspark_device == 1, "a drafter device other than the main one is kept");
        drafter.device_link = ninfer::DeviceLinkMode::Peer;
        rt::resolve_component_devices(drafter, Architecture::Inkling2);
        expect(drafter.device_link == ninfer::DeviceLinkMode::Peer, "a forced link with a drafter device passes validation");
    } else {
        std::cout << "one visible device: the other-device checks are skipped\n";
    }
    return failures == 0 ? 0 : 1;
}
