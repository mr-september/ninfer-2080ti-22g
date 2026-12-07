#include "models/inkling2/execution/profile.h"

#include "models/inkling2/load.h"

namespace ninfer::models::inkling2::execution {
namespace {
std::shared_ptr<const ModelProfile> describe(const Config& config, const LoadOptions& options,
                                             const std::optional<ComponentSource>& vision,
                                             const std::optional<ComponentSource>& drafter) {
    return std::make_shared<const ModelProfile>(
        ModelProfile{config, options, config.unpadded_vocab_size,
                     vision ? vision->device_bytes : std::size_t(0),
                     drafter ? drafter->device_bytes : std::size_t(0)});
}
} // namespace

std::shared_ptr<const ModelProfile> describe_model(const LoadPlan& plan) {
    return describe(plan.config(), plan.options(), plan.vision_source(), plan.drafter_source());
}

std::shared_ptr<const ModelProfile> describe_model(const Model& model) {
    return describe(model.config(), model.options(), model.vision_source(), model.drafter_source());
}

} // namespace ninfer::models::inkling2::execution
