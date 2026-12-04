#include "models/inkling2/execution/profile.h"

#include "models/inkling2/load.h"

namespace ninfer::models::inkling2::execution {
namespace {
std::shared_ptr<const ModelProfile> describe(const Config& config, const LoadOptions& options) {
    return std::make_shared<const ModelProfile>(ModelProfile{config, options, config.unpadded_vocab_size});
}
} // namespace

std::shared_ptr<const ModelProfile> describe_model(const LoadPlan& plan) {
    return describe(plan.config(), plan.options());
}

std::shared_ptr<const ModelProfile> describe_model(const Model& model) {
    return describe(model.config(), model.options());
}

} // namespace ninfer::models::inkling2::execution
