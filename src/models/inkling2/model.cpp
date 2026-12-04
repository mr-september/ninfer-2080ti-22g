#include "models/inkling2/model.h"

#include <utility>

namespace ninfer::models::inkling2 {

Model::Model(Config config, LoadOptions options, InstanceInfo info, ModelWeights weights,
             std::vector<BoundWeight> bound, qwen::FrontendResources resources,
             artifact::MaterializedArtifact backing)
    : backing_(std::move(backing)), config_(std::move(config)), options_(options),
      info_(std::move(info)), weights_(std::move(weights)), bound_(std::move(bound)),
      resources_(std::move(resources)) {}

Model::~Model() = default;

} // namespace ninfer::models::inkling2
