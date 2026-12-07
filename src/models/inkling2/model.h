#pragma once

#include "artifact/materializer.h"
#include "models/common/component_weights.h"
#include "models/common/qwen/frontend/resources.h"
#include "models/common/weights.h"
#include "models/inkling2/port_config.h"
#include "models/inkling2/weights.h"
#include "models/load_options.h"

#include <memory>
#include <optional>
#include <span>
#include <string>

namespace ninfer {
class DeviceContext;
struct StartupObserver;
} // namespace ninfer

namespace ninfer::models::inkling2 {

class ResolvedLoadPlan;

struct InstanceInfo {
    std::string name;
};

// Frozen weights plus the materialized backing they borrow from.
class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }

    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }

    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }

    // Byte views into the backing; the tokenizer owns its tables.
    [[nodiscard]] const qwen::FrontendResources& resources() const noexcept { return resources_; }

    // The vision tower's weights (load option `vision`), which the Program loads on demand; the
    // Model's own backing holds none of them.
    [[nodiscard]] const std::optional<ComponentSource>& vision_source() const noexcept {
        return vision_;
    }

    // The drafter and the embedding and head it reads, when the drafter lives on another device: the
    // Program loads them there; the Model's own backing holds none of them.
    [[nodiscard]] const std::optional<ComponentSource>& drafter_source() const noexcept {
        return drafter_;
    }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

private:
    friend std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    Model(Config config, LoadOptions options, InstanceInfo info, ModelWeights weights,
          std::vector<BoundWeight> bound, qwen::FrontendResources resources,
          std::optional<ComponentSource> vision, std::optional<ComponentSource> drafter,
          artifact::MaterializedArtifact backing);

    // Destroy all borrowers before backing. The caller keeps DeviceContext alive through cleanup.
    artifact::MaterializedArtifact backing_;
    Config config_;
    LoadOptions options_;
    InstanceInfo info_;
    ModelWeights weights_;
    std::vector<BoundWeight> bound_;
    qwen::FrontendResources resources_;
    std::optional<ComponentSource> vision_;
    std::optional<ComponentSource> drafter_;
};

} // namespace ninfer::models::inkling2
