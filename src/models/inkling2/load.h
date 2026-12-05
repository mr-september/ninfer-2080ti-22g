#pragma once

#include "models/inkling2/model.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace ninfer::artifact {
class Reader;
} // namespace ninfer::artifact

namespace ninfer::models::inkling2 {

// Cold load plan borrows its Reader until materialization. No device allocation is needed.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    [[nodiscard]] const ModelWeights& weights() const;
    [[nodiscard]] const qwen::FrontendResources& resources() const;
    // The vision tower's weights when the load options ask for it: not materialized by this plan.
    [[nodiscard]] const std::optional<ComponentSource>& vision_source() const;
    [[nodiscard]] artifact::MaterializationPlan placement(Device cuda) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend ResolvedLoadPlan resolve_load(LoadPlan&&, Device);
    friend std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

class ResolvedLoadPlan {
public:
    [[nodiscard]] const LoadPlan& logical() const noexcept { return logical_; }

private:
    friend ResolvedLoadPlan resolve_load(LoadPlan&&, Device);
    friend std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    ResolvedLoadPlan(LoadPlan&& logical, artifact::MaterializationPlan&& materialization,
                     std::vector<Device>&& devices);
    artifact::MaterializationPlan materialization_;
    LoadPlan logical_;
    std::vector<Device> devices_;
};

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] ResolvedLoadPlan resolve_load(LoadPlan&& plan, Device cuda);
[[nodiscard]] std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&& plan,
                                                       DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

} // namespace ninfer::models::inkling2
