#pragma once

#include "models/inkling2/model.h"

#include <cstdint>
#include <memory>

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
    [[nodiscard]] artifact::MaterializationPlan placement(Device cuda) const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions, std::uint32_t);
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

// A nonzero `unpadded_vocab_override` replaces Config::unpadded_vocab_size: v3 artifacts predate
// the converter's unpadded_vocab_size member.
[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {},
                                 std::uint32_t unpadded_vocab_override = 0);
[[nodiscard]] ResolvedLoadPlan resolve_load(LoadPlan&& plan, Device cuda);
[[nodiscard]] std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&& plan,
                                                       DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);

} // namespace ninfer::models::inkling2
