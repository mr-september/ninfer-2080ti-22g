#include "models/inkling2/load.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "core/qtype.h"
#include "models/common/bindings.h"
#include "models/inkling2/load/bindings.h"

#include <utility>

namespace ninfer::models::inkling2 {

namespace {
// Zero bytes after every GGUF block weight: the integer matrix kernels read whole 256-value steps,
// so rows whose width is not one (the experts' 1152-wide down rows) read up to 128 values past
// their end; the last row of an object reads into this tail instead of its neighbour.
} // namespace

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<PendingWeight> pending;
    const artifact::Reader* reader = nullptr;
    artifact::PreparedResources prepared_resources;
    qwen::FrontendResources resources;
    InstanceInfo info;
    std::optional<ComponentSource> vision;
    std::optional<ComponentSource> drafter; // the drafter off the main device: not in the Model's backing
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const LoadOptions& LoadPlan::options() const { return impl_->options; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const qwen::FrontendResources& LoadPlan::resources() const { return impl_->resources; }

const std::optional<ComponentSource>& LoadPlan::vision_source() const { return impl_->vision; }

const std::optional<ComponentSource>& LoadPlan::drafter_source() const { return impl_->drafter; }

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options, bool drafter_off_device) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->reader  = &reader;
    out->options = options;
    out->config  = config_from_directory(reader.directory());
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    out->weights.text       = loading::bind_text(bindings, out->config);
    if (options.speculative == SpeculativeBackend::DSpark) {
        if (!reader.directory().components.contains("dspark")) {
            throw artifact::ArtifactError(
                "the artifact carries no DSpark drafter (convert with --components text,dspark)");
        }
        out->config.dspark =
            dspark_config_from_directory(reader.directory(), out->config);
        if (drafter_off_device) {
            // The drafter, with the embedding table and head it reads, is a component of the
            // device it runs on: the Program loads it there, so only its size is planned here.
            out->drafter = describe_component(
                reader, loading::drafter_binder(out->config, *out->config.dspark),
                loading::drafter_tail(out->config));
        } else {
            out->weights.dspark =
                loading::bind_dspark(bindings, out->config, *out->config.dspark);
        }
    } else if (options.speculative != SpeculativeBackend::None) {
        throw std::invalid_argument("Inkling-2 drafts with its DSpark drafter only");
    }
    if (options.vision) {
        if (!reader.directory().components.contains("vision")) {
            throw artifact::ArtifactError(
                "the artifact carries no vision tower (convert with --components text,vision)");
        }
        // The tower is not part of the Model's backing: the Program loads and releases it
        // (ComponentWeights), so only its size is planned here.
        out->config.vision = vision_config_from_directory(reader.directory(), out->config);
        out->vision = describe_component(reader, loading::vision_binder(*out->config.vision));
    }
    out->pending            = std::move(bindings.weights);
    out->resources          = loading::bind_resources(binder, out->config);
    out->info.name          = reader.directory().metadata.value(
        "name", std::string(architecture_name(out->config.architecture)));
    out->prepared_resources = std::move(binder).finish();
    return LoadPlan(std::move(out));
}

artifact::MaterializationPlan LoadPlan::placement(Device cuda) const {
    if (cuda.type() != DeviceType::CUDA) {
        throw artifact::ArtifactError("weight placement requires the selected GPU");
    }
    std::vector<artifact::PlacementRequest> requests;
    for (std::size_t i = 0; i < impl_->pending.size(); ++i) {
        for (const auto& part : impl_->pending[i].reference.binding.parts) {
            const auto format = impl_->reader->geometry(part.object).format;
            std::size_t tail  = is_gguf(format) ? loading::kGgufRowTailBytes : 0;
            if (i == impl_->weights.text.output_head.index && is_gguf(format)) {
                // The head's rows are not a whole number of 128-row tiles: the matrix kernel's
                // last tile reads up to 127 rows past the object.
                const auto block = gguf_block_shape(format);
                tail += 127 * std::size_t(impl_->config.hidden_size / block.elements) * block.bytes;
            }
            requests.push_back({part.object, cuda, artifact::HostAccess::CpuOnly, tail});
        }
    }
    return artifact::plan_materialization(*impl_->reader, requests);
}

ResolvedLoadPlan::ResolvedLoadPlan(LoadPlan&& logical,
                                   artifact::MaterializationPlan&& materialization,
                                   std::vector<Device>&& devices)
    : materialization_(std::move(materialization)), logical_(std::move(logical)),
      devices_(std::move(devices)) {}

ResolvedLoadPlan resolve_load(LoadPlan&& plan, Device cuda) {
    if (!plan.impl_) throw artifact::ArtifactError("load plan was already consumed");
    auto storage      = plan.placement(cuda);
    storage.resources = std::move(plan.impl_->prepared_resources);
    std::vector<Device> devices(plan.impl_->pending.size(), cuda);
    return ResolvedLoadPlan(std::move(plan), std::move(storage), std::move(devices));
}

std::unique_ptr<Model> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.logical_.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data    = std::move(plan.logical_.impl_);
    auto backing = artifact::materialize(*data->reader, std::move(plan.materialization_),
                                         device.transfer_view(), observer);
    auto bound   = resolve_weights(std::move(data->pending), backing, plan.devices_);
    return std::unique_ptr<Model>(new Model(std::move(data->config), data->options,
                                            std::move(data->info),
                                            std::move(data->weights), std::move(bound),
                                            std::move(data->resources), std::move(data->vision), std::move(data->drafter),
                                            std::move(backing)));
}

} // namespace ninfer::models::inkling2
