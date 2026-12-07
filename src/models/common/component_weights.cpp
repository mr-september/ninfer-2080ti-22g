#include "models/common/component_weights.h"

#include "artifact/placement.h"
#include "artifact/reader.h"

#include <utility>

namespace ninfer::models {
namespace {

std::vector<artifact::PlacementRequest> placement_requests(const artifact::Reader& reader,
                                                           const std::vector<PendingWeight>& pending,
                                                           Device cuda, const ComponentTail& tail) {
    std::vector<artifact::PlacementRequest> requests;
    for (const PendingWeight& weight : pending) {
        for (const auto& part : weight.reference.binding.parts) {
            const std::size_t bytes =
                tail ? tail(weight.reference.name, reader.geometry(part.object).format) : 0;
            requests.push_back({part.object, cuda, artifact::HostAccess::CpuOnly, bytes});
        }
    }
    return requests;
}

} // namespace

ComponentSource describe_component(const artifact::Reader& reader, const ComponentBinder& bind,
                                   const ComponentTail& tail) {
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    bind(bindings);
    const auto requests = placement_requests(reader, bindings.weights, Device::cuda(0), tail);
    const auto plan = artifact::plan_materialization(reader, requests, std::move(binder).finish());
    if (plan.host_capacity_bytes != 0 || !plan.resources.objects.empty()) {
        throw artifact::ArtifactError("a releasable component holds device weights only");
    }
    ComponentSource out;
    out.artifact      = reader.path();
    out.artifact_id   = reader.artifact_id();
    out.directory     = reader.shared_directory();
    out.device_bytes  = plan.device_capacity_bytes;
    out.object_count  = plan.device_objects.size();
    return out;
}

ComponentWeights::ComponentWeights(ComponentSource source, ComponentBinder bind, ComponentTail tail)
    : source_(std::move(source)), bind_(std::move(bind)), tail_(std::move(tail)) {}

void ComponentWeights::load(DeviceContext& device, const StartupObserver* observer) {
    if (resident()) { return; }
    // The directory was parsed at startup (a second parse costs more than reading the weights).
    const artifact::Reader reader(source_.artifact, source_.directory, source_.artifact_id);
    artifact::Binder binder(reader);
    Bindings bindings(binder);
    bind_(bindings);
    const auto requests = placement_requests(reader, bindings.weights, device.device(), tail_);
    auto plan = artifact::plan_materialization(reader, requests, std::move(binder).finish());
    if (plan.device_capacity_bytes != source_.device_bytes) {
        throw artifact::ArtifactError("the component's device size differs from its plan");
    }
    auto backing = artifact::materialize(reader, std::move(plan), device.transfer_view(), observer);
    const std::vector<Device> devices(bindings.weights.size(), device.device());
    auto bound = resolve_weights(std::move(bindings.weights), backing, devices);
    backing_ = std::move(backing);
    bound_   = std::move(bound);
}

void ComponentWeights::release() noexcept {
    bound_.clear();
    bound_.shrink_to_fit();
    backing_ = artifact::MaterializedArtifact();
}

} // namespace ninfer::models
