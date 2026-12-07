#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "core/device.h"
#include "models/common/bindings.h"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models {

// The weights of one artifact component that a Program loads on demand and releases again, instead
// of the Model holding them for its whole life. The component's objects are bound by `bind` (the
// same callable plans and loads them), read from the artifact file into their own device backing,
// and dropped by release(); the Model's main materialization never contains them.
using ComponentBinder = std::function<void(Bindings&)>;

// Zero bytes reserved after a weight's device region, by the weight's name and storage format
// (kernels that read whole steps past a row's end read zeros there); empty: none.
using ComponentTail = std::function<std::size_t(const std::string& name, QType format)>;

// What the Model knows of such a component after planning: where it comes from and what it takes
// on the device when loaded. Immutable.
struct ComponentSource {
    std::filesystem::path artifact;
    artifact::ArtifactId artifact_id{};
    std::shared_ptr<const artifact::Directory> directory; // parsed once, at startup
    std::size_t device_bytes  = 0;
    std::size_t object_count  = 0;
};

[[nodiscard]] ComponentSource describe_component(const artifact::Reader& reader,
                                                 const ComponentBinder& bind,
                                                 const ComponentTail& tail = {});

// Mutable residency of one component on one device; owned by the Program that executes with it.
class ComponentWeights {
public:
    ComponentWeights(ComponentSource source, ComponentBinder bind, ComponentTail tail = {});

    [[nodiscard]] const ComponentSource& source() const noexcept { return source_; }
    [[nodiscard]] bool resident() const noexcept { return !bound_.empty(); }
    // Valid while resident(); the views borrow this object's backing.
    [[nodiscard]] std::span<const BoundWeight> weights() const noexcept { return bound_; }
    [[nodiscard]] const artifact::MaterializationStats& stats() const noexcept {
        return backing_.stats();
    }

    // Reopens the artifact (it must be the file the source was planned from: the header's identity is
    // checked, and the artifact is not parsed again), streams the objects
    // into a new device backing and binds them. Strong guarantee: on any exception nothing stays
    // resident and no device memory stays allocated. Device allocation failure is
    // DeviceAllocationError, a missing or changed artifact artifact::ArtifactError.
    void load(DeviceContext& device, const StartupObserver* observer = nullptr);

    // Frees the device backing. The caller has finished every device operation that reads it and
    // dropped every pointer into weights().
    void release() noexcept;

private:
    ComponentSource source_;
    ComponentBinder bind_;
    ComponentTail tail_;
    // Destroy the views before the backing they borrow.
    artifact::MaterializedArtifact backing_;
    std::vector<BoundWeight> bound_;
};

} // namespace ninfer::models
