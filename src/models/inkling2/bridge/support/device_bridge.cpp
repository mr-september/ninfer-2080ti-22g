// Destination-side definitions of the few donor symbols the ggml reader, the arena and the device
// wait watchdog call that the engine implements differently or not at all: Tensor's device-less
// construction, the per-kernel dynamic shared-memory attribute cache, and the device binding and
// rank queries of the donor's DeviceContext.

#include "core/buffer.h"
#include "core/device.h"
#include "core/mirror_layout.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

NINFER_BRIDGE_MIRROR_LAYOUT_ASSERTS();

namespace {

ninfer::Device current_device() {
    int id = 0;
    return cudaGetDevice(&id) == cudaSuccess ? ninfer::Device::cuda(id) : ninfer::Device::cuda(0);
}

} // namespace

namespace ninfer {

// --- Tensor: the donor's device-less construction over the engine's device-carrying ctor ------
Tensor::Tensor(void* data, DType dtype, std::initializer_list<std::int32_t> shape)
    : Tensor(data, current_device(), dtype, shape) {}

} // namespace ninfer

// --- raise_dynamic_shared_memory (donor core/device_launch.cpp) ----------------------------------
// The engine owns cuda_check (src/core/device.cu); only the per-kernel dynamic-shared-memory
// attribute cache is defined here. The ggml mma kernels call it on every large-tile route.
#include "core/device_launch.h"
#include <cuda.h> // cuCtxGetCurrent (driver API): DeviceBinding donor transplant
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace ninfer {

void raise_dynamic_shared_memory(const void* kernel, int bytes) {
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, int> raised;
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    const std::scoped_lock lock(mutex);
    int& limit = raised[{device, kernel}];
    if (limit >= bytes) { return; }
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    limit = bytes;
}

// --- DeviceBinding / DeviceContext rank queries (donor core/device.cu transplant) ----------------
// The donor's device.cu is not compiled (it defines the engine's own device-layer symbols too);
// these donor member functions have no engine counterpart, so they are defined here.
namespace {
[[noreturn]] void cuda_throw(const char* prefix, cudaError_t err) {
    throw std::runtime_error(std::string(prefix) + ": " + cudaGetErrorName(err) + ": " +
                             cudaGetErrorString(err));
}
} // namespace

DeviceBinding::DeviceBinding(int device) {
    const cudaError_t get = cudaGetDevice(&previous_);
    if (get != cudaSuccess) { cuda_throw("cudaGetDevice failed", get); }
    if (previous_ == device) { return; }
    // Donor #279: a thread with no current context must not create device 0's primary context as
    // a side effect; only restore a binding if this thread actually had one.
    CUcontext current = nullptr;
    restore_          = cuCtxGetCurrent(&current) == CUDA_SUCCESS && current != nullptr;
    const cudaError_t set = cudaSetDevice(device);
    if (set != cudaSuccess) { cuda_throw("cudaSetDevice failed", set); }
}

DeviceBinding::~DeviceBinding() noexcept {
    if (restore_) {
        const cudaError_t err = cudaSetDevice(previous_);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "CUDA cleanup failed during cudaSetDevice: %s: %s\n",
                         cudaGetErrorName(err), cudaGetErrorString(err));
        }
    }
}

std::size_t DeviceContext::size() const noexcept { return endpoints_.size(); }

const RankContext& DeviceContext::rank(std::size_t index) const {
    if (index >= endpoints_.size()) { throw std::out_of_range("CUDA device rank is out of range"); }
    return endpoints_[index];
}

} // namespace ninfer
