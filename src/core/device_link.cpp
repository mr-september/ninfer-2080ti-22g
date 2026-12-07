#include "core/device_link.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace ninfer {
namespace {

[[nodiscard]] std::string device_label(Device device) {
    try {
        const DeviceDescription d = describe_device(device.index(), "device");
        return "device " + std::to_string(d.ordinal) + " (" + d.name + ", " + d.pci_bus_id + ")";
    } catch (const std::exception&) {
        return "device " + std::to_string(device.index());
    }
}

void destroy_event(cudaEvent_t& event, Device device) noexcept {
    if (event == nullptr) { return; }
    int previous = -1;
    (void)cudaGetDevice(&previous);
    (void)cudaSetDevice(device.index());
    (void)cudaEventDestroy(event);
    if (previous >= 0) { (void)cudaSetDevice(previous); }
    event = nullptr;
}

[[nodiscard]] double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// A byte pattern no copy can reproduce by accident: position-dependent and not periodic in 256.
void fill_pattern(std::vector<std::uint8_t>& bytes, std::uint32_t seed) {
    std::uint32_t x = 0x9E3779B9u ^ seed;
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        x        = x * 1664525u + 1013904223u;
        bytes[i] = std::uint8_t(x >> 24);
    }
}

// Both directions of one link between the endpoints, `slot_bytes` per transfer: the source buffer
// on `from`, a landing buffer on `to` and the return buffer on `from`.
struct RoundTrip {
    RoundTrip(DeviceLinkBackend backend, DeviceLink::Endpoint from, DeviceLink::Endpoint to,
              std::size_t bytes)
        : from(from), to(to), bytes(bytes), forward(backend, from, to, bytes, 1),
          backward(backend, to, from, bytes, 1), source(from.device, bytes),
          landing(to.device, bytes), returned(from.device, bytes) {}

    // Source -> landing on `to` -> returned on `from`, complete on return.
    void run() {
        forward.acquire(0);
        forward.send(0, source.data(), landing.data(), bytes);
        backward.acquire(0);
        backward.send(0, landing.data(), returned.data(), bytes);
        CudaDeviceScope scope(from.device);
        const cudaError_t error = cudaStreamSynchronize(from.stream);
        if (error != cudaSuccess) {
            throw DeviceLinkError(device_label(from.device) + ": round trip failed: " +
                                  cudaGetErrorString(error));
        }
    }

    DeviceLink::Endpoint from, to;
    std::size_t bytes;
    DeviceLink forward, backward;
    DeviceBuffer source, landing, returned;
};

[[nodiscard]] bool pattern_survives(DeviceLinkBackend backend, DeviceLink::Endpoint from,
                                    DeviceLink::Endpoint to) {
    constexpr std::size_t kBytes = 4096;
    RoundTrip trip(backend, from, to, kBytes);
    std::vector<std::uint8_t> pattern(kBytes), back(kBytes);
    for (std::uint32_t round = 0; round < 2; ++round) {
        fill_pattern(pattern, round);
        trip.source.copy_from_host(pattern.data(), kBytes);
        trip.landing.fill(0);
        trip.returned.fill(0);
        trip.run();
        // The landing buffer holds the forward copy, the returned one the way back.
        trip.landing.copy_to_host(back.data(), kBytes);
        if (std::memcmp(back.data(), pattern.data(), kBytes) != 0) { return false; }
        trip.returned.copy_to_host(back.data(), kBytes);
        if (std::memcmp(back.data(), pattern.data(), kBytes) != 0) { return false; }
    }
    return true;
}

[[nodiscard]] double median_round_trip_us(DeviceLinkBackend backend, DeviceLink::Endpoint from,
                                          DeviceLink::Endpoint to, std::size_t bytes) {
    RoundTrip trip(backend, from, to, bytes);
    std::vector<std::uint8_t> pattern(bytes);
    fill_pattern(pattern, 7);
    trip.source.copy_from_host(pattern.data(), bytes);
    constexpr int kWarmup = 5, kTimed = 100;
    std::vector<double> us;
    for (int i = 0; i < kWarmup + kTimed; ++i) {
        const auto start = std::chrono::steady_clock::now();
        trip.run();
        const auto stop = std::chrono::steady_clock::now();
        if (i >= kWarmup) {
            us.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
        }
    }
    return median(std::move(us));
}

} // namespace

const char* device_link_backend_name(DeviceLinkBackend backend) noexcept {
    return backend == DeviceLinkBackend::Peer ? "peer" : "host-staged";
}

const char* device_link_mode_name(DeviceLinkMode mode) noexcept {
    switch (mode) {
    case DeviceLinkMode::Auto: return "auto";
    case DeviceLinkMode::Host: return "host";
    case DeviceLinkMode::Peer: return "peer";
    }
    return "auto";
}

std::size_t DeviceLink::host_bytes_for(DeviceLinkBackend backend, std::size_t slot_bytes,
                                       int slots) noexcept {
    return backend == DeviceLinkBackend::HostStaged ? slot_bytes * std::size_t(slots) : 0;
}

void DeviceLink::check(cudaError_t error, const char* what, Device device) const {
    if (error == cudaSuccess) { return; }
    (void)cudaGetLastError();
    throw DeviceLinkError("device link " + std::to_string(from_.device.index()) + " -> " +
                          std::to_string(to_.device.index()) + ": " + what + " on " +
                          device_label(device) + ": " + cudaGetErrorName(error) + ": " +
                          cudaGetErrorString(error));
}

DeviceLink::DeviceLink(DeviceLinkBackend backend, Endpoint from, Endpoint to, std::size_t slot_bytes,
                       int slots)
    : backend_(backend), from_(from), to_(to), slot_bytes_(slot_bytes) {
    if (from.device.type() != DeviceType::CUDA || to.device.type() != DeviceType::CUDA ||
        slot_bytes == 0 || slots <= 0) {
        throw std::invalid_argument("device link: two CUDA devices and at least one slot of at least one byte");
    }
    slots_.resize(std::size_t(slots));
    try {
        if (backend_ == DeviceLinkBackend::HostStaged) {
            staging_ = PinnedHostBuffer(host_bytes_for(backend_, slot_bytes, slots));
        }
        {
            CudaDeviceScope scope(from.device);
            check(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking), "cudaStreamCreate", from.device);
            for (Slot& s : slots_) {
                check(cudaEventCreateWithFlags(&s.produced, cudaEventDisableTiming), "cudaEventCreate", from.device);
                check(cudaEventCreateWithFlags(&s.sent, cudaEventDisableTiming), "cudaEventCreate", from.device);
            }
        }
        {
            CudaDeviceScope scope(to.device);
            for (Slot& s : slots_) {
                check(cudaEventCreateWithFlags(&s.landed, cudaEventDisableTiming), "cudaEventCreate", to.device);
            }
        }
        if (backend_ == DeviceLinkBackend::Peer && from.device != to.device) {
            for (const auto& [self, other] : {std::pair{from.device, to.device}, std::pair{to.device, from.device}}) {
                CudaDeviceScope scope(self);
                const cudaError_t error = cudaDeviceEnablePeerAccess(other.index(), 0);
                if (error == cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                } else {
                    check(error, "cudaDeviceEnablePeerAccess", self);
                }
            }
        }
    } catch (...) {
        for (Slot& s : slots_) {
            destroy_event(s.produced, from.device);
            destroy_event(s.sent, from.device);
            destroy_event(s.landed, to.device);
        }
        if (copy_ != nullptr) {
            CudaDeviceScope scope(from.device);
            (void)cudaStreamDestroy(copy_);
        }
        throw;
    }
}

DeviceLink::~DeviceLink() {
    try {
        synchronize();
    } catch (...) {}
    for (Slot& s : slots_) {
        destroy_event(s.produced, from_.device);
        destroy_event(s.sent, from_.device);
        destroy_event(s.landed, to_.device);
    }
    if (copy_ != nullptr) {
        int previous = -1;
        (void)cudaGetDevice(&previous);
        (void)cudaSetDevice(from_.device.index());
        (void)cudaStreamDestroy(copy_);
        if (previous >= 0) { (void)cudaSetDevice(previous); }
    }
}

void DeviceLink::acquire(int slot) {
    Slot& s = slots_.at(std::size_t(slot));
    CudaDeviceScope scope(from_.device);
    check(cudaStreamWaitEvent(from_.stream, s.sent, 0), "cudaStreamWaitEvent", from_.device);
}

void DeviceLink::send(int slot, const void* src, void* dst, std::size_t bytes) {
    Slot& s = slots_.at(std::size_t(slot));
    if (bytes == 0 || bytes > slot_bytes_) {
        throw std::invalid_argument("device link: a transfer of 1 to slot_bytes bytes");
    }
    {
        CudaDeviceScope scope(from_.device);
        check(cudaEventRecord(s.produced, from_.stream), "cudaEventRecord", from_.device);
        check(cudaStreamWaitEvent(copy_, s.produced, 0), "cudaStreamWaitEvent", from_.device);
        if (backend_ == DeviceLinkBackend::HostStaged) {
            // The slot's previous host-to-device leg has finished reading the staging slot.
            check(cudaStreamWaitEvent(copy_, s.landed, 0), "cudaStreamWaitEvent", from_.device);
            check(cudaMemcpyAsync(static_cast<char*>(staging_.data()) + std::size_t(slot) * slot_bytes_,
                                  src, bytes, cudaMemcpyDeviceToHost, copy_),
                  "device-to-host staging copy", from_.device);
        } else {
            check(cudaMemcpyPeerAsync(dst, to_.device.index(), src, from_.device.index(), bytes, copy_),
                  "cudaMemcpyPeerAsync", from_.device);
        }
        check(cudaEventRecord(s.sent, copy_), "cudaEventRecord", from_.device);
    }
    CudaDeviceScope scope(to_.device);
    check(cudaStreamWaitEvent(to_.stream, s.sent, 0), "cudaStreamWaitEvent", to_.device);
    if (backend_ == DeviceLinkBackend::HostStaged) {
        check(cudaMemcpyAsync(dst, static_cast<const char*>(staging_.data()) + std::size_t(slot) * slot_bytes_,
                              bytes, cudaMemcpyHostToDevice, to_.stream),
              "host-to-device staging copy", to_.device);
        check(cudaEventRecord(s.landed, to_.stream), "cudaEventRecord", to_.device);
    }
}

void DeviceLink::synchronize() {
    {
        CudaDeviceScope scope(from_.device);
        check(cudaStreamSynchronize(copy_), "cudaStreamSynchronize", from_.device);
    }
    CudaDeviceScope scope(to_.device);
    check(cudaStreamSynchronize(to_.stream), "cudaStreamSynchronize", to_.device);
}

DeviceLinkProbe decide_device_link(DeviceLinkProbe p) {
    const auto micros = [](double us) {
        char text[32];
        std::snprintf(text, sizeof text, "%.0f us", us);
        return std::string(text);
    };
    const bool peer_works = p.peer_problem.empty() && p.access_forward && p.access_backward && p.peer_exact;
    if (p.requested == DeviceLinkMode::Peer && !peer_works) {
        throw DeviceLinkError("--device-link peer: " +
                              (p.peer_problem.empty() ? std::string("peer access was not probed") : p.peer_problem) +
                              " between " + p.devices);
    }
    if (p.requested == DeviceLinkMode::Host) {
        p.backend = DeviceLinkBackend::HostStaged;
        p.reason  = "forced by --device-link host";
    } else if (p.requested == DeviceLinkMode::Peer) {
        p.backend = DeviceLinkBackend::Peer;
        p.reason  = "forced by --device-link peer; peer round trip " + micros(p.peer_round_trip_us) +
                    ", host-staged " + micros(p.host_round_trip_us);
    } else if (!peer_works) {
        p.backend = DeviceLinkBackend::HostStaged;
        p.reason  = "peer unavailable: " + p.peer_problem;
    } else if (p.peer_round_trip_us < p.host_round_trip_us) {
        p.backend = DeviceLinkBackend::Peer;
        p.reason  = "peer round trip " + micros(p.peer_round_trip_us) + " beats host-staged " +
                    micros(p.host_round_trip_us);
    } else {
        p.backend = DeviceLinkBackend::HostStaged;
        p.reason  = "peer round trip " + micros(p.peer_round_trip_us) + " does not beat host-staged " +
                    micros(p.host_round_trip_us);
    }
    return p;
}

DeviceLinkProbe measure_device_link(DeviceLink::Endpoint from, DeviceLink::Endpoint to,
                                    DeviceLinkMode mode) {
    if (from.device == to.device) {
        throw std::invalid_argument("device link probe: two different devices");
    }
    DeviceLinkProbe out;
    out.requested        = mode;
    out.round_trip_bytes = kDeviceLinkProbeBytes;
    out.devices          = device_label(from.device) + " and " + device_label(to.device);
    if (mode != DeviceLinkMode::Host) {
        int forward = 0, backward = 0;
        const auto query = [](int& flag, Device a, Device b) {
            const cudaError_t error = cudaDeviceCanAccessPeer(&flag, a.index(), b.index());
            if (error != cudaSuccess) {
                (void)cudaGetLastError();
                flag = 0;
            }
        };
        query(forward, from.device, to.device);
        query(backward, to.device, from.device);
        out.access_forward  = forward != 0;
        out.access_backward = backward != 0;
        if (!out.access_forward || !out.access_backward) {
            out.peer_problem = std::string("cudaDeviceCanAccessPeer is ") + (out.access_forward ? "1" : "0") +
                               " from " + std::to_string(from.device.index()) + " to " +
                               std::to_string(to.device.index()) + " and " + (out.access_backward ? "1" : "0") +
                               " the other way (peer access needs a P2P-capable path such as an NVLink bridge)";
        } else {
            try {
                out.peer_exact = pattern_survives(DeviceLinkBackend::Peer, from, to);
                if (!out.peer_exact) {
                    out.peer_problem = "a 4 KiB test pattern did not arrive byte-exact over peer copies";
                } else {
                    out.peer_round_trip_us =
                        median_round_trip_us(DeviceLinkBackend::Peer, from, to, kDeviceLinkProbeBytes);
                }
            } catch (const DeviceLinkError& error) {
                out.peer_problem = error.what();
            }
        }
    }
    out.host_round_trip_us =
        median_round_trip_us(DeviceLinkBackend::HostStaged, from, to, kDeviceLinkProbeBytes);
    return out;
}

DeviceLinkProbe probe_device_link(DeviceLink::Endpoint from, DeviceLink::Endpoint to,
                                  DeviceLinkMode mode) {
    return decide_device_link(measure_device_link(from, to, mode));
}

} // namespace ninfer
