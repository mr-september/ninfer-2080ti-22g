#pragma once

// A one-way copy path between two CUDA devices of the process, for a component that runs on another
// device than the target it reads (Inkling-2-Mini's DSpark drafter). Two backends with the same
// contract: host-staged (a device-to-host copy into a pinned slot on a stream the link owns, then a
// host-to-device copy on the destination stream) and peer (one cudaMemcpyPeerAsync). Every ordering
// is stream and event ordering; the host never waits inside a call, and the link allocates nothing
// after construction. The source and destination buffers belong to the caller.
//
// A slot is one transfer in flight. Per transfer, on the thread that drives both devices:
//   link.acquire(slot);                    // source stream waits for the slot's previous send to have read the source buffer
//   ... enqueue the producer of the source buffer on from.stream ...
//   link.send(slot, src, dst, bytes);      // everything on from.stream so far, then the copy, then to.stream is ordered after it
//   ... enqueue the consumer of dst on to.stream ...
// The source and destination may be the same device (loopback): the backends then copy within it.

#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/types.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer {

enum class DeviceLinkBackend : std::uint8_t { HostStaged, Peer };

[[nodiscard]] const char* device_link_backend_name(DeviceLinkBackend) noexcept;
[[nodiscard]] const char* device_link_mode_name(DeviceLinkMode) noexcept;

// A CUDA failure on a link or on the device behind it; the message names the device.
class DeviceLinkError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeviceLink {
public:
    struct Endpoint {
        Device device;
        cudaStream_t stream = nullptr; // the stream the device's work is ordered on
    };

    // `slots` transfers of up to `slot_bytes` each. The Peer backend enables peer access between two
    // different devices in both directions (and throws DeviceLinkError where the driver refuses).
    DeviceLink(DeviceLinkBackend backend, Endpoint from, Endpoint to, std::size_t slot_bytes,
               int slots);
    ~DeviceLink();
    DeviceLink(const DeviceLink&)            = delete;
    DeviceLink& operator=(const DeviceLink&) = delete;

    [[nodiscard]] DeviceLinkBackend backend() const noexcept { return backend_; }
    [[nodiscard]] int slots() const noexcept { return int(slots_.size()); }
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return slot_bytes_; }
    [[nodiscard]] const Endpoint& from() const noexcept { return from_; }
    [[nodiscard]] const Endpoint& to() const noexcept { return to_; }
    // Pinned host bytes this link holds (zero for Peer).
    [[nodiscard]] std::size_t host_bytes() const noexcept { return staging_.size(); }
    [[nodiscard]] static std::size_t host_bytes_for(DeviceLinkBackend, std::size_t slot_bytes, int slots) noexcept;

    // The source stream waits until the slot's previous send has finished reading its source buffer.
    void acquire(int slot);

    // Enqueues the transfer of `bytes` (at most slot_bytes) from device memory `src` of the source to
    // `dst` of the destination; the destination stream is ordered after its completion.
    void send(int slot, const void* src, void* dst, std::size_t bytes);

    // The host waits for every enqueued send to have completed on both devices.
    void synchronize();

private:
    struct Slot {
        cudaEvent_t produced = nullptr; // from.device, on from.stream: the source buffer is final
        cudaEvent_t sent     = nullptr; // from.device, on the copy stream: the source buffer has been read
        cudaEvent_t landed   = nullptr; // to.device, on to.stream: the staging slot has been read (host-staged)
    };

    void check(cudaError_t, const char* what, Device) const;

    DeviceLinkBackend backend_;
    Endpoint from_, to_;
    std::size_t slot_bytes_;
    cudaStream_t copy_ = nullptr; // from.device: the legs the link owns
    std::vector<Slot> slots_;
    PinnedHostBuffer staging_;
};

// What `probe_device_link` found between two devices.
struct DeviceLinkProbe {
    DeviceLinkMode requested = DeviceLinkMode::Auto;
    bool access_forward  = false;       // cudaDeviceCanAccessPeer(from, to)
    bool access_backward = false;       // cudaDeviceCanAccessPeer(to, from)
    bool peer_exact      = false;       // a 4 KiB pattern crossed both ways byte-exact over the peer backend
    double peer_round_trip_us = 0.0;    // median, 0 when peer was not measured
    double host_round_trip_us = 0.0;    // median of the host-staged path measured the same way
    std::size_t round_trip_bytes = 0;   // bytes each way in a timed round trip
    std::string devices;                // "device 0 (name, bus id) and device 1 (name, bus id)"
    std::string peer_problem;           // why peer cannot be used, empty when it can (or was not tested)
    DeviceLinkBackend backend = DeviceLinkBackend::HostStaged;
    std::string reason;                 // why `backend` was chosen
};

// The bytes of a default 3-row speculative round (anchor and two drafts of 36,864 B of taps each, plus 12 B per row of positions).
inline constexpr std::size_t kDeviceLinkProbeBytes = 110'592;

// Measures what the link between `from` and `to` can do: the peer access queries, the exact pattern
// and median round trips of kDeviceLinkProbeBytes over each backend (peer only when `mode` is not
// Host and the queries pass). Decides nothing.
[[nodiscard]] DeviceLinkProbe measure_device_link(DeviceLink::Endpoint from, DeviceLink::Endpoint to,
                                                  DeviceLinkMode mode);

// Selects the backend from measurements (a pure function): Host selects staging; Peer requires access,
// exactness and no problem, else throws DeviceLinkError with the reason; Auto takes peer when both
// pass and its median beats host staging, else staging.
[[nodiscard]] DeviceLinkProbe decide_device_link(DeviceLinkProbe measured);

// decide_device_link(measure_device_link(from, to, mode)). Distinct devices only.
[[nodiscard]] DeviceLinkProbe probe_device_link(DeviceLink::Endpoint from, DeviceLink::Endpoint to,
                                                DeviceLinkMode mode);

} // namespace ninfer
