// The device link (core/device_link.h): both backends byte-exact over 4 KiB to 64 MiB, the ordering
// the contract promises (producer before copy, consumer after it, slot backpressure, source reuse
// after acquire) with a delay kernel that makes a missing edge show, the probe's refusals, and with
// two visible devices the same cases across them (the peer backend only where the probe finds peer
// access, which is when an NVLink bridge is present). `--bench` prints the probe and per-size
// latencies instead.
#include "core/buffer.h"
#include "core/device.h"
#include "core/device_link.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

int failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

__global__ void spin_kernel(long long cycles) {
    const long long start = clock64();
    while (clock64() - start < cycles) {}
}

__global__ void fill_kernel(std::uint8_t* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; i < n;
         i += std::size_t(gridDim.x) * blockDim.x) {
        p[i] = std::uint8_t((i * 2654435761u + seed * 40503u) >> 13);
    }
}

std::vector<std::uint8_t> pattern(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) { v[i] = std::uint8_t((i * 2654435761u + seed * 40503u) >> 13); }
    return v;
}

// Launches on `stream` of `device`.
void delay(Device device, cudaStream_t stream, double milliseconds) {
    CudaDeviceScope scope(device);
    int khz = 0;
    cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, device.index());
    spin_kernel<<<1, 1, 0, stream>>>((long long)(milliseconds * khz));
}

void fill(Device device, cudaStream_t stream, void* p, std::size_t n, std::uint32_t seed) {
    CudaDeviceScope scope(device);
    fill_kernel<<<64, 256, 0, stream>>>(static_cast<std::uint8_t*>(p), n, seed);
}

void sync(Device device, cudaStream_t stream) {
    CudaDeviceScope scope(device);
    cudaStreamSynchronize(stream);
}

bool equals(const DeviceBuffer& buffer, const std::vector<std::uint8_t>& want, std::size_t n) {
    std::vector<std::uint8_t> got(n);
    buffer.copy_to_host(got.data(), n);
    return std::memcmp(got.data(), want.data(), n) == 0;
}

// One device's context and a second stream on it, or a separate device's context.
struct Side {
    Device device;
    cudaStream_t stream = nullptr;
};

void exactness(const char* name, DeviceLinkBackend backend, Side from, Side to) {
    constexpr std::size_t kMax = std::size_t(64) << 20;
    DeviceLink link(backend, {from.device, from.stream}, {to.device, to.stream}, kMax, 2);
    DeviceBuffer src(from.device, kMax), dst(to.device, kMax);
    for (std::size_t bytes : {std::size_t(4096), std::size_t(110'592), std::size_t(1) << 20,
                              std::size_t(7) * 1000 * 1000 + 13, kMax}) {
        const int slot = int(bytes & 1);
        dst.fill(0);
        link.acquire(slot);
        fill(from.device, from.stream, src.data(), bytes, std::uint32_t(bytes));
        link.send(slot, src.data(), dst.data(), bytes);
        sync(to.device, to.stream);
        expect(equals(dst, pattern(bytes, std::uint32_t(bytes)), bytes),
               std::string(name) + ": " + std::to_string(bytes) + " bytes exact");
    }
}

void ordering(const char* name, DeviceLinkBackend backend, Side from, Side to) {
    constexpr std::size_t kBytes = 1 << 20;
    DeviceLink link(backend, {from.device, from.stream}, {to.device, to.stream}, kBytes, 1);
    DeviceBuffer src(from.device, kBytes), dst(to.device, kBytes), seen(to.device, kBytes);

    // The producer finishes late; the consumer's copy of the destination, enqueued right after the
    // send, must still see its output.
    dst.fill(0);
    seen.fill(0);
    link.acquire(0);
    delay(from.device, from.stream, 30);
    fill(from.device, from.stream, src.data(), kBytes, 11);
    link.send(0, src.data(), dst.data(), kBytes);
    {
        CudaDeviceScope scope(to.device);
        cudaMemcpyAsync(seen.data(), dst.data(), kBytes, cudaMemcpyDeviceToDevice, to.stream);
    }
    sync(to.device, to.stream);
    expect(equals(seen, pattern(kBytes, 11), kBytes), std::string(name) + ": consumer sees the late producer");

    // Backpressure and source reuse: the destination side stalls first, so the second and third
    // transfers' staging reads and the source rewrites between them all run while it is stalled.
    // Every destination must still hold its own transfer.
    DeviceBuffer dst2(to.device, kBytes), dst3(to.device, kBytes);
    delay(to.device, to.stream, 40);
    link.acquire(0);
    fill(from.device, from.stream, src.data(), kBytes, 21);
    link.send(0, src.data(), dst.data(), kBytes);
    link.acquire(0);
    fill(from.device, from.stream, src.data(), kBytes, 22);
    link.send(0, src.data(), dst2.data(), kBytes);
    link.acquire(0);
    fill(from.device, from.stream, src.data(), kBytes, 23);
    link.send(0, src.data(), dst3.data(), kBytes);
    link.synchronize();
    expect(equals(dst, pattern(kBytes, 21), kBytes), std::string(name) + ": first of three queued sends");
    expect(equals(dst2, pattern(kBytes, 22), kBytes), std::string(name) + ": second of three queued sends");
    expect(equals(dst3, pattern(kBytes, 23), kBytes), std::string(name) + ": third of three queued sends");
}

void run_cases(const char* name, DeviceLinkBackend backend, Side from, Side to) {
    const std::string tag = std::string(name) + " " + device_link_backend_name(backend);
    try {
        exactness(tag.c_str(), backend, from, to);
        ordering(tag.c_str(), backend, from, to);
    } catch (const std::exception& error) {
        expect(false, tag + ": " + error.what());
    }
}

// The backend decision over synthetic measurements: every branch, no device needed.
void decisions() {
    const auto measured = [](DeviceLinkMode mode, bool fwd, bool back, bool exact, double peer_us, double host_us) {
        DeviceLinkProbe p;
        p.requested          = mode;
        p.access_forward     = fwd;
        p.access_backward    = back;
        p.peer_exact         = exact;
        p.peer_round_trip_us = peer_us;
        p.host_round_trip_us = host_us;
        p.devices            = "device 0 and device 1";
        if (mode != DeviceLinkMode::Host && !(fwd && back)) { p.peer_problem = "no peer access"; }
        if (mode != DeviceLinkMode::Host && fwd && back && !exact) { p.peer_problem = "pattern differs"; }
        return p;
    };
    const auto backend = [&](DeviceLinkMode m, bool f, bool b, bool e, double pu, double hu) {
        return decide_device_link(measured(m, f, b, e, pu, hu)).backend;
    };
    expect(backend(DeviceLinkMode::Auto, false, false, false, 0, 180) == DeviceLinkBackend::HostStaged, "decide: auto without access is host-staged");
    expect(backend(DeviceLinkMode::Auto, true, false, false, 0, 180) == DeviceLinkBackend::HostStaged, "decide: auto with one-way access is host-staged");
    expect(backend(DeviceLinkMode::Auto, true, true, false, 20, 180) == DeviceLinkBackend::HostStaged, "decide: auto with an inexact copy is host-staged");
    expect(backend(DeviceLinkMode::Auto, true, true, true, 20, 180) == DeviceLinkBackend::Peer, "decide: auto takes a faster peer");
    expect(backend(DeviceLinkMode::Auto, true, true, true, 200, 180) == DeviceLinkBackend::HostStaged, "decide: auto keeps staging when peer is slower");
    expect(backend(DeviceLinkMode::Host, true, true, true, 20, 180) == DeviceLinkBackend::HostStaged, "decide: host forces staging");
    expect(backend(DeviceLinkMode::Peer, true, true, true, 200, 180) == DeviceLinkBackend::Peer, "decide: peer forces peer even when slower");
    for (const bool exact : {false, true}) {
        bool threw = false;
        std::string message;
        try {
            (void)decide_device_link(measured(DeviceLinkMode::Peer, exact, false, exact, 0, 180));
        } catch (const DeviceLinkError& error) {
            threw   = true;
            message = error.what();
        }
        expect(threw && message.find("--device-link peer") != std::string::npos &&
                   message.find("device 0 and device 1") != std::string::npos,
               "decide: peer without access fails naming the devices: " + message);
    }
    bool threw = false;
    try {
        (void)decide_device_link(measured(DeviceLinkMode::Peer, true, true, false, 0, 180));
    } catch (const DeviceLinkError&) { threw = true; }
    expect(threw, "decide: peer with an inexact copy fails");
}

 void probe_refusals(Side a, Side b, bool peer_expected) {
    const DeviceLink::Endpoint from{a.device, a.stream}, to{b.device, b.stream};
    const DeviceLinkProbe host = probe_device_link(from, to, DeviceLinkMode::Host);
    expect(host.backend == DeviceLinkBackend::HostStaged && host.host_round_trip_us > 0,
           "probe: host mode selects staging and measures it");
    const DeviceLinkProbe automatic = probe_device_link(from, to, DeviceLinkMode::Auto);
    std::printf("probe auto: access %d/%d exact %d peer %.0f us host %.0f us -> %s (%s)\n",
                automatic.access_forward, automatic.access_backward, automatic.peer_exact,
                automatic.peer_round_trip_us, automatic.host_round_trip_us,
                device_link_backend_name(automatic.backend), automatic.reason.c_str());
    if (!peer_expected) {
        expect(automatic.backend == DeviceLinkBackend::HostStaged, "probe: auto selects host staging without peer access");
        bool threw = false;
        std::string message;
        try {
            (void)probe_device_link(from, to, DeviceLinkMode::Peer);
        } catch (const DeviceLinkError& error) {
            threw   = true;
            message = error.what();
        }
        expect(threw && message.find("--device-link peer") != std::string::npos &&
                   message.find(std::to_string(a.device.index())) != std::string::npos,
               "probe: peer mode fails with a message naming the devices: " + message);
    } else {
        expect(automatic.peer_exact, "probe: the peer pattern is exact");
        (void)probe_device_link(from, to, DeviceLinkMode::Peer);
    }
}

void bench(Side a, Side b) {
    const DeviceLinkProbe probe = probe_device_link({a.device, a.stream}, {b.device, b.stream}, DeviceLinkMode::Auto);
    std::printf("probe: access %d/%d exact %d peer %.1f us host %.1f us (%zu B round trip) -> %s (%s)\n",
                probe.access_forward, probe.access_backward, probe.peer_exact,
                probe.peer_round_trip_us, probe.host_round_trip_us, probe.round_trip_bytes,
                device_link_backend_name(probe.backend), probe.reason.c_str());
    std::printf("device link latency, microseconds, median of 100, one way %d -> %d | host-staged | peer\n",
                a.device.index(), b.device.index());
    for (const bool peer : {false, true}) {
        if (peer && !(probe.access_forward && probe.access_backward)) { continue; }
        for (std::size_t bytes : {std::size_t(4096), std::size_t(16) << 10, std::size_t(64) << 10,
                                  std::size_t(256) << 10, std::size_t(1) << 20, std::size_t(4) << 20,
                                  std::size_t(16) << 20, std::size_t(64) << 20}) {
            DeviceLink link(peer ? DeviceLinkBackend::Peer : DeviceLinkBackend::HostStaged,
                            {a.device, a.stream}, {b.device, b.stream}, bytes, 1);
            DeviceBuffer src(a.device, bytes), dst(b.device, bytes);
            std::vector<double> us;
            for (int i = 0; i < 25; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                link.acquire(0);
                link.send(0, src.data(), dst.data(), bytes);
                sync(b.device, b.stream);
                if (i >= 5) { us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count()); }
            }
            std::sort(us.begin(), us.end());
            std::printf("%10zu B  %s  %10.1f\n", bytes, peer ? "peer       " : "host-staged", us[us.size() / 2]);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::cout << "no CUDA device: skipped\n";
        return 77;
    }
    const bool run_bench = argc > 1 && std::string(argv[1]) == "--bench";
    DeviceContext main_context(0);
    CudaStream second_stream(main_context);
    const Side primary{main_context.device(), main_context.stream()};
    const Side loop{main_context.device(), second_stream.stream()};

    std::unique_ptr<SidecarDevice> other;
    Side remote{};
    if (count >= 2) {
        other  = std::make_unique<SidecarDevice>(1);
        remote = Side{other->context().device(), other->context().stream()};
    }
    if (run_bench) {
        bench(primary, count >= 2 ? remote : loop);
        return 0;
    }

    decisions();
    run_cases("loopback", DeviceLinkBackend::HostStaged, primary, loop);
    run_cases("loopback", DeviceLinkBackend::Peer, primary, loop);
    if (count >= 2) {
        const DeviceLinkProbe probe = probe_device_link({primary.device, primary.stream},
                                                        {remote.device, remote.stream}, DeviceLinkMode::Auto);
        const bool peer = probe.access_forward && probe.access_backward;
        run_cases("0->1", DeviceLinkBackend::HostStaged, primary, remote);
        run_cases("1->0", DeviceLinkBackend::HostStaged, remote, primary);
        if (peer) {
            run_cases("0->1", DeviceLinkBackend::Peer, primary, remote);
            run_cases("1->0", DeviceLinkBackend::Peer, remote, primary);
        } else {
            std::cout << "no peer access between devices 0 and 1: the peer backend is tested on the loopback only\n";
        }
        probe_refusals(primary, remote, peer);
    } else {
        std::cout << "one visible device: cross-device cases skipped\n";
    }
    if (failures == 0) { std::cout << "device link: ok\n"; }
    return failures == 0 ? 0 : 1;
}
