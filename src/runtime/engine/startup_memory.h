#pragma once

#include "core/device.h"

namespace ninfer::runtime {

// Startup has one Device owner. Snapshots are taken with its transfers and work settled.
// Re-read after destroying a candidate: retained driver storage is already charged.
// Headroom cushions planning.
class StartupMemoryBudget {
public:
    StartupMemoryBudget(DeviceMemorySnapshot initial, std::size_t limit, std::size_t headroom);
    [[nodiscard]] std::size_t available(DeviceMemorySnapshot current) const;
    [[nodiscard]] bool fits(DeviceMemorySnapshot current) const noexcept;
    [[nodiscard]] std::int64_t retained(DeviceMemorySnapshot current,
                                        std::size_t owned_bytes) const;

    [[nodiscard]] std::size_t limit() const noexcept { return limit_; }

    [[nodiscard]] std::size_t headroom() const noexcept { return headroom_; }

private:
    DeviceMemorySnapshot initial_;
    std::size_t limit_, headroom_;
};

// The most a device may use at startup: `available` bytes, lowered to the MiB the environment
// variable `variable` names when it is set (a positive integer).
[[nodiscard]] std::size_t limit_from_environment(const char* variable, std::size_t available);

// The budget of a device that holds components besides the main one: its snapshot now, limited by
// NINFER_VRAM_BUDGET_MIB_<ordinal> (NINFER_VRAM_BUDGET_MIB limits the main device only).
[[nodiscard]] StartupMemoryBudget sidecar_budget(Device device, std::size_t headroom);

} // namespace ninfer::runtime
