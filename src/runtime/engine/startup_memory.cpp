#include "runtime/engine/startup_memory.h"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::runtime {

StartupMemoryBudget::StartupMemoryBudget(DeviceMemorySnapshot initial, std::size_t limit,
                                         std::size_t headroom)
    : initial_(initial), limit_(std::min(initial.free_bytes, limit)), headroom_(headroom) {
    if (limit_ <= headroom_)
        throw std::invalid_argument("Device budget is smaller than runtime headroom");
}

std::size_t StartupMemoryBudget::available(DeviceMemorySnapshot current) const {
    const auto consumed = static_cast<std::size_t>(
        std::max<std::int64_t>(0, device_memory_growth(initial_, current)));
    const auto remaining = std::min(current.free_bytes, consumed < limit_ ? limit_ - consumed : 0);
    return remaining > headroom() ? remaining - headroom() : 0;
}

bool StartupMemoryBudget::fits(DeviceMemorySnapshot current) const noexcept {
    const auto consumed = device_memory_growth(initial_, current);
    return consumed <= static_cast<std::int64_t>(limit_);
}

std::int64_t StartupMemoryBudget::retained(DeviceMemorySnapshot current,
                                           std::size_t owned_bytes) const {
    return device_memory_growth(initial_, current) - static_cast<std::int64_t>(owned_bytes);
}

std::size_t limit_from_environment(const char* variable, std::size_t available) {
    const char* value = std::getenv(variable);
    if (!value) return available;
    const std::string_view text(value);
    std::uint64_t mib = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), mib);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || !mib ||
        mib > std::numeric_limits<std::size_t>::max() / (1024ULL * 1024)) {
        throw std::invalid_argument(std::string(variable) + " requires a positive MiB integer");
    }
    return std::min(available, static_cast<std::size_t>(mib * 1024 * 1024));
}

StartupMemoryBudget sidecar_budget(Device device, std::size_t headroom) {
    const auto initial         = device_memory_snapshot(device);
    const std::string variable = "NINFER_VRAM_BUDGET_MIB_" + std::to_string(device.index());
    return StartupMemoryBudget(initial, limit_from_environment(variable.c_str(), initial.free_bytes),
                               headroom);
}

} // namespace ninfer::runtime
