#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace ninfer::models::inkling2 {

struct Config;

// A rank-1 edit of the residual stream per visit: after each listed visit (0 to 47 in execution
// order: layers 0 to 5, 6 to 17 three times, 18 to 23) the current state h of every row becomes
// h - scale a r with that visit's unit direction r and a = h . r - offset; with `cap` set a is
// clipped below at zero, so only the component above `offset` is removed (a cap on the activation
// along r), and states below it are unchanged. Offset 0 without `cap` is the projection
// h - scale (h . r) r. The executor applies it; the weights are untouched, and without an edit the
// executor runs as before.
struct ResidualEdit {
    std::uint32_t hidden = 0;
    bool cap             = false;       // one-sided: only h . r above the offset is removed
    std::vector<std::uint32_t> visits;  // ascending, unique
    std::vector<float> scales;          // per entry
    std::vector<float> offsets;         // per entry
    std::vector<float> directions;      // [entries][hidden], unit rows

    [[nodiscard]] std::size_t entries() const noexcept { return visits.size(); }
    // The entry of a visit, or -1.
    [[nodiscard]] int find(std::uint32_t visit) const noexcept;
};

// The direction file, little endian: "I2REDIT1", u32 hidden_size, u32 entries, u32 cap (0 or 1),
// then per entry u32 visit, f32 scale, f32 offset, f32 direction[hidden_size]. Reading checks the
// geometry against `config`
// and normalizes every direction to unit length; any mismatch throws std::invalid_argument.
[[nodiscard]] ResidualEdit read_residual_edit(const std::filesystem::path&, const Config& config);

void write_residual_edit(const std::filesystem::path&, const ResidualEdit&);

} // namespace ninfer::models::inkling2
