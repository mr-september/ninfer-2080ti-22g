#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace ninfer::models::inkling2 {

struct Config;

// Where an entry acts: on the state a visit leaves (after its FFN residual update), or on the
// attention output projection (`attn.wo_ud`, FP32 [rows][hidden]) of a visit, before its per-channel
// post-convolution and the residual add.
enum class EditSite : std::uint32_t { Residual = 0, AttnOut = 1 };

// A rank-1 edit per (site, visit), visits 0 to 47 in execution order (layers 0 to 5, 6 to 17 three
// times, 18 to 23): the row x at the site becomes x - scale a r with that entry's unit direction r and
// a = x . r - offset; with `cap` set a is clipped below at zero, so only the component above `offset`
// is removed (a cap on the activation along r), and rows below it are unchanged. Offset 0 without
// `cap` is the projection x - scale (x . r) r. At the attention-output site an entry is a projection
// (no cap, offset 0): with scale s it is the output-space edit W' = (I - s r r^T) W of the stored
// `wo_ud`, applied at the listed visits (the three visits of a looped layer share one stored weight,
// so an edit baked into it would list all three with one direction). The executor applies it; the
// weights are untouched, and without an edit the executor runs as before.
struct ResidualEdit {
    std::uint32_t hidden = 0;
    // Per entry, ascending by (site, visit), unique.
    std::vector<EditSite> sites;
    std::vector<std::uint32_t> visits;
    std::vector<std::uint8_t> caps;     // one-sided: only x . r above the offset is removed
    std::vector<float> scales;
    std::vector<float> offsets;
    std::vector<float> directions;      // [entries][hidden], unit rows

    [[nodiscard]] std::size_t entries() const noexcept { return visits.size(); }
    // The entry of a site and visit, or -1.
    [[nodiscard]] int find(EditSite site, std::uint32_t visit) const noexcept;
};

// The direction file, little endian: "I2REDIT2", u32 hidden_size, u32 entries, then per entry u32 site
// (0 residual, 1 attention output), u32 cap (0 or 1), u32 visit, f32 scale, f32 offset,
// f32 direction[hidden_size]. Reading checks the geometry against `config` and normalizes every
// direction to unit length; any mismatch throws std::invalid_argument.
[[nodiscard]] ResidualEdit read_residual_edit(const std::filesystem::path&, const Config& config);

void write_residual_edit(const std::filesystem::path&, const ResidualEdit&);

} // namespace ninfer::models::inkling2
