#include "models/inkling2/residual_edit.h"

#include "models/inkling2/port_config.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::inkling2 {
namespace {

static_assert(std::endian::native == std::endian::little, "the direction file is little endian");

constexpr std::array<char, 8> kMagic = {'I', '2', 'R', 'E', 'D', 'I', 'T', '2'};

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
    throw std::invalid_argument("residual edit " + path.string() + ": " + what);
}

template <class T>
T read_value(std::ifstream& in, const std::filesystem::path& path) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (std::size_t(in.gcount()) != sizeof(T)) { fail(path, "truncated"); }
    return value;
}

} // namespace

int ResidualEdit::find(EditSite site, std::uint32_t visit) const noexcept {
    for (std::size_t e = 0; e < visits.size(); ++e) {
        if (sites[e] == site && visits[e] == visit) { return int(e); }
    }
    return -1;
}

ResidualEdit read_residual_edit(const std::filesystem::path& path, const Config& config) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { fail(path, "cannot open"); }
    std::array<char, 8> magic{};
    in.read(magic.data(), std::streamsize(magic.size()));
    if (std::size_t(in.gcount()) != magic.size() || magic != kMagic) {
        fail(path, "not a residual edit file");
    }
    ResidualEdit edit;
    edit.hidden            = read_value<std::uint32_t>(in, path);
    const auto entries     = read_value<std::uint32_t>(in, path);
    const std::uint64_t visits = config.loop.visits_per_token(config.num_hidden_layers);
    if (edit.hidden != config.hidden_size) {
        fail(path, "width " + std::to_string(edit.hidden) + " differs from the model's " +
                       std::to_string(config.hidden_size));
    }
    if (entries == 0 || entries > 2 * visits) {
        fail(path, std::to_string(entries) + " entries for a model of " + std::to_string(visits) +
                       " visits");
    }
    edit.sites.resize(entries);
    edit.visits.resize(entries);
    edit.caps.resize(entries);
    edit.scales.resize(entries);
    edit.offsets.resize(entries);
    edit.directions.resize(std::size_t(entries) * edit.hidden);
    for (std::uint32_t e = 0; e < entries; ++e) {
        const auto site = read_value<std::uint32_t>(in, path);
        const auto cap  = read_value<std::uint32_t>(in, path);
        if (site > 1) { fail(path, "site is 0 (residual) or 1 (attention output)"); }
        if (cap > 1) { fail(path, "cap is 0 or 1"); }
        edit.sites[e]   = EditSite(site);
        edit.caps[e]    = std::uint8_t(cap);
        edit.visits[e]  = read_value<std::uint32_t>(in, path);
        edit.scales[e]  = read_value<float>(in, path);
        edit.offsets[e] = read_value<float>(in, path);
        if (edit.visits[e] >= visits ||
            (e > 0 && std::pair(site, edit.visits[e]) <= std::pair(std::uint32_t(edit.sites[e - 1]),
                                                                    edit.visits[e - 1]))) {
            fail(path, "entries must ascend by site and visit, unique, with visits below " +
                           std::to_string(visits));
        }
        if (edit.sites[e] == EditSite::AttnOut && (cap != 0 || edit.offsets[e] != 0.0f)) {
            fail(path, "an attention-output entry is a projection: cap 0 and offset 0");
        }
        if (!std::isfinite(edit.scales[e]) || !std::isfinite(edit.offsets[e])) {
            fail(path, "scale or offset is not finite");
        }
        float* row = edit.directions.data() + std::size_t(e) * edit.hidden;
        in.read(reinterpret_cast<char*>(row), std::streamsize(edit.hidden) * 4);
        if (std::size_t(in.gcount()) != std::size_t(edit.hidden) * 4) { fail(path, "truncated"); }
        double norm2 = 0.0;
        for (std::uint32_t i = 0; i < edit.hidden; ++i) {
            if (!std::isfinite(row[i])) { fail(path, "direction is not finite"); }
            norm2 += double(row[i]) * double(row[i]);
        }
        if (norm2 <= 0.0) { fail(path, "direction is zero"); }
        const double inv = 1.0 / std::sqrt(norm2);
        for (std::uint32_t i = 0; i < edit.hidden; ++i) { row[i] = float(double(row[i]) * inv); }
    }
    if (in.peek() != std::char_traits<char>::eof()) { fail(path, "size does not match the header"); }
    return edit;
}

void write_residual_edit(const std::filesystem::path& path, const ResidualEdit& edit) {
    const std::size_t n = edit.visits.size();
    if (edit.sites.size() != n || edit.caps.size() != n || edit.scales.size() != n ||
        edit.offsets.size() != n || edit.directions.size() != n * edit.hidden) {
        throw std::invalid_argument(
            "residual edit: sites, visits, caps, scales, offsets and directions disagree");
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { fail(path, "cannot create"); }
    const auto entries = std::uint32_t(n);
    out.write(kMagic.data(), kMagic.size());
    out.write(reinterpret_cast<const char*>(&edit.hidden), 4);
    out.write(reinterpret_cast<const char*>(&entries), 4);
    for (std::uint32_t e = 0; e < entries; ++e) {
        const auto site = std::uint32_t(edit.sites[e]);
        const std::uint32_t cap = edit.caps[e];
        out.write(reinterpret_cast<const char*>(&site), 4);
        out.write(reinterpret_cast<const char*>(&cap), 4);
        out.write(reinterpret_cast<const char*>(&edit.visits[e]), 4);
        out.write(reinterpret_cast<const char*>(&edit.scales[e]), 4);
        out.write(reinterpret_cast<const char*>(&edit.offsets[e]), 4);
        out.write(reinterpret_cast<const char*>(edit.directions.data() + std::size_t(e) * edit.hidden),
                  std::streamsize(edit.hidden) * 4);
    }
    if (!out) { fail(path, "write failed"); }
}

} // namespace ninfer::models::inkling2
