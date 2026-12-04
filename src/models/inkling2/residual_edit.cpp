#include "models/inkling2/residual_edit.h"

#include "models/inkling2/port_config.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

static_assert(std::endian::native == std::endian::little, "the direction file is little endian");

constexpr std::array<char, 8> kMagic = {'I', '2', 'R', 'E', 'D', 'I', 'T', '1'};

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

int ResidualEdit::find(std::uint32_t visit) const noexcept {
    const auto at = std::lower_bound(visits.begin(), visits.end(), visit);
    return at != visits.end() && *at == visit ? int(at - visits.begin()) : -1;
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
    const auto cap         = read_value<std::uint32_t>(in, path);
    if (cap > 1) { fail(path, "cap is 0 or 1"); }
    edit.cap = cap == 1;
    const std::uint64_t visits = config.loop.visits_per_token(config.num_hidden_layers);
    if (edit.hidden != config.hidden_size) {
        fail(path, "width " + std::to_string(edit.hidden) + " differs from the model's " +
                       std::to_string(config.hidden_size));
    }
    if (entries == 0 || entries > visits) {
        fail(path, std::to_string(entries) + " entries for a model of " + std::to_string(visits) +
                       " visits");
    }
    edit.visits.resize(entries);
    edit.scales.resize(entries);
    edit.offsets.resize(entries);
    edit.directions.resize(std::size_t(entries) * edit.hidden);
    for (std::uint32_t e = 0; e < entries; ++e) {
        edit.visits[e] = read_value<std::uint32_t>(in, path);
        edit.scales[e]  = read_value<float>(in, path);
        edit.offsets[e] = read_value<float>(in, path);
        if (edit.visits[e] >= visits || (e > 0 && edit.visits[e] <= edit.visits[e - 1])) {
            fail(path, "visits must be ascending, unique and below " + std::to_string(visits));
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
    if (edit.visits.size() != edit.scales.size() || edit.visits.size() != edit.offsets.size() ||
        edit.directions.size() != edit.visits.size() * edit.hidden) {
        throw std::invalid_argument("residual edit: entries, scales, offsets and directions disagree");
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) { fail(path, "cannot create"); }
    const auto entries = std::uint32_t(edit.visits.size());
    out.write(kMagic.data(), kMagic.size());
    out.write(reinterpret_cast<const char*>(&edit.hidden), 4);
    out.write(reinterpret_cast<const char*>(&entries), 4);
    const std::uint32_t cap = edit.cap ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&cap), 4);
    for (std::uint32_t e = 0; e < entries; ++e) {
        out.write(reinterpret_cast<const char*>(&edit.visits[e]), 4);
        out.write(reinterpret_cast<const char*>(&edit.scales[e]), 4);
        out.write(reinterpret_cast<const char*>(&edit.offsets[e]), 4);
        out.write(reinterpret_cast<const char*>(edit.directions.data() + std::size_t(e) * edit.hidden),
                  std::streamsize(edit.hidden) * 4);
    }
    if (!out) { fail(path, "write failed"); }
}

} // namespace ninfer::models::inkling2
