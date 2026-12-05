// The edit file: a written edit reads back normalized, and every header or body that does
// not fit the model is refused. No artifact or GPU.
#include "models/inkling2/port_config.h"
#include "models/inkling2/residual_edit.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

namespace ink = ninfer::models::inkling2;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL " << what << "\n";
        ++failures;
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

} // namespace

int main() {
    ink::Config config;  // 24 layers, layers 6..17 three times: 48 visits
    config.hidden_size       = 4;
    config.num_hidden_layers = 24;
    config.loop              = {.start = 6, .end = 18, .count = 3, .controller_rank = 64};
    const auto path          = std::filesystem::temp_directory_path() / "ninfer_residual_edit_test.bin";

    ink::ResidualEdit edit;
    edit.hidden     = 4;
    edit.sites      = {ink::EditSite::Residual, ink::EditSite::Residual, ink::EditSite::AttnOut};
    edit.visits     = {4, 30, 47};
    edit.caps       = {1, 0, 0};
    edit.scales     = {1.0f, 0.5f, 2.5f};
    edit.offsets    = {0.0f, -1.5f, 0.0f};
    edit.directions = {3, 0, 4, 0, 0, 2, 0, 0, 1, 1, 1, 1};
    ink::write_residual_edit(path, edit);
    const ink::ResidualEdit read = ink::read_residual_edit(path, config);
    expect(read.sites == edit.sites && read.caps == edit.caps, "site and cap round trip");
    expect(read.visits == edit.visits && read.scales == edit.scales && read.offsets == edit.offsets, "entries round trip");
    expect(std::abs(read.directions[0] - 0.6f) < 1e-7f && std::abs(read.directions[2] - 0.8f) < 1e-7f &&
               std::abs(read.directions[5] - 1.0f) < 1e-7f && std::abs(read.directions[8] - 0.5f) < 1e-7f,
           "every direction normalized to unit length");
    using ink::EditSite;
    expect(read.find(EditSite::Residual, 30) == 1 && read.find(EditSite::AttnOut, 47) == 2 &&
               read.find(EditSite::Residual, 47) == -1 && read.find(EditSite::AttnOut, 4) == -1 &&
               read.find(EditSite::Residual, 5) == -1,
           "entry lookup by site and visit");

    ink::Config narrow = config;
    narrow.hidden_size = 8;
    expect(throws([&] { (void)ink::read_residual_edit(path, narrow); }), "width differs from the model");
    ink::Config shallow = config;
    shallow.num_hidden_layers = 20;
    expect(throws([&] { (void)ink::read_residual_edit(path, shallow); }), "visit beyond the model's");

    ink::ResidualEdit unordered = edit;
    unordered.visits = {4, 4, 47};
    ink::write_residual_edit(path, unordered);
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "visits not ascending");

    ink::ResidualEdit site_order = edit;
    site_order.sites = {EditSite::AttnOut, EditSite::Residual, EditSite::Residual};
    ink::write_residual_edit(path, site_order);
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "sites not ascending");

    ink::ResidualEdit both = edit;  // the same visit at both sites is two entries
    both.sites   = {EditSite::Residual, EditSite::AttnOut, EditSite::AttnOut};
    both.visits  = {47, 4, 47};
    both.caps    = {0, 0, 0};
    both.offsets = {0.0f, 0.0f, 0.0f};
    ink::write_residual_edit(path, both);
    expect(ink::read_residual_edit(path, config).find(EditSite::AttnOut, 47) == 2, "one visit at both sites");

    ink::ResidualEdit capped_attn = edit;
    capped_attn.caps = {0, 0, 1};
    ink::write_residual_edit(path, capped_attn);
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "attention-output cap");
    ink::ResidualEdit offset_attn = edit;
    offset_attn.offsets = {0.0f, -1.5f, 0.5f};
    ink::write_residual_edit(path, offset_attn);
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "attention-output offset");

    ink::ResidualEdit zero = edit;
    zero.directions.assign(12, 0.0f);
    ink::write_residual_edit(path, zero);
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "zero direction");

    ink::write_residual_edit(path, edit);
    {
        std::ofstream append(path, std::ios::binary | std::ios::app);
        append << 'x';
    }
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "trailing bytes");
    {
        std::ofstream bad(path, std::ios::binary | std::ios::trunc);
        bad << "not an edit file at all, but long enough for a header";
    }
    expect(throws([&] { (void)ink::read_residual_edit(path, config); }), "wrong magic");
    expect(throws([&] { (void)ink::read_residual_edit(path.string() + ".missing", config); }), "missing file");
    std::filesystem::remove(path);
    return failures == 0 ? 0 : 1;
}
