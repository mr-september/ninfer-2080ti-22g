// The residual edit file: a written edit reads back normalized, and every header or body that does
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
    edit.cap        = true;
    edit.visits     = {4, 30, 47};
    edit.scales     = {1.0f, 0.5f, 2.5f};
    edit.offsets    = {0.0f, -1.5f, 3.0f};
    edit.directions = {3, 0, 4, 0, 0, 2, 0, 0, 1, 1, 1, 1};
    ink::write_residual_edit(path, edit);
    const ink::ResidualEdit read = ink::read_residual_edit(path, config);
    expect(read.cap, "cap flag round trip");
    expect(read.visits == edit.visits && read.scales == edit.scales && read.offsets == edit.offsets, "entries round trip");
    expect(std::abs(read.directions[0] - 0.6f) < 1e-7f && std::abs(read.directions[2] - 0.8f) < 1e-7f &&
               std::abs(read.directions[5] - 1.0f) < 1e-7f && std::abs(read.directions[8] - 0.5f) < 1e-7f,
           "every direction normalized to unit length");
    expect(read.find(30) == 1 && read.find(47) == 2 && read.find(5) == -1 && read.find(48) == -1,
           "entry lookup by visit");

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
