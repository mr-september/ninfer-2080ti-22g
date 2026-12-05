#pragma once

#include "artifact/reader.h"

#include <filesystem>
#include <string_view>

namespace ninfer::test {

// Whether the artifact carries a companion component (mtp, vision, dflash, dflash2). A real-model
// test of a companion reports a skip (CTest SKIP_RETURN_CODE 77) on an artifact without it, as it
// does without NINFER_TEST_ARTIFACT: the test could not run, which says nothing against the code.
inline bool artifact_has_component(const char* path, std::string_view component) {
    const artifact::Reader reader{std::filesystem::path(path)};
    return reader.directory().components.contains(component);
}

} // namespace ninfer::test
