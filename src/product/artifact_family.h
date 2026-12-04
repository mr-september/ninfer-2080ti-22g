#pragma once

#include "artifact/reader.h"
#include "models/registry.h"

#include <filesystem>

namespace ninfer::product {

// The architecture of the artifact's text component, read from its directory without loading
// weights. The executables use it to choose family defaults before the Engine exists.
[[nodiscard]] inline models::Architecture artifact_architecture(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    return models::resolve_architecture(reader.directory());
}

} // namespace ninfer::product
