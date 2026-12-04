#pragma once

#include "artifact/reader.h"
#include "models/registry.h"
#include "ninfer/types.h"
#include "product/defaults.h"

#include <filesystem>

namespace ninfer::product {

// The architecture of the artifact's text component, read from its directory without loading
// weights. The executables use it to choose family defaults before the Engine exists.
[[nodiscard]] inline models::Architecture artifact_architecture(const std::filesystem::path& path) {
    const artifact::Reader reader(path);
    return models::resolve_architecture(reader.directory());
}

// What Inkling-2-Mini speculates with when no flag chose: its DSpark drafter at the default width when
// the artifact carries one, otherwise nothing. Other families use the flags' values.
[[nodiscard]] inline SpeculativeOptions
resolve_speculative(const std::filesystem::path& path, const SpeculativeOptions& requested,
                    bool explicit_flags) {
    const artifact::Reader reader(path);
    if (models::resolve_architecture(reader.directory()) != models::Architecture::Inkling2 ||
        explicit_flags) {
        return requested;
    }
    if (!reader.directory().components.contains("dspark")) { return {}; }
    return {SpeculativeBackend::DSpark, kDefaultDsparkDraftTokens, ProposalHead::Full};
}

} // namespace ninfer::product
