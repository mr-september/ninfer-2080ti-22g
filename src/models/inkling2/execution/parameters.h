#pragma once

#include "models/inkling2/execution/profile.h"
#include "models/inkling2/model.h"

#include <memory>

namespace ninfer::models::inkling2::execution {

// Cold native preparation owner, stable before startup sizing and execution. The Executor
// resolves weights by name from the source Model, so this holds no tensors; all weight addresses
// borrow the Model.
class Parameters {
public:
    explicit Parameters(const Model& source, std::shared_ptr<const ModelProfile> profile = {})
        : model(source), profile(profile ? std::move(profile) : describe_model(source)) {}
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    const std::shared_ptr<const ModelProfile> profile;
};

} // namespace ninfer::models::inkling2::execution
