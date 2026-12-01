#include "models/common/bindings.h"

#include "artifact/views.h"

#include <cmath>

namespace ninfer::models {

WeightUseId Bindings::use(WeightId id, std::string_view input) const {
    const auto& parameter = at(id);
    for (std::size_t i = 0; i < parameter.uses.size(); ++i) {
        if (parameter.uses[i].input == input) { return {id, i}; }
    }
    throw artifact::ArtifactError(parameter.reference.name + ": unresolved Use " +
                                  std::string(input));
}

WeightId Bindings::parameter(std::string name, artifact::Shape shape,
                             std::vector<std::string> inputs, std::optional<QType> exact_format) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference = binder.parameter(name, std::move(shape), exact_format);
    for (const auto& input : inputs) {
        const auto& use = binder.use(name, input);
        // No usable policy annotation (row absent, as donor artifacts record for routers, or
        // row without the field) => conservative A16 activations; never silently A8.
        const auto policy = use.activation_policy.value_or(artifact::ActivationPolicy::A16Only);
        WeightUse result;
        result.input = input;
        switch (policy) {
        case artifact::ActivationPolicy::A16Only:
            result.policy = ops::LinearPolicy::A16Only;
            break;
        case artifact::ActivationPolicy::AllowA8:
            result.policy = ops::LinearPolicy::AllowA8;
            break;
        }
        for (const auto& [role, binding] : use.auxiliaries) {
            if (role != "activation_input_divisor") {
                throw artifact::ArtifactError(name + "@" + input + ": unknown auxiliary " + role);
            }
            const auto value = binder.values(binding, QType::FP32).scalar_f32();
            if (!std::isfinite(value) || value <= 0) {
                throw artifact::ArtifactError(name + "@" + input +
                                              ": activation divisor must be positive finite FP32");
            }
            result.activation_input_divisor = value;
        }
        pending.uses.push_back(std::move(result));
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::slice(std::string name, artifact::Shape shape, WeightId base,
                         std::uint64_t row_begin, std::uint64_t row_count) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    const auto& source = at(base);
    const auto& src_binding = source.reference.binding;
    if (src_binding.parts.size() != 1) {
        throw artifact::ArtifactError(name + ": fused source must be one stored region");
    }
    // Rows index the base parameter's row space; a GgufBlocks part range is an element span
    // (block bytes scale linearly with rows), validated downstream against the object geometry.
    const auto k     = shape[1];
    const auto begin = src_binding.parts[0].begin + row_begin * k;
    const auto end   = begin + row_count * k;
    if (end > src_binding.parts[0].end) {
        throw artifact::ArtifactError(name + ": fused slice exceeds its source region");
    }
    artifact::Binding binding;
    binding.elements = end - begin;
    binding.parts.push_back({src_binding.parts[0].object, begin, end});
    PendingWeight pending;
    pending.reference      = binder.binding(name, binding, std::move(shape), {});
    pending.uses           = source.uses;  // same producer inputs and policy as the fused bank
    pending.source_objects = source.source_objects;
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

WeightId Bindings::direct(std::string name, artifact::Shape shape, QType format) {
    return parameter(std::move(name), std::move(shape), {}, format);
}

std::vector<BoundWeight> resolve_weights(std::vector<PendingWeight>&& pending,
                                         const artifact::MaterializedArtifact& materialized,
                                         std::span<const Device> devices) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (std::size_t i = 0; i < pending.size(); ++i) {
        auto& item = pending[i];
        auto view  = artifact::bind_view(item.reference, materialized, devices[i]);
        out.push_back({std::move(item.reference.name), std::move(item.source_objects),
                       std::move(view), std::move(item.uses)});
    }
    return out;
}

} // namespace ninfer::models
