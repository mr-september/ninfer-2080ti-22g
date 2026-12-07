#pragma once

#include "runtime/engine/model_instance.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "models/registry.h"
#include "models/inkling2/program/runtime_types.h"
#include "models/qwen3_5/program/runtime_types.h"
#include "models/qwen4_exp/program/runtime_types.h"

#include <type_traits>
#include <variant>

namespace ninfer::runtime {

[[nodiscard]] EngineOptions normalize_engine_options(EngineOptions options);

// Finite architecture dispatch ends at Engine startup; inner execution remains statically typed.
using ActiveModel = std::variant<std::unique_ptr<ModelInstance<models::qwen3_5::RuntimeTypes>>,
                                 std::unique_ptr<ModelInstance<models::qwen4_exp::RuntimeTypes>>,
                                 std::unique_ptr<ModelInstance<models::inkling2::RuntimeTypes>>>;

namespace detail {

template <class... Ts>
struct TypeList {};

template <class Seen, class... Rest>
struct UniqueTypes;

template <class... Seen>
struct UniqueTypes<TypeList<Seen...>> {
    using type = std::variant<Seen...>;
};

template <class... Seen, class T, class... Rest>
struct UniqueTypes<TypeList<Seen...>, T, Rest...>
    : UniqueTypes<std::conditional_t<(std::is_same_v<T, Seen> || ...), TypeList<Seen...>,
                                     TypeList<Seen..., T>>,
                  Rest...> {};

template <class Active>
struct PromptsOf;

template <class... Instances>
struct PromptsOf<std::variant<std::unique_ptr<Instances>...>>
    : UniqueTypes<TypeList<>, typename Instances::ModelContract::PreparedPrompt...> {};

} // namespace detail

// The distinct PreparedPrompt types of the ActiveModel alternatives, in alternative order.
using ActivePrompt = typename detail::PromptsOf<ActiveModel>::type;

struct ConstructedModel {
    ActiveModel instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

[[nodiscard]] ConstructedModel construct_model(EngineOptions&, DeviceContext&);

// Checks `vision_device` and `dspark_device` against the architecture and the other options and
// against the visible devices (they must exist and be sm_75), and clears one that names the main
// device (local placement). Throws std::invalid_argument; the drafter on another device is refused
// as not implemented.
void resolve_component_devices(EngineOptions&, models::Architecture);

} // namespace ninfer::runtime
