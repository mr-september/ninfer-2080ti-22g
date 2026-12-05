# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp common/bindings.cpp common/weights.cpp)
target_sources(ninfer_model_loading PRIVATE
  qwen4_exp/ple/parameters.cpp
  qwen4_exp/ple/disk/table.cpp)
ninfer_internal_includes(ninfer_model_loading)
target_link_libraries(ninfer_model_loading PUBLIC ninfer_artifact ninfer_text ninfer_ops)

add_library(ninfer_model_runtime STATIC)
target_sources(ninfer_model_runtime PRIVATE
  qwen4_exp/ple/hash.cpp
  qwen4_exp/ple/upload.cpp
  qwen4_exp/ple/disk/row_reader.cpp
  qwen4_exp/ple/disk/prepare.cpp
)
ninfer_internal_includes(ninfer_model_runtime)
target_link_libraries(ninfer_model_runtime
  PUBLIC ninfer_model_loading ninfer_ops ninfer_runtime_support
  PRIVATE ninfer_media_decode ninfer_jinja ninfer_grammar ninfer_xgrammar)
target_include_directories(ninfer_model_runtime PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(ninfer_model_runtime SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)

target_sources(ninfer_model_loading PRIVATE common/moe/weights.cpp inkling2/port_config.cpp inkling2/residual_edit.cpp
    inkling2/load/text.cpp inkling2/load/dspark.cpp inkling2/load/vision.cpp inkling2/load/resources.cpp inkling2/model.cpp inkling2/load.cpp inkling2/frontend/tokenizer_spec.cpp
    inkling2/frontend/resources.cpp inkling2/execution/profile.cpp)
target_sources(ninfer_model_runtime PRIVATE inkling2/startup.cpp inkling2/program/planning.cpp inkling2/program/program.cpp
    inkling2/frontend/chat_template.cpp
    inkling2/frontend/image.cpp
    inkling2/frontend/frontend.cpp inkling2/frontend/output_session.cpp)
target_sources(ninfer_model_runtime PRIVATE
  common/context/state_store.cpp
  common/context/logical_kv_store.cpp
  common/context/host_kv_store.cpp
  common/context/kv_history.cpp
  common/context/work.cpp
  common/context/migration.cpp
  common/moe/execution.cpp
  common/moe/schedule.cpp)

include(qwen3_5/loading_sources.cmake)
include(qwen4_exp/loading_sources.cmake)
include(common/qwen/sources.cmake)
include(qwen3_5/execution_sources.cmake)
include(qwen4_exp/execution_sources.cmake)
include(qwen3_5/program_sources.cmake)

# Inkling-2 lean port: the vendored kernels keep a private include root (their fork-local
# headers) that must not shadow the engine's own for every other model translation unit, so
# the executor and kernels compile in their own target.
add_library(ninfer_inkling2_execution STATIC)
target_sources(ninfer_inkling2_execution PRIVATE
  inkling2/execution/executor.cpp
  inkling2/execution/vision.cpp
  inkling2/execution/vision_kernels.cu
  inkling2/execution/vendor/models/inkling2/kernels.cu)
target_include_directories(ninfer_inkling2_execution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/execution/vendor)
ninfer_internal_includes(ninfer_inkling2_execution)
# M5: the graft gguf interface header (ops/linear/gguf/gguf_linear.h). Placed AFTER the internal
# includes so every engine-owned core header (arena, tensor, weight, qtype) still resolves to
# src/core; graft/include contributes only paths the engine does not provide.
target_include_directories(ninfer_inkling2_execution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/include)
# The ggml archive also carries donor/arena.cu (moved from the graft target): the executor owns
# a WorkspaceArena, and graft links execution — keeping arena.cu on the engine side of that edge
# avoids a static-library cycle.
target_link_libraries(ninfer_inkling2_execution PUBLIC ninfer_ops ninfer_runtime_support ninfer::json CUDA::cublas ninfer_inkling2_ggml)
target_link_libraries(ninfer_model_runtime PUBLIC ninfer_inkling2_execution)

# Donor ggml block-quant bridge (the ops::gguf layer the grafted executor calls), copied verbatim
# under graft/gguf. Its own archive: the ggml headers define CUDA_CHECK and friends, so no other
# NInfer translation unit may see them (donor rule, sources.cmake there).
set(NINFER_GGML_QUANTS_ROOT "E:/ninfer-all/repo/third_party/ggml-quants" CACHE PATH
    "ggml CUDA kernel headers for the inkling2 graft gguf bridge (donor tree)")
add_library(ninfer_inkling2_ggml STATIC)
target_compile_definitions(ninfer_inkling2_ggml PRIVATE "NINFER_CUDA_ARCHITECTURES=\"75\"" NINFER_TIER_TURING)
# Donor ggml target flags (donor src/ops/linear/gguf/sources.cmake): fattn-mma-f16.cuh uses
# __device__-annotated lambdas; 177 = unused-variable noise in the vendored ggml kernels.
target_compile_options(ninfer_inkling2_ggml PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177>)
file(GLOB NINFER_INKLING2_GGML_KERNELS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/gguf/*.cu
     ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/sm70/*.cu)
target_sources(ninfer_inkling2_ggml PRIVATE
  ${NINFER_INKLING2_GGML_KERNELS}
  inkling2/bridge/gguf/gguf_linear.cpp
  # Donor support objects the ggml reader calls into (the workspace arena the executor owns,
  # device-route and wait helpers, layout).
  inkling2/bridge/support/arena.cu
  inkling2/bridge/support/device_route.cpp
  inkling2/bridge/support/device_wait.cu
  inkling2/bridge/support/layout.cpp
  # graft bridge: destination-side definitions (Tensor device ctor, joins) + disabled-feature
  # stubs; the ggml reader calls the Tensor ctor.
  inkling2/bridge/support/device_bridge.cpp)
target_include_directories(ninfer_inkling2_ggml PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/include
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/gguf
  # graft_bridge.cpp includes donor model.h -> models/inkling2/config.h, which the engine-side
  # vendor forwarder provides (same path the graft target uses).
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/execution/vendor
  ${NINFER_GGML_QUANTS_ROOT}/include
  ${NINFER_GGML_QUANTS_ROOT}/src
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
# graft_bridge.cpp includes artifact/schema.h -> nlohmann/json.hpp
target_link_libraries(ninfer_inkling2_ggml PRIVATE ninfer::json)
ninfer_internal_includes(ninfer_inkling2_ggml)
