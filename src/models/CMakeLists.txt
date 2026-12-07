# Immutable loading and mutable execution have separate compile owners.
add_library(ninfer_model_loading STATIC registry.cpp common/bindings.cpp common/weights.cpp common/component_weights.cpp)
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
  inkling2/execution/drafter.cpp
  inkling2/execution/executor.cpp
  inkling2/execution/mirror_layout_check.cpp
  inkling2/execution/vision.cpp
  inkling2/execution/vision_kernels.cu
  inkling2/execution/vendor/models/inkling2/kernels.cu)
target_include_directories(ninfer_inkling2_execution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/execution/vendor)
ninfer_internal_includes(ninfer_inkling2_execution)
# The bridge's gguf interface header (ops/linear/gguf/gguf_linear.h). Placed AFTER the internal
# includes so every engine-owned core header (arena, tensor, weight, qtype) still resolves to
# src/core; bridge/include contributes only paths the engine does not provide.
target_include_directories(ninfer_inkling2_execution PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/include)
target_link_libraries(ninfer_inkling2_execution PUBLIC ninfer_ops ninfer_runtime_support ninfer::json CUDA::cublas ninfer_inkling2_ggml)
target_link_libraries(ninfer_model_runtime PUBLIC ninfer_inkling2_execution)

# The ggml block-quant bridge (the ops::gguf layer the executor calls): ggml's integer
# tensor-core and vector kernels over GGUF blocks, compiled against third_party/ggml-quants. Its
# own archive: the ggml headers define CUDA_CHECK and friends, so no other NInfer translation unit
# may see them. It also carries the support objects the reader links (arena, device wait, device
# route, layout, device bridge), which the executor's archive needs resolved from this side.
add_library(ninfer_inkling2_ggml STATIC)
target_compile_definitions(ninfer_inkling2_ggml PRIVATE "NINFER_CUDA_ARCHITECTURES=\"75\"" NINFER_TIER_TURING)
# 177 = unused-variable noise in the vendored ggml kernels.
target_compile_options(ninfer_inkling2_ggml PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177>)
file(GLOB NINFER_INKLING2_GGML_KERNELS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/gguf/*.cu
     ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/sm70/*.cu)
target_sources(ninfer_inkling2_ggml PRIVATE
  ${NINFER_INKLING2_GGML_KERNELS}
  inkling2/bridge/gguf/gguf_linear.cpp
  # Support objects the ggml reader calls into (the workspace arena the executor owns,
  # device-route and wait helpers, layout).
  inkling2/bridge/support/arena.cu
  inkling2/bridge/support/device_route.cpp
  inkling2/bridge/support/device_wait.cu
  inkling2/bridge/support/layout.cpp
  # Engine-side definitions of the donor symbols the reader calls (Tensor device ctor, kernel
  # attribute cache, device binding).
  inkling2/bridge/support/device_bridge.cpp)
target_include_directories(ninfer_inkling2_ggml PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/inkling2/bridge/include
  ${PROJECT_SOURCE_DIR}/third_party/ggml-quants/include
  ${PROJECT_SOURCE_DIR}/third_party/ggml-quants/src
  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
ninfer_internal_includes(ninfer_inkling2_ggml)
# The archive calls engine symbols (Tensor, device checks, Op surface) and the CUDA driver API
# (cuCtxGetCurrent); name them so a shared-library build resolves them without relying on the
# consumer's link line.
target_link_libraries(ninfer_inkling2_ggml PUBLIC ninfer_core ninfer_ops CUDA::cudart CUDA::cuda_driver)
