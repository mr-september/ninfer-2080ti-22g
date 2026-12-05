# ggml block-quant headers

The ggml CUDA headers the Inkling-2-Mini block-quant matrix kernels (`src/models/inkling2/bridge/gguf`) compile against: ggml's integer tensor-core matrix multiplication (`ggml-cuda/mmq.cuh`, its tile loaders, vector dot products and configs), the vector dot and dequantize helpers, and the block structs and grids of `ggml-common.h`. The files are copied from [llama.cpp](https://github.com/ggml-org/llama.cpp) commit [`a25c9865fe03c954c93fd755b5d79ae86ba99750`](https://github.com/ggml-org/llama.cpp/commit/a25c9865fe03c954c93fd755b5d79ae86ba99750), `ggml/include/` and `ggml/src/`, under the MIT license ([LICENSE](LICENSE)), by way of the `third_party/ggml-quants` tree of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (Apache-2.0) at commit `2852838a3417cdd65d41d4fe564bc0b0322ec002`, which carries the changes below. Only the headers a translation unit includes are kept.

Changes, marked `NInfer:` in the source:

- Q4_0 DP4A matrix product (`mmq-vec-dot.cuh`): the -8 offset term comes from the quantized activation instead of the block's FP16 sum, which overflows once 32 activations sum past 65504.
- IQ1_M (`mmq-load-tiles.cuh`, `mmq-config-ampere.cuh`, `mmq.cuh`): a matrix tile loader and config entries copied from IQ2_S's, folding each eight-value row's ±1/8 shift into int8 values 8g ± 1 and each 16 values' scale into d(2s + 1)/8.
- Asynchronous tile loop (`mmq.cuh`, `cp-async.cuh`): at the column tiles J = 16, 32, 64 and 128 the next activation tile and the raw weight tile are staged through `cp.async` while the current tile is multiplied (4-, 8- and 16-byte copies by format); the values are unchanged. It needs `cp.async`, so sm_75 builds take the synchronous loop.
