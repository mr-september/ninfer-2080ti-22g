# M5 — Engine backend port: dispatch map of the vendored reader

Historical record of the decisions behind `src/models/inkling2/bridge` (formerly `graft/`, with `graft/donor` now `bridge/support`). The goal and current results are in [the roadmap](../roadmap.md); the speed diagnosis that motivated the port is in [plan.md](plan.md). The flash-attention and sm_70 small-T translation units of the first vendoring were deleted as unreferenced, and the donor-name tolerances of the binder, bindings and `load/text.cpp` were removed.

Goal: close the decode gap (GPU-busy 23.49 ms/token against the donor's 14.16) by running the donor's kernel readers over block-layout weights, then land the NVFP4-pack artifact on the same plumbing. The census put the gap at GEMV/MoE -8.3 ms, elementwise fusion -1.8, attention -0.9, with a duty cycle of about 99 percent, so only kernel throughput mattered.

## Structure

The tree vendors the donor's complete GGUF reader backend byte-identically (`bridge/gguf/ggml_bridge*.{cu,cuh,h}`: vec, mmq, fattn and sm70 launchers), built as target `ninfer_inkling2_ggml`; the fused family is vendored at `execution/vendor/models/inkling2/kernels.cu`. The port's executor routed every linear through `ops::linear` tile tiers (q4/q5/q6/q8_a16 SIMT) and did not call them, so the port was wiring plus weight layout, not a code transplant.

The vec kernels read GGML quant blocks (`row_bytes`, `gguf_block_shape(qtype)`), not grouped tiles. The artifact therefore stores blocks verbatim (`gguf_blocks_v1`), which is also what the NVFP4-pack route needs (expert bytes copied as they are): engine port and artifact port converge on one converter/loader change.

## Sequencing (decided 2026-11-30)

1. Backend port first, same artifact semantics: a block-layout artifact from the Q4_K_M GGUF lineage, executor dispatch re-pointed at `ninfer_inkling2_ggml`. This step changes numerics (the donor path quantizes activations to q8_1; the port passed BF16 rows), so it was compared to the donor: corpus perplexity per window against `ppl_donor_reference_20261128.json`, greedy battery reported, GPU-busy ms/token re-censused.
2. NVFP4-pack artifact second: the official pack, expert blocks written verbatim, MXFP8 mapped to int8, backbone requantized, FP4 tier added to the vec kernel family as one more qtype.
3. DSpark after both.

## Dispatch map of the donor chain

- Every linear (executor and the generic facade): `ops::detail::gguf_project`, then `bridge/gguf/gguf_linear.cpp`. Decode and verify (up to `kMaxVectorColumns` columns) quantize the activation per column slice to q8_1 and call the vec kernel; prefill quantizes the matrix activation and calls the mmq path (`matrix_product_bf16`). BF16 weights take the matrix route, not vec. Input contract: contiguous BF16 [K,T].
- MoE (in `bridge/gguf/ggml_bridge*.{cu,cuh}`): decode through `moe_decode_prep/up/down` and `moe_decode_transposed`, keyed by the bank's qtype; prefill through the `moe_matrix_sm70_launch` family, gated in the executor by `gguf::moe_matrix_supported`.
- Executor-side (outside the bridge): all activation quantization, workspace sizing (`gguf_project_workspace_bytes`, `vector_activation_bytes`, `moe_routing_bytes`, `moe_matrix_activation_bytes`) and the verify cap `kMaxVectorColumns`.
- Weight store contract: raw block pointer plus `row_bytes` per product; the format switch in `gguf_linear.cpp` defines the per-qtype readers.
- Entry points of the vec family (`ggml_bridge_vec_launch.cuh`): `vec_launch<type>`, `moe_launch<type>`, `moe_matrix_sm70_launch<type>`, `moe_decode_up/down/prep_launch<type>`, `slice_dequantize<type,dst_t>`. The fused family's surface is `execution/vendor/models/inkling2/kernels.h`.

## Decision on donor naming (2026-12-01)

Loading the donor's own artifact through the port binder showed sparse `Use` rows, fused expert banks and about 24 per-layer naming differences. The loader was not bent further to donor naming: the converter emits `gguf_blocks_v1` under port names, with per-expert slices as separate parameters. The temporary fallbacks (sole-`Use` fallback in the binder, `A16Only` default, donor-name branches) were removed once the port-named artifact loaded without them.
