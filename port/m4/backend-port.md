# M5 — Engine backend port (vec/fused readers) — started 2026-11-30

Historical record, kept for its dates and measurements. The code it describes is now `src/models/inkling2/bridge` (formerly `graft/`, with `graft/donor` now `bridge/support`); the flash-attention and sm_70 small-T translation units it lists were deleted as unreferenced, and the donor-name tolerances its checklist still lists were removed from the binder, bindings and `load/text.cpp`.

Goal (owned by the roadmap, `docs/plans/inkling2-port-roadmap.md`): close the decode-speed
gap (GPU-busy 23.49 → the donor's 14.16 ms/token) by running the donor's kernel *readers*,
then land the NVFP4-pack artifact on the same plumbing.
Evidence basis: `.agent-tmp/census/` node-traced censuses (see plan.md
"2026-11-30 speed diagnosis — CLOSED"): busy/token ours 23.49 ms vs donor
14.16 ms; gap = GEMV/MoE −8.3, elementwise fusion −1.8, attention −0.9;
duty cycle is ~99%, so only kernel throughput matters.

## Key structural finding (2026-11-30 evening)
Our tree already vendors the donor's complete GGUF reader backend, **byte-
identical** to the donor (`diff` = 0 lines):
`E:\ninfer\src\models\inkling2\graft\gguf\ggml_bridge*.{cu,cuh,h}` (now `bridge/gguf`; vec + mmq +
fattn + sm70 launchers), built as target **`ninfer_inkling2_ggml`** (objs
present in build tree). The fused family is likewise partly vendored at
`execution/vendor/models/inkling2/kernels.cu`. The port's executor simply does
not call these — it routes all linear through `ops::linear` tile tiers
(q4/q5/q6/q8_a16 SIMT). So this port is **wiring + weight layout**, not a code
transplant.

## Why layout is the crux
Vec kernels read GGML quant blocks (`row_bytes`, `gguf_block_shape(qtype)`),
not our g-grouped tiles. The donor engine's Inkling weights come as
`gguf_blocks_v1` layout (its converter writes it; our `formats.cpp` does not
parse it — known since 2026-11-26). The destination artifact therefore stores
blocks verbatim — which is simultaneously what the NVFP4-pack route needs
(expert bytes copied as-is). Engine port and artifact port converge on one
converter/loader change.

## Sequencing (decided 2026-11-30, with Larry)
1. **Backend port first, same artifact semantics**: build a block-layout
   artifact from the existing Q4_K_M GGUF lineage (blocks copied verbatim,
   matching what the donor oracle loads), re-point executor dispatch at
   `ninfer_inkling2_ggml`, keep everything else fixed.
   Acceptance (roadmap, "Step 1"): this step changes numerics (the donor path quantizes
   activations to q8_1; the port passed BF16 rows), so fingerprints and perplexity are
   compared to the DONOR, not to the pre-change port: corpus PPL per window against
   `ppl_donor_reference_20261128.json` (the requantization term vanishes; a residual is an
   engine defect), routing/stage set re-baselined to the donor, greedy battery reported,
   speed re-census (GPU-busy ms/token vs 14.16; expectation ~14-16 ms, basis: the census
   gap decomposition above).
2. **NVFP4-pack artifact second**: official `thinkingmachines/Inkling-2-Mini`
   (downloading, background) → converter writes NVFP4 expert blocks verbatim +
   MXFP8→int8 (measured coin-flip) + backbone requant to rule ladder + rank-1
   uncensor pre-quant. Acceptance: corpus PPL ≤ donor-oracle 6.6505 expected
   (single native quant vs donor's Q4_K_M), size ~13.4 GiB class; then FP4
   tier added to the (now existing) vec kernel family as one more qtype.
3. DSpark graft remains after both.

## Dispatch skeleton (mapped inline 2026-12-01 after child died: :8191 was DOWN —
## pitfall: check server before delegating; child burned 50 retries/6h7m on
## "Connection error". Re-dispatch only with :8191 up, or just do it inline.)
Donor chain (file:line from E:\ninfer-all\repo\src):
- **Every linear** (executor AND generic facade `ops/linear/part_projection.cpp:50`):
  → `ops::detail::gguf_project` → `ops/linear/gguf/gguf_linear.cpp`.
  Decode/verify = ≤ `kMaxVectorColumns` (file comment line 17): column-sliced
  `gguf::quantize_vector_activation` (q8_1, ops-side, lines 303/380) → vec kernel.
  Prefill = `quantize_matrix_activation(_padded)` (355/358) → `matrix_product_bf16`
  (mmq, 367). BF16 weights take `matrix_product_bf16`/gemm route (format switch
  line 179), not vec. Input contract: contiguous BF16 [K,T] (line 67).
- **MoE**: `ops/moe_experts/moe_experts_gguf.cu` (+ `moe_latent_gguf.cu`).
  Decode: `gguf::moe_decode_prep/up/down` + `moe_decode_transposed` keyed by
  bank qtype (lines 652–891). Prefill: `moe_matrix_sm70_launch` family
  (executor gates via `gguf::moe_matrix_supported`, executor.cpp:661).
- **Executor-side machinery** (stays outside the bridge): all activation
  quantization (`quantize_vector_activation`, executor.cpp:1114; matrix variant
  in gguf_linear), workspace sizing via `gguf_project_workspace_bytes` /
  `vector_activation_bytes` / `moe_routing_bytes` / `moe_matrix_activation_bytes`
  (executor.cpp:1415–1558), verify cap `kMaxVectorColumns` (305, 1513).
- Weight store contract: raw block pointer + `row_bytes` per product
  (`gguf_block_shape(qtype)`); format switch at gguf_linear.cpp:179 defines the
  per-qtype readers.

## Our junction points
- `execution/executor.cpp` linear sites → call `gguf_project`-equivalent
  (CONFIRMED 2026-12-01: `graft/gguf/gguf_linear.{cpp,h}` (now `bridge/`) + full mmq/fattn set
  already vendored — the whole interface layer exists in-tree, not just the
  bridge .cu; moe headers under graft/include/ops/moe_experts, sources TBD).
- moe plumbing sites → ported `moe_experts_gguf.cu` decode path.
- Scratch sizing math copies donor 1415–1558 formulas (same constants).

## Checklist (fill from dispatch map, delegated sa-0-b21f79e0)
- [ ] Dispatch table: every executor linear/MoE site → donor entry → vec/moe
      kernel (decode vs prefill, per qtype).
- [ ] Arg structs + weight-store contract: raw block pointer + row_bytes
      sourcing; scratch/workspace sizing (`gguf_project_workspace_bytes`,
      `vector_activation_bytes`).
- [ ] Executor-side machinery outside the bridge: q8_1 activation quant,
      fixed-point expert sums (`add_fixed`), decode prep/up/down chunking.
- [ ] `formats.cpp` (+ packer): add `gguf_blocks_v1` parse/store (port from
      donor loader).
- [ ] CMake: link `ninfer_inkling2_ggml` into `ninfer_inkling2_execution`.
- [ ] Architecture gating check: sm70-named launchers on sm_75 (donor census
      proves these exact kernels run on our card — confirm build flags cover
      sm_75 in our tree).
- [x] Remove the donor-name tolerance added in `62f4aa38` once the port-named artifact
      loads without it: `Binder::use` fallback to the sole/empty `Use` (`src/artifact/binder.cpp`),
      the `A16Only` default for a missing policy (`src/models/common/bindings.cpp`), and
      the donor-name branches in `load/text.cpp`. They sit in shared validation code, so
      Qwen artifacts also lose the missing-Use error; `Bindings::slice` stays only if the
      port-named artifact still uses fused expert banks.
- [ ] Battery + census re-run; update plan.md ledger.

## Build recipe (verified 2026-12-01, supersedes all earlier variants)
From git-bash, use the direct `cmd /c` chain with QUOTE-FREE 8.3 short paths (quoted paths get
re-escaped into `'\"C:\...\"'` and fail; `cmd //c foo.bat` is a silent no-op; batch files under
`.agent-tmp` proved unreliable too):
`MSYS_NO_PATHCONV=1 cmd /c 'call C:\PROGRA~2\MICROS~3\2022\BUILDT~1\VC\Auxiliary\Build\vcvars64.bat
>nul && cd /d E:\ninfer &&
C:\PROGRA~2\MICROS~3\2022\BUILDT~1\Common7\IDE\COMMON~1\MICROS~1\CMake\Ninja\ninja.exe
-C build\windows <targets> 2>&1 && echo BUILD_DONE'`
Two traps: (1) after any CMakeLists edit, ninja's in-build cmake regeneration can make the FIRST
ninja invocation exit with `FAILED: build.ninja` having built nothing — just run ninja again;
(2) verify via `BUILD_DONE`/log content + exe mtime, never cmd's exit code alone.

## Inputs status
- 2026-11-30 21:0x: official pack DOWNLOADED — `E:\AI_Models\LLM\thinkingmachines\Inkling-2-Mini\`
  (19,526,019,168 B safetensors + `mtp.safetensors` 636 MB + `hf_quant_config.json`
  with parameter_groups + 48 `.scale` sidecars over 1,244 tensors). DSpark drafter
  head is inside this pack (mtp) — serves step 3 too.
- DISK: E: free was 9.0 GB after the download. v1 and v2 requantized artifacts were
  deleted 12-03 (E: free 34 GB); `out/inkling2/inkling_2_mini_v3.ninfer` (15.74 GB, not the
  donor artifact's 18.5) stays until step 1 passes. The step-1 `gguf_blocks` artifact
  (18.04 GB) lives in `E:\ninfer-all\models`.
- Dispatch map: delegated to subagent sa-0-b21f79e0 (donor `ops::gguf` chain),
  lands into the checklist below.

## Donor entry points (from ggml_bridge_vec_launch.cuh)
`vec_launch<type>`, `moe_launch<type>`, `moe_matrix_sm70_launch<type>`,
`moe_decode_up/down/prep_launch<type>`, `slice_dequantize<type,dst_t>`.
Fused family API surface: `execution/vendor/models/inkling2/kernels.h` (donor
`E:\ninfer-all\repo\src\models\inkling2\kernels.h`, 484 lines).

## Donor-artifact load probe (2026-12-01, Stage A3) — closed by decision
Loaded the donor artifact through the port binder to validate the GGUF-vec path early.
Findings (all measured from the donor file header + conversion.json):
- `Use` rows are sparse (361 rows; routers and loop/controller weights have none) and their
  `input` names are the donor's own graph nodes (`.../attention/query_input` vs our
  `.../mixer_input`). Binder now falls back per-parameter, then to a conservative
  A16Only default (binder.cpp, bindings.cpp).
- Expert banks are fused: `moe/gate_up [experts*2*inter, h]`, `moe/down [experts*h, inter]`,
  per-expert row-interleaved. Added `Bindings::slice` (row-slice of a bound single-region
  parameter) and a fused branch in text.cpp. Block-format part ranges are ELEMENT spans —
  executor Mat now converts elements -> bytes via the block geometry (the old
  `parent->data + begin` was only correct for begin == 0).
- Remaining text-layer naming deltas (24/layer): donor `attention/input_norm`,
  `attention_mix [1,h]` (ours pre-tiled `[3,h]` for full layers), `ffn_mix`, `ffn_norm`
  (= our post_attention_norm), `attention/{key,value,output}_conv`, `moe/output_conv`,
  `attention/relative` (= relative_bias), `attention/distances` [1024,16],
  `attention/sinks`; controller under `<layer>/loop/{queries, <stream>/{gain,forget,down}}`;
  `text/output_mix` (= final_residual_query). Donor has NO relative_projection/sink_projection.
  Full table: compare `bindings` keys of the two artifacts.
DECISION (2026-12-01): stop bending the engine loader to donor naming. Stage C converter
emits gguf_blocks_v1 under PORT names (per-expert slices stay per-expert parameters; uses
table carries the donor AllowA8 rows). The M4 binder path then exercises the GGUF-vec
backend unchanged. The donor-name fallbacks stay in-tree (inert for our artifacts,
documented, zero runtime cost); the load probe never reached token scoring.
