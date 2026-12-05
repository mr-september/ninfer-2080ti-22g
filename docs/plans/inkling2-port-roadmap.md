# Inkling-2-Mini port roadmap (sm_75) — v3

v3 (2026-12-03): rewritten around one goal and two tracks. Superseded v2 content (requantize-at-convert decision, reuse-verdict table, M3 executor seams, 14.4 GB gate, survey logs) is in git history; M3 binding facts live in `port/m3/`, the M4/M5 working record in `port/m4/`.

## Goal

Beat the donor engine (ninfer-all, `E:\ninfer-all`) on Inkling-2-Mini on one RTX 2080 Ti 22 GB, on all three axes at once.

| Axis | Donor | Ours now | Target |
|---|---|---|---|
| Decode speed (ordinary decoding, batch 1) | 69.8 t/s measured 12-03 by `ninfer_bench` on the official Q4_K_M artifact (14.3 ms/token); 69.6 raw and 85.0 with DSpark as earlier reported; census 14.14 ms/token kernel time | 14.6–14.7 ms/token, CUDA graphs, untraced (about 68 t/s; includes a 0.3 ms host argmax copy), 12-03, Unbound and official artifacts; census 13.9–14.0 ms kernel time, 1,320 graph nodes per token (donor about 1,320) | beat donor raw, then beat donor with DSpark |
| Artifact size | donor ninfer artifact on the official Q4_K_M: 18.67 GB text-only (Unbound Q4_K_M GGUF 17.8 GB; the earlier donor artifact 18.55 GB includes vision and DSpark objects) | 15.25 GB (`inkling_2_mini_official.ninfer`: NVFP4 experts L0–19, coda experts Q4_K gate/up and Q4_0 down, Q8_0 attention, Q4_K head, Q6_G64 embedding); full corpus ppl 6.3168 against 6.3112 for the donor (+0.0011 nll) at 14.53 ms/token | no fixed number: the knee where further shrinking starts to cost quality. Per-tier ablation (paired per-window Δnll against the 17.65 GB Q8_0-coda baseline): coda 4-bit −2.04 GB for +0.0014; embedding Q6_G64 −0.13 GB for 0 (within noise); head Q4_K −0.23 GB for +0.0019, 0.6 ms faster; attention Q4_K −0.32 GB for +0.0064, 1.3 ms faster (taken only if speed outranks quality: 14.93 GB, ppl 6.357); attention Q6_K is dominated (smaller gain, slower). Costs add; no interaction seen |
| Quality (corpus perplexity, wikitext-2-raw first 60,000 tokens, kv mxfp8) | official Q4_K_M: 6.3112 (nll 1.8423); Unbound Q4_K_M: 6.6505 (nll 1.8947) | official artifact 6.2972 (nll 1.8401, per window −0.0024 ± 0.0031 against the donor's); Unbound gguf_blocks 6.6536 (nll 1.8952, per window +0.0002 ± 0.0023), both full 29 windows 12-03 | at or below the donor |

The donor figures are for the Unbound Q4_K_M GGUF; the step-2 comparison uses the donor on the official base (Open items).

The earlier 0.0845 nats/token gap (7.2371 vs 6.6505) was not quantization-dominated: the executor passed the tap weight matrices instead of the computed per-token taps to `kv_post` on the four full-attention layers (5/11/17/23). Localized 12-03 by per-visit residual comparison against a scratch donor build (first departure at visit 5, relative L2 0.57 against 0.029 donor route noise); with the fix, windows 0–3 match the donor to within 0.0008 nats on three windows and 0.0067 on window 0 (cause not isolated; candidates: BF16 rounding of linear outputs where the donor keeps fp32, and the Q8 embedding against the donor's Q4_K). The v3 requantization term (0.0248 nats on one window) was measured with the defect present and is not established. Full corpus after the fixes and the speed work: Unbound within 0.0005 nats of the donor overall (17 of 29 windows above it), so step 1's perplexity gate is closed.

Scope: text and image input (the release's vision tower as an optional artifact component; status below). DSpark is step 3.

## Two coupled tracks

1. **Quantization** — a first-principles, training-free mixed quantization of the release checkpoint, chosen per component and shaped by what Turing supports: INT8 tensor cores (IMMA), DP4A, FP16; no FP4 or FP8 tensor cores. Qualified by perplexity and same-word/KL against the reference server, not by format.
2. **Integration** — rewrite and integrate the code for this model and these formats, without bloat. Donor code is not a problem in itself; the problem is code that is not cohesively integrated (shim include trees, a parallel archive, a second storage taxonomy beside the repo's). Direction (Larry, 12-03): step 1 is a bridge, and the hot kernels are then rewritten into repo-native formats. There is no numeric threshold; the criterion is review for cohesion, and which kernels go first is decided from step-1 census data.

Sequence (agreed 2026-11-30): engine backend first, artifact second, DSpark last. The two tracks meet in the artifact: step 1 builds the plumbing and the measurements step 2 relies on.

## Status (2026-12-03)

| Stage | State |
|---|---|
| M0 reconnaissance | done (`port/m0/`) |
| M1 converter, requantized artifact | done; v3 is the current requantized artifact; superseded as the production path by steps 1–2 |
| M2–M3 correctness | qualified 11-29 after two defects: reference sink-softmax numerator, and executor layer schedule `[0..23, 6..17, 6..17]` instead of `[0..5, (6..17)×3, 18..23]`. Perplexity 2049.64 → 7.2371; the 7.2371 still carried the full-layer tap defect (see Goal). The earlier M3 closure (defective schedule and reference) and the 11-28 "chaos" verdict (made with both defects live) are not evidence; the 11-24 M2 "chaos" closure rested on the defective reference and is untested |
| M4 speed | closed by M5: fused device-routed MoE decode, per-group q8_1 activation quantization with FP32 outputs, key-split attention and CUDA graphs bring decode to 14.6 ms/token (graph) against the donor's 14.3; census parity per kernel group except the LM head (+0.15 ms: the donor selects a cooperative Q6_K route through a per-device route profile, which we do not install). Serve seam (`model_construction.cpp` has no Inkling2 route) still open |
| M5 step 1 | passed 12-03: gguf_blocks_v1 storage, reader dispatch, fused MoE, graphs; full-corpus perplexity matches the donor (Unbound 6.6536 vs 6.6505). Greedy battery still unreported (reported only, not a gate); remaining LM-head gap above |
| M5 step 2 | in progress: official pack converts on CPU to a port-named artifact (NVFP4 repack, power-of-two int8 coda, Q8_0 dense, per-expert scale vectors); engine consumes it; tier set chosen by the per-tier ablation (coda experts 4-bit, head Q4_K, embedding Q6_G64, attention left at Q8_0): 15.25 GB, full-corpus ppl 6.3168 (donor 6.3112, official Q8_0-coda baseline 6.2972), 14.53 ms/token; NVFP4 decode is no faster than Q4_K per visit; remaining: greedy battery against the donor, repo-native kernels replacing the bridge |
| Vision | done 12-05: tower (BF16 matrices, FP32 residual) as the optional `vision` artifact component, Frontend image planning and placeholder expansion, prefill row injection, `ninfer --image`, serve image parts. Rows match an independent float64 forward at 1.0 to 1.5 percent relative RMS (the BF16 pipeline's own noise floor); three synthetic images are described correctly, the first 23 greedy tokens equal the donor's on the shapes image; encode 149 ms for 300 tokens, 16.0 s at the 4,096-token maximum; planned total 16.6 GiB at context 4096 and at the maximum image; text-only gates unchanged. Details in `port/m6/engine-seam.md` |

## Steps and gates

**Step 1 — bridge: donor weights through the donor reader.** Same Q4_K_M Unbound weights as the donor (chosen because the donor serves exactly these, so any difference is the engine), blocks stored verbatim under port names, executor linears and MoE dispatched to the vendored ggml-vec and fused kernels. It exists to measure and to localize the unexplained gap, not to ship. This changes numerics (donor q8_1 activations replace BF16 rows), so it is qualified against the donor, not against the pre-change port:
- corpus perplexity, overall and per window against `port/m4/ppl_donor_reference_20261128.json`; the requantization term vanishes, so a residual is an engine defect to localize before step 2;
- routing and stage comparison against the donor (re-baseline the stage set to the donor);
- greedy battery against the donor oracle, reported, not used alone (greedy prefixes are chaos-dominated beyond short lengths, `port/m0/parity/README.md`);
- speed re-census by the same method: GPU-busy ms/token against 14.16.

**Step 2 — official-base artifact in repo-native formats.** `thinkingmachines/Inkling-2-Mini` (downloaded; the product is the official base, see Decided): NVFP4 expert values repacked losslessly into the ggml `block_nvfp4` layout the vendored reader consumes (bytes permuted per 16-group, gate/up de-interleaved, per-expert global scale `amax/2688` as two F32 vectors per layer), MXFP8 coda experts as power-of-two-scale int8 in standard Q8_0 blocks (measured 0.55% relative error against E4M3's own 2.7%, power-of-two scale 0.72–0.80× that error), backbone tiers from the repo's groupwise-int formats chosen under the memory policy (`port/m4/plan.md`), and sm_75 kernels written for those formats in the repo's own op structure, replacing the bridge on the hot shapes in the order the step-1 census gives. Comparison is the donor engine running a GGUF of the same official base (see Open items) against ours. Size is a result, not a gate: each tier (the four MXFP8 coda expert layers, embedding/head, dense backbone) is chosen from first-principles reasoning plus a few high-value measurements, and shrinking stops where degradation escalates. Gates: corpus perplexity, same-word/KL against the donor, speed census; size is reported measured.

**Step 3 — DSpark.** The drafter head ships in the official pack (`mtp.safetensors`). Gate: tokens/s and acceptance against the donor's 85.0. Status 2026-12-05: drafter, multi-row verification and the Program's speculative rounds are in (port/m6/engine-seam.md, D1 to D3); through the `ninfer` CLI, greedy, the four-prompt mean is 92.8 t/s with output identical to plain decoding (70.8 t/s plain), against the donor's 85.0 reported by its own harness (not re-measured on this machine with this protocol). Speed review 2026-12-05 (`port/m6/speed-review.md`): the step is 3.35 GB of weight reads (5.75 ms floor at the measured 582.5 GB/s) and 1320 kernels; the hot classes are the donor's ggml-derived vector kernels at 65 to 75 percent of their floors, which is why plain decoding is at parity. Landed: MoE column chunk 2 (verification of 5 to 8 rows 4 to 6 ms faster, the cliff at five rows gone) and a Q8_0 word-load decode (decode step 14.16 to 13.97 ms); width 2 mean 97.0 t/s. Next by expected gain: fused mix chain (0.8 to 1.2 ms), NVFP4 and Q4 down kernels (up to 1.4 ms), Q8_0 small-row kernels (0.3 to 0.5 ms).

## Decided

- The product is the official base. Uncensoring follows the Strata approach: the engine applies the rank-1 refusal-direction edit itself when a parameter enables it (a control vector, `h = h − (h·r)r`, or the equivalent edit baked into a few tensors), instead of shipping a second full checkpoint. It is judged separately, later; the speed, size and quality comparisons do not depend on it. Loop-aware per-visit semantics are its porting risk (`port/m4/strata-lut-research.md`). The Unbound lineage appears only as step-1 test weights. Status 2026-12-05: implemented as `--residual-edit FILE` (a companion file of per-visit directions, not an artifact component; flag off is bit-identical and kernel-free, on costs 0.13 ms per step). No direction exists on disk, so `ninfer-inkling2-direction` derives it by difference of means. A plain projection at layers 4 to 23 costs 6 to 12 percent perplexity on the first 14k tokens for 26 to 78 of 104 refusals remaining; a one-sided cap at the harmless maximum keeps it to +1.5 percent on the full corpus (6.4108 against 6.3168) with 35 of 104 refusals remaining (`port/m6/engine-seam.md`, Residual edit). Not judged for answer usefulness; the operating point and a better direction are open.
- Step-1 storage is GGUF blocks verbatim under port names; donor tolerances in the binder (`62f4aa38`) are removed once the port-named artifact loads. Step 1 is a bridge; the end state is repo-native formats and kernels (Integration track).
- No fixed GB gate; each component's quantization is individually justified (`port/m4/plan.md`, Memory policy). Total footprint within ±1 GB of ~15 GB is uninteresting.
- Weight and perplexity baselines are measured on the pinned corpus; stated numbers carry a file or command.
- Any negative result separates config from model before the port is judged.

## Open items

1. **Donor baseline for the official base.** ninfer-all ingests only llama.cpp GGUFs (`tools/convert/inkling2.py` there), not the official safetensors pack, so the step-2 baseline is the donor engine running a GGUF of the official (non-abliterated) model. The 6.6505, 69.6 and 17.8 GB figures above are for the Unbound GGUF; the official-base GGUF's size, perplexity and speed on the donor engine must be obtained, at the quant tier that matches the donor comparison, before step 2 is judged. Downloaded 12-03: bartowski `Inkling-2-Mini-Q4_K_M.gguf` (official base, 18,658,096,192 bytes, sha256 matches the HF listing) at `E:\AI_Models\LLM\bartowski\Inkling-2-Mini-GGUF\`. Converted with the donor converter (text only, 18,672,477,184 bytes, `E:\ninfer-all\models\Inkling-2-Mini-official-Q4_K_M-ninfer-v3.ninfer`) and measured 12-03 with the donor's own tools at the same settings as the Unbound reference: ppl 6.3112 (nll 1.8423; every window 0.037–0.069 below the Unbound's 6.6505), decode 69.80 ± 0.07 t/s at 128 tokens (`ninfer_bench`, batch 1, graphs, mxfp8 KV; the method behind the 69.6 figure was not found), prefill 1173 t/s at pp512. These are the step-2 baselines.
2. **Disk.** The superseded artifacts v1 and v2 were deleted 12-03. `inkling_2_mini_v3.ninfer` (15.74 GB) no longer backs a valid figure (7.2371 carried the tap defect) and can be deleted. E: has about 46 GB free after the official-base donor artifact (18.67 GB) and the K2 cleanup.

## Cross-pollination to the Qwen paths (candidates for a later sprint)

Rule for now: an Inkling change enters a shared path only if Qwen stays bit-identical (the behavior-preserving gates) or measurably improves; anything else stays in `src/models/inkling2`. Everything below is a hypothesis from the Inkling measurements, not measured on Qwen; each needs its own baseline and gate on the Qwen artifact before landing.

1. **Per-group q8_1 activation quantization with FP32 projection outputs.** Quantizing the activation once per consuming group and projecting through integer dot readers closed most of the decode gap on Inkling. Qwen's Q4/Q5/Q6/Q8 groupwise path takes A16 inputs; the transfer question is whether the integer path (DP4A) beats the SIMT tile tiers at Qwen's shapes, and at what perplexity cost.
2. **CUDA-graph decode with device-side control flow.** Inkling routes experts on the device inside the graph; Qwen's graph path already exists, so the gain is limited to whatever host synchronization remains in its decode loop (a census of host gaps decides).
3. **Key-split full-attention decode.** `splits = clamp(ceil(32·SMs/kv_heads), 1, 512)` keeps all SMs busy at small batch and long context; Qwen's 4 KV heads per full-attention layer is the regime where it should matter. Measure decode at 32k+ context.
4. **Fused small elementwise kernels** (split mix/residual and normalization chains): the census attributed 1.8 ms/token of the donor gap to fusion; the same census method applies to Qwen.
5. **MXFP8 KV cache.** Used for all Inkling scoring; Qwen has no equivalent after the K8V4 removal. Quality and bandwidth at long context decide whether it is worth restoring in a form that runs on sm_75.
6. **Block-format weights (Q4_K/Q5_K/Q6_K) as an additional Qwen format.** Not as a replacement for groupwise formats: the Inkling ablation shows K-quants at the head and attention cost 0.002–0.006 nll for 0.2–0.3 GB; a dense 27B has no expert bulk to absorb, so the trade must be re-measured per tier.
7. **Method, not code:** per-tier ablation with paired per-window nll deltas against a full-precision-tier baseline, cost per GB saved, and the knee rule (stop where degradation escalates). Qwen's tier choices were made without this table.

Not transferable: NVFP4 repack and the power-of-two int8 coda (no such source formats in the Qwen checkpoints), expert routing kernels, loop/controller state.

## Reference

**Weight inventories (keep separate).** Checkpoint (HF): experts NVFP4 (L0–19) + MXFP8 (L20–23). Port input for steps 1 and M1: the nokeepai Unbound GGUF, Q4_K_M physical (experts Q4_K; down half Q5_0/half Q8_0; attention Q8_0; embedding Q4_K; head Q6_K; vectors F32 or Q4_K, decode any block type at convert time). Size statements name their file, not the filename's label.

**Geometry** (GGUF metadata, namespace `inkling2_loop.*`, 704 tensors): width 2304; 24 q / 8 kv heads × 128; no RoPE; learned relative bias over the last 1024 positions plus per-head sink; Q,K L2-clipped, V RMS-normed; causal 4-tap convs on K/V and both residual updates; layers 5/11/17/23 full attention, others window 1024; prelude 0–5, core 6–17 ×3, coda 18–23 = 48 visits, each visit owning KV and conv state; depth-attention residual is a softmax mix over finished 6-layer blocks; rank-64 controllers on core passes 2–3; MoE sigmoid top-8 of 128 (width 1152), SiTU soft-capped gate, no shared expert; head soft cap 30; vocabulary 200,058 (padded 201,024).

**Memory.** Source GGUF 16.55 GiB (experts 15.19). KV per visit 2.66 GiB at 80K BF16-K/FP16-V; 8-bit experts do not fit (22.78 GiB). Capacity is measured at startup, not claimed from estimates; desktop occupancy under 3 GB and GPU exclusivity apply. KV dtype is decided by measurement (`port/m4/plan.md` step 4).

**Oracles.** Primary: the donor server on `:8191` (greedy continuation only; it exposes no per-token logprobs or tokenizer endpoint). Per-op: FP32 CPU references in `port/reference/`, each qualified against a donor anchor before use. Tiebreaker: llama.cpp #32694.

**Risks.**
1. The unexplained ~0.060 nats; ruled in or out by step 1.
2. NVFP4 decode speed on sm_75 (no FP4 tensor cores): the vendored reader already exists and compiles for sm_75 (LUT/PRMT plus DP4A in decode, IMMA in prefill), so the open question is its measured throughput on a model whose 3-pass decode an external benchmark found compute-bound on this card.
3. Per-visit state layout decides decode speed (48 state sets per token).
4. Looped models amplify error per visit; KV precision stays a gated decision.

**Track 1 design inputs.**
- Measured in this repo (K2 program): IQ4_XS+imatrix Pareto-dominated Q4_K_M; imatrix repaired about a third of the RTN gap; Q8_0 free at 8.5 bpw; the one measurable 4-bit cost was thinking-termination overruns.
- External, as reported: native-NVFP4 experts requantized to INT4 W4A16 ran slower than original-weight paths (tonyd2wild, 94 t/s), so experts are not a requantization target; over 90% of bytes-per-token are dense/attention parts (Basalt discussion), so those are. llama.cpp IQ4_NL on the same card: 82.6 t/s at 1 pass, 38.7 at 3 passes, compute-bound, so the speed lever is INT8 tensor-core execution, not smaller files.
- Planned experiment (tier-floor probe, 11-24): 4/8-only recipe, experts all Q4, attention Q8, head Q4 or Q8, embedding Q4, ≈13.2 GiB. Gate: pinned corpus plus behavior probes. W4A8 excluded on the repo's own measurement; ConvRot, GTPQ and PRISM-Q were citations only, never implemented.
- Quality methodology (Strata, external): same-word agreement and KL drift against the reference, robust where greedy prefixes are chaos-dominated; Strata reports 92.35/96.68/100.00% same-word for its 10.47/14.35/19.35 GB packs.
- Known landmine: SM75 int8 GEMM shape holes (M=97..127 via the cuBLAS int8 path).

**Deferred.** int8 KV beyond the M4 measurement; expert host-residency; W8A8 tensor-core linears until the speed census shows compute-bound work worth serving.
