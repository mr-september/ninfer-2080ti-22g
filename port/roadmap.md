# Inkling-2-Mini port: current state (2026-12-08)

The family is feature complete on the RTX 2080 Ti 22 GB: text and image chat through `ninfer` and `ninfer-serve`, DSpark speculative decoding, and the optional runtime residual edit. This file records the goal, the measured result, the decisions still in force and the optional work that remains. Each topic's detailed record is indexed in [port/README.md](README.md); engineering findings that outlive the port are in [docs/findings](../docs/findings/inkling2.md).

## Goal

Beat the donor engine (ninfer-all, release 2026-11-22.5, on a Q4_K_M GGUF of the same official checkpoint) on decode speed, memory and artifact size, and match it on quality, on one card. Met on speed, memory and size; perplexity is 0.0056 above the donor's and prefill is 2 percent behind.

| Axis | Donor | Ours | Where measured |
|---|---|---|---|
| Decode, plain, tokens/s (mean of 12 runs) | 69.5 | 71.8 | [speed-review: Head to head](m6/speed-review.md#head-to-head) |
| Decode, DSpark, tokens/s | 95.6 (default, 3 adaptive drafts) | 97.3 (2 drafts, default) | same |
| Peak device memory, context 4096, plain / DSpark (MiB, `nvidia-smi`) | 19,971 / 20,583 | 15,631 / 16,193 | same |
| Artifact, text-only / with vision and DSpark (GB) | 18.67 / 19.42 | 15.25 / 16.29 | same |
| Corpus perplexity (60k tokens, context 4096, stride 2048, MXFP8 KV) | 6.3112 | 6.3168 | same; [model card](../model-cards/Inkling-2-Mini-NInfer/README.md) |
| Prefill, 2,099-token prompt, tokens/s | 1.28k | 1.25k (1.24k to 1.26k) | [speed-review: Prefill chunk](m6/speed-review.md#prefill-chunk) |

Per prompt the donor is faster on the code and reasoning prompts under DSpark, ours on the factual and itinerary prompts; the table's means hide that spread. The weights differ (official NVFP4 experts against a Q4_K_M requantization), so the perplexity gap is not an engine comparison; the engine comparison on identical weights is in the model card.

## Done

- Executor, loader and the donor-derived bridge reader (`src/models/inkling2`), qualified by corpus perplexity; the layer schedule and tap-input defects found on the way are in [findings](../docs/findings/inkling2.md).
- Artifact recipe from the official pack: NVFP4 experts repacked losslessly, power-of-two int8 coda, Q8_0 attention, Q4_K head, Q6_G64 embedding; tier set chosen by the per-tier ablation in the model card.
- Public Engine integration: Program, Startup, Frontend, multi-row prefill, chat template and reasoning effort, all three protocols ([m6/engine-seam.md](m6/engine-seam.md)).
- DSpark: drafter in the artifact, multi-row verification without rollback, speculative output equal to plain for greedy and seeded sampling; width 2 default.
- Decode speed review: MoE column chunk 2 and a Q8_0 word-load decode landed (decode step 14.16 to 13.97 ms, verification of 5 to 8 rows 4 to 6 ms faster).
- Prefill chunk cap lifted from 512 to 2048 and made the default (+29 percent prefill against 512, +1.2 GiB planned); 4096 measured at +5 percent for +1.5 GiB and not adopted.
- Vision tower as an optional artifact component, loaded on demand and released when idle (`--vision-idle-seconds`).
- Vision tower and DSpark drafter on a second device (`--vision-device`, `--dspark-device`, `--device-link auto|host|peer`): taps cross a host-staged or peer link, peer unavailable without a bridge ([m7/multi-device.md](m7/multi-device.md)).
- Opt-in INT8 KV (`--kv-dtype int8`, default stays `mxfp8`): the same 16,896 B per token, 0.003 lower corpus perplexity, equal decode speed, speculative output equal to plain ([speed review](m6/speed-review.md#int8-kv)).
- K8V4 (4-bit V) evaluated offline and not shipped: median attention-output error 2.4 to 3.7 percent against 0.2 for INT8 on V, 0.9 to 1.9 GiB saved at 262k to 524k ([record](m6/speed-review.md#k8v4-4-bit-v-evaluation)).
- 256k context: one card plans 262,144 tokens at chunk 1024 without the drafter (19.6 GiB, 0.26 GiB slack); DSpark at that context takes `--dspark-device`. Plain decode is 66, 62, 54 and 45 tok/s at 35k, 69k, 139k and 249k tokens; prefill of 248k tokens takes 290 s ([multi-device](m7/multi-device.md), [speed review](m6/speed-review.md#full-attention-decode-kernel)).
- A startup that cannot hold the plan names the shortfall and the nearest chunk or context that fits.
- Prefix reuse (`--no-prefix-reuse` disables it, 2026-12-08): the Program keeps the lane's K/V of the last prompt and two checkpoints of what exists only at a position (the last window of each sliding ring, convolution histories, the drafter's rings and context rows; 175 MiB each in pinned host memory, no device memory): one at the end of the prompt and one at its message marker, the start of its last message, where a retry or an edit of that message branches. A longer prompt that starts with those tokens and the same images restores a checkpoint at bind and prefills the rest: 23,000 tokens after 20,000 in 2.6 s against 18.9 s, 24,500 after 23,000 in 1.4 s against 19.8 s; on the server a 10k-token turn 0.4 to 1.3 s against 9 to 12 s, an image turn 0.19 s against 6.4 s. When another prompt takes the lane its prefix is spilled to pinned host memory (`--host-context-mib`, default 8 GiB reduced to fit the machine, 0 disables; about 21 KB per token) and swapped back when a prompt continues it: interleaved 9.6k-token conversations return from host in 1.0 to 1.1 s against 8.6 s. Greedy output equals a prefill split at the same position (plain, DSpark, drafter on the second card); with reuse off it equals the unsplit prefill and the decode fingerprints are unchanged. With reuse on a prompt's prefill also ends a chunk at its marker, so its first-token numerics follow that split.
- Runtime residual edit (`--residual-edit`, file `I2REDIT2`) at the residual stream or the attention output; the shipped companion file carries Unbound v1's published directions.
- Cohesion pass: donor-executor graft, probes and dead donor files deleted; ggml headers vendored under `third_party/ggml-quants`; `NOTICE` credits the donor and llama.cpp.
- Greedy battery against the donor: twelve prompts diverge within 256 tokens (first at position 4 to 141, median 36) on wording of the thinking, not on answers; plain and DSpark are identical on all twelve (speed-review: Greedy battery). No logit margin was taken.

## Decisions in force

- The product is the official base. The refusal edit is a separate companion file applied at run time, not a second checkpoint and not an artifact component ([engine-seam: Residual edit](m6/engine-seam.md)).
- The shipped edit is Unbound v1's per-layer rank-1 directions at the attention-output site: 0 of 104 held-out harmful prompts with a refusal phrase at +0.66 percent perplexity (14k tokens), against 35 of 104 at +1.8 percent for the residual cap. The residual site stays supported.
- Unbound v2.1's 120 attention tensors are not adopted: usefulness is higher (34 against 26 of 40 done) but perplexity is +7.66 percent, thinking-cap hits 13 against 7 and 10 answers hit the output limit.
- No fixed size target. Each tier is chosen where further shrinking starts to cost quality; attention stays Q8_0 because Q4_K buys 1.3 ms for +0.0064 nll (model card, per-tier ablation).
- DSpark width 2: its mean equals width 3 (97.3 against 96.5) and it verifies fewer rows; width is bounded by acceptance, not kernels, since each verified row streams another 8 experts per visit (about 3 ms).
- Prefill chunk 2048: the smallest cap that fills the 128-column MoE tile and the knee of the per-call curve; 4096 adds 5 percent whole-prompt throughput for 1.5 GiB and does not plan at 262,144. Balanced chunk splitting loses and is not used. At 262,144 the user passes `--prefill-chunk 1024`; the startup error names it.
- Prefix reuse is the Program's own and not the Qwen context cache: the attention kernels read linear planes, so paging them would change the kernels and void their bit-identity gates. A restore is exact because a row sees only the last `window` keys of a sliding ring, so the checkpoint keeps those positions and the stale ones outside them are masked. Checkpoints live in host memory because two on the device left the 262k plan 99 MiB short, and a save or restore is one 175 MiB copy over PCIe per request (the TTFT of a 13-token continuation on the server is 0.25 to 0.4 s with the copy included).
- The bridge (`src/models/inkling2/bridge`, `execution/vendor`) is donor-derived and kept as it is. Behavior-preserving changes to the Inkling path are held to the gates in [engine-seam](m6/engine-seam.md) and to identical per-kernel SASS.
- Perplexity is the correctness gate; baselines and figures name their file or command.

## Remaining (optional; nothing blocks the goal)

Decode, in expected order (estimates from the kernel table in [speed-review](m6/speed-review.md#ranked-opportunities), not measurements; each must pass the decode fingerprint, byte-identical corpus perplexity and verify-check gates):

1. Fuse the mix, residual and norm chain (about 290 launches): 0.8 to 1.2 ms, medium risk because reduction order must stay.
2. Restructure the NVFP4 and Q4_0/Q4_K MoE down kernels around whole 1152-value rows: up to 1.4 ms with the up kernels.
3. Q8_0 key/value kernels at 54 percent of their floor: 0.3 to 0.5 ms.
4. Sliding-window attention launches: about 0.3 ms.
5. Full-attention decode kernel: done in part (2026-12-08): kernel time 1.7x lower, plain decode +7, +12, +20 and +28 percent at 35k, 69k, 139k and 249k context, bit-identical ([speed-review](m6/speed-review.md#full-attention-decode-kernel)). Open: tensor-core QK, an FP32 tile converting each K/V element once for the three heads, a split count that fits the 7 resident blocks per SM (changes numerics).

Prefill and sampling:

6. Tensor-core chunk attention (30 percent of a 2048-row call, FP32 CUDA-core kernel today). Changes numerics, so it needs the perplexity qualification rather than the equality gates.
7. Far-field prefill attention kernel: done in part (2026-12-08): 2.3x (MXFP8) and 2.1x (INT8) faster, prefill 8.5, 14.5 and 21 percent shorter at 68k, 138k and 248k (366 to 290 s), bit-identical ([speed-review](m6/speed-review.md#far-field-prefill-attention-kernel)). Still 35 percent tensor pipe active; open: 64-key or Q-in-shared-memory restructurings, which change accumulation order and need the prefill perplexity check.
8. 64-column MoE tile for 65 to 128 average pairs per expert; affects tail chunks of 1,025 to 1,535 rows and a kernel launch parameter under the SASS gate.
9. Full-vocabulary sampling: see [Deferred](#deferred), D2.


Quality and research:

10. Reasoning-effort suite at 0.3, 0.5 and 0.7, or adopt 0.3 as the default; the effect of each level on reasoning length and answer quality is unmeasured.
11. Ozaki II conceptual study (arXiv 2609.37693): INT8 limb GEMMs for the BF16 vision and prefill products. Related, Qwen: every weight GEMM runs FP16 tensor cores with FP32 accumulate (no integer MMA); INT8-activation GEMMs would raise prefill throughput (decode is memory-bound and unaffected). Numerics-changing, so it needs perplexity qualification and re-baselined gates.
12. A self-derived edit direction. The last-token difference of means at the attention output is a different direction from Unbound's (mean absolute cosine about 0.21; 9 to 18 of 104 refusals at +3.4 percent), so Unbound's file stays the source. A rank-2 edit is not pursued: OpenUncensored's rank-2 arm leaves 2 of 104 at +2.5 percent, past the +1.8 percent bound.
13. The runtime edit costs +0.0023 perplexity against the baked weights on the full corpus; requantization and the `diag(r)` rescale are candidates, the two were not separated.
14. Repo-native kernels in place of the bridge's hot classes and a narrower GGUF reader: see [Deferred](#deferred), D3.
15. DSpark speed at 256k depth and INT8 against MXFP8 quality beyond 4k context are unmeasured; the peer (NVLink) device link is implemented but needs a bridge to validate.
16. Prefix-reuse spill volume: see [Deferred](#deferred), D1.

## Deferred

Taken up after the decode and prefill items above (1 to 8, 11) are done or dropped. GPU time is exclusive card time with the server down, excluding writing and compiling code; the figures are estimates from the recorded durations (262k prefill 290 s, artifact load about 30 s, 68k prefill 62 s), not measurements. The duration of the full equality gate set (corpus perplexity at two chunks and two KV formats, fingerprints, `--verify-check`) is not recorded; the first full run should be timed and these figures corrected.

### D1. Prefix-reuse spill volume (item 16)

The Program copies the lane's whole K/V planes to pinned host memory when a conversation is swapped out: 1.6 to 1.7 GiB at 81k tokens, copy time at that size not measured (interleaved conversations swapped in about 1 s at the sizes tested). Change: copy only the planes below the chosen checkpoint, and compact the drafter's window the way the target's is.

- Payoff: shorter conversation switches at long context; about 0.5 s each way for 1.7 GiB over the x4 link (derived), so 1 to 2 s per switch. Matters only when long conversations alternate on one server.
- Risk: low; the restore stays exact. Gate is the engine-check protocol of [engine-seam: Prefix reuse](m6/engine-seam.md#prefix-reuse-2026-12-08) (plain, DSpark, DSpark with the drafter on the second device) plus the decode fingerprints.
- First step and kill criterion: time the current spill and restore at 81k tokens; under 1 s per switch closes the item.
- GPU time: measurement 0.5 to 1 h (an 81k prefill is about 1.5 min per setup); implementation gate 2 to 3 h. Total about half a day.

### D2. Full-vocabulary sampling (item 9)

The shared sampler is a top-K candidate pipeline with `kSamplerCandidateCap = 20` (`src/ops/sampling/kernels/workspace.h`): an unset or larger `top_k` selects the 20-candidate set, so temperature sampling appears to be truncated to the 20 most likely tokens (read from `sampling_candidate_cap`, not yet confirmed end to end). A Gumbel-max path would draw from the untruncated softmax in one vocabulary pass without a sort when no `top_k` or `top_p` truncation applies.

- Payoff: exact sampling at high temperature or `top_p` 1 if the tail beyond 20 carries mass; possible per-row sampler-launch savings, unmeasured and probably small (sampled DSpark decode, 81.7 tok/s against 92.8 greedy, is dominated by acceptance).
- Risk: small to medium. Speculative output must stay equal to plain for seeded sampling, because verification samples each row with the same launch; the draw must stay keyed by token position.
- First step: measure sampler time per round and the probability mass beyond the top 20 on the twelve-prompt battery at the served temperatures. A negligible mass and negligible sampler time close the item.
- GPU time: measurement 1 to 2 h; implementation gate (seeded plain against DSpark, `--verify-check`, a distribution test of the kernel alone) 2 to 3 h. Total about half a day.

### D3. Repo-native kernels in place of the bridge (item 14)

Replace the bridge's hot kernel classes (NVFP4, Q4_K/Q4_0 and Q8_0 vector kernels, the MMQ path and the MoE matrix launchers) with repo-native ones, and decide whether the engine keeps ingesting arbitrary GGUF block types; narrowing to the types the recipes produce removes 27 of the reader's 39 units. The prefill (A1) and decode (B2) MoE work in the specs can be done kernel by kernel inside the bridge first; D3 is the wholesale version.

- Payoff: the weight classes sit 2.6 ms above their DRAM floors (8.37 against 5.75 ms of a 13.97 ms step) and the MoE prefill kernels are 44 percent of a chunk-sized call at 8 percent of INT8 peak; only part of that is recoverable. Less vendored code, build time and attribution.
- Risk: high; multi-week in my estimate. A rewrite cannot meet the identical-SASS requirement for Inkling-path changes in AGENTS.md. Integer block sums are order-free, so bit-identical outputs are achievable; the owner would need to accept bit-identical decode logits fingerprints, corpus perplexity JSON and speculative-equals-plain as the gate for rewritten kernels, with identical SASS kept for the untouched ones.
- GPU time: about 2 to 3 h of gates per kernel family (five families: NVFP4, Q4_K/Q4_0, Q8_0 vector, MMQ, MoE matrix) plus 15 to 30 min per iteration; 2 to 3 days in total. Narrowing the reader alone is one gate run, 2 to 3 h.
