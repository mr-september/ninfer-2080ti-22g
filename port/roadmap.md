# Inkling-2-Mini port: current state (2026-12-06)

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
- Prefill chunk cap lifted from 512 to 2048 and made the default (+29 percent prefill against 512, +1.2 GiB planned).
- Vision tower as an optional artifact component, loaded on demand and released when idle (`--vision-idle-seconds`).
- Vision tower and DSpark drafter on a second device (`--vision-device`, `--dspark-device`, `--device-link auto|host|peer`): taps cross a host-staged or peer link, peer unavailable without a bridge ([m7/multi-device.md](m7/multi-device.md)).
- Runtime residual edit (`--residual-edit`, file `I2REDIT2`) at the residual stream or the attention output; the shipped companion file carries Unbound v1's published directions.
- Cohesion pass: donor-executor graft, probes and dead donor files deleted; ggml headers vendored under `third_party/ggml-quants`; `NOTICE` credits the donor and llama.cpp.
- Greedy battery against the donor: twelve prompts diverge within 256 tokens (first at position 4 to 141, median 36) on wording of the thinking, not on answers; plain and DSpark are identical on all twelve (speed-review: Greedy battery). No logit margin was taken.

## Decisions in force

- The product is the official base. The refusal edit is a separate companion file applied at run time, not a second checkpoint and not an artifact component ([engine-seam: Residual edit](m6/engine-seam.md)).
- The shipped edit is Unbound v1's per-layer rank-1 directions at the attention-output site: 0 of 104 held-out harmful prompts with a refusal phrase at +0.66 percent perplexity (14k tokens), against 35 of 104 at +1.8 percent for the residual cap. The residual site stays supported.
- Unbound v2.1's 120 attention tensors are not adopted: usefulness is higher (34 against 26 of 40 done) but perplexity is +7.66 percent, thinking-cap hits 13 against 7 and 10 answers hit the output limit.
- No fixed size target. Each tier is chosen where further shrinking starts to cost quality; attention stays Q8_0 because Q4_K buys 1.3 ms for +0.0064 nll (model card, per-tier ablation).
- DSpark width 2: its mean equals width 3 (97.3 against 96.5) and it verifies fewer rows; width is bounded by acceptance, not kernels, since each verified row streams another 8 experts per visit (about 3 ms).
- Prefill chunk 2048: the smallest cap that fills the 128-column MoE tile and the knee of the per-call curve; 4096 adds 5 percent whole-prompt throughput for 1.5 GiB. Balanced chunk splitting loses and is not used.
- The bridge (`src/models/inkling2/bridge`, `execution/vendor`) is donor-derived and kept as it is. Behavior-preserving changes to the Inkling path are held to the gates in [engine-seam](m6/engine-seam.md) and to identical per-kernel SASS.
- Perplexity is the correctness gate; baselines and figures name their file or command.

## Remaining (optional; nothing blocks the goal)

Decode, in expected order (estimates from the kernel table in [speed-review](m6/speed-review.md#ranked-opportunities), not measurements; each must pass the decode fingerprint, byte-identical corpus perplexity and verify-check gates):

1. Fuse the mix, residual and norm chain (about 290 launches): 0.8 to 1.2 ms, medium risk because reduction order must stay.
2. Restructure the NVFP4 and Q4_0/Q4_K MoE down kernels around whole 1152-value rows: up to 1.4 ms with the up kernels.
3. Q8_0 key/value kernels at 54 percent of their floor: 0.3 to 0.5 ms.
4. Sliding-window attention launches: about 0.3 ms.

Prefill and sampling:

5. Tensor-core chunk attention (30 percent of a 2048-row call, FP32 CUDA-core kernel today). Changes numerics, so it needs the perplexity qualification rather than the equality gates.
6. 64-column MoE tile for 65 to 128 average pairs per expert; affects tail chunks of 1,025 to 1,535 rows and a kernel launch parameter under the SASS gate.
7. Full-vocabulary Gumbel sampler path; no design or measurement exists, so its scope is set first.

Quality and research:

8. Reasoning-effort suite at 0.3, 0.5 and 0.7, or adopt 0.3 as the default; the effect of each level on reasoning length and answer quality is unmeasured.
9. Ozaki II conceptual study (arXiv 2609.37693): INT8 limb GEMMs for the BF16 vision and prefill products.
10. A self-derived edit direction. The last-token difference of means at the attention output is a different direction from Unbound's (mean absolute cosine about 0.21; 9 to 18 of 104 refusals at +3.4 percent), so Unbound's file stays the source. A rank-2 edit is not pursued: OpenUncensored's rank-2 arm leaves 2 of 104 at +2.5 percent, past the +1.8 percent bound.
11. The runtime edit costs +0.0023 perplexity against the baked weights on the full corpus; requantization and the `diag(r)` rescale are candidates, the two were not separated.
12. Repo-native kernels in place of the bridge's hot classes, and a decision on whether the engine keeps ingesting arbitrary GGUF block types (narrowing the reader to the types the recipes produce removes 27 of its 39 units).
