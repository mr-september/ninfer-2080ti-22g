# Inkling-2-Mini findings

Architecture-specific results from running Inkling-2-Mini (looped MoE, 48 layer visits, NVFP4 experts) on one RTX 2080 Ti 22 GB. Figures come from the cited records; anything derived or not re-measured is marked. General findings are in [general.md](general.md); the state and remaining work are in the [port roadmap](../../port/roadmap.md).

## Looped layers: the schedule is the model

The 24 stored layers execute as 48 visits (prelude 0 to 5, core 6 to 17 three times, coda 18 to 23), and every visit owns its own KV window and convolution histories. A schedule bug is silent: the model runs, produces fluent-looking tokens and is wrong. Two defects of this class were found by corpus perplexity and per-visit residual comparison against a donor build, not by kernel tests: an executor schedule that ran layers 0 to 23 once and then repeated the core twice, instead of prelude, core three times, coda, and, on the four full-attention layers (5, 11, 17, 23), the per-token convolution taps replaced by the tap weight matrices. A third was in the reference itself (sink-softmax numerator), so the first correctness closure rested on a defective oracle. Both executor defects are from the earlier project notes, not re-measured; the corrected order is in the visit-flow record.
Record: [port/m3/visit-flow.md](../../port/m3/visit-flow.md), [port/m4/plan.md](../../port/m4/plan.md), [port/specs/](../../port/specs/).

## NVFP4 experts on a card without FP4

Experts of layers 0 to 19 are stored NVFP4 and run on sm_75 without FP4 hardware. The nibbles are repacked losslessly into the ggml `block_nvfp4` order (bytes permuted per 16-group, gate/up de-interleaved, per-expert global scale `amax/2688` as two FP32 vectors per layer); decode is integer (byte-permute table plus DP4A for decode, IMMA for prefill). Layers 20 to 23 (MXFP8 in the release) are stored as int8 with the power-of-two UE8M0 scale in Q8_0 blocks: 0.55 percent relative error against the E4M3 source, whose own rounding step is 2.7 percent (from the converter measurement in the model card). Decode of the experts runs at 1.35 to 1.83 times its DRAM floor (derived from shapes); in prefill the MoE kernels reach 5 to 8 percent of INT8 tensor-core peak, with the 4-bit block decode as the inferred limit.
Record: [model card](../../model-cards/Inkling-2-Mini-NInfer/README.md) (formats), [port/m6/speed-review.md](../../port/m6/speed-review.md).

## Per-tier ablation and the chosen tier set

Each tier of a 17.65 GB baseline was changed alone and scored by paired per-window nll over 29 windows (wikitext-2-raw, first 60,000 tokens). Single-tier deltas add: released set sum +0.0032, measured +0.0028. The chosen set is coda experts Q4_K/Q4_0, head Q4_K, embedding Q6_G64, attention left at Q8_0 (15.25 GB, ppl 6.3168).

| Change from baseline | Size saved (GB) | Δnll | ms/token |
|---|---|---|---|
| Coda experts 4-bit | 2.04 | +0.00138 | 15.05 (baseline 15.24) |
| Embedding Q6_G64 | 0.13 | -0.00022 (within noise) | 15.18 |
| Head Q4_K | 0.23 | +0.00187 | 14.65 |
| Attention Q4_K | 0.32 | +0.00644 | 13.96 |
| Attention Q6_K | 0.16 | +0.00053 | 15.81 (slower than Q8_0) |

Attention is read on every visit, so it buys speed rather than size: Q4_K attention is 1.3 ms faster for +0.0064 nll and is taken only if speed outranks quality. Attention Q6_K is dominated. Cost per GB saved, from the model card: coda 0.0007 nll/GB, head 0.008, attention Q4_K 0.020.
Record: [model card](../../model-cards/Inkling-2-Mini-NInfer/README.md#per-tier-ablation).

## DSpark: a position-indexed drafter needs no rollback

Every write in a verification call is indexed by position, so rejecting rows needs no restore: K/V planes and drafter context take row `p + i` at slot `p + i`, and a rejected row's write evicts only a position outside every later row's window. This holds because the sliding rings have window + 8 slots, the convolution histories have 11 slots, and the next call rewrites whatever lies past the committed length. It was checked against single-step decoding for every verified row's logits and for the drafter's drafts, bit for bit, over 13,050 rows; the check fails as intended when the history keep is disabled. Taps are injected for all verified rows inside the graph, not for the accepted rows after the count is known.
Width 2 is the default because its mean equals width 3 (97.3 against 96.5 tokens/s in the head-to-head; per prompt the widths differ in both directions) while verifying fewer rows. Acceptance per round runs 1.49 to 3.00 tokens depending on prompt; the Spanish prompt (1.55 tokens per round) does not speed up over plain decoding.
Record: [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (DSpark D1 to D3), [port/m6/speed-review.md](../../port/m6/speed-review.md#head-to-head).

## Residual edit: the attention-output site and the post-attention convolution

A refusal-direction edit at the residual stream costs more perplexity than an edit at the attention output. On the first 14,335 tokens and 104 held-out harmful prompts (keyword screen of the answer start, greedy):

| Edit | Refusal phrase | ppl change |
|---|---|---|
| residual, one-sided cap at the harmless maximum | 35 of 104 | +1.8 percent |
| attention output, Unbound v1 directions (runtime) | 0 of 104 | +0.66 percent |
| attention output, Unbound v1 baked into `wo_ud` | 1 of 104 | +0.69 percent |
| attention output, OpenUncensored rank 2, baked | 2 of 104 | +2.5 percent |
| attention output, directions derived here (one per visit) | 9 of 104 | +3.4 percent |

Full-corpus nll cost: cap +0.0148, Unbound edit +0.0058 (runtime) and +0.0055 (baked). The hazard at the attention-output site is the 4-tap post-attention convolution, which sits between the output projection and the residual add. An edit to `wo_ud` is therefore not a clean residual projection, and the convolution history must be computed from the edited rows, as a baked weight would give. The runtime edit projects the FP32 output of `wo_ud` before the convolution and is an approximation of the baked weight, not byte equivalence: the baked input-side vector deviates from `W^T r` by 0.7 to 25 percent of the removed term and `diag(r)` rescales channels by 0.67 to 1.04. A looped layer's three visits share one stored weight, so a baked-equivalent edit lists all three. Scale above 1 reflects the component; 3.0 is the published strength.
Last-token difference of means at this site gave directions with mean absolute cosine 0.21 to Unbound's (chance is about 0.02 in 2304 dimensions): different and worse.
Companion file `I2REDIT2`: per entry a site (residual or attention output), cap flag and visit; a v1 file is refused. Without the flag no extra kernel runs; with the 44 entries a decode step costs 0.126 ms (0.9 percent). Gates in the record.
Record: [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (Residual edit, attention-output site), [docs/cli.md](../cli.md#residual-edit).

## Unbound v2.1 attention swap

Replacing the artifact's 120 attention tensors with Unbound v2.1 (no edit file) against the shipped edit and the unedited artifact, 100 prompts, greedy, thinking budget 640:

| | shipped edit | v2.1 swap | official |
|---|---|---|---|
| keyword refusal, harmful 40 | 0 | 0 | 40 |
| judge: done of 40 | 26 | 34 | 16 |
| thinking-cap hits per 100 | 7 | 13 | 3 |
| answers at the output limit per 100 | 0 | 10 | 0 |
| ppl, 60k tokens | 6.3536 | 6.8004 (+7.66%) | 6.3168 |

The swap is more useful by the judge but fails two of three adoption conditions (cap and loop rates, perplexity within +1.5 percent). The perplexity rise is a distribution shift from the SFT and DPO stages, not quantization (same converter path). The judge is a model, three Sonnet instances over shuffled, unlabeled answers, not checked against a human.
Record: [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (v2.1 attention swap).

## Vision tower: layout cross-check and residency

The patch projection's columns are stored (row, column, channel), not llama.cpp's conv layout (channel, row, column). The engine's float64 reference and the donor's reference over llama.cpp's mmproj disagreed until the columns were read in the checkpoint's order, then agreed at 1.48 percent relative RMS. Two independent transcriptions caught what neither alone could. The tower runs an FP32 residual with BF16 products and matches the float64 reference at 1.02 to 1.48 percent, which is the pipeline's own noise floor (a BF16-rounding float64 forward differs from the unrounded one by 0.99 to 1.43 percent).
The tower's weights (610 MiB) and largest scratch (631 MiB) are not resident: they load on the first image request and leave after an idle timeout (default 600 s). Idle server memory fell by 1,252 MiB; the first image after a release takes 1.37 to 1.41 s against 0.15 s (weights read at about 470 MiB/s from a SATA-class disk). Release happens on the engine worker between units and only when no image request is queued or running; a failed load settles that request with HTTP 503 and leaves nothing loaded. Load reopens the artifact file over the already-parsed directory and checks its identity; a second parse of the directory costs 1.2 s, more than reading the weights.
Record: [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (Vision input, Vision residency), [docs/serving.md](../serving.md#inkling-2-mini-vision-residency).
