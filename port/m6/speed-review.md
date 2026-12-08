# Inkling-2-Mini decode speed review (2026-12-05)

Question: plain decode is at parity with the donor (14.17 against 14.3 ms/token); why do Turing-specific kernels not win? Answer from the profile: the kernels that carry 62 percent of the step are the donor's own ggml-derived DP4A vector kernels (NVFP4, Q4_K and Q4_0 experts, Q8_0 attention, Q4_K head), run by both engines at 65 to 75 percent of the DRAM floor. The port's own kernels are the small operations, which are latency-bound in both. Parity is what identical hot kernels give. The remaining distance to the floor is 8 ms of 14.2.

## Method

Card: RTX 2080 Ti, 68 SMs, 7000 MHz memory, 352-bit bus, 616 GB/s peak. Achieved DRAM read bandwidth, measured with a streaming read kernel (1 GiB, int4 loads, 544 to 4352 blocks of 256, best of 12): 582.5 GB/s (94.6 percent of peak); read+write copy 492 to 505 GB/s. Floors below use 582.5 GB/s.

Capture: Nsight Systems 2025.1.3 (`--trace=cuda --cuda-graph-trace=node`), artifact `inkling_2_mini.ninfer`, 512-token prefill, then 5 graph-replayed decode steps (1320 kernels each), release build before the changes of this review. Nsight Compute 2025.2.1 replay of the 1320 kernels did not finish in 40 minutes and was stopped, so DRAM bytes are derived from the tensor shapes, not counted: a Q8_0 row of K values is K/32 x 34 bytes, an NVFP4 row K/64 x 36, Q4_K K/256 x 144, Q4_0 K/32 x 18. Per visit: attention linears query and gate 3072 x 2304, relative 384 x 2304, key and value 1024 x 2304, output 2304 x 3072 (28.5 MB Q8_0); the 8 routed experts, gate-up 2304 x 2304 and down 2304 x 1152 (35.8 MB in every layer: NVFP4, and Q4_K gate-up with Q4_0 down in layers 20 to 23, have the same bytes per value); head 200058 x 2304 Q4_K, 259 MB. The activations, KV window (about 2 MB a visit at 512 tokens) and the fp32 router, controller and sink matrices (under 6 MB a visit) are not in the floors.

## Where the 14.2 ms goes (one decode step, 512 tokens of context)

| Class | Launches | Kernel ms | Bytes (derived) | Floor ms | Kernel / floor |
|---|---|---|---|---|---|
| NVFP4 experts, up (layers 0-19, 44 visits) | 44 | 2.44 (55.5 us each) | 1051 MB | 1.80 (41.1 us) | 1.35 |
| NVFP4 experts, down | 44 | 1.65 (37.6 us) | 525 MB | 0.90 (20.5 us) | 1.83 |
| Q4_K up / Q4_0 down experts (layers 20-23) | 8 | 0.35 | 143 MB | 0.25 | 1.42 |
| Q8_0 attention linears | 288 | 3.46 | 1369 MB | 2.35 | 1.47 |
| Head, Q4_K | 1 | 0.47 | 259 MB | 0.45 | 1.06 |
| Attention (kernels, kv_post, query_post, combine) | 192 | 1.47 | about 100 MB | about 0.2 | about 7 |
| Mix and residual (split passes) | 290 | 1.79 | small | latency | |
| fp32 gemv (router, sink, taps, controllers) | 208 | 1.01 | about 100 MB | about 0.2 | about 5 |
| Controls, route, situ, quantize, norms | 245 | 0.82 | small | latency | |
| Sum of kernel time | 1320 | 13.47 | 3.35 GB + small | 5.75 + about 0.5 | |
| Gaps between graph nodes (first start to last end 14.53 ms in the capture) | | 1.06 | | | |

Weight traffic alone sets a floor of 5.75 ms (3.35 GB at 582.5 GB/s; 174 tokens/s); with the small matrices and KV about 6.2 ms. The step measures 14.17 ms (13.47 ms of kernels, about 0.8 us of node-to-node latency for each of the 1320 nodes). The three weight classes sit 2.6 ms above their floors (8.37 ms against 5.75 ms for experts, attention linears and head), the 1100 other kernels cost 5.1 ms, node gaps 1.1 ms.

## Why only parity

1. The hot kernels are the donor's. `ggml_bridge_vec.cuh` is the ggml vector kernel (one warp, two rows, one 32-value slice per lane and pass); the M4 census (`port/m4/plan.md`) matched the donor group by group (13.9 to 14.0 against 14.14 ms of kernel time). A Turing-aware rewrite of these classes has not happened; DP4A is already the Turing integer path.
2. Their efficiency is bounded by shape: K = 2304 gives 72 slices over 3 passes of 32 lanes (the third 25 percent occupied), K = 1152 of the down projections 36 slices over 2 passes (the second 12.5 percent occupied), and every kernel begins with a chain of dependent loads (active count, expert id, bounds, sorted pair, table, weights) before the first weight byte is requested. At 20 to 55 us a kernel that fixed latency is a visible fraction.
3. 1320 serial kernels. Even at 2 us each they cost 2.6 ms; the measured small kernels average 4 us.

## Ranked opportunities

Expected gains are estimates from the table, not measurements, unless marked.

| # | Opportunity | Expected | Risk |
|---|---|---|---|
| 1 | MoE column chunk: 2 for every multi-row call (done, measured -4.1 ms at 5 rows, -6.4 ms at 8) | speculative round cost -10 to -15 percent | none, numerics unchanged |
| 2 | Q8_0 slice decode with nine aligned word loads instead of seventeen 16-bit loads (done, measured -0.19 ms per decode step, -0.2 to -0.4 ms per verify) | 1.3 percent decode | none, bytes reassembled |
| 3 | Fuse the mix chain (mix terms, mix rows twice, residual split, rms norm: about 290 launches, 1.8 ms) into fewer kernels with the same per-element arithmetic and warp-order sums | 0.8 to 1.2 ms (6 to 8 percent) | medium: the split design exists to keep reduction order equal to the one-block row; fusing across the grid needs a cooperative or atomic-ticket last-block pattern, order preserved |
| 4 | NVFP4 and Q4_0/Q4_K MoE down: restructure so a warp covers whole 1152-value rows (lanes per row matched to 36 slices, or 4 rows a warp with the two passes interleaved) and issue the next pass's weight loads before the current pass's arithmetic. Unrolling the pass loop by 3 was tried: decode and verify 0.1 to 3 ms slower (register pressure), reverted | up to 0.8 ms on down, 0.6 on up (kernel to 80 percent of floor) | medium: reduction tree per lane must stay (lane-sliced partial sums, butterfly), so only load scheduling may change |
| 5 | Q8_0 dense at 68 percent: the 1024-row key and value kernels run at 54 percent (8 us against 4.3): 128 blocks over 68 SMs is under two waves; more rows per CTA or split-K with a fixed-order combine | 0.3 to 0.5 ms | medium; split-K changes reduction order unless the lane partial sums are kept |
| 6 | Graph-node latency (1.06 ms): PDL does not exist on Turing; fewer, larger nodes is item 3 | with 3 | |
| 7 | Attention kernels 1.47 ms for 0.2 ms of traffic: 40 sliding-window launches of 18 us at 512 context | 0.3 ms | low to medium; context-length dependent |
| 8 | DSpark: expert reads dominate verification, and rows route to different experts, so each extra row costs about 3 ms (35.8 MB x 48 at 582 GB/s = 2.95 ms floor). The width is therefore set by acceptance, not by kernels; only a drafter-aware expert overlap (not available) would change that | | |

Per-row verification cost after item 1 is 3.1 to 3.5 ms per added row against the 2.95 ms floor of reading 8 more experts per visit; the call is near its floor at every row count, which is why item 1 had the large effect and further verify-side kernel work does not.

## Changes landed

Two changes, each bit-identical by construction (columns are independent accumulators; the Q8_0 decode reassembles the same bytes) and checked as such. Verification and decode timings (`ninfer-inkling2-dspark --verify-bench`, 512 tokens of context, drafter on, 100 calls after 3 warm-ups, one synchronization per call; ms):

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | decode step pipelined / synchronized |
|---|---|---|---|---|---|---|---|---|---|
| before | 14.22 | 16.36 | 19.96 | 22.43 | 29.32 | 32.80 | 36.86 | 41.35 | 14.16 / 14.23 |
| MoE chunk 2 | 14.21 | 16.37 | 19.48 | 22.10 | 25.18 | 27.83 | 31.25 | 34.93 | 14.18 / 14.24 |
| plus Q8_0 decode | 14.02 | 16.05 | 19.18 | 21.84 | 24.85 | 27.59 | 30.81 | 34.56 | 13.97 / 14.05 |

The 22.4 to 29.3 ms step at five rows reproduced (22.43 to 29.32). Its cause is the MoE column chunk (an expert's columns per pass over its rows), which went 1, 2, 4, 8 for 1, 2, 3-4, 5-8 rows. Sweep over fixed chunks for every call of two or more rows (ms, rows 2 / 4 / 5 / 8): chunk 1 17.31 / 24.22 / 27.83 / 39.64, chunk 2 16.37 / 22.10 / 25.18 / 34.93, chunk 4 17.27 / 22.46 / 25.55 / 35.17, chunk 8 19.12 / 26.10 / 29.34 / 41.47. Rows of a verification route to mostly different experts, so an expert has one or two columns; the 8-column kernel pays registers and occupancy for columns that are absent and the 4-column one does the same at two rows, while chunk 1 rereads an expert's rows for each pair. Chunk 2 is the minimum from two rows up, so the policy is `t <= 1 ? 1 : 2`; an expert with more columns takes further passes. An unroll of the moe kernel's pass loop (3) was measured and reverted: 14.34 ms at one row, 17.35 at two, 28.30 at five.

Per added row the call now costs 2.6 to 3.7 ms against 2.95 ms for streaming 8 more experts through 48 visits at 582.5 GB/s.

Gates (release build, artifact `inkling_2_mini.ninfer`): decode fingerprint dd7a5c9cd3b6b55b at `max_rows` 8 and 512 unchanged; full-corpus decode ppl JSON byte-identical to the previous run's; `--verify-check` over five configurations (rows 512 and 8, prefix 300, no drafter, `--poison`): 10,719 rows and 2,246 draft comparisons, 0 mismatches; plain decoding token ids of the four chat prompts equal those before the change and equal the speculative ids; dev build and CTest 137 of 137 (skipped tests need artifacts or removed formats). No Qwen file changed.

Speculative decoding through the `ninfer` CLI (width 2, greedy, 256 tokens, one run each; tokens/s plain / speculative): reasoning 71.5 / 99.3, code 71.5 / 110.0, factual 71.9 / 88.5, itinerary 71.8 / 90.1; mean 71.7 / 97.0 against 70.8 / 92.8 before (+4.5 percent); the donor measured side by side is in [Head to head](#head-to-head).

## Head to head

Session 2026-12-06, one machine, one protocol, interleaved (repetition outermost, then prompt, then configuration), one GPU job at a time on one card (the other card carries the desktop and was not used). Driver 621.47, 250 W limit, card at 35 to 37 C before the first run, 42.5 C maximum during, SM clock while busy 1,877 to 1,890 MHz in every configuration (no throttling in the 200 ms `nvidia-smi` samples), nothing else on the card (180 MiB resident before each run: Explorer and PowerToys).

Engines. Ours: release build `build\windows`, `inkling_2_mini.ninfer` (16.29 GB with vision and DSpark). Donor: ninfer-all release 2026-11-22.5 (CUDA 12.9, sm_70 to 89 fat binary, built-in device profile for the 2080 Ti at 250 W), `ninfer` CLI. The donor's 18.67 GB artifact is text-only and carries no drafter, so a new artifact was converted with the donor converter from the same bartowski Q4_K_M GGUF, `mmproj-Inkling-2-Mini-Q8_0.gguf` and `dspark-Inkling-2-Mini-Q8_0.gguf` (`--components text,vision,dspark`, 19.42 GB, 1,125 objects, on a second drive); its text objects are those of the 18.67 GB artifact. Vision stays unloaded in both (no image request).

Protocol. Context 4096, greedy, 256 new tokens, `--reasoning-effort medium` passed explicitly to both (ours defaults to it; the donor's default is thinking off), KV mxfp8 chosen by both for this model, the four prompts of the table above (sheep puzzle, fast-doubling Fibonacci, sky blue, Kyoto itinerary; prompt tokens 55, 42, 33, 40 in both engines), a fresh process per run (so each run includes the first request after startup), three runs per prompt and configuration. Neither CLI takes token ids, so the prompts are text and equality was checked by prompt token counts; all 256 tokens were generated on every run. Donor configurations: plain (`--spec none`); DSpark at the engine's default (draft window 3, adaptive, confidence floor 0.5); DSpark at 2 drafts (`--spec dspark --draft-tokens 2 --draft-min-p 0.5`). Ours: `--spec none`; DSpark at 2 drafts (default); at 3.

Definitions. Both CLIs print decode speed as (generated - 1) / decode seconds. Ours sums per-step timers (a step or round from launch to synchronize), the donor's decode seconds is the wall time from the end of prefill to the last token, which includes host work between steps. To make them comparable, wall decode speed was also computed for both from the Engine totals, (generated - 1) / (total - prepare - vision - prefill); it differs from the native figure by 0.1 to 0.4 percent per configuration (below), so the native figures are used. Prefill speed is prompt tokens over prefill seconds.

Decode, tokens/s, mean (min to max) over 12 runs, and per-prompt means (each prompt's three runs lie within 1.2 percent of its mean):

| configuration | all runs | wall-based mean | reasoning | code | factual | itinerary | tokens per round |
|---|---|---|---|---|---|---|---|
| donor plain | 69.5 (69.4 to 69.6) | 69.6 | 69.5 | 69.5 | 69.6 | 69.5 | |
| ours plain | 71.8 (71.6 to 71.9) | 71.9 | 71.8 | 71.7 | 71.9 | 71.7 | |
| donor DSpark, default (3 adaptive) | 95.6 (80.2 to 116.3) | 95.7 | 104.7 | 116.2 | 80.3 | 81.3 | 2.42 |
| donor DSpark, 2 drafts | 92.0 (78.1 to 106.6) | 92.4 | 104.0 | 106.5 | 79.2 | 78.1 | 2.13 |
| ours DSpark, 2 drafts (default) | 97.3 (88.8 to 110.7) | 97.1 | 99.2 | 110.4 | 88.8 | 90.7 | 2.15 |
| ours DSpark, 3 drafts | 96.5 (80.8 to 116.1) | 96.6 | 103.1 | 115.9 | 80.9 | 86.3 | 2.42 |

Ours against the donor: plain +3.3 percent; DSpark 2 drafts against the donor's default +1.8 percent, against its 2-draft setting +5.8 percent; 3 drafts against the default +0.9 percent. The earlier figure for the donor (85.0 with DSpark) is 11 percent below what its CLI does here. Acceptance per round is equal at three drafts (2.42 both); at 3 drafts the two engines are within 0.3 percent on code and 1.5 percent on reasoning, and the factual and itinerary prompts, where drafts are accepted least (about 2 tokens per round), are where ours is ahead. Two further prompts were run on both engines at the default widths (two runs each; not part of the mean): Spanish explanation (`u_es`), donor 67.5 (1.49 tokens per round), ours width 2 70.4 to 70.5 (1.55), neither speeds up over plain; Chinese explanation (`u_zh`), donor 87.4 to 87.5 (2.15), ours 104.9 to 105.2 (2.31).

Prefill, a 2,099-token prompt (a wikitext excerpt sent as a chat message), three runs: donor 1.28k tokens/s in all three (prefill 1.6 s, prompt chunks of 2,048 tokens), ours 959, 963 and 968 tokens/s (2.2 s, chunk 512, then the engine's maximum: `--prefill-chunk` above 512 was refused; the cap was lifted the same day, see [Prefill chunk](#prefill-chunk)). For the short prompts of the table (33 to 55 tokens) prefill is latency-bound: donor 261 to 377 tokens/s (0.13 to 0.14 s), ours 134 to 239 (about 0.2 to 0.25 s), the first request of each process in both.

Load (time to engine ready, `ninfer` CLI start to first request, three runs each). The artifacts on the first drive read at a flat 512 MiB/s for both engines in every run (the weights stage, not the OS cache, is the limit): donor 18.67 GB text-only artifact 35.7 s (weights 34.5 s), ours 30.5 s (weights 28.3 s). From the second drive with the file in the OS cache (a copy of ours was made for this): donor 8.3 s (weights 7.1 s at 2.5 GiB/s), ours 7.9 s (weights 5.8 s); ours spends about 2.1 s after the weights and the donor 1.2 s (graph capture). The first load of the donor artifact from the second drive after it had left the cache took about 14 minutes (cold reads 12 to 100 MiB/s); that run is excluded.

Memory. Peak `nvidia-smi` memory.used on the compute card over the run (MiB, includes the 180 MiB desktop share): donor plain 19,971, donor DSpark 20,583 (19.5 and 20.1 GiB); ours plain 15,631, ours DSpark 16,193 (15.3 and 15.8 GiB), context 4096. The startup plans: donor 18.9 GiB (workspace 1.25 GiB at the 2,048-token chunk), ours 15.0 GiB. Artifact size on disk: donor 18,672,477,184 B text-only and 19,415,410,688 B with vision and DSpark; ours 16,285,106,176 B with vision and DSpark (15.25 GB text-only).

Quality reference. The donor's corpus perplexity was rerun in this session (`ninfer-perplexity`, the pinned 59,988-token wikitext text, context 4096, stride 2048, kv mxfp8): 6.311175 (nll 1.842322), equal to the recorded 6.3112. Ours 6.316778.

### Greedy battery

Twelve prompts, greedy, 256 new tokens, context 4096, effort medium (high for the last), the donor plain against ours plain and ours DSpark at 2 drafts, one run each. Ours plain and ours DSpark are identical token for token on all twelve (same length, no divergence). The donor's DSpark output also equalled its plain output on the one prompt checked (code, 256 tokens, both widths). Ids are not equal to the donor's anywhere: each prompt diverges within 256 tokens, which the different weights make expected (ours are the official NVFP4 experts with Q8_0 attention and a Q6_G64 embedding, the donor's a Q4_K_M requantization of the official base). Positions are of generated token indices (0 is the first token after the prompt, so the thinking opener is positions 0 to 3).

| prompt | first divergence | donor continues with | ours continues with | outcome |
|---|---|---|---|---|
| reasoning puzzle (sheep) | 33 | ` Interpretation: "All but ` | ` Means 9 remain (` | wording of the thinking |
| code (fast doubling) | 96 | ` pair (F(n)` | ` F(n). Could` | wording of the thinking |
| factual (sky) | 46 | ` blue wavelengths more strongly (` | ` wavelengths (blue) more` | word order of the thinking |
| itinerary | 4 | ` wants a three-day trip` | ` asks for a three-day` | synonym, first words of the thinking |
| math (n squared plus 1 mod 5) | 141 | ` residues 2 and 3` | ` each block of 5,` | two ways to count in the thinking |
| factual (continental drift) | 39 | ` accurate. Continental drift proposed` | ` careful: continental drift proposed` | synonym |
| multi-turn (name, then Rust move error) | 25 | `: name Priya. Provide` | ` in English. Need be careful` | thinking differs; both answers state the name and give the same move-error example; donor stops at 245 tokens, ours at the 256 limit |
| long context (2,099-token summary) | 20 | ` themes:\n\n1. Overview` | ` points:\n\n1. Overview` | wording of the thinking |
| tool call (JSON) | 126 | ` "get_weather",` | `"get_weather",` | spacing only; both emit the same call (156 tokens) |
| Chinese | 24 | ` clear explanation. Mention objective` | ` explanation: definition, intuition,` | wording of the thinking |
| Spanish | 74 | ` pure water but leaves salts` | ` freshwater but leaves salts` | synonym |
| thinking high (pets puzzle) | 10 | ` carefully. Let's re` | ` through. Let's solve` | wording of the thinking |

Positions: median 36 (4 to 141). The first four generated tokens agree on all twelve. The outcomes were judged from the decoded text; no logit margin was taken (the donor exposes no logprobs, and our probe tools take token ids while the CLIs do not print the rendered prompt), so "wording" means a swap between phrasings that are both fluent, not a measured near-tie.

### What could bias the comparison

- The donor artifact is a fresh conversion with vision and drafter, run without `--vision`; text weights are those of the 18.67 GB artifact, but the file is not the one measured before.
- The donor's default (3 adaptive drafts) and ours (2 fixed) are each engine's own default; the width-matched rows are the 2-draft donor and 3-draft ours. Four prompts, one drafter; speed-ups follow acceptance, which is prompt-dependent (1.49 to 3.00 tokens per round).
- Different definitions of decode time (above); the wall-based figures agree to 0.4 percent.
- CUDA synchronization mode: the donor logs `auto`, ours `spin` (each product default; not changed). Neither CLI exposes the other's setting here.
- Non-ASCII prompts must go through `--messages` files. As command-line arguments the two CLIs decode them differently (Chinese: 20 against 38 prompt tokens; the donor rejected the Spanish argument as invalid UTF-8), so the first battery pass for those three prompts, and the long prompt (7 extra tokens), was discarded and rerun from UTF-8 message files with equal prompt tokens.
- Each run starts a fresh process, so every figure includes first-request effects (graph capture and first-use kernels); short-prompt prefill is dominated by them. Decode figures are steady (runs within 1.2 percent of their mean).
- Storage differs by engine only through the file location; load figures with both on the first drive and both from the OS cache on the second are given above. Page-cache state was not controlled for the first-drive runs.
- Prefill chunk sizes differ (2,048 against 512 at the time of the measurement; ours is 2,048 since the cap was lifted, see [Prefill chunk](#prefill-chunk)).
- 
## Prefill chunk

Question (2026-12-06): why does prefill of a 2,099-token prompt run at 0.97k tokens/s against the donor's 1.28k, and is the chunk of 512 a real constraint? Artifact `inkling_2_mini.ninfer`, context 4096, mxfp8, DSpark loaded, RTX 2080 Ti at 250 W.

### Attribution

Nsight Systems 2025.1.3 (`--trace=cuda`), `ninfer-inkling2-ppl --bench 2048` (one untimed call and three timed, each of 2,048 tokens on a fresh session; kernel times are the mean of the four), kernels classed by name. The kernel sum equals the wall time of a call (1.87 s against 1.89 s timed at chunk 512), so the GPU is busy throughout and host gaps are not a factor.

| class | chunk 512, ms | share | chunk 2048, ms | share |
|---|---|---|---|---|
| MoE experts (`moe_mul_mat_q`: NVFP4 in 44 visits, Q4_K gate-up and Q4_0 down in the 4 visits of layers 20 to 23) | 986 | 52.7 % | 634 | 44.2 % |
| attention (chunk kernel, 40 sliding and 8 full visits) | 457 | 24.4 % | 435 | 30.3 % |
| elementwise and mixes (residual, controller, situ, mix, routing) | 198 | 10.5 % | 190 | 13.2 % |
| dense Q8_0 projections (`mul_mat_q` and the activation quantization) | 175 | 9.4 % | 131 | 9.1 % |
| FP32 gemms (controller, router, sink; cuBLAS) | 57 | 3.0 % | 46 | 3.2 % |
| total | 1,873 | | 1,435 | |

Only the MoE and dense classes fall with the chunk; attention and the elementwise kernels are per token and do not. The 512 to 2048 gain (438 ms) is 352 ms of MoE, 44 ms of dense projections and 11 ms of FP32 gemms.

Roofline (derived from shapes, not counted; ncu replay of these kernels is impractically slow, see above). The routed experts cost 3.06 G multiply-accumulates per token over the 48 visits (8 of 128 experts, 3 x 1152 x 2304 each), 12.9 TOP for 2,099 tokens; the 2080 Ti's INT8 tensor-core peak at the 1.88 GHz it holds is 261 TOPS, a floor of 49 ms. The expert weights are 573 MB per visit (128 x 4.47 MB) and every expert is active in every chunk of 512 or more rows (4,096 pairs over 128 experts), so a chunk reads 27.5 GB: 47 ms at the measured 582.5 GB/s, 189 ms for the four chunks of 512, 47 ms for one of 2,048. The MoE kernels take 986 ms (chunk 512) and 634 ms (chunk 2048): 5 and 8 percent of the INT8 peak and 5.2 and 13.5 times their bandwidth floor, so neither DRAM nor the MMA is the limit. The remaining cost is plausibly the decode of the 4-bit blocks into int8 operands, paid once per output tile; the 2048 build instantiates the 128-column tile (`moe_mul_mat_q<..., 128, ...>`) where 512 uses 32 columns (about 32 pairs per expert), so the decode is amortized over four times the columns. That mechanism is inferred from the template parameter and the scaling, not from counters. Attention does 0.98 TFLOP (2,048 rows x 24 heads x average keys x 128 x 4: 773 GFLOP in the sliding visits at an average of 768 keys in the 1,024 window, 206 GFLOP in the full ones) in 435 to 457 ms, 2.1 to 2.3 TFLOP/s, 13 to 14 percent of the FP32 peak (16.4 TFLOP/s) and independent of the chunk. The vendored `attention_kernel` has no tensor-core call (the `mma_f16` calls of `kernels.cu` are in `far_attention_kernel`, the far field past the 1,024 window). It is the largest class that lifting the chunk cannot reduce and the next prefill lever; a tensor-core chunk kernel is new numerics, outside the behavior-preserving gates.

### The cap

`kPrefillChunk` was a constant, checked in `make_sequence_planner`, and the planner's executor-scratch estimate was a fixed 512 MiB (459.6 MiB measured at chunk 512 when it was set; 628 MiB incl. sampler operands with DSpark loaded, now). The executor itself takes any `max_rows`: its workspace is planned from it (`plan_chunk_space`), no kernel has a row limit below 2,048 (routing pairs are 16,384 at 2,048), and the sliding rings are window + `max_rows` slots. Decode and verification do not depend on it: decode logits fingerprint `dd7a5c9cd3b6b55b` (1,536 steps) at `max_rows` 8, 512, 1024 and 2048; `--verify-bench` per-call times at 512 and 2048 rows agree within 0.04 ms (verify 1 row 14.14 to 14.18 ms, 8 rows 35.83 to 35.87 ms, decode step 14.17 ms).

The cap is now 2,048 and the default, and the estimate is `320 MiB + 640 KiB per row` (measured workspace at chunks of 128, 256, 512, 1024 and 2048: 392, 470, 628, 942 and 1,566 MiB including the sampler operands, linear at 0.61 MiB per row; the Session adds 160 KiB per row for the sliding rings). Cost against 512 at context 4096: peak `nvidia-smi` 15,633 MiB (512), 16,003 (1024) and 16,743 (2048); the printed plan 15.5, 15.9 and 16.7 GiB.

### Result

`ninfer` CLI, the 2,099-token prompt (wikitext excerpt as one chat message, `--max-new 256 --greedy --reasoning-effort medium`, fresh process per run, interleaved over three repetitions, first request of each process); tokens/s as the CLI prints them, prefill seconds in brackets:

| chunk | run 1 | run 2 | run 3 | planned total |
|---|---|---|---|---|
| 512 (before) | 977.6 (2.1 s) | 967.3 (2.2 s) | 974.0 (2.2 s) | 15.5 GiB |
| 1024 | 1,150 (1.8 s) | 1,140 (1.8 s) | 1,150 (1.8 s) | 15.9 GiB |
| 2048 (now) | 1,260 (1.7 s) | 1,250 (1.7 s) | 1,240 (1.7 s) | 16.7 GiB |

+29 percent against 512; the donor's 1.28k is 2 percent above the 2048 mean (1.25k) on the same prompt length (the donor figures are those of the head to head above, not remeasured). Warm calls through the executor (`--bench`, three timed runs each): 1,081, 1,292 and 1,417 tokens/s at 512, 1024 and 2048. The CLI figures include the first-request cost of the process (about 0.2 s of the 1.7).

A 4,096-row chunk (measured once, executor experiment; not a supported setting) reached 1.33k tokens/s, +5 percent over 2048, for about +1.5 GiB of workspace. The 2048 cap stays: the gain is small and the memory does not fit the 262,144-token configuration.

Numerics. A different chunk is a different tiling of the matrix routes, so prefill logits change in the last bits; the decode path does not. Prefill perplexity (corpus60k, context 4096, stride 2048, mxfp8): 6.317240 at 512 (byte-identical to `ppl_prefill_final.json`), 6.318229 at 1024, 6.314677 at 2048 (mean nll 1.843282, 1.843439, 1.842877). Paired per-window nll against the decode path (29 windows, prefill minus decode): +0.00028 (SD 0.00255, SE 0.00047) at 512, +0.00040 (0.00229, 0.00042) at 1024, -0.00016 (0.00246, 0.00046) at 2048; no chunk differs from decode by more than its standard error, so the 2048 default computes the same function to within the noise the 512 path already had.

The CLI decode speed on this prompt fell with the larger chunk (94.3 tokens/s at 512, 90.0 at 1024, 90.6 at 2048). Per-call times are unchanged (above); the difference is DSpark acceptance on this one prompt, whose greedy continuation depends on the prefill bits: 116 rounds at 512 (2.20 tokens per round), 121 at 1024 and 2048 (2.10 and 2.11). It is a property of the prompt and the speculation, not of the chunk.

### Why 2048

Not a kernel limit, and not the largest value that fits. The measurements below used a scratch build with the cap at 4096 (reverted; `--prefill-chunk` is refused above 2048), `inkling_2_mini.ninfer`, DSpark loaded, RTX 2080 Ti at 250 W, prompts cut from the pinned wikitext text.

Thresholds in the code. `select_moe_launch` takes the narrowest column tile J in {16, 32, 64, 128} that holds the average pairs per active expert, `ceil(8 x rows / 128) = ceil(rows / 16)`, and 128 when none does. The tile is 16 up to 256 rows, 32 up to 512, 64 up to 1,024 and 128 from 1,025; above 2,048 rows the average exceeds the widest tile and an expert simply gets more tiles, so nothing switches between 2,048 and 4,096 (`device_route_schedule` finds no installed profile, so the synchronous kernel is always used). The dense projections (`select_matrix_launch`, fewest column tiles) are on J = 128 from about 65 rows. Attention, the FP32 gemms, the vision staging and the routing have no row threshold; the executor scratch is linear in the rows. The one other chunk-dependent branch is the far field of the full-attention visits: it runs on tensor cores only when the chunk starts past the 1,024-distance extent (`c.first > relative_extent`), so chunk 0 of any size is scalar attention throughout and larger chunks put more rows on the scalar path. Attention is therefore not strictly chunk-invariant for prompts past 1,024 tokens; its size was not measured (no profile at 4,096).

Per-call throughput (`ninfer-inkling2-ppl --bench`, rows = chunk, from position 0, a fresh session per call, three timed calls after one untimed; tokens/s):

| rows per call | 51 | 512 | 1,024 | 1,050 | 1,536 | 2,048 | 3,072 | 4,096 |
|---|---|---|---|---|---|---|---|---|
| tokens/s | 283 to 373 | 1,252 to 1,260 | 1,432 to 1,435 | 1,176 to 1,277 | 1,186 to 1,314 | 1,303 to 1,433 | 1,461 to 1,463 | 1,453 to 1,455 |

The curve is a sawtooth in the tile: it peaks where the tile is full (1,024 rows on J = 64, 2,048 on J = 128), drops 11 percent from 1,024 to 1,050 rows, where J = 128 is half full (a 1,050-row call takes 0.82 s against 0.715 s for 1,024), and is flat from 2,048 to 4,096 (2 percent). That is the amortization limit of the expert decode and weight reads: once an expert's tile is full, more rows add no reuse. A call of 51 rows costs 0.14 s, a floor set by reading every expert (47 ms of bandwidth for the MoE alone) and the fixed per-visit work.

Steady state, a 6,144-token prompt (`ninfer` CLI, fresh process per run, three runs interleaved, `--max-new 1`, first request of each process; tokens/s, median of three with the range; the third repetition ran slower in about half of the configurations, cause not established):

| chunk | calls | tokens/s | planned total, context 8,192 | peak `nvidia-smi`, context 65,536 |
|---|---|---|---|---|
| 1,024 | 6 | 1.17k (1.16 to 1.17k) | 16.0 GiB | |
| 1,536 | 4 | 1.19k (1.00 to 1.20k) | 16.4 GiB | |
| 2,048 | 3 | 1.27k (1.26 to 1.27k) | 16.8 GiB | 18,983 MiB (planned 17.9 GiB) |
| 3,072 | 2 | 1.32k (1.31 to 1.33k) | 17.5 GiB | |
| 4,096 | 4,096 + 2,048 | 1.33k (1.27 to 1.33k) | 18.3 GiB | 20,595 MiB (planned 19.5 GiB) |

Past 2,048 the whole-prompt gain is 4 percent at 3,072 and 5 percent at 4,096, against 0.7 and 1.5 GiB. Warm calls over the same prompt (`--bench 6144`) agree and drift with temperature (2,048: 1,326 three times; 3,072: 1,298 to 1,359; 4,096: 1,307 to 1,389, falling across the three calls).

Tail chunks, the 2,099-token prompt (tokens/s, three runs; warm calls in brackets):

| split | calls | tokens/s | seconds |
|---|---|---|---|
| chunk 1,024 | 1,024 + 1,024 + 51 | 1.14 to 1.15k | 1.8 |
| chunk 2,048, greedy (the default) | 2,048 + 51 | 1.18 to 1.25k (1,239 to 1,293) | 1.7 to 1.8 |
| balanced | 1,050 + 1,049 | 1.09 to 1.12k (1,103 to 1,174) | 1.9 |
| one call (chunk 2,176 or 4,096) | 2,099 | 1.28 to 1.34k (1,425 to 1,441) | 1.6 |

Balanced splitting loses: the two half-full 1,050-row calls cost 1.65 s against 1.43 s for the full 2,048-row call plus 0.14 s for the tail. The same holds on the 6,144-token prompt at cap 4,096 (3,072 + 3,072 against 4,096 + 2,048: 1.33, 1.33, 1.35k against 1.33, 1.33, 1.27k, no difference beyond the noise). Greedy full chunks are the right plan while the tile structure rewards full tiles. What helps the 2,099-token prompt is a call wide enough to hold it (+7 percent), which a larger cap provides only for prompts between 2,049 and the cap.

Memory. The cap costs `320 MiB + 0.78 MiB per row` of the plan (above). At context 65,536, the CLI default, with DSpark: planned 17.9 GiB at 2,048 and 19.5 GiB at 4,096 against the 20.8 GiB device budget; peak `nvidia-smi` 18,983 and 20,595 MiB. The vision tower is loaded on demand and not planned (610 MiB of weights and 631 MiB of scratch for the largest image): resident, it brings 4,096 to 21,836 MiB of the card's 22 GB (20,595 + 1,241 MiB) and the plan to 20.7 GiB of the 20.8 GiB budget, while 2,048 stays at 19.1 GiB. At context 8,192 to 16,384 4,096 fits with vision (18.3 to 18.5 GiB planned, peak 19.4 to 19.6 GiB).

Decision. 2,048 is the smallest cap that fills the 128-column tile (2,048 rows x 8 / 128 experts = 128 pairs per expert), the knee of the per-call curve, and it leaves the default context 65,536 with the tower resident inside the budget. 4,096 is within 5 percent of it in throughput and costs 1.5 GiB. Not changed: a balanced plan, a larger default. Open, not tried: the tile rule picks J = 128 for 65 to 128 average pairs, where a J = 64 tile would be fuller (the 1,050 and 1,536-row dips); it only matters for tail chunks of 1,025 to 1,535 rows and changes a launch parameter of a kernel under the identical-SASS gates.

### Gates

Release and dev builds, CTest (139 run, 0 failed; the tests that need an artifact are skipped as before), no CUDA source touched (device objects not rebuilt, SASS unchanged by construction). Decode logits fingerprint `dd7a5c9cd3b6b55b` at `max_rows` 8 and 2048; `--verify-check` (1,400 positions, 2,247 rows, 614 draft comparisons) at rows 8 and 2048: 0 logits, greedy and draft mismatches (512 prints the same tables); greedy text of the 2,099-token prompt, 256 tokens, with and without DSpark byte-identical; decode perplexity 6.316778 with the per-window JSON byte-identical to `ppl_final.json`; prefill perplexity at the default chunk 6.314677 (the 512 value, 6.317240, is reproduced with `--chunk 512`). The startup plan changes by design: default chunk 512 to 2048 and the estimate formula (above). Qwen code is untouched, so the Qwen gates were not rerun.

## INT8 KV

`--kv-dtype int8` stores the 8 full-attention visits' K and V as symmetric INT8 with an FP16 scale (absmax / 127) per 64 values, the engine's Int8G64 row coding, instead of MXFP8. A row is 128 code bytes plus 4 scale bytes in both, so the plans are byte-identical (16,896 B per token for the target; a unit test guards it). `kv_post` encodes into the planes (the MXFP8 instance of the kernel is unchanged, SASS identical to before); the attention loaders already decoded Int8G64, so decode and the far-field prefill kernels are the same code at the same speed. The drafter's context K/V are F16 (4,096 B per token) and written by a different kernel, so they do not follow the option.

Reconstruction error on dumped K/V of the 8 full-attention visits (8,191 rows, emulation patch before the implementation): relative RMS 0.68 percent (K) and 0.78 (V) against 2.65 and 2.64 for MXFP8; attention-output error median 0.48 percent against 1.7. On layer 5 keys INT8 flushes 1.6 percent of values to zero where MXFP8 flushes 0.001 percent.

Corpus perplexity (first 60k tokens, context 4096, stride 2048, `ninfer-inkling2-ppl`):

| path | MXFP8 | INT8 |
|---|---|---|
| decode (max_rows 8) | 6.316778 (nll 1.843209) | 6.313909 (nll 1.842755) |
| prefill, chunk 512 | 6.317240 | 6.316754 |
| prefill, chunk 2048 | 6.314677 | 6.312546 |

Decode logits fingerprint (1,536 steps, `max_rows` 8 and 512): MXFP8 `dd7a5c9cd3b6b55b` (unchanged), INT8 `2393b50f647c825f`. INT8 is below MXFP8 on all three paths, by 0.003 at most; the 29-window corpus does not resolve a quality difference of that size.

Speculative output equals plain decoding token for token with INT8: `--verify-check` (1,400 positions, `--kv-dtype int8`; rows 2,048 and 8, a 300-token prefill, `--poison`, no drafter, the attention residual edit, and the drafter on a second device with and without the edit; 1,695 to 2,323 rows per run) has 0 logits, greedy and draft mismatches in 9 runs; through the CLI, greedy, seeded sampling and a thinking budget on five prompts, each with the edit off and on, with the local and the remote drafter: all 20 speculative runs equal their plain run.

Speed, same session, one job at a time, plain decode (`--spec none`), 128 new tokens after an 8,142-token prompt, three runs each: 67.9 tok/s MXFP8, 68.0 INT8 (no run-to-run spread at the printed resolution). After a 68,367-token prompt: 55.3 and 55.5; after 137,673 tokens: 45.5 and 46.0; prefill of the 68k prompt 1.00k and 1.01k tok/s.

Needle retrieval (`long_niah_64k.json` and `long_niah_128k.json` with the answer removed from the question's format line, greedy, thinking on, 600 new tokens): both formats return `ORCHID=493817; COLOR=COBALT` at 68,367 and 137,673 tokens (one needle position each, so this shows no loss rather than measuring one).

## Full-attention decode kernel

`attention_kernel<1>` (decode and verification of the 8 full-attention visits) is instruction-bound: at 34k context 85.9 M warp instructions per launch for 74 MB of KV (ncu, 1.34 GHz locked clock: 342 us, 216 GB/s, issue slots 68 percent busy). By source line 47 percent were the tile loader (a run-time switch over four codings, 64-bit address arithmetic per word) and 40 percent of the compute was `key_reduce16`, which the compiler left as a loop over dynamically indexed registers.

Changes (decode instances only; the prompt kernel `attention_kernel<8>` and the far-field kernel are unchanged, SASS identical): the KV coding is a template parameter (F16, MXFP8, INT8 G64; other codings are refused); the loader fetches the next tile into registers before computing on the current one; `key_reduce16` is unrolled with the same additions in the same order; the row's position is read once and a tile with no key inside the bias extent skips the bias; MXFP8 chunks (scale exponent 105 to 134) and INT8 chunks decode with one packed F16 multiply, which rounds the same exact product as the F32 multiply and F16 pack of the generic path, other exponents take the generic path. Row-group blocks (verification) load with their first 128 threads.

Numerics: bit-identical. Decode logits fingerprint (1,536 steps, `max_rows` 8, 512, 2048) `dd7a5c9cd3b6b55b` MXFP8 and `2393b50f647c825f` INT8, unchanged; corpus decode perplexity 6.316778 and 6.313909 with the per-window JSON byte-identical to the previous runs; `--verify-check` (1,400 positions, prefix 200, `--poison`, rows 8 and 512, 1,849 rows, 501 draft comparisons) 0 logits, greedy and draft mismatches in both formats. The 64 other functions of `kernels.cu` have identical SASS (per-function instruction text, release object recompiled); CTest 141 run, 0 failed (artifact-dependent tests skipped as before).

Kernel (ncu, same context, MXFP8): 342 to 204 us, 85.9 M to 48.0 M instructions, 216 to 370 GB/s, 64 to 63 registers, issue slots busy 68 to 67 percent; stalls now barrier 19, not selected 14, wait 13, no instruction 11 percent. Shared memory (9.2 KB per block) caps residency at 7 blocks per SM.

Decode speed, `ninfer` release build, `--spec none --greedy --max-context 262144 --prefill-chunk 1024`, 192 new tokens after the long-needle prompts (34,156, 68,362, 137,668 and 248,216 prompt tokens), tok/s as printed (0.1 resolution), RTX 2080 Ti, CUDA 12.9, device 0 at 0 percent utilization with 824 MiB held by the desktop before the sweeps, the other applications of the desktop running. Baseline: three runs per cell (one at 249k), no spread; after: two runs (one at 249k), no spread; the 35k to 139k cells repeated on the final binary differ by at most 0.2.

| context | MXFP8 before | MXFP8 after | INT8 before | INT8 after |
|---|---|---|---|---|
| 35k | 61.6 | 66.0 (+7.1 %) | 61.9 | 66.0 (+6.6 %) |
| 69k | 55.1 | 61.6 (+11.8 %) | 55.5 | 61.7 (+11.2 %) |
| 139k | 45.4 | 54.3 (+19.6 %) | 45.9 to 46.0 | 54.4 (+18.4 %) |
| 249k | 35.4 | 45.4 (+28.2 %) | 36.0 | 45.6 (+26.7 %) |

No cell regressed. The 4k context and the speculative (DSpark) path were not timed; the DSpark verification blocks use the same kernel with `row_group` 1 to 4 and pass verify-check, but their speed is unmeasured. Tried and dropped: none beyond the three steps above (each kept: coding template, unrolled reduction and prefetch 61.6 to 65.2 at 35k; hoisting and packed-half decode 66.0).

## Far-field prefill attention kernel

`far_attention_kernel` (the tensor-core far field of a chunk's full-attention visits, keys past the 1,024 window, mma.m16n8k16 F16 with FP32 accumulate; K and V decoded from MXFP8 or INT8 G64 to F16 in shared memory) ran at 248 registers, one block of six warps per SM, 34.8 KB of shared memory, with a run-time switch over KV codings and 64-bit address arithmetic in its tile loader. Two changes, accumulation order untouched: the KV coding is a template parameter (F16, MXFP8, INT8 G64; the loader keeps raw codes and scales in registers and decodes with the decode kernel's packed-half `decode_word`), and the tile is single-buffered in shared memory (17.4 KB), which lets two blocks share an SM at a 168-register cap (`__launch_bounds__(..., 2)`, 12 warps per SM instead of 6, at most 120 bytes of register spill per thread). Single buffering costs a second barrier per tile; K and V are separate buffers, so the next K is stored after every warp finishes the scores, the next V after every warp finishes the P V products, and the global loads of the next tile's K and V words are issued a half tile apart so only one of the two sets is live in registers at a time. That last step alone took the kernel from 30.3 to 20.9 ms (spill 160 to 72 bytes, 19 percent fewer instructions).

Kernel (ncu, one launch at 52k positions, chunk of 1,024 rows, 24 query heads, 1.34 GHz locked clock, derived FLOP counts 2 x 2 x 128 per row, head and key):

| | MXFP8 before | MXFP8 after | INT8 before | INT8 after |
|---|---|---|---|---|
| duration, ms | 48.4 | 20.9 (2.3x) | 47.5 | 22.5 (2.1x) |
| TFLOP/s (about 0.64 TFLOP) | 13 | 31 | 14 | 29 |
| warp instructions, G | 3.09 | 2.16 | 2.79 | 2.00 |
| registers, blocks per SM | 248, 1 | 168, 2 | 248, 1 | 168, 2 |
| tensor pipe active, % | 15.7 | 35.7 | 16.0 | 33.5 |
| issue slots busy, % | 18.7 | 35.3 | 18.7 | 34.0 |

Prefill wall time as the CLI prints it (`ninfer`, `--max-new 1 --greedy --spec none --max-context 262144 --prefill-chunk 1024`, the needle prompts of 68,362, 137,668 and 248,216 tokens, RTX 2080 Ti, device 0 with 460 MiB held by the desktop and 0 percent utilization before each run, 35 to 37 degrees, 1,875 MHz at start; the two baseline repetitions agree to 0.1 s, the after rows are single runs):

| context | MXFP8 before | MXFP8 after | INT8 before | INT8 after |
|---|---|---|---|---|
| 68k | 68.2 s | 62.4 s (-8.5 %) | 68.0 s | 62.3 s (-8.4 %) |
| 138k | 162.9 s | 139.2 s (-14.5 %) | 162.4 s | 138.4 s (-14.8 %) |
| 248k | 366.5 s | 289.5 s (-21.0 %) | 365.3 s | 287.2 s (-21.4 %) |

Confound: a 30 s release build ran on the CPU during one of the INT8 baseline runs; the two repetitions agree to 0.1 s.

Numerics: bit-identical. Prefill perplexity (corpus60k, context 4,096, stride 2,048) per-window JSON byte-identical to the previous kernel at chunk 2,048 in both formats (MXFP8 6.314677, INT8 6.312546) and at chunk 512 (MXFP8 6.317240, byte-identical to `ppl_prefill_final.json`; INT8 6.316754). Decode logits fingerprints `dd7a5c9cd3b6b55b` (MXFP8) and `2393b50f647c825f` (INT8) at `max_rows` 8, 512 and 2048, decode perplexity JSON byte-identical (6.316778, 6.313909), `--verify-check` 0 mismatches at rows 8 and 512 in both formats. The 65 other functions of `kernels.cu` have identical SASS; CTest 141 run, 0 failed.

Tried and dropped. Skipping the `o *= corr` rescale when no row's maximum moved (bit-identical, 6 percent fewer instructions): kernel 20.9 to 22.1 ms, the vote costs more than it saves. Blocks of 12 warps over 64 rows (two row groups share every K/V tile load and decode; one block per SM at 168 registers): 1.83 G instructions but 23.4 ms. Not tried: 64-key tiles and Q fragments in shared memory (both change accumulation order or exceed the shared memory of two blocks).

## K8V4 (4-bit V) evaluation

Not implemented. Offline error of storing V in 4 bits with K exact, on the real K/V/Q of the 8 full-attention visits (8,192 and 32,768 tokens; 8k figures below, 32k within 5 percent). Attention-output error, median / p99, pooled over the visits; Hadamard rotation is per KV head, 128 wide, with the inverse rotation applied to the attention output.

| V storage | bytes per row | plain | rotated |
|---|---|---|---|
| INT8 G64 | 132 | 0.24 / 1.06 percent | 0.19 / 0.62 |
| MXFP8 | 132 | 0.85 / 2.90 | 0.85 / 2.76 |
| int4 (-8..7) G16, fp16 scale | 80 | 2.72 / 9.54 | 2.42 / 7.83 |
| int4 (-8..7) G32, fp16 scale | 72 | 3.26 / 12.9 | 2.71 / 8.92 |
| int4 (+-7) G32, fp16 scale | 72 | 3.69 / 14.4 | 3.05 / 10.1 |

With K at INT8 G64 and V at int4 G32 the median is 3.73 percent plain and 3.08 rotated, against 0.49 for INT8 on both. The saving is 0.94 GiB at 262,144 tokens and 1.88 GiB at 524,288. Rotation reduces V4 error by 17 to 20 percent and leaves it about 10 times INT8's; the last full-attention visit has twice the error of the others, and the sink token's V row 14 percent (8 rotated). A 4-bit V decode would be about 12 instructions per 8 values and needs a mixed-coding instance of the three attention kernels. Plain int4 V is not shipped; if a capacity-bound user needs it, the rotated -8..7 G16 or G32 variants are the candidates, and long-context perplexity (32k, 64k), needle retrieval at 128k and beyond and a logit comparison are the checks it still needs.

