# Inkling-2-Mini decode speed review (2026-12-05)

Question: plain decode is at parity with the donor (14.17 against 14.3 ms/token); why do Turing-specific kernels not win? Answer from the profile: the kernels that carry 62 percent of the step are the donor's own ggml-derived DP4A vector kernels (NVFP4, Q4_K and Q4_0 experts, Q8_0 attention, Q4_K head), run by both engines at 65 to 75 percent of the DRAM floor. The port's own kernels are the small operations, which are latency-bound in both. Parity is what identical hot kernels give. The remaining distance to the floor is 8 ms of 14.2.

## Method

Card: RTX 2080 Ti, 68 SMs, 7000 MHz memory, 352-bit bus, 616 GB/s peak. Achieved DRAM read bandwidth, measured with a streaming read kernel (1 GiB, int4 loads, 544 to 4352 blocks of 256, best of 12): 582.5 GB/s (94.6 percent of peak); read+write copy 492 to 505 GB/s. Floors below use 582.5 GB/s.

Capture: Nsight Systems 2025.1.3 (`--trace=cuda --cuda-graph-trace=node`), `.agent-tmp/speed/prof.cpp`: artifact `inkling_2_mini_official.ninfer`, 512-token prefill, then 5 graph-replayed decode steps (1320 kernels each), release build before the changes of this review. Nsight Compute 2025.2.1 replay of the 1320 kernels did not finish in 40 minutes and was stopped, so DRAM bytes are derived from the tensor shapes, not counted: a Q8_0 row of K values is K/32 x 34 bytes, an NVFP4 row K/64 x 36, Q4_K K/256 x 144, Q4_0 K/32 x 18. Per visit: attention linears query and gate 3072 x 2304, relative 384 x 2304, key and value 1024 x 2304, output 2304 x 3072 (28.5 MB Q8_0); the 8 routed experts, gate-up 2304 x 2304 and down 2304 x 1152 (35.8 MB in every layer: NVFP4, and Q4_K gate-up with Q4_0 down in layers 20 to 23, have the same bytes per value); head 200058 x 2304 Q4_K, 259 MB. The activations, KV window (about 2 MB a visit at 512 tokens) and the fp32 router, controller and sink matrices (under 6 MB a visit) are not in the floors.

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

1. The hot kernels are the donor's. `ggml_bridge_vec.cuh` is the ggml vector kernel (one warp, two rows, one 32-value slice per lane and pass); the roadmap's M4 census matched the donor group by group (13.9 to 14.0 against 14.14 ms of kernel time). A Turing-aware rewrite of these classes has not happened; DP4A is already the Turing integer path.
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

Gates (release build, artifact `inkling_2_mini_official.ninfer`): decode fingerprint dd7a5c9cd3b6b55b at `max_rows` 8 and 512 unchanged; full-corpus decode ppl JSON byte-identical to `.agent-tmp/ablate/ppl_final.json`; `--verify-check` over five configurations (rows 512 and 8, prefix 300, no drafter, `--poison`): 10,719 rows and 2,246 draft comparisons, 0 mismatches; plain decoding token ids of the four chat prompts equal those before the change and equal the speculative ids; dev build and CTest 137 of 137 (skipped tests need artifacts or removed formats). No Qwen file changed.

Speculative decoding through the `ninfer` CLI (width 2, greedy, 256 tokens, one run each; tokens/s plain / speculative): reasoning 71.5 / 99.3, code 71.5 / 110.0, factual 71.9 / 88.5, itinerary 71.8 / 90.1; mean 71.7 / 97.0 against 70.8 / 92.8 before (+4.5 percent), the donor's 85.0 not re-measured here.
