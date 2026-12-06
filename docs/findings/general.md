# Engine findings

Results from building this engine on one Turing card that are not specific to a model family. Each entry gives the finding, the evidence, and the record that owns the detail. Inkling-2-Mini findings are in [inkling2.md](inkling2.md).

## Scheduler: a lane reserved before a binding could lose its write

The engine reserved a lane's page write, then admitted a lane whose copy-on-write tail copy pinned that same page as a read source. The first lane then needed a copy its reservation did not cover and an internal check threw. The real-artifact grammar test `ninfer_qwen3_5_grammar_real_test`, which covers mixed batches and prefix reuse, found it. The fix re-applies the block after admission, so the earlier lane runs after the binding completes. By construction a single-lane test cannot reach it: the hazard needs a reservation and a new binding in one scheduling pass (derived from the code, not tested separately).
Record: `src/runtime/engine/engine_core.h` (comment at the re-check loop); test description in [tests/README.md](../../tests/README.md).

## Prefill chunk size against MoE tile thresholds

Prefill throughput of a mixture-of-experts model is a sawtooth in rows per call, not a monotone curve. The expert kernel picks the narrowest column tile that holds the average pairs per active expert (`ceil(8 x rows / 128)` for top-8 of 128), so throughput peaks where a tile is full and falls where the next wider tile is half full. Measured on Inkling-2-Mini: 1,432 to 1,435 tokens/s at 1,024 rows, 1,176 to 1,277 at 1,050 rows, flat (1,453 to 1,463) from 3,072 to 4,096. Once an expert's tile is full, more rows add no weight-read or decode reuse. Past the knee, 3,072 and 4,096 rows add 4 and 5 percent whole-prompt throughput for 0.7 and 1.5 GiB of planned memory.
Two consequences: split a prompt into full chunks plus a tail, not into balanced halves (two 1,050-row calls took 1.65 s against 1.43 s for a full 2,048-row call plus 0.14 s for the 51-row tail); and when attention is per-token cost, a larger chunk cannot reduce it (about 435 ms of the 1,435 ms call at 2,048 rows).
Record: [port/m6/speed-review.md](../../port/m6/speed-review.md#prefill-chunk).

## Speculative verification has a cost cliff set by kernel column chunking

Verifying k+1 rows through MoE kernels that process a fixed number of columns per expert pass produced a 7 ms step between four and five rows (22.43 to 29.32 ms). The column chunk went 1, 2, 4, 8 with row count; rows of a verification route to mostly different experts, so an expert sees one or two columns and the 8-column kernel pays registers and occupancy for columns that are absent. A fixed chunk of 2 from two rows up was the minimum in a sweep over 1, 2, 4 and 8, removed the cliff (5 to 8 rows 4 to 6 ms faster) and left output bit-identical, because columns are independent accumulators. After the fix a verified row costs 2.6 to 3.7 ms against a 2.95 ms floor for streaming 8 more experts through every visit, so the call is near its floor at every width and further verify-side kernel work does not pay. Width is then set by acceptance: a donor measurement of a fixed width of 7 ran slower than plain decoding.
Record: [port/m6/speed-review.md](../../port/m6/speed-review.md#changes-landed); the fixed-width-7 measurement is in [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (DSpark probe), taken on the donor engine.

## Speculative output equal to plain decoding: compare against the sampler's draw

Accepting a draft when it equals the verification argmax gives plain-equal output only for greedy decoding. Sampling each verified row with the same sampler launch a plain round makes, keyed by token position, and accepting the draft when it equals that draw, gives output equal to plain decoding for greedy, seeded sampling, stop tokens, stop strings, output limits and a vocabulary mask in one code path. Presence and frequency penalties break it (the sampler would count rejected rows), so those rounds fall back to plain steps. Checked token for token on nine cases.
Record: [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (DSpark D3).

## Perplexity gates correctness; kernel parity does not

An executor can match its reference kernel by kernel and still be wrong in wiring or schedule. Inkling-2-Mini carried a wrong layer schedule and a defective reference through an earlier "closed" correctness milestone; corpus perplexity exposed both, and the closure was void until the fixes. Perplexity is also the only gate that survives legitimate numerical change: a different prefill tiling changes logits in the last bits, and in a looped model those differences amplify (logit rms difference 0.35 against an rms of 6, top-1 agreement 96 to 97 percent between prefill and decode), so bit equality across tilings is not attainable. The gate there is paired per-window nll on the full corpus: prefill minus decode differed by +0.00028 (SE 0.00047) at chunk 512 and -0.00016 (SE 0.00046) at 2,048.
Record: [port/m4/plan.md](../../port/m4/plan.md) (sequence, item 1), [port/m6/engine-seam.md](../../port/m6/engine-seam.md) (multi-row executor, prefill); the rule is in [AGENTS.md](../../AGENTS.md).

## Exact-equality gates for behavior-preserving changes

Refactors, deletions and renames are held to bit equality, not "within noise": decode-logits fingerprint, byte-identical per-window perplexity JSON, speculative output equal to plain, identical per-kernel SASS of the surviving kernels, identical startup memory plan. Three practical rules from running them:

- Hash SASS per kernel on the compiled device objects. Executable-level hashes move when the device linker lays out shared memory for a different set of objects, with no kernel change.
- Recompile before reporting a SASS difference. One `q5_a16_sliced_k_mma` kernel compiles non-reproducibly under nvcc 12.9.
- A gate that cannot see a change is not evidence of preservation. The decode fingerprint is blind to prefill, so prefill changes carry their own perplexity JSON; the Inkling gates include a prefill-then-decode fingerprint beside the decode one.

Record: [AGENTS.md](../../AGENTS.md) (behavior-preserving changes), [port/m6/engine-seam.md](../../port/m6/engine-seam.md).

## Head-to-head comparisons between engines

Differences that moved a conclusion in the Inkling-2-Mini comparison against ninfer-all:

- Interleave configurations, one fresh process per run, one GPU job at a time, and record clocks and temperature; both engines held 1,877 to 1,890 MHz with no throttling.
- A donor figure from an older harness (85.0 tokens/s with speculation) was 11 percent below what its CLI produces in the same session (95.6). Re-measure the baseline; do not carry it.
- Decode seconds are defined differently by each CLI (summed step timers against wall time from the end of prefill); computing both for both engines showed a 0.1 to 0.4 percent difference.
- Each engine's default thinking mode and speculation width differ; pass them explicitly and report width-matched rows next to defaults.
- Non-ASCII prompts on a command line decode differently in the two CLIs (Chinese: 20 against 38 prompt tokens); use message files and check prompt token counts.

Record: [port/m6/speed-review.md](../../port/m6/speed-review.md#head-to-head).

## Roofline check before kernel work

At decode the hot kernels of both engines ran at 65 to 75 percent of the measured DRAM floor (582.5 GB/s of 616 GB/s peak), derived from tensor shapes rather than counted, because Nsight Compute replay of 1,320 kernels did not finish in 40 minutes. Identical hot kernels give decode parity, so a Turing-specific rewrite of the small operations does not move it: the three weight classes sat 2.6 ms above their floors, the other 1,100 kernels cost 5.1 ms, and node gaps 1.1 ms. For prefill the same arithmetic showed the MoE kernels at 5 to 8 percent of INT8 tensor-core peak and 5 to 13 times their bandwidth floor, so neither limit binds; the cost is inferred to be 4-bit block decode (from the tile template parameter and the scaling, not from counters).
Record: [port/m6/speed-review.md](../../port/m6/speed-review.md).
