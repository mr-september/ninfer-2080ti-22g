# Turing (sm_75)

The build targets NVIDIA Turing only (RTX 2080 Ti 22 GB, `CMAKE_CUDA_ARCHITECTURES=75`); device code is written for sm_75. This page records what differs from newer GPUs, the standing performance figures and the rules for measuring and accepting changes. The gates for behavior-preserving changes are in [AGENTS.md](../AGENTS.md).

## Supported surface

| Area | sm_75 |
|---|---|
| Artifacts | `groupwise-int` (Q4/Q5/Q6/Q8 + BF16 tensors): Qwen3.8-27B is the only tested Qwen model; Qwen3.6-27B is untested; Qwen3.6-35B-A3B has no kernels in this tree and its 21.2 GiB artifact does not fit 22 GB. Inkling-2-Mini runs through its own NVFP4/ggml block-quant reader ([roadmap](../port/roadmap.md)) |
| FP8 weights and KV | readable formats, no Turing kernels |
| KV cache | Qwen: `bf16`, `int8`; Inkling-2-Mini: `mxfp8`, `int8` |
| Speculation | MTP (tested), DFlash2 (supported, not yet run end to end on this fork), DSpark (Inkling-2-Mini); DFlash targets 35B-A3B and has no kernels |

Unsupported routes link throwing definitions (`src/ops/unsupported/turing_unsupported.cpp`); `src/ops/CMakeLists.txt` filters the Blackwell-only sources out of the source manifests. An Ampere (sm_86) build is not supported: the tree contains TMA kernels (`cp.async.bulk.tensor`) that need sm_90.

## Hardware differences and how each is handled

| Turing limit | Handling |
|---|---|
| no `cp.async` | `src/core/arch_traits.cuh`, `src/ops/common/cuda/memory.cuh`: synchronous copies, `commit`/`wait` are no-ops |
| no PDL | `src/core/pdl.cuh`: plain launches, `griddepcontrol` calls removed |
| no BF16 / TF32 tensor core | `mma_bf16`: BF16 to FP16 operands on the FP16 tensor core (exact in range, saturating beyond ±65504); `mma_bf16_simt` is the exact FP32 reference; `mma_tf32`: SIMT emulation |
| FP16 MMA is k8, INT8 MMA is m8n8k16 | `mma_f16`, `mma_s8`: decomposed into the native shapes |
| 64 KiB shared memory per CTA | `core::kMaxCtaSharedBytes`; schedules fit by single-buffering, halving K warps (Q8), smaller tiles (attention) |
| no `redux`, no `cvt.rn.bf16x2.f32` | `warp_reduce_max_u32` butterfly; `pack_bf16x2` via intrinsics |
| 68 SMs | launch plans derive from `DeviceExecutionView::multiprocessor_count`; cooperative residency is queried with the occupancy calculator |

`tests/ops/test_mma_shim.cu` checks every tensor-core wrapper against naive math in the PTX fragment layouts; run it first when touching `ops/common/mma.cuh`.

FP16 range: every BF16 operand becomes FP16 before a tensor-core GEMM (5 or more tokens), so values beyond 65504 saturate. With `NINFER_SM75_RANGE_PROBE=ON` (debug) the largest magnitude reaching the conversion is printed at shutdown. On Qwen3.8-27B the maxima were 516 (protocol B corpus), 438 (a 65,536-token window) and 304 (a chat prompt), with nothing clamped, so no pre-scaling exists. If a workload reaches 16384 at some GEMM input, add an exact power-of-two pre-scale while staging, fold it into the FP32 epilogue, and require perplexity not to get worse.

## Qwen3.8-27B design points

- **Prefill tiles.** About 95% of prefill time is the dequantizing GEMMs. Without `cp.async` the 5090-sized two-stage tiles left one 4-warp CTA per SM at 9.8% tensor-pipe utilization; single-stage tiles (about 27 KB) fit two CTAs per SM, and the next tile's operands are prefetched into registers before the current tile's MMAs. Applied to the Q5 plain and `linear_add` projections, Q4 plain projections, the folded Q4 gate/up SwiGLU and the grouped GDN and attention input projections. Routes were chosen per shape by `ninfer_turing_route_sweep` (below). Together these raised 8k prefill by about 17% and 512-token prefill by 16%.
- **INT8 activations (default; `--no-int8-activations` turns them off).** A projection call of 256 or more tokens quantizes its BF16 activations per (token, 64 columns) to INT8 (scale amax/127, round to nearest, the group's code sum kept) and runs the Q4 and Q5 weights on the INT8 tensor cores (`mma.m8n8k16`) in a 128-token by 128-row tile, one weight group per step: the weight codes enter as the unsigned `u ^ 8` (Q4) or `u ^ 16` (Q5), the bias leaves through 8 or 16 times the activation code sum, each group's int32 dot product is exact, and `scale_w * scale_a` is applied in FP32 group by group in increasing K. Covered: the dense MLP gate/up SwiGLU, the MLP down and the attention and GDN output projections (`linear_add`), and the Q4+Q5 attention and GDN input projections; 88.5% of pp512 was in these three kernel families. Q6, Q8, decode and calls under 256 tokens (including a prompt's last chunk when it is narrower) are unchanged. Same-session interleaved A/B on the second card: pp512 1027.5 against 552.6 tok/s and pp1024 1048.9 against 564.5 (1.86x), protocol B scoring 490.8 against 273.5 tok/s, decode 24.8 either way, workspace +4 MiB. Protocol B perplexity 4.799289 against 4.796799 (+0.052%; per domain chinese_reference +0.52%, english_long_form +0.08%, english_reference -0.41%, ninfer_code +0.02%); the paired per-window difference is +0.00055 nats with a standard error of 0.0027 (124 windows). `ninfer-logit-compare` on four prompts (three AIME, one 8k needle; 965 scored tokens): median absolute log-probability difference 0, mean 0.004 to 0.013, maximum 0.32 (AIME 30) and 0.21 (needle) against the preset 0.2 limit, so the route misses that limit; it became the default on the owner's decision, on the strength of the perplexity result; BF16 logits move in steps of 0.25 at that magnitude. With `--no-int8-activations` the output is bit-identical to v0.5.0 (protocol B, `ninfer-logit-compare`); equality gates against baselines recorded before the default changed run with that flag. In a standalone benchmark of the 34,816 x 5,120 gate/up shape the first kernel reached 55 TOPS (21% of the INT8 peak); removing its epilogue arithmetic or its next-group loads each saved about 28% of the kernel time and the two did not overlap, which is the remaining headroom. `ldmatrix` fragment loads and vectorized scale reads gave +7% end to end with byte-identical output; pipelining the epilogue of one weight half under the MMAs of the other was 8% slower and was dropped.
- **Decode.** The T=1 Q5 GDN input projection uses the direct SIMT kernel (+3.3% decode). The INT8-KV attention tile is 64x32 (+9% at 64k prefill). Converting sliced-K activations once was tried and reverted (-4.4% at MTP depth 5). Fusing the small decode kernels is bounded at 1 to 2% and was not pursued. Decode is power-capped at 250 W: in-situ kernels run slower than the same kernels in isolation.
- **Token embedding.** Gathered one row per token, so it lives in pinned host memory that kernels read over PCIe (`Residency::PinnedHost`, `NINFER_HOST_MAPPED_EMBEDDING`): 1.26 GiB less device memory, output byte-identical, no measurable decode change. It is what lets the 64k context fit with MTP; a host short of page-lockable RAM fails at startup.
- **Output head.** Q8 stays the recommended head. A Q6 head is 341 MiB smaller, plans 358 MB less device memory and costs 0.4% decode (27.07 against 26.96 tok/s, five interleaved rounds); perplexity +0.014% (protocol B). A keep-list head would make a few percent of tokens ungeneratable (the 131,072 most frequent tokens cover 97.5 to 99.6% of real tokens depending on language) and was not taken.
- **MTP depth.** `--lm-head-draft` is free speed (+3% decode, identical output). Depth 3 is best for code (decode at depth 1 to 5: 31.8, 37.0, 39.3, 31.4, 32.9 tok/s) and depth 1 or 2 for prose (28.3, 28.0, 26.4, 21.4, 20.0). Depth is fixed at startup because the draft count shapes the captured graphs and round buffers.

## Native Windows

The same sources build with MSVC 14.4 and `nvcc` 12.9 (`cmake --preset windows`; prerequisites in the [README](../README.md#build)). Differences from Linux:

| Area | Handling |
|---|---|
| process id, time, tty, console | `src/core/os.h`; `init_console()` enables UTF-8, ANSI escapes and untranslated `\n` |
| 128-bit products | `src/core/wide_math.h` (`mul_wide`) |
| artifact reads | `src/core/io/windows/`: overlapped `ReadFile` with `FILE_FLAG_NO_BUFFERING`, a completion-port read queue |
| sockets | TCP keep-alive options (no `TCP_USER_TIMEOUT`); Winsock started before name resolution |
| FFmpeg, libcurl | vcpkg packages on Windows, pkg-config on Linux, both exposed as `ninfer::ffmpeg` / `ninfer::curl` |
| argv/path encoding, long paths | `cmake/windows_utf8.manifest` embedded in the executables |

Runtime notes: keep the artifact on NTFS; the card runs in WDDM mode, so the desktop and other GPU programs take VRAM that `--kv-capacity auto` can no longer use; disable the driver's "CUDA - Sysmem Fallback Policy" for these executables so a full card fails instead of slowing down. `ninfer-serve` pins about 3 GiB of host memory by default; on a desktop with little free RAM pass a smaller `--host-context-mib`. Against WSL2 (2026-10-16, interleaved) decode is at parity and prefill is 2.5% (8k) to 6% (122 tokens) lower natively, consistent with a per-launch cost under WDDM.

## Linux and Docker

The `Dockerfile` builds for sm_75 (CUDA 13.1.2, GCC 13) and serves `qwen3_8_27b.ninfer` from a mounted folder:

```bash
docker run --gpus all -v /path/to/models:/models -p 8080:8080 ninfer
```

Checked on 2026-10-30: the dev build compiled and CTest ran 141 tests (119 pass, 22 skip, 0 fail), the real 27B loading test passed, and the image answered a chat request (TTFT 0.7 s, decode 40 to 49 tok/s with MTP). Artifact reads use `O_DIRECT`: keep the model on a native Linux filesystem, not `/mnt/*`. Inkling-2-Mini is verified on Windows only.

## Current performance

Measured 2026-10-19 on the release tree (`scripts\build.ps1`; the benchmark executable from `scripts\build.ps1 -Dev`). One RTX 2080 Ti 22 GB (SM clock 1350 MHz idle, 2.3 GiB of VRAM held by the desktop), native Windows 11, driver 610.88, CUDA 12.9, MSVC 14.44, Qwen3.8-27B `groupwise-int` (`qwen3_8_27b.ninfer`, 18.2 GB), INT8 KV, CUDA Graph decode, `ninfer_bench` on the repository token corpus (`bench/fixtures/bench_corpus.ids`, random token ids). Each command takes `--weights M`.

| Run | Options | Prefill (tok/s) | Decode (tok/s) |
|---|---|---|---|
| bench-short | `-p 512 -n 256 -r 3 --warmup 1 --kv-dtype int8 --max-ctx 16384` | pp512 615.99 +- 0.70 | tg256 27.03 +- 0.11 (MTP off) |
| bench-mtp | bench-short plus `--spec mtp --draft-tokens 3 --lm-head-draft` | pp512 594.56 +- 4.31 | tg256 29.58 +- 0.05, acceptance 0.377 |
| bench-long | `-p 8192,65536 -n 32 -r 2 --warmup 2 --kv-dtype int8 --max-ctx 70000` | pp8192 568.63 +- 7.59, pp65536 457.51 +- 7.26 | tg32 25.91 +- 0.01 (MTP off, `--max-ctx 70000`) |

The corpus is random token ids, so MTP acceptance and the MTP decode figure are far below real text. On real prompts (`ninfer`, `examples/cli/messages`, `--greedy --max-new 256 --no-thinking`, default flags against `--spec none`), decode was 47.5 against 26.3 tok/s for `scenario_code_python` and 28.8 against 26.0 tok/s for `scenario_story_en_mystery`. Through `ninfer-serve` (one request, 174-token prompt, thinking on, MTP) the first token arrived in 0.71 s and decode ran at 40.0 tok/s with 62% of drafted tokens accepted.

Memory at the default configuration (64k-token context, MTP): 15.4 GiB of weights on the device (14.7 GiB without MTP), a 2.60 GiB runtime (64k INT8 KV, workspace and graphs), 1.26 GiB of embedding table and 0.8 to 3.2 GiB of host context pinned in RAM (the server halves the default host context when free RAM is short). The 22 GiB card had 1.97 GiB left with the desktop running.

Session-to-session variation is several percent (8k prefill: 612 tok/s in an earlier session, 568.6 here; a same-session comparison gave 566 and 568), so compare only runs taken in one session. Perplexity (`ninfer-perplexity`, protocol B: `--corpus eval/corpora/perplexity-1m/manifest.json --quick --kv-dtype int8`, 261,223 scored tokens): overall 4.796799 on the release and the dev build.

Derived, not measured separately: decode without MTP reads the 14.66 GiB of device weights once per token, so 27.0 tok/s is about 425 GB/s, 69% of the card's 616 GB/s peak (584.2 GB/s sustained read, measured with `tools/hbm_bandwidth_probe.cu`). Prefill at 616 and 569 tok/s is about 33 and 31 TFLOPS dense-equivalent at two FLOPs per parameter per token.

Inkling-2-Mini figures are in the [roadmap](../port/roadmap.md) and its [model card](../model-cards/Inkling-2-Mini-NInfer/README.md).

## Standard measurements and acceptance rules

Use these commands unless a change calls for something else. `M` is the artifact path.

| Name | Command | Reports |
|---|---|---|
| bench-short | `ninfer_bench --weights M -p 512 -n 256 -r 3 --warmup 1 --kv-dtype int8 --max-ctx 16384` | pp512, tg256 with MTP off |
| bench-long | `ninfer_bench --weights M -p 8192,65536 -n 32 -r 2 --warmup 2 --kv-dtype int8 --max-ctx 70000` | long prefill with MTP off (two warmups: one warmup once gave a 26 tok/s outlier at 8k) |
| bench-mtp | bench-short plus `--spec mtp --draft-tokens 3 --lm-head-draft` | decode with MTP (random-token corpus, so acceptance is low) |
| ppl-quick | `ninfer-perplexity M --corpus eval/corpora/perplexity-1m/manifest.json --quick --kv-dtype int8` | protocol B perplexity, overall and per domain ([perplexity.md](perplexity.md#reference-values)) |
| logit-compare | `ninfer M --messages examples/cli/messages/<file> --greedy --max-new 256 --spec none --kv-dtype bf16 --print-token-ids` on the baseline build, then score those ids with `ninfer-logit-compare` on both builds ([perplexity.md](perplexity.md#compare-two-builds-token-by-token)) | first-token candidate gap and per-token absolute log-probability differences |

Rules that have held up:

- Compare before and after in one session, interleaved, on an idle card. A gain smaller than the run-to-run spread counts as no change; the pair-to-pair spread of one build is about 0.2% and session-to-session drift is several percent.
- Use a tolerance gate only where the arithmetic is allowed to change. Set the limits before measuring: median absolute log-probability difference <= 0.02, maximum <= 0.2, and no top-2 logit gap moving by more than 3 BF16 output steps (0.375 at magnitude 16 to 32; the final logits are BF16, so a gap moves in whole steps). A change that must not alter the arithmetic (removing code, moving files) is gated on exact equality instead: `ninfer-logit-compare` bit-identical, protocol B perplexity unchanged, full CTest.
- Perplexity and the op oracle suites, not greedy text, decide whether a port is numerically right: a wrong port once produced plausible text with perplexity 6.66 against 5.17. Greedy text legitimately diverges after a change of accumulation order (five of eight prompts did after the port onto upstream; pooled median log-probability difference 0.0000, maximum 0.1931).
- Perplexity protocols are not comparable with each other; quote the protocol with the number.

## Route sweep tool

`ninfer_turing_route_sweep` (`bench/ops/turing_route_sweep.cu`, sm_75 with `NINFER_BUILD_BENCHMARKS=ON`) forces every Q4/Q5/Q6/Q8 launcher of one shape, drops the ones that throw or whose output differs from the production route's by more than 5% of the output RMS, times the rest with cold-cache CUDA Graph replay, and prints the ranking per token count plus a `TokenRoute` table for the shape selector. It includes private `ops/linear` headers, so it is a developer tool, not a product or CI target.

```bash
./build/windows-dev/bench/ninfer_turing_route_sweep --qtype q5 --n 5120 --k 17408 --t 1,2,3,4,1024 --top 8
```

## Test status

`ctest --test-dir build\windows-dev` (`PYTHONUTF8=1`): 141 tests at the latest full run, 0 failed. Skipped: FP8 cases (their routes are throwing stubs on Turing) and the real-model tests, which need `NINFER_TEST_ARTIFACT`. The Python-driven tests need Python 3.10 or newer with `jinja2` and `jsonschema`; on Windows set `PYTHONUTF8=1` because they pipe UTF-8 text to child processes. `ninfer_device_sync_empty_test` is registered only outside Windows (CTest on Windows drops an environment entry with an empty value). See [Tests](../tests/README.md).

## Open items

- Small inefficiencies left alone (re-verify before acting): the BF16-KV attention kernel (`src/ops/softmax_attention/kernels/causal/bf16/grouped_mma.cuh`) converts the query fragment on every key tile; Turing's `cp_async` ignores `Cache::cg`, so streamed weights could use `ld.global.cg` to avoid filling L1; the SIMT TF32 emulation in `src/ops/common/cuda/mma.cuh` costs 32 shuffles per call in the GDN chunk recurrence but is under 5% of prefill.
- Pipeline parallelism across two cards for Qwen stays a design note ([multi-gpu.md](multi-gpu.md)).
