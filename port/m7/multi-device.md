# M7 — second-GPU sidecars and 256k context for Inkling-2-Mini (design record, 2026-12-06)

Scope: (A) optional placement of the vision tower and of the DSpark drafter (weights and its KV) on a second GPU behind a device link with a host-staged and a peer backend; (B) 256k context on one card without new KV formats. Defaults without new flags must stay bit-identical (decode fingerprint `dd7a5c9cd3b6b55b`, byte-identical corpus perplexity JSON, speculative output equal to plain, identical startup plan, identical SASS of existing kernels). No product code changed in this record.

Evidence labels: **[M]** measured on this machine (raw logs in `.agent-tmp/multidev/out*`), **[C]** read from code, **[D]** derived from [M]/[C] by the stated arithmetic, **[R]** recalled, unverified, **[A]** assumption.

Machine: two RTX 2080 Ti 22 GB, GPU0 (PCIe 3.0 x4), GPU1 (PCIe 3.0 x8) [M, `nvidia-smi`, link gen 3/3 and width 4 and 8 before and after load; maximum width 16 on both, so both slots are lane-limited]. `nvidia-smi topo -m`: PHB, no NVLink; `nvidia-smi nvlink -s`: all links inactive [M]. Windows 11, WDDM (`tccDriver` 0), CUDA 12.9, sync mode `spin`.

## 0. Findings that contradict the brief

1. `CUDA_VISIBLE_DEVICES=<compute bus id>` is set in the user environment [M]. Every CUDA process started from a normal shell sees one device, so `--dspark-device 1` cannot work until the variable is unset or lists both cards (my first link benchmark saw one device because of it; a list of two PCI ids also failed with "invalid device ordinal", so unset it). Device indices in the flags are indices of the visible set; the startup plan must print name and PCI bus id of every device used, and the error for an index beyond the visible count must name this variable. `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the order stable for identical cards; the engine does not set it.
2. The vision tower needs no device link. The encoder takes patches from host memory and returns the prompt rows into host memory (`Executor::encode_image`; `ImageRows` are host spans) [C]. Placing it on GPU1 is a placement and accounting change only.
3. The drafter is not self-contained. `spark_pass` embeds the anchor with the target's `embed_table` and multiplies the drafter's hidden rows by the target's LM head (`head_mat`), and `fold_head_into_table` folds the head into `table_m` (BF16 [200,058][256], 102.4 MB) and `table_c` at construction [C]. A drafter on GPU1 needs its own residency of the embedding table and the head in addition to the `dspark/*` objects (about 0.3 GiB [M: weights 14.5 against 14.2 GiB printed, 0.1 GiB resolution]; embedding and head are 260.5 MB and 379.9 MB in the Q4_K GGUF ledger, `port/m0/memory_ledger.md`; the artifact's formats may differ [A]).
4. The NVLink bridge cannot change decode speed materially: the whole host-staged link cost of a default round is 0.11 to 0.18 ms of a 21.7 ms round (section 3). Build the peer backend because it was asked for and the probe is cheap, but expect no speed result from it for this workload. Peer access over NVLink on GeForce Turing under WDDM is [R] only; today `cudaDeviceCanAccessPeer` is 0 in both directions and every P2P attribute is 0 [M].
5. Round time: with the default 2 drafts a round is verify(3 rows) 19.31 ms + draft(2) 2.36 ms = 21.7 ms [M, `ninfer-inkling2-dspark --verify-bench` and `--bench`, 512 tokens of context]. The "about 28 ms" corresponds to 4 drafts (verify 5 rows 24.73 + draft 3.25 = 28.0 ms).
6. A tensor-core far-field attention kernel already exists for full-attention visits (`far_attention_kernel`, F16 `mma.m16n8k8` with FP32 accumulate, engaged for chunks starting beyond 1,024 positions) [C]. The 2.1 to 2.3 TFLOP/s "scalar" rate in `m6/speed-review.md` was measured from position 0, where the far field is off. Prefill at depth is therefore not scalar-bound (section 9).
7. `--spec none` does not merely skip drafting: the drafter is never bound, so its weights, its KV and the injection workspace are absent (section 4) [C and M].

## 1. Ownership: a Program with components on a second device

Present structure [C]: the Engine worker owns one `DeviceContext` (stream, transfer stream, properties), binds the thread to it once, and lends it to `create_program`. `Program` owns `Executor`, `Session` (all mutable device state), the sampler operands and the vision `ComponentWeights`. Ops assume the calling thread is bound to the execution view's device and do not query it per launch. `StartupMemoryBudget` covers one device.

Rules kept (AGENTS.md, engine-architecture 2.6): every device allocation is a `DeviceBuffer` owned by the Program component that uses it; allocations happen at startup or at the existing on-demand vision acquisition; binding and execution stay explicit; no runtime repacking.

Design:

- **Placement is data in `EngineOptions`**: `std::optional<int> vision_device`, `std::optional<int> dspark_device`, `DeviceLinkMode device_link` (`auto`, `host`, `peer`). Unset selects exactly today's code path; the default path reads the new fields only to branch on `has_value()`.
- **`SidecarDevice`**: a `DeviceContext` for device N plus a `ScopedDevice` RAII helper (cudaSetDevice and restore). The Engine worker owns the `SidecarDevice` objects beside the primary `DeviceContext` and lends them to `create_program` keyed by ordinal. One worker thread drives both devices; no extra threads. Every call into a sidecar component (`Drafter::inject/draft`, `VisionTower::encode`, their allocations and destruction) is wrapped in a `ScopedDevice` at the Program boundary, and Ops get the sidecar's `CudaExecutionView`, so the operand-device checks keep their meaning.
- **Split the drafter out of `Executor`.** `Spark` and about 400 lines (`plan_spark`, `fold_head_into_table`, `spark_mix_taps`, `spark_store_context`, `spark_inject`, `spark_pass`) live inside `Executor::Impl` and use its stream, its workspace arena `chunk_ws`, its `embed_table` and `head_mat`, and the Session's `spark_kv` and `spark_contexts`. They become `execution::Drafter` with its own device, stream, arena, weights and a `DraftSession` (drafter KV and context ring, moved out of `Session::Storage`). Local placement constructs the Drafter on the primary device and lends it the Executor's stream and arena, so the memory plan and launch order do not change. Host interface:
  - `inject(DraftSession&, TapsView /*device pointers on the drafter's device*/, rows, first_position)`;
  - `draft(DraftSession&, anchor, first_position, k, drafts_out, confidence_out)`;
  - `workspace_bytes(max_rows)`, `weight_bytes()`, `session_bytes(max_context)`.
- **Weights**: the Model stays immutable. The load plan already carries a Device per bound weight (`ResolvedLoadPlan::devices_`) and materialization plans per (object, device) request, with shared objects resident once per Device [C, engine-architecture 2.4]. The sidecar adds requests for the drafter objects plus the embedding and head on the drafter's device. The vision tower already loads through `ComponentWeights::load(DeviceContext&)`; it needs the vision device's context and its cuBLAS handle created under `ScopedDevice`.
- **State**: a request's mutable state is the primary `Session`, a `DraftSession` and the vision scratch, each owned by the Program and allocated on its own device (drafter at startup, vision scratch per request, as today). Destruction: drain every stream of every device, free sidecar buffers, then primary.

## 2. Streams, graphs, events

Today [C]: one stream. Decode and verify are CUDA graphs (`Executor::Graph`, one per row count, captured on the second call of each kind); `run_call` ends with `spark_inject`, so the drafter's context injection is inside the captured graph. `draft()` is not graphed: it stages 3 x block int32, runs `spark_pass`, copies drafts and confidences to host and calls `cudaStreamSynchronize`. Prefill chunks are not graphed and also call `spark_inject` per chunk.

Remote drafter:

| device | stream | work |
|---|---|---|
| primary | compute stream (graph) | verify graph: visits, head, argmax, plus tap export: the three stored taps and the final hidden of every row copied into a link-owned export buffer `[rows][4][2304] f32` (36,864 B per row), then the link's send nodes |
| primary | transfer stream | prefill: send of a chunk's export slot overlapping the next chunk's compute |
| drafter device | drafter stream | wait for the slot's event; receive; `inject`; after the host decision: stage anchor and positions; `draft`; copy drafts and confidences to pinned host; one `cudaStreamSynchronize` |

- The primary graph stays a single-device graph. The export copy and the D2H into the staging slot are ordinary memcpy nodes (pinned host memory is legal in graph memcpy nodes), followed by an event record on the primary stream. Whether an event record captured in a graph is observed by a stream on another device without a host round trip is untested here; step 3 settles it with a small CUDA program. If it fails, the export is issued right after the graph launch on the same stream (extra launch overhead of order 10 us [A]); nothing else changes.
- Cross-device ordering uses `cudaStreamWaitEvent(drafter_stream, event recorded on the primary stream)`, which CUDA allows across devices [R]; the loopback and two-device tests check it. Events are created at startup per slot and owned by the link; none on the hot path.
- No graph spans two devices. The drafter side is launched eagerly as today (2.1 to 3.96 ms for widths 1 to 7 [M]); capturing it as a drafter-device graph per width is an optional later optimization.
- Round order with a remote drafter:
  1. the host launches the verify graph on the primary stream (it ends with export, D2H into the staging slot, event E);
  2. the host enqueues on the drafter stream: wait E, H2D of the slot, `inject` of the verified rows (position-indexed writes; rejected rows are overwritten later, as now). This overlaps the primary's sampling and the host reading the decision;
  3. after the decision the host stages anchor and positions (tiny H2D on the drafter stream), launches `draft`, synchronizes the drafter stream, and has the drafts for the next `verify` (the host already round-trips every round).
  The dependency drafts(r+1) <- decision(r) <- verify(r) is unchanged, so a remote drafter does not shorten a round. It adds the link cost minus the inject work that left the primary graph; the second term is not measured here (the `--no-dspark` timing of `--verify-bench` gives it).
- `DeviceContext::synchronize()` waits for the owned compute stream only; the Program's end-of-round wait becomes primary stream then drafter stream, each under its device scope.

## 3. Device link

```
class DeviceLink {           // owned by the Program, created at startup
    enum class Backend { HostStaged, Peer };
    Backend backend() const;
    // export side, in the primary graph or after a prefill chunk
    void send(cudaStream_t src_stream, const void* src_device, size_t bytes, Slot&);
    // import side, enqueued on the drafter stream once the slot's event is recorded
    void receive(cudaStream_t dst_stream, void* dst_device, Slot&);
};
```

- **HostStaged**: a ring of `PinnedHostBuffer` slots (portable pinned allocation, accounted in `host_capacity_bytes`, allocated at startup), each with an event. `send` = D2H on the source stream + event record; `receive` = `cudaStreamWaitEvent` + H2D on the destination stream. Slot reuse waits on the drafter's completion event for that slot (backpressure).
- **Peer**: `cudaMemcpyPeerAsync` into a drafter-device import buffer on the source stream + event; `receive` is the event wait. Needs `cudaDeviceEnablePeerAccess` in both directions at startup.
- **Probe and selection** (`--device-link auto`, default): (1) `cudaDeviceCanAccessPeer` both ways; if false, host-staged. (2) If true: enable peer access, copy a 4 KiB pattern both ways and compare, then time 100 round trips of a 110,592 B export (the default 3-row round). Use peer only if the pattern is exact and its median is below the host-staged median measured the same way at startup (about 10 ms of startup); otherwise host-staged, with the reason printed. `--device-link host` and `--device-link peer` force a backend; `peer` fails startup when the probe fails. The startup plan prints backend, measured median round trip and bytes per round.
- **Failure behaviour**: a device index outside the visible set, compute capability other than 7.5 (the build is `sm_75` only), insufficient free memory for the sidecar plan (checked with the planning arithmetic against that device's snapshot before any upload), or pinned allocation failure abort startup with `std::invalid_argument` or `DeviceMemoryError` naming the device, its bus id and the numbers. No fallback to the primary device: a user who asked for placement gets an error, not different memory use.

### Measured host-staged link [M]

`.agent-tmp/multidev/linkbench.cu`; pinned portable buffer, host clock, medians; 200 iterations up to 1 MiB, 40 up to 16 MiB, 20 above. Per-leg throughput at 64 MiB: GPU0 device-to-host 3.27 GB/s, host-to-device 2.83 GB/s (x4); GPU1 6.58 and 6.66 GB/s (x8).

GPU0 to GPU1, microseconds:

| bytes | D2H leg | H2D leg | staged, host-sequenced | staged, event-chained | `cudaMemcpyPeerAsync` (no P2P, driver-staged) |
|---|---|---|---|---|---|
| 4 KiB | 12.9 | 11.4 | 24.2 | 23.8 | 25.6 |
| 16 KiB | 16.1 | 12.8 | 29.6 | 27.6 | 29.1 |
| 64 KiB | 31.2 | 21.6 | 53.0 | 55.0 | 51.7 |
| 256 KiB | 93.1 | 51.2 | 144.3 | 143.0 | 146.9 |
| 1 MiB | 336.6 | 173.7 | 527.0 | 503.0 | 507.2 |
| 4 MiB | 1,295 | 642.5 | 1,938 | 1,932 | 1,491 |
| 16 MiB | 5,143 | 2,532 | 7,682 | 7,665 | 5,448 |
| 64 MiB | 20,519 | 10,083 | 30,604 | 30,590 | 21,253 |

GPU1 to GPU0, microseconds:

| bytes | D2H leg | H2D leg | staged, host-sequenced | staged, event-chained | `cudaMemcpyPeerAsync` |
|---|---|---|---|---|---|
| 4 KiB | 7.8 | 13.8 | 21.6 | 26.7 | 29.9 |
| 16 KiB | 9.7 | 17.8 | 27.7 | 30.8 | 33.9 |
| 64 KiB | 18.8 | 34.7 | 53.8 | 51.2 | 52.3 |
| 256 KiB | 48.7 | 105.8 | 154.5 | 154.6 | 157.4 |
| 1 MiB | 169.1 | 383.8 | 552.9 | 548.4 | 551.0 |
| 4 MiB | 647.7 | 1,495 | 2,143 | 2,144 | 1,690 |
| 16 MiB | 2,563 | 5,942 | 8,542 | 8,506 | 6,256 |
| 64 MiB | 10,200 | 23,714 | 33,953 | 33,907 | 24,341 |

The sizes 8, 32 and 128 KiB, 512 KiB, 2, 8 and 32 MiB are in the raw log. Naive two-leg staging plateaus at 2.2 GB/s (GPU0 to GPU1) and 2.0 GB/s (GPU1 to GPU0), the legs in series; the driver's own staging in `cudaMemcpyPeerAsync` pipelines the legs and reaches 3.16 and 2.76 GB/s at 64 MiB. For bulk transfers the staged backend should chunk and pipeline its two legs (slots of 4 to 8 MiB). The small-message floor of the staged pair is 22 to 27 us. Event-chained and host-sequenced staging are within noise of each other for single transfers.

One DSpark round, target on GPU0 and drafter on GPU1 [M]. Model: taps D2H, event wait, taps H2D, a `globaltimer` spin kernel as drafter stand-in, 64 B of drafts and confidences back, one host synchronize; added = total minus the same stand-in alone on the drafter device. Taps are 4 x 2304 x 4 = 36,864 B per row plus 12 B per row of token, position and sequence.

| rows verified | bytes | added, event-chained, us (median) | added, host-sequenced, us | share of the 21.7 ms round |
|---|---|---|---|---|
| 1 | 36,876 | 51 to 144 | 98 to 104 | 0.2 to 0.7 % |
| 3 (default) | 110,628 | 154 to 179 | 114 to 126 | 0.5 to 0.8 % |
| 8 | 295,008 | 237 to 261 | 184 to 200 | 0.8 to 1.2 % |
| 64 (prefill-sized probe) | 2,360,064 | 1,192 to 1,202 | 1,136 to 1,140 | |

Ranges are over stand-in compute of 0, 3 and 6 ms; target on GPU1 with the drafter on GPU0 is 10 to 40 us worse. Against the 14 ms decode step the same costs are 0.4 to 1.3 percent. Host-sequenced beats event-chained by 30 to 50 us here, so the first implementation is host-sequenced (the host blocks every round anyway); event chaining is an optional refinement to overlap the export with sampling.

Prefill traffic [D]: 36,864 B x 2,048 rows = 75.5 MB per chunk against a 1.4 s chunk, 54 MB/s, 1.6 percent of the x4 link's D2H rate; the full 262,144-token prompt moves 9.66 GB. Exports overlap the next chunk on the transfer stream. Each slot costs chunk x 36,864 B on GPU0 and the same in pinned host memory (75.5 MB at chunk 2,048, linear in the chunk).

Bytes per round across the link [D]: down, (1 + drafts) x 36,864 B + 12 B per row = 110,628 B at 2 drafts and 295,008 B at 7; up, `k` int32 drafts and `k` float confidences, 16 B at 2 drafts and 56 B at 7. Levers if ever needed: send only accepted rows after the decision (mean 2.15 rows [M, speed-review] against 3), or run the tap mix on the primary and send mixed rows (23 KB instead of 36.9 KB per row); both cost a data-dependent size or a split of the drafter math across devices.

## 4. Memory planning per device and exact 256k numbers

### 4.1 Code facts

- Plan: `SequencePlan::device_reservation_bytes` = `session_device_bytes` + `executor_scratch_estimate(chunk)` + sampler layout (+ vision staging, + pinned tower); scratch estimate `320 MiB + 640 KiB per row` [C `program/internal.h`]. KV capacity is fixed by `max_context` (curve minimum equals maximum; no automatic growth) [C `planning.cpp`].
- Printed "planned device total" = weights capacity + runtime reservation + graph rebuild estimate + measured `startup_retained_bytes`, so one term is measured [C `apps/cli/main.cpp`].
- Admission: `weights + reservation <= free_at_start - headroom` at planning (`Startup::plan` receives `budget.available()`, which subtracts the headroom); the post-construction check `budget.fits` compares total growth with the limit, without the headroom [C `startup_memory.cpp`, `model_startup.h`]. "Planned slack" is limit minus headroom minus planned total [D from the printed values, e.g. 19.6 GiB total and 269.7 MiB slack against the 20.8 GiB budget].
- **KV capacity headroom 1.00 GiB**: the constant `kDefaultKvCapacityHeadroomBytes` in `include/ninfer/types.h`; the effective headroom is `max(constant, kv_capacity.automatic_headroom_bytes)`, so `EngineOptions` can raise it but nothing lowers it, and no CLI flag sets it; `NINFER_VRAM_BUDGET_MIB` lowers the limit instead [C]. Inkling-2's `Startup::plan` zeroes `automatic_headroom_bytes` because its capacity is fixed, so the constant is the only margin. What it protects [C/D]: the executor scratch is an estimate reconciled only by the post-construction check; allocations after the plan (graph instantiation at the second decode call, cuBLAS and ggml state, driver growth); desktop growth on a display card; and the on-demand vision tower, which needs 609.7 MiB of weights plus 631.0 MiB of scratch for the largest image (1.24 GiB, more than the headroom) and is not in the plan. Lowering it moves the limit by at most 1 GiB (about 61k tokens at 16.5 KiB per token) at the cost of those protections; it was not changed.

### 4.2 Measured plans

Release build, `inkling_2_mini_official.ninfer`, GPU0 with 688 MiB of desktop use, device budget 20.8 GiB, `ninfer.exe --device 0 --max-new 1`, plan lines of the CLI report [M]. "sequence" is the Session (KV and rings), "ws" the executor workspace peak, "runtime" the runtime reservation, "free" the free memory after startup, "slack" the planned slack, "total" the planned device total. GiB values are printed to two decimals. A dash is a startup that failed in planning with "Device budget cannot hold model weights and required execution resources".

| context | chunk | spec | weights | sequence | ws | runtime | free | slack | total |
|---|---|---|---|---|---|---|---|---|---|
| 131,072 | 2048 | dspark | 14.5 | 3.05 | 1.65 GiB | 4.62 | 1.58 | 681.5 MiB | 19.2 |
| 131,072 | 1024 | dspark | 14.5 | 2.90 | 942 MiB | 3.83 | 2.46 | 1.45 GiB | 18.4 |
| 131,072 | 512 | dspark | 14.5 | 2.82 | 628 MiB | 3.44 | 2.85 | 1.84 GiB | 18.0 |
| 131,072 | 2048 | none | 14.2 | 2.54 | 1.30 GiB | 4.11 | 2.81 | 1.54 GiB | 18.3 |
| 131,072 | 1024 | none | 14.2 | 2.39 | 751 MiB | 3.33 | 3.53 | 2.33 GiB | 17.5 |
| 131,072 | 512 | none | 14.2 | 2.31 | 461 MiB | 2.94 | 3.89 | 2.72 GiB | 17.1 |
| 196,608 | 2048 | dspark | - | | | | | | |
| 196,608 | 1024 | dspark | 14.5 | 4.18 | 942 MiB | 5.12 | 1.18 | 169.5 MiB | 19.7 |
| 196,608 | 512 | dspark | 14.5 | 4.10 | 628 MiB | 4.73 | 1.57 | 569.5 MiB | 19.3 |
| 196,608 | 2048 | none | 14.2 | 3.58 | 1.30 GiB | 5.14 | 1.78 | 525.7 MiB | 19.3 |
| 196,608 | 1024 | none | 14.2 | 3.42 | 751 MiB | 4.36 | 2.50 | 1.29 GiB | 18.5 |
| 196,608 | 512 | none | 14.2 | 3.34 | 461 MiB | 3.97 | 2.86 | 1.69 GiB | 18.1 |
| 229,376 | 2048, 1024 or 512 | dspark | - | | | | | | |
| 229,376 | 2048 | none | - | | | | | | |
| 229,376 | 1024 | none | 14.2 | 3.93 | 751 MiB | 4.87 | 1.98 | 797.7 MiB | 19.0 |
| 229,376 | 512 | none | 14.2 | 3.86 | 461 MiB | 4.48 | 2.35 | 1.17 GiB | 18.7 |
| 262,144 | 2048, 1024 or 512 | dspark | - | | | | | | |
| 262,144 | 2048 | none | - | | | | | | |
| 262,144 | 1024 | none | 14.2 | 4.45 | 751 MiB | 5.39 | 1.47 | 269.7 MiB | 19.6 |
| 262,144 | 512 | none | 14.2 | 4.37 | 461 MiB | 5.00 | 1.83 | 669.7 MiB | 19.2 |

`--vision` (not pinned, default idle timeout) changes the plan by the image-row staging only: reserved at startup 9.00 MiB at chunk 2048 and 2.25 MiB at chunk 512, slack lower by about that much (131,072/2048/dspark: 672.5 against 681.5 MiB); it does not change which configurations start. The tower itself (609.7 MiB, 631.0 MiB scratch for the largest image) is reported as an on-demand need outside the plan.

### 4.3 KV bytes per token and per row [D]

| component | bytes | basis |
|---|---|---|
| target full-attention KV | 16,896 per token (16.5 KiB) | [C] 8 full visits (layers 5, 11, 17, 23 with the loop passes: 1 + 3 + 3 + 1) x K and V x 8 KV heads x (128 MXFP8 code bytes + 4 scale bytes); [M] none sequence grows 1.04 GiB from 131,072 (2.54 GiB) to 196,608 (3.58 GiB) tokens against 1.031 GiB expected |
| drafter KV | 4,096 per token (4 KiB), plus 8.5 MB fixed | [C] one full-attention layer of three, F16, 2 x 8 x 128 x 2 B; the two sliding layers hold `round_up(1024 + 11, 16)` slots; [M] (dspark - none) sequence 0.51 GiB at 131,072 and 0.76 GiB at 196,608 (0.25 GiB per 65,536 tokens) |
| target sliding rings | 160 KiB per prefill-chunk row | [C] 40 visits x 2 x 8 x (1,024 + rows) x 128 x 2 B; [M] none sequence 2.31 / 2.39 / 2.54 GiB at chunks 512 / 1024 / 2048 |
| executor workspace | about 0.57 MiB per chunk row (none): 461 / 751 / 1,331 MiB at 512 / 1024 / 2048 | [M]; the drafter adds 168 / 192 / 359 MiB at the same chunks (dspark minus none) |
| drafter weights | about 0.3 GiB | [M] 14.5 against 14.2 GiB (0.1 GiB print resolution) |

At 262,144 tokens: target KV 4.125 GiB, drafter KV 1.000 GiB.

### 4.4 Largest context per configuration on the main card [D]

The plan is linear in `max_context`, so the largest context is the measured context plus slack divided by the per-token bytes (16,896 without the drafter, 20,992 with it), rounded down to 128. Every configuration that failed lies beyond its computed maximum (none/2048: computed 229,120, failed at 229,376; dspark/512: computed 225,024, failed at 229,376). Values above 262,144 are extrapolations; the artifact's `max_position_embeddings` was not read.

| spec | chunk | largest context | slack at the measured point |
|---|---|---|---|
| none | 512 | 303,616 (262,144 starts [M]) | 669.7 MiB at 262,144 |
| none | 1024 | 278,784 (262,144 starts [M]) | 269.7 MiB at 262,144 |
| none | 2048 | 229,120 | 525.7 MiB at 196,608 |
| dspark | 512 | 225,024 | 569.5 MiB at 196,608 |
| dspark | 1024 | 205,056 | 169.5 MiB at 196,608 |
| dspark | 2048 | 164,992 | 681.5 MiB at 131,072 |

**262,144 on the main card today needs `--spec none` and `--prefill-chunk 1024` or smaller.** Verified with a 96-token greedy decode in both configurations [M]: chunk 512 planned 19.2 GiB, peak `nvidia-smi` 20,297 MiB (card 22,528 MiB including 688 MiB of desktop), 69.8 tok/s; chunk 1024 planned 19.6 GiB, peak 20,667 MiB, 71.3 tok/s. These runs have an 18-token prompt: they show that the 4.4 GiB of KV allocates, the graph captures and decode runs; they do not time decode at 256k depth. Floor for plain decode at full depth [D]: each step reads the 4.125 GiB of target KV at 582.5 GB/s [M, speed-review], 7.6 ms on top of the 14 ms step, so about 22 ms (45 tok/s) if the attention kernels stream at that rate (unmeasured); each draft block also reads its 1 GiB, and DSpark acceptance at that depth is unmeasured. Chunk 512 costs prefill throughput (speed-review: 1.08k against 1.25k tokens/s at 2,099 tokens, chunk 512 against 2048).

DSpark at 256k on the main card is out of reach without offload: it needs 1.0 GiB of KV, 0.3 GiB of weights and 0.17 GiB of workspace more than the none rows, and the none/512 row has 0.65 GiB of slack.

### 4.5 What the sidecars add [D]

- Drafter on GPU1 frees on GPU0: weights 0.3 GiB (the embedding and head stay, the target uses them), KV 4 KiB x context (0.50 GiB at 131,072, 1.00 GiB at 262,144), and the injection workspace 0.17 / 0.19 / 0.35 GiB at chunks 512 / 1024 / 2048, minus a double-buffered tap export ring on GPU0 (38 / 75 / 151 MB). Net at 262,144 and chunk 512 about 1.4 GiB, which makes the dspark rows equal to the none rows of 4.4 (largest context about 303k at chunk 512, 278k at 1024, about 220k at 2048 after the export ring). Speculative decoding at 256k then fits on GPU0.
- GPU1 holds for it: drafter weights 0.3 GiB + embedding 0.24 GiB + head 0.35 GiB + `table_m`/`table_c` 0.10 GiB + KV 1.0 GiB at 262,144 + workspace 0.17 to 0.35 GiB + CUDA context, about 2.2 to 2.4 GiB at 256k and 1.3 GiB at short contexts (embedding and head sizes from the GGUF ledger [A]). The idle desktop uses 1.8 GiB there [M]; this memory is permanent while the drafter is placed there.
- Vision on GPU1 removes from GPU0 the on-demand 1.24 GiB need; the 9 MiB image-row staging (chunk 2048) stays on GPU0 because it belongs to the text prefill. On GPU1 the tower follows the existing residency (load at the first request with an image, release after the idle timeout), returning the memory to games.

### 4.6 Startup plan and accounting with two devices

- `StartupMemoryBudget` becomes one instance per device in use, each with its own initial snapshot, limit and the same 1 GiB default headroom. `NINFER_VRAM_BUDGET_MIB` keeps meaning the primary; testing a too-small sidecar needs a per-device form (for example `NINFER_VRAM_BUDGET_MIB_1`).
- `SequencePlan` reports `device_reservation_bytes` per device; `Startup::plan` admits a configuration only when each device's weights + reservation fit that device's `available`. The sidecar plan comes from the same formulas (`Drafter::session_bytes`, `workspace_bytes`, weight bytes from the load plan), not from measurement.
- `MemorySummary` gains a vector of per-device blocks (ordinal, name, PCI id, weights, sequence, workspace, vision residency, headroom, slack, planned total). The CLI prints the primary block as today and appends one block per sidecar and a `device link` line; without sidecar flags no line changes, so the default plan stays identical.
- Exactness: sequence, KV and scratch bytes are exact sums as today; the one measured term (startup retained) is taken per device from that device's snapshots.

## 5. CLI and serve options

| option | meaning | validation |
|---|---|---|
| `--vision-device N` | device of the vision tower: weights, scratch, cuBLAS handle | requires `--vision`; Inkling-2 only; N in the visible set; sm_75 |
| `--dspark-device N` | device of the drafter weights, KV, workspace and stream | requires `--spec dspark` (the default when the artifact carries it); Inkling-2 only |
| `--device-link auto\|host\|peer` | link backend of the drafter, default `auto` | requires a `--dspark-device` different from `--device`; `peer` fails startup when the probe fails |

Both device options default to `--device` and then change nothing; a sidecar equal to the primary is accepted and means local placement. `ninfer-serve` takes the same names and `--vision-idle-seconds` keeps its meaning on the sidecar device. Errors name the device, its bus id and the visible device count, and for an invalid index mention `CUDA_VISIBLE_DEVICES`. The plan prints name and PCI bus id of every device. `docs/cli.md` and `docs/serving.md` get each flag in the step that lands it.

## 6. Vision residency with a remote device

The state machine is unchanged: weights load at the first request with an image (on the worker thread), scratch is acquired per request sized by the widest image, `release_vision()` runs after the idle timeout when no image request is queued, running or paused; a zero timeout pins weights and the maximum scratch at startup. With a vision device V:

- the plan reserves on V the pinned tower (zero timeout) and nothing otherwise; the 9 MiB staging stays on the primary;
- `load_vision` runs `ComponentWeights::load` against V's context under `ScopedDevice(V)`; the tower's cuBLAS handle is created and destroyed under the same scope; `encode_image` copies patches host to V, encodes on V's stream, copies rows device to host and synchronizes V's stream; the primary prefill consumes the host rows as now;
- load failures (allocation, host staging, artifact) are `RequestScopedFailure` with the device ordinal in the message, as today; a sticky error on V during `encode_image` is request-scoped when the Program can show the primary context is unaffected (the tower holds no primary state), and an Engine failure otherwise;
- `release_vision()` frees on V, which is the point when V is the game card.

Encoding precedes the first prefill chunk and is serial with it, so a vision device changes latency only through the x8 against x4 link for the patches (about 39 MB for a 4,096-cell image, about 6 ms against 12 ms [D]) and the weight upload. The rows must be bit-equal to those from the primary device (same architecture; cuBLAS choices may depend on the device; tested in step 4).

## 7. Error behaviour and tests

Errors: a sticky CUDA error or lost device on the primary is an Engine failure as now. On the drafter device it is also an Engine failure (fail closed): its KV is no longer a function of the committed prefix, and a silent fallback to plain decoding would change throughput without notice; recovery is a restart without the flag. No partial-degrade path is proposed. An allocation failure at drafter startup fails startup. Vision: section 6.

Tests that run on one GPU:
- option parsing and validation (`test_cli_options`); per-device plan arithmetic (`test_sequence_plan`: the per-token bytes above, the sidecar plan equals the sum of its parts, the default plan unchanged); a device index beyond the visible count gives the named error;
- `DeviceLink` loopback: host-staged backend with source and destination the same device, byte-exact for 4 KiB to 64 MiB, slot-ring backpressure, event ordering with an injected delay kernel on the consumer;
- the extracted Drafter, local: decode fingerprint, `--verify-check`, ppl JSON, speculative equals plain;
- remote path on one GPU: the drafter on a second `DeviceContext` of the same device (own stream and arena, loopback link) must give draft ids and confidences bit-equal to local placement over a full `--verify-check` run; this exercises everything except cross-device events and contexts;
- a sidecar budget smaller than its plan fails startup with the named message;
- a CUDA graph with an event-record node waited on by another stream (the step 3 question), on one device.

Tests that need two visible GPUs (skipped otherwise; `CUDA_VISIBLE_DEVICES` unset or listing both): cross-device event ordering; the link round benchmark against the table in section 3; peer probe and enable, and the NVLink self-test when the bridge is present; vision load, release and rows on device 1 compared bit for bit with device 0 (`ninfer-inkling2-vision-residency` with a device argument); full remote-drafter `--verify-check` and speculative equals plain; a second-device out-of-memory request (ballast allocation on the sidecar, expect `RequestScopedFailure` for vision).

## 8. Implementation order, gates, effort

Every step that touches default behaviour is held to the AGENTS.md exact gates (build, CTest, decode fingerprint `dd7a5c9cd3b6b55b`, byte-identical ppl JSON, `ninfer-logit-compare` bit-identical, greedy CLI output and startup plan identical, per-object SASS of existing kernels identical; the `q5_a16_sliced_k_mma` recompile rule applies). Effort in focused engineering days [A].

| # | step | gate beyond the exact gates | days |
|---|---|---|---|
| 1 | Extract `Drafter` and `DraftSession` from `Executor::Impl`, local placement sharing stream and arena | `--verify-check` 0 mismatches; workspace plan unchanged (same `plan_chunk_space` sum) | 3 |
| 2 | Device plumbing: `EngineOptions` fields, flags, per-device budgets and plan, `SidecarDevice`, `ScopedDevice`, summary blocks; a sidecar equal to the primary is a no-op | option and plan tests; plan text identical without flags | 2 |
| 3 | `DeviceLink` host-staged backend, pinned slot ring, probe skeleton, loopback test, graph event-record test | loopback byte-exact; two-GPU round table reproduces section 3 within noise | 2 |
| 4 | Vision on device V | rows bit-equal across devices; residency tool passes on device 1; failure injection gives `RequestScopedFailure` | 2 |
| 5 | Remote drafter: tap export in the verify graph and the prefill ring, drafter stream, per-device plan | remote `--verify-check` bit-equal drafts; speculative equals plain; round time within the link cost of section 3; GPU0 plan equals the none rows plus the export ring | 5 |
| 6 | Peer backend, `auto` selection with self-test and timing, `--device-link` | exact peer copy test; probe decision logged; measured peer table added here | 1 to 2 (bridge required) |
| B1 | 256k without code: document `--spec none --prefill-chunk 512` or `1024` (4.4) in `docs/cli.md` | docs only | 0.5 |
| B2 | DSpark at 256k follows from step 5 (GPU0 plan equals the none rows) | planned totals at 262,144 on both cards | included |
| B3 | Prefill speed at depth: far-kernel tuning, optional tensor-core near field (section 9) | section 9.3 | 4 to 8 |

Order: 1, 2, 3, 4 (vision ships alone, no link needed), 5, 6 when the bridge is installed; B1 immediately; B3 is independent of A.

## 9. Prefill at 256k

### 9.1 Measured scaling [M]

`ninfer.exe --messages FILE --max-new 1 --greedy --max-context 131072 --prefill-chunk 2048 --spec none --reasoning-effort 0`, fresh process, first request, wikitext corpus (the 120k prompt is the 60k text twice), prefill seconds from the CLI report:

| prompt tokens | prefill s | tokens/s |
|---|---|---|
| 7,788 | 6.1 | 1,270 |
| 33,181 | 28.5 | 1,170 |
| 60,009 | 55.8 | 1,080 |
| 119,998 | 131.5 | 913 |

Fit T(N) = a N + b N^2 through the 7.8k and 120k points: a = 0.762 ms/token, b = 2.785e-9 s/token^2; it reproduces the 33k and 60k points to 0.1 s (28.4 and 55.7 s) [D]. The quadratic term is the far field of the 8 full-attention visits: 8 visits x 24 heads x 512 FLOP per key x N^2/2 = 49,152 N^2 FLOP, so the existing tensor-core far kernel runs at an effective 17.6 TFLOP/s including MXFP8 decode [D].

### 9.2 Extrapolation to 262,144 [D]

| term | seconds | basis |
|---|---|---|
| linear, non-attention (MoE, dense, mixes) | about 126 | 0.48 ms/token: 1,435 ms per 2,048-row chunk minus 435 ms of attention (speed-review) is 0.49 ms/token |
| linear, scalar attention (40 sliding visits and the last 1,024 keys of the 8 full visits) | about 73 | 0.28 ms/token: 40 x 24 x 1,024 x 512 FLOP per row at 2.2 TFLOP/s, plus a fifth for the full visits' near field |
| quadratic far field (8 full visits) | 191 | b N^2: 3.38 PFLOP at 17.6 TFLOP/s |
| total | 391 (6.5 min) | a N + b N^2 = 200 + 191 s, the reference; the first two rows sum to 199 s. 2.2 times beyond the largest measured point |

The fit gives 62 / 148 / 257 s at 65,536 / 131,072 / 196,608 tokens. If the whole quadratic term ran at the scalar rate (the brief's premise, 2.2 TFLOP/s) it would take 3.38 PFLOP / 2.2 TFLOP/s = 1,535 s and the total would be about 29 min; this is not the current behaviour. The far kernel runs only for chunks that start beyond 1,024; the first chunk and the linear term stay on the scalar kernel.

Scenarios (extrapolations [D]; kernel rates [A]):

| far kernel rate | sliding and near field | prefill at 262,144 |
|---|---|---|
| 17.6 TFLOP/s (today) | scalar (today) | 391 s |
| 35 TFLOP/s | scalar | 296 s |
| 35 TFLOP/s | tensor cores, 8 x faster than scalar (0.28 to 0.035 ms/token) | 232 s |
| unbounded | unbounded | 126 s (floor: MoE and dense) |

Peak for reference [R]: FP16 tensor rate with FP32 accumulate on a 2080 Ti is about 57 TFLOP/s at the 1.55 GHz reference boost and about 65 at the 1.88 GHz this card holds (the speed-review's 261 TOPS INT8 halves twice); today's far kernel is 27 to 31 percent of that. A flash-attention-class kernel at 50 percent (about 30 TFLOP/s) is plausible on Turing [A]. Five minutes needs the far kernel at about 25 TFLOP/s with the scalar parts unchanged; four minutes needs about 35; nothing goes below the 126 s floor. The Inkling-2 Program has no prefix or context cache, so every request pays the prefill again.

DRAM floor of the far kernel [D]: each (32-row group, KV head) block streams all keys at 264 B per key (K and V, MXFP8), independent of the chunk size; at depth 262,144 that is 35.4 GB per visit per 2,048-row chunk and 283 GB for 8 visits, 0.49 s at 582.5 GB/s, against 3.0 s of compute per chunk today (1.5 s at 35 TFLOP/s). L2 reuse across the 64 concurrent groups is not assumed. Bandwidth is a third of the time at 35 TFLOP/s, so 64-row groups (half the traffic) are worth evaluating.

### 9.3 Constraints on a faster attention kernel

1. **Numerics gate.** Prefill already differs from decode in the last bits, and the chunk changes it again (perplexity 6.317240 / 6.318229 / 6.314677 at chunks 512 / 1024 / 2048; paired per-window nll differences within one standard error, `m6/speed-review.md`). A new kernel changes the prefill function and the KV it writes, so it meets the exact-equality gate only if it keeps the accumulation order of the existing kernel: the same 32-key tiles in the same sequence, the same online-softmax update, FP32 accumulation and F16 rounding of probabilities and Q. Order-preserving restructuring (more warps over heads or rows, prefetch, ldmatrix scheduling, 64-row groups) is exact-gated and can be the default. Anything that reorders sums (split-K over keys, another tile, FP16 accumulation) is a numerics change qualified by perplexity (the prefill protocol at 4096/2048 plus windows of 32k and 131k, paired per-window nll against the exact path, `ninfer-logit-compare` at depth) and must be opt-in, because defaults stay bit-identical. Prefill output feeds decode through the KV, so greedy text after a long prompt changes with any such kernel.
2. **Turing instruction set.** `mma.sync.m16n8k8` F16 with FP32 accumulate (the code emulates k16 with two k8, `sm75_mma.cuh`), `m8n8k16` S8, `ldmatrix`; no `m16n8k16`, no BF16 mma (emulated), no `cp.async`. GeForce runs FP32 accumulation at half the FP16-accumulate rate. FP16 accumulation (`mma_f16_f16acc` exists) doubles the tensor rate but rounds partial sums to FP16, unacceptable for PV and row sums over 262k keys.
3. **Window layers.** 40 sliding visits, window 1,024, ring storage with slot = position mod (window + max_rows), a per-element mask (window edge and causal edge) in a 32-row group that sees a union of about 1,055 keys. Inside the window every key carries the relative bias `sum_j r[row,head,j] * table[distance,j]` over 16 features, `distance = position(row) - position(key)`, fp32 table, added to the FP32 score (for full visits only the last 1,024 distances). A tensor-core version computes `B[row][distance]` (a [rows x 16] x [16 x about 1,055] product, 12.5 percent of the QK MACs) and gathers along diagonals into the score fragments; F16 operands change the bias numerics (opt-in tier of constraint 1) unless the bias stays in FP32 outside the mma. The far field excludes the bias by construction (`far_end` keeps keys at least `extent` positions before every row of the group); the near field of full visits has the same masked-bias problem for 1,024 keys.
4. **Sink logit.** A per (row, head) additive key without a value, applied at finalize: `top = max(m, sink)`, `inv = 1 / (l exp(m - top) + exp(sink - top))`. The far kernel returns (acc, m, l) states that the scalar kernel merges before finalize (the `kFar` instantiation); a new kernel keeps that protocol or takes over the whole finalize including the sink, the sigmoid output gate (per head and channel) and the BF16 store; the sink must not be applied at the far/near seam.
5. **Per-visit KV.** Each of the 48 visits has its own planes: 8 full visits with MXFP8 codes and scales (decoded to F16 in registers, amortized over 96 row-heads per key) and 40 sliding visits with F16 rings. The kernel reads both layouts, honors `ring` and the `sequence`/`seq_stride` addressing; each visit is its own launch family (48 launches per chunk, negligible at 2,048 rows).
6. **Grid shape.** Blocks are (32-row group, KV head): 64 x 8 = 512 per visit at chunk 2048, 16 x 8 at chunk 512; the tail chunk and small chunks are latency-limited, and split-K (opt-in, constraint 1) is the usual remedy.
7. **Qualification oracle.** A kernel-level test against a double-precision attention over random q, K and V at positions up to 262,144, tolerances from the error analysis (F16 rounding of probabilities and Q, FP32 accumulation over up to 262k keys), covering window edges, the sink, the gate, MXFP8 decode and ring wrap; then model-level perplexity as above. Kernel parity with the old kernel and plausible text do not establish correctness (AGENTS.md).

## 10. Risks

- Event records in captured graphs observed across devices, and cross-device event waits under WDDM, are untested; step 3 decides between a graph node and a post-launch export.
- The drafter extraction (step 1) moves 400 lines of the hottest host path under exact gates; local placement must reproduce the same workspace sum, launch order and stream usage.
- A sticky error or a WDDM timeout on the second card (a game on it can trigger a driver reset of that GPU) fails the Engine under the fail-closed policy; the second card's use for games makes this practical.
- Memory contention with games: the drafter's 1.3 to 2.4 GiB on GPU1 is permanent while loaded; vision is released after the idle timeout.
- NVLink: peer access under WDDM on GeForce Turing is [R]; measure when the bridge arrives and expect little effect on decode.
- 256k on one card today leaves 0.27 to 0.67 GiB of planned slack and 1.5 to 1.9 GiB free after startup; an on-demand vision load of 1.24 GiB leaves 0.2 to 0.6 GiB at 262,144 (none, chunk 1024 or 512). Not exercised end to end; the vision-enabled startups above were planned only.
- Prefill at 256k is about 6.5 minutes today (extrapolated) and every request pays it; decode at full depth is estimated, not measured.

## 11. Reproduction

Scratch and raw logs: `.agent-tmp/multidev/` (`linkbench.cu`, `out/` plan matrix and `nvidia-smi` captures, `out2/` prefill depth, `out3/` drafter timing, `out4/` 256k decode runs, `out5/` link benchmark with both cards visible; `out4/linkbench.txt` is the failed run with the two-id `CUDA_VISIBLE_DEVICES`). Plans: `ninfer.exe out\inkling2\inkling_2_mini_official.ninfer --device 0 --prompt "Say hi." --max-new 1 --greedy --max-context N --prefill-chunk C --spec dspark|none [--vision]`. Link benchmark: `linkbench.exe` with `CUDA_VISIBLE_DEVICES` unset and `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Drafter timing: `ninfer-inkling2-dspark.exe ARTIFACT --bench IDS --tokens 512` and `--verify-bench`. All GPU runs held `.agent-tmp/gpu.lock`.

## 12. Implementation status (steps 1 and 2, B1; 2026-12-06)

**Step 1 landed.** `execution::Drafter` and `DraftSession` (`src/models/inkling2/execution/drafter.*`, shared helpers in `common.h`) own the DSpark weights, the folded head tables, the draft and injection passes and the drafter's KV and context ring. Local placement lends the Drafter the executor's stream, identity row ids and workspace arena; `Drafter::workspace_bytes` reproduces the per-piece `round_up(bytes, 256) + 256` sum of `plan_chunk_space`. `Session` owns its `DraftSession`, so `Executor::draft`, `draft_width` and `make_session` are unchanged for callers. Gates against the pre-change release build: decode fingerprint `dd7a5c9cd3b6b55b` at 8, 512 and 2048 rows, decode and prefill perplexity JSON byte-identical, `--verify-check` output identical at 8 and 512 rows, speculative ids equal plain on two prompts, startup plan lines identical apart from the measured workspace peak (1.61 to 1.63 GiB between runs of the pre-change binary), 4,193 kernels in 174 objects with identical SASS (no `.cu` recompiled), compile database differing only by `drafter.cpp`.

**Step 2 landed, with vision placement implemented (not only plumbed).** `EngineOptions::vision_device` and `dspark_device`, flags `--vision-device` and `--dspark-device` in the CLI and `ninfer-serve`, validation in `runtime::resolve_component_devices` (architecture, component requirement, existence and `sm_75` through `describe_device`, equal-to-main cleared). The drafter on another device is refused as not implemented until step 5. Deviations from sections 1 and 4.6: the second device's `DeviceContext` is a `SidecarDevice` created by `Startup` before anything else touches the device (`cudaSetDeviceFlags` must precede context creation) and shared with the Program, not owned by the Engine worker; `CudaDeviceScope` is the `ScopedDevice`; the second device's budget is a `StartupMemoryBudget` kept in `Startup` (`NINFER_VRAM_BUDGET_MIB_<N>`) rather than a vector in the generic engine startup, and `MemorySummary` carries `sidecar_devices` plus the main device's name and bus id only when a component is off the main device. The executor's vision section (tower, cuBLAS handle, scratch, encode) runs under a device scope on the sidecar's stream; the staging of image rows stays on the main device. Evidence on two cards (`CUDA_VISIBLE_DEVICES` unset): a greedy image request gives equal token ids with the tower on device 1 and on device 0, and `ninfer-inkling2-vision-residency --vision-device 1` passes all 44 checks (load, reuse, release, race, queue, missing artifact, ballast on device 1 failing the request and recovering). Not done from step 4: bit-comparison of the encoded rows across devices (only the downstream token ids were compared) and a sticky-error policy for the second device. Qwen gates G2 to G5 were rerun because shared files changed and are identical.

**B1 landed** as `docs/cli.md` "256k context". The manual link override `--device-link auto|host|peer` of section 5 stays for step 3.

## 13. Implementation status (steps 3 and 5; 2026-12-07)

**Step 3 landed.** `ninfer::DeviceLink` (`src/core/device_link.*`) with the host-staged and peer backends of section 3, `probe_device_link` (access queries, exact 4 KiB pattern both ways, 100 timed round trips of 110,592 B over each backend, `decide_device_link` as a pure function over the measurements), `--device-link auto|host|peer` in the CLI and `ninfer-serve`, `EngineOptions::device_link`, and the plan line `device link A -> B` (CLI summary, server log, `device_link` in the request log's `memory` object). On this machine `cudaDeviceCanAccessPeer` is 0 both ways, so `auto` selects host staging and `peer` fails startup naming both devices.

Deviations from section 3 and 2:
- Event-chained, not host-sequenced: `send` records an event on the source stream, a link-owned copy stream waits on it, copies into the pinned slot, and the destination stream waits on that copy's event, copies into the destination buffer and records the slot's release event; the host never waits. Slot reuse is stream-ordered (`landed` event for the staging slot, `sent` event through `acquire` for the source buffer).
- The send is enqueued after the verification graph's launch, not captured in it. The graph holds only the copies of the taps into the export slot (slot 0, baked in); the link copy and the drafter's injection are enqueued after the launch. This is the section 2 fallback, chosen because it keeps pinned addresses and events out of the captured graph. The question of event-record nodes observed across devices was therefore not needed and was not tested.
- The draft ids and confidences return to the host straight from the drafter's device (a device-to-host copy and the stream synchronize `draft` already did), not through the link: the host decides on them before the next verification anyway, so a peer return copy would add a hop.
- The positions of a call's rows go to the drafter's device by a tiny host-to-device copy; the link carries only the tap planes (36,864 B per row).

**Step 5 landed.** With `--dspark-device N` other than `--device`, the drafter's weights, the target's embedding table, embedding norm and LM head (second copies), its folded head tables, workspace arena, K/V and head context rows and the landing slots live on device N; they load as a `ComponentWeights` on N's context (`drafter_binder`, with the same GGUF row tails as the main load), so the main device's backing no longer holds the `dspark/*` objects. The main plan loses the drafter's K/V (4 KiB per token) and workspace (`local_drafter_workspace_bytes`, a lower bound) and gains two export slots of `--prefill-chunk` rows; the link's pinned slots are the plan's `host_capacity_bytes`. Device N has its own `StartupMemoryBudget` (`NINFER_VRAM_BUDGET_MIB_<N>`), a startup admission check of the plan's sum (weights, folded head, K/V, a workspace bound, landing slots), and a post-construction check of its real growth against the budget. A failure on N (the drafter's stream reporting an error at its synchronize, a link copy failing) throws with the device named and fails the Engine; there is no fallback.

**Measurements on two devices [M]** (release build, `inkling_2_mini_official.ninfer`, GPU0 and GPU1 with `CUDA_VISIBLE_DEVICES` unset and `CUDA_DEVICE_ORDER=PCI_BUS_ID`; GPU1 carried the desktop's load of 6 to 22 percent utilization and 2.9 to 3.2 GiB while the runs held it, no game; GPU0's utilization before the timed runs read 67 to 98 percent in the second after the previous run of the same sequence and 0 percent before the first). Peak GPU1 memory with the drafter at 262,144 reached 5.4 GiB.
- Equality: `ninfer-inkling2-dspark --verify-check` with `--remote-drafter 1` (host-staged): 0 logits, greedy and draft mismatches at 8 and 512 rows (1,849 rows, 501 draft comparisons); the draft ids and confidence bits written by `--drafts-out` are byte-identical to the local drafter's. `ninfer --spec dspark --dspark-device 1` gives token ids identical to the local drafter and to `--spec none` on both smoke prompts (256 tokens, greedy), and identical to the local drafter on a third prompt.
- Link: `cudaDeviceCanAccessPeer` 0 both ways, `auto` selects host staging, `--device-link peer` fails startup with the message naming both devices. Probe round trip of 110,592 B host-staged 153 to 167 us. One way, host-staged, 0 to 1 (median of 100): 4 KiB 41 us, 64 KiB 59 us, 256 KiB 156 us, 1 MiB 512 us, 4 MiB 1.95 ms, 64 MiB 30.7 ms, against the section 3 table's 24, 53, 144, 503 us, 1.93 and 30.6 ms (the small sizes carry the desktop's load). `ninfer_device_link_test` passes across both devices (exactness 4 KiB to 64 MiB, producer, consumer, backpressure and source-reuse ordering, in both directions).
- Decode, three prompts, 256 tokens (233 on one), width 2, greedy, two runs each, local drafter then remote: 103.4 / 100.5 / 84.0 tokens/s local and 98.1 / 96.3 / 80.5 remote, 4.2 to 5.2 percent lower; same ids and rounds (110, 104, 135). Round time (generated tokens / (decode speed x rounds)) 22.5, 22.3, 22.6 ms local and 23.7, 23.3, 23.6 ms remote: the remote drafter adds 1.0 to 1.2 ms per round, five to ten times the 0.1 to 0.2 ms of section 3. The cause is not isolated. The link's own cost is the 0.15 ms of the probe; what the model of section 3 lacked is the drafter's injection, which is no longer inside the verification graph (its kernels are launched from the host after the graph and run after the transfer, ahead of the next draft), and the host's launch time for them before it launches the sampler.
- 262,144 context, chunk 512 / 1024 / 2048: GPU0 plans 19.2 GiB with 666.5 MiB slack / 19.6 GiB with 254.7 MiB / does not plan, against `none` 669.7 and 269.7 MiB; the workspace peak is 496.6 MiB against 460.6 MiB (the 36 MiB export slots). GPU1 reserved 2.18 and 2.24 GiB, 18.7 and 18.6 GiB free after startup, link slots 36 and 72 MiB on GPU0 and in pinned host memory. The claim of section 4.5 that speculative decoding at 256k fits on GPU0 holds for chunks 512 and 1024 and not for 2048 (largest context about 220k there). Both chunk 512 and 1024 started and generated one token.
- A bug found by this run and fixed: the export slots were zeroed with a raw `cudaMemset` under the drafter's device scope, which fails for another device's memory without peer access (an unconsumed invalid-argument error surfaced at a later launch); the loopback runs on one device could not show it.
