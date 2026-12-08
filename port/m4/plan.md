# M4 — Gating and Serving

The goal and current results are in [the roadmap](../roadmap.md) (beat the donor on speed, size and quality). This file keeps the M4 baselines, the memory policy and the speed diagnosis that led to the bridge ([backend-port.md](backend-port.md)).

## Baselines (from M1, same card, same prompt style)
| System | Decode t/s | VRAM |
|---|---|---|
| llama.cpp IQ4_NL | 38.7 | ~22 GB |
| Strata (fp16 KV) | — | quality gates 92.35/96.68/100% same-word; KL 0.072/0.011/0.000 |
| Lean floor (M4) | ≥ ~39 | passed 11-28 at 42.4 |
| Donor (ninfer-all) | 69.6 raw / 85.0 DSpark (owner, 12-03) | the target to beat |

The donor server (ninfer-all) was the correctness reference and, for M5, the speed and quality baseline.

## Sequence (M4 original; superseded by the gates recorded in the roadmap and `m6/engine-seam.md`)
1. **Token parity**: reported against `port/m0/parity/reference_baseline.json` on the 20-prompt set, not used alone as a gate (greedy prefixes are chaos-dominated beyond short lengths). The M3 closure it carried was void until the 11-29 fixes; corpus perplexity is the correctness gate.
2. **Serve integration**: engine-level loader, registry entry, Startup memory plan, Program and graph path.
3. **int8-KV decision**: deferred then; landed as the opt-in `--kv-dtype int8` ([speed review](../m6/speed-review.md#int8-kv)).

## Memory policy (revised 2026-11-28 — supersedes the "≤ 14.4 GB" gate)

The 14.4 GB absolute was arbitrary and is RETIRED (violated the quantitative-gate rule: no basis,
invented into the plan). The actual criterion: each component's quantization (per-tile expert
tiers, attention q8-class, embeddings/head, conv/norm fp32 keeps, KV dtype) is chosen by known
rules of thumb plus first-principles reasoning — smallest size with minimal behavior
degradation/divergence for that component's sensitivity class — and each choice must be
individually considered and justifiable, with the overall table coherent. Total footprint may land
±1 GB around ~15 GB; that variance is uninteresting. No overly-fine-tuned benchmark sweeps to
justify components; the PPL/behavior gates already in this plan are the qualification.

### Artifact pass (after the engine line is clean/integrated) — two options

The port took option 2 (the official pack); option 1 (bf16 Unbound, uncensored lineage) was not built, since the product is the official base and the refusal edit is a runtime companion file.

Soft size basis: the Q4_K_M GGUF (16.56 GiB) and our requantized v3 artifact (15.74 GB); the donor's ninfer artifact (18.55 GB) includes vision and DSpark objects and is not a basis for ours.
~15 GB with no extra degradation is a commendable outcome. No vendor supplies NVFP4/MXFP8 for the
Unbound lineage (it is community-abliterated) and sm_75 has no FP4/FP8 tensor cores — the earlier
"vendor NVFP4" suggestion was wrong and is withdrawn.

1. **Training-free mixed quant ladder**: source = the FULL bf16 Unbound checkpoint (not the GGUF),
   so the Q4_K_M ceiling does not apply — training-free calibrated methods (GPTQ/AWQ/imatrix-style:
   calibration corpus only, no post-training) are on the table and can in principle BEAT the
   community Q4_K_M at equal size. Best-known methods for the best
   quality ladder; formats with direct sm_75 hardware support first (int8/int4 weight-only, fp16;
   W8A16/W4A16 dequant-then-fp16-GEMM styles where sensible — Turing INT8 tensor cores). Reserved
   knob from the GGUF path (down-proj → gate_up tier, ≈ −2.5 GiB) is subsumed by this: from bf16 we
   choose every component's tier fresh under the Memory policy.
2. **Strata-style runtime uncensor** — mechanism ESTABLISHED 2026-11-28 (`strata-lut-research.md`,
   primary sources read): not a weight-delta LUT. The uncensor edit is rank-1 along one refusal
   direction — for Flash-Next, Strata applies `h = h − (h·r)r` at runtime from a 480 KB control
   vector (weights byte-unchanged); for Inkling-2-Mini, SC117 bakes the same class of edit
   (`late_24_47_orth, k=1`, s_nonloop 4.0 / s_loop 2.5) into only 20/1,244 tensors
   (`layers.4..23.attn.wo_ud`) on TOP of the official Strata packs (NVFP4/MXFP8 experts preserved;
   ΔPPL +0.70 %, refusal 98→9/100, SQ-15 = 13.36 GiB). Reframes the vendor point: no vendor ships
   Unbound in native formats (still true), but official-quantized + rank-1 uncensor = uncensored
   from best-quantized weights. Build-time (our ladder from official bf16 + direction applied
   pre-quant) or runtime (port implements the projection; loop-aware per-visit semantics are the
   porting risk). Discriminator before choosing: diff Unbound v2 vs official bf16 — if Unbound is
   itself rank-1-on-wo_ud, the two routes share one uncensor direction — but they remain DIFFERENT
   artifact pipelines: (1) downloads bf16 and requantizes; (2) consumes an already-quantized
   checkpoint + applies the rank-1 edit (no requantization of experts).
   Lineage caveat: SC117 direction derived from
   the official base, not Unbound; equivalence UNMEASURED.

## Eager decode (2026-11-27)

The first direct-launch decode ran 22.3 to 23.3 tok/s (64 tokens, warm) against a gate of about 39. A node census showed about 1,550 launches per step (about 32 per visit) and about 21 ms of host launch time per step under WDDM against about 9 ms of GPU kernel time: launch-submission bound. CUDA graphs removed the host cost; the 9 ms estimate was an eager-trace artifact, and post-graph GPU busy time is 23.5 ms per token.

## 2026-11-30 speed diagnosis — CLOSED (kernel census, nsys node-traced graphs)
Method: `nsys profile --cuda-graph-trace=node` over full decode on both sides, same card,
`--spec none`: ours over 256 steps through the probe app, the donor over 768 tokens (66.6 tok/s
under the tracer).
- Ours: GPU busy **23.49 ms/token** vs wall 23.6 → duty cycle ~99%. Host idle is NOT a
  factor post-graphs (the "47% idle" read earlier was a census artifact: default graph
  tracing hid replayed kernels). The pre-graphs ceiling estimate above (busy ~9 ms) was
  likewise an eager-sample artifact.
- Donor: GPU busy **14.16 ms/token** (matches raw ledger 14.4), 1,332 launches/token vs
  our ~4,900.
- **Root cause = linear-op kernel choice, not plumbing.** Donor decode runs
  `ops::gguf::detail::vec::kernel`/`moe_kernel` (ggml-vec family on GGUF types) + the
  fused `models::inkling2::kernels` family (mix_split_rows 6.1 us, residual_split 7.5 us,
  gemv_batch/gemv_short, attention 17.6 us/visit, kv_post, route_sorted). Our decode runs
  the generic vendored SIMT path (`q4_a16_gemv` 5.5 ms/tok, `q5_a16_direct_simt` 4.1,
  `q8_a16_simt` 4.6, `bf16_rows_f32` 1,465 launches/tok, attention 36.2 us/visit).
- Gap decomposition (per token): GEMV/MoE −8.3 ms, elementwise fusion −1.8, attention −0.9.
- Fix = wire the donor's ggml-vec + fused inkling2 kernel backends into our executor's
  linear dispatch (source pattern already lives in `execution/vendor/models/inkling2/`).
  Not a tensor-core research problem — a backend port.
