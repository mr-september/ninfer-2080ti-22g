---
library_name: ninfer
pipeline_tag: text-generation
inference: false
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: quantized
tags:
  - ninfer
  - inkling-2
  - moe
  - nvfp4
  - cuda
---

# Inkling-2-Mini-NInfer

NInfer v3 artifact of `thinkingmachines/Inkling-2-Mini` for one Turing GPU (RTX 2080 Ti, 22 GB, `sm_75`). Text weights are 15.25 GB; batch-1 decode is 14.5 ms/token with CUDA graphs; corpus perplexity is within 0.0011 nll of a Q4_K_M GGUF of the same checkpoint that is 3.4 GB larger. The conversion is training-free and starts from the release pack. The native 262,144-token context fits one 22 GB card.

Files: `inkling_2_mini.ninfer` (16.29 GB: text, the DSpark drafter and the vision tower) and the optional `inkling_2_mini_unbound_attn_edit.bin` (see Residual edit). The engine is [ninfer-2080ti-22g](https://github.com/mr-september/ninfer-2080ti-22g); options are in its [CLI guide](https://github.com/mr-september/ninfer-2080ti-22g/blob/master/docs/cli.md#inkling-2-mini).

## Model structure

Looped MoE: 24 stored layers run as 48 visits (prelude 0–5, core 6–17 three times, coda 18–23). Width 2304; 24 query / 8 KV heads of 128; full attention at layers 5/11/17/23, window 1024 elsewhere; sigmoid top-8-of-128 experts of width 1152; vocabulary 200,058. The release pack stores experts of layers 0–19 as NVFP4 (E4M3 scale per 16 values, per-expert global scale `amax/2688`) and layers 20–23 as MXFP8; dense tensors are BF16. Attention, router, controller and head weights are read on every one of the 48 visits.

## Formats

| Component | Format | Notes |
|---|---|---|
| Experts, layers 0–19 | NVFP4, lossless repack | nibble values unchanged; bytes permuted per 16-group into the ggml `block_nvfp4` order; gate/up de-interleaved per expert; per-expert global scale carried as two F32 vectors per layer. Integer decode (byte-permute table + DP4A, IMMA for prefill); no FP4 hardware |
| Experts, layers 20–23 | Q4_K gate/up, Q4_0 down | Down banks have K=1152, not a multiple of 256, so only Q4_0/Q5_0/Q8_0 apply there. The 8-bit alternative (below) costs 2.0 GB for 0.0014 nll |
| Attention, router, controller, dense glue | Q8_0 (FP32 for small tensors) | |
| LM head | Q4_K | |
| Embedding | Q6_G64 (FP16 scales) | |

**Power-of-two int8.** MXFP8 groups of 32 map to Q8_0 blocks whose FP16 scale is the UE8M0 scale itself, with int8 codes obtained by rescaling the E4M3 values: exact for |code| ≥ 32, 0.55% relative error against the E4M3 source (E4M3's own rounding step is 2.7%), 0.72–0.80× the error of an amax/127 Q8_0 scale on the same weights. Activations are quantized to q8_1 per consuming group (W8A8 for int8 experts, W4A8 for NVFP4).

## Quality, size and speed

Corpus: first 60,000 tokens of wikitext-2-raw, context 4096, stride 2048, 29 windows, KV cache in MXFP8. Reference: the Q4_K_M GGUF of the same checkpoint (18.67 GB as a text-only artifact in a ggml-derived engine).

| | Size (GB) | ppl | nll | Decode (ms/token) |
|---|---|---|---|---|
| Q4_K_M GGUF reference | 18.67 | 6.3112 | 1.84232 | 14.3 |
| NInfer, 8-bit coda baseline | 17.65 | 6.2972 | 1.84011 | 15.2 |
| **NInfer, released tier set** | **15.25** | **6.3168** | **1.84321** | **14.5** |
| NInfer, plus Q4_K attention | 14.93 | 6.3566 | 1.84950 | 13.3 |

Decode: 128 steps after 16 warm-up, batch 1, CUDA graph, including a host argmax copy of about 0.5 ms; step standard deviation 0.09 to 0.19 ms. The reference figure is its engine's own benchmark.

## KV cache and long context

`--kv-dtype mxfp8` (default) and `--kv-dtype int8` (symmetric, one scale per 64 values) store 16,896 B per token for the target, 4.1 GiB at 262,144 tokens. INT8 has about 3.5x lower attention-output error than MXFP8 in an emulation on saved K/V (median 0.48 vs 1.7%), the same decode speed, and corpus perplexity 6.3139 (decode) and 6.3125 (prefill, chunk 2048) against 6.3168 and 6.3147; quality beyond 4k context is unmeasured for both.

Plain decode and prefill at depth (needle prompts, `--max-context 262144 --prefill-chunk 1024`, `--spec none`; the two KV formats agree to 0.2 tok/s and 1 s):

| Context | Decode (tok/s) | Prefill (s) |
|---|---|---|
| 35k | 66.0 | – |
| 68k | 61.6 | 62 |
| 138k | 54.3 | 139 |
| 249k | 45.4 | 289 (248k) |

With one 22 GB card (20.8 GiB budget) the 262,144-token configuration plans 19.6 GiB at chunk 1024 without the drafter; chunk 2048, the default, does not plan at this context on either configuration, so pass `--prefill-chunk 1024`. A startup that does not fit names the shortfall and the nearest chunk or context that does.

Prefix reuse is on by default (`--no-prefix-reuse` disables it). The lane keeps the K/V of the last prompt and two 175 MiB checkpoints in pinned host memory (no device memory) of the state that exists only at a position (the sliding windows' last keys, convolution histories, drafter state): one at the end of the prompt and one at the start of its last message, so a retry or an edit of that message also continues. A longer prompt that starts with the same tokens and images restores a checkpoint and prefills only the rest: a 10k-token turn reaches its first token in 0.4 to 1.3 s instead of 9 to 12 s, an image turn in 0.19 s instead of 6.4 s. When another conversation takes the lane its prefix is spilled to pinned host memory (`--host-context-mib`, default 8 GiB reduced to fit the machine, 0 disables; about 21 KB per token) and swapped back when it continues, in about 1 s for a 9.6k-token prefix. Output equals a prefill split at the same position bit for bit, plain and with the drafter on either device.

## Speculative decoding

The release's DSpark drafter (Q8_0 matrices, 0.40 GB) is used by default with 2 drafts per round. Output equals plain decoding token for token for greedy and seeded sampling, including stop tokens, stop strings and the thinking budget; requests with a presence or frequency penalty decode plainly. Context 4096, 256 generated tokens, four prompts (reasoning puzzle, Python function, factual explanation, itinerary): 97.0 tokens/s against 71.7 without the drafter (per prompt 88.5 to 110.0 against 71.5 to 71.9; 1.95 to 2.44 tokens per round). A verified row costs 2.6 to 3.7 ms.

Against the ggml-derived engine ninfer-all (release 2026-11-22.5) on its Q4_K_M conversion of the same base, same card and prompts, greedy, three runs each (tokens/s, mean over the prompts, range over the 12 runs): plain 71.8 (71.6 to 71.9) against 69.5 (69.4 to 69.6); DSpark 97.3 (88.8 to 110.7) with two drafts, against 95.6 (80.2 to 116.3) for its default of three adaptive drafts. That engine is faster on the code and reasoning prompts (116.2 and 104.7 against 110.4 and 99.2), this one on the factual and itinerary prompts. Prefill of a 2,099-token prompt at chunk 2048: 1.25k against 1.28k tokens/s. Peak device memory at context 4096: 15.3 GiB plain and 15.8 GiB with DSpark against 19.5 and 20.1 GiB; files 16.29 GB against 19.42 GB.

## Two GPUs

`--vision-device N` and `--dspark-device N` place the vision tower and the drafter on a second GPU; `--device-link auto|host|peer` selects the transfer between cards (`auto` takes the peer path only when a 4 KiB probe is correct and faster than the host-staged one). The host-staged link is tested on two RTX 2080 Ti; a remote drafter decodes 4–5% slower than a local one (round +1.0 to 1.2 ms on 22.5 ms). The NVLink (peer) path is implemented and not yet validated on hardware. With both sidecars on the second card the 262,144-token context plans on the main card at chunk 1024 and fits with 0.25 GiB to spare.

## Image input

`ninfer --vision` and `ninfer-serve --vision` take images (`--image`, message image parts, OpenAI/Anthropic image blocks): one prompt token per 40 x 40 pixel cell, at most 4096 cells an image (larger images are resized). The tower is the release's, stored exactly (422 objects, BF16 matrices and FP32 vectors, 0.64 GB; every text and drafter object is byte-identical to the artifact without it): 23 blocks, width 1024, 2D-rotary heads, layer scales, 2 x 2 merge, two-matrix projector, FP32 residual and BF16 cuBLAS products.

Against an independent float64 forward over the release's safetensors (semantics are llama.cpp's; the release ships no modeling code), rows of four images differ by 1.02 to 1.48 percent relative RMS, worst row cosine 0.9953 to 0.9990, which is the noise of the BF16 pipeline (a float64 forward rounded to BF16 at the engine's points differs from the unrounded one by 1.0 to 1.4 percent). The reference agrees with llama.cpp's own mmproj at 1.48 percent (the Q8_0 rounding), which fixes the weight mapping. Preprocessing is bit-identical to a PIL/numpy implementation.

Encode time (BF16 products run on the SIMT path; attention is quadratic in patches): 149 ms for 1,200 patches (300 tokens), 1.06 s for 4,800 (1,200 tokens), 16.0 s for the 4,096-token maximum. The weights load from the artifact on the first image request (1.2 s from a SATA-class disk) and leave after an idle timeout (10 minutes; `--vision-idle-seconds`, 0 keeps them); buffers (159 MiB at 256 tokens, 631 MiB at 4,096) are acquired per request, so an idle server holds 1,252 MiB less. Synthetic shapes, bar-chart and gradient images are described correctly through the CLI; against ninfer-all prompt token counts are equal and the first 23 greedy tokens of the shapes image are identical.

## Per-tier ablation

Each row changes one tier of the 17.65 GB baseline. Δnll is the mean over windows of variant minus baseline nll, SE = sd/√29 (windows share 2048 tokens of context, so the SE is optimistic); "worse" counts windows with higher nll than baseline.

| Variant | Size (GB) | ppl | Δnll (SE) | Worse | ms/token |
|---|---|---|---|---|---|
| baseline | 17.645 | 6.2972 | – | – | 15.24 |
| Coda experts Q4_K / Q4_0 | 15.607 | 6.3057 | +0.00138 (0.00023) | 25/29 | 15.05 |
| Embedding Q6_G64 | 17.516 | 6.2966 | −0.00022 (0.00035) | 15/29 | 15.18 |
| Head Q4_K | 17.415 | 6.3099 | +0.00187 (0.00032) | 25/29 | 14.65 |
| Attention Q6_K | 17.489 | 6.3011 | +0.00053 (0.00035) | 18/29 | 15.81 |
| Attention Q4_K | 17.323 | 6.3384 | +0.00644 (0.00082) | 27/29 | 13.96 |
| Coda + head + embedding (released) | 15.247 | 6.3168 | +0.00281 (0.00050) | 25/29 | 14.53 |
| Released + attention Q4_K | 14.925 | 6.3566 | +0.00929 (0.00096) | 27/29 | 13.34 |

Cost per GB saved: coda experts 0.0007 nll/GB, head 0.008, attention Q4_K 0.020; the embedding change is free. Single-tier deltas add. Attention Q6_K is dominated (saves 0.16 GB, 0.6 ms slower than Q8_0). Attention is read on every visit, so Q4_K buys speed (1.3 ms) rather than size, at +0.0064 nll; it is left at Q8_0. Greedy generation on four prompts at 256 tokens for every variant and 1536 for four of them showed no degeneration or runaway thinking.

## Residual edit

The artifact is the unmodified official base. `--residual-edit FILE` applies rank-1 edits at run time, at the residual stream or the attention output projection (a direction per layer visit, 0.4 MB); without the flag the executor runs the same kernels. `inkling_2_mini_unbound_attn_edit.bin` carries the per-layer rank-1 directions published with Unbound v1 by nokeepai (strength 3.0, layers 4 to 23, all 44 visits). With it, 0 of 104 held-out harmful requests start with a refusal phrase (keyword screen of greedy answers, thinking capped at 48 tokens; 104 of 104 without it) at ppl +0.66% on the first 14k tokens and +0.0058 nll per token on the full corpus (6.3168 to 6.3536), for 0.13 ms more per decode step. A residual-stream edit with a one-sided cap at the harmless prompts' maximum along each direction leaves 35 of 104 at +0.0148 nll per token (paired per-window +0.0144, SE 0.0012, all 29 windows); lower caps remove more and cost more (14 refusals at +10% ppl, 2 at +33%).

## Linux and Docker

The Inkling-2 path (the NVFP4 reader, DSpark, vision, `--vision-device`) has been built and run on Windows only; the Qwen path has Linux and Docker records in [Turing port](https://github.com/mr-september/ninfer-2080ti-22g/blob/master/docs/turing-port.md), and the Inkling-2 bridge compiles in the same Linux build.

Build with `cmake --preset release` or the repository `Dockerfile` (the image holds `ninfer` and `ninfer-serve`):

```bash
docker run --rm --gpus all -v /srv/models:/models:ro ninfer \
  ninfer /models/inkling_2_mini.ninfer --prompt "What is 17 * 23? Answer briefly." --greedy --max-new 400
docker run --rm --gpus all -v /srv/models:/models:ro -p 8080:8080 ninfer \
  ninfer-serve /models/inkling_2_mini.ninfer --host 0.0.0.0
```

- Select GPUs with `--gpus all` and `--device`, not `CUDA_VISIBLE_DEVICES`, which changes what `--vision-device` and `--dspark-device` index; add `-e CUDA_DEVICE_ORDER=PCI_BUS_ID` for PCI order.
- The loader opens artifacts with `O_DIRECT`: the artifact must be on a native Linux filesystem; a WSL2 `/mnt/c` or other 9p/DrvFs path fails to open.
- Pinned host staging counts against VRAM only under Windows WDDM.

## Engine and verification

- Decode path: fused device-routed MoE (route kernel, up/down vector products with fixed-point expert sum), per-group q8_1 activation quantization with FP32 outputs, key/value 4-tap convolutions, key-split full-attention decode, CUDA graphs with 1,320 nodes per token.
- Artifact-side tests (`tests/convert`): NVFP4 nibble order against the ggml block order, gate/up de-interleave, power-of-two Q8_0 scale exactness and ggml `roundf` rounding, scale vector equals `amax/2688`, complete pack coverage, tier table defaults and rejected choices (K-quants on K=1152), block encoders against an independent decoder.
- Engine gate: windowed corpus nll against the reference engine on the same Q4_K_M weights: mean per-window delta +0.0002 nll (sd 0.0023) over 29 windows, ppl 6.6536 against 6.6505. The official-pack artifact at 17.65 GB differs from the Q4_K_M reference by −0.0024 mean (sd 0.0031).
