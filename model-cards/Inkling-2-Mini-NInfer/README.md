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

NInfer v3 artifact of `thinkingmachines/Inkling-2-Mini` (text, with optional DSpark drafter and vision components) for one Turing GPU (RTX 2080 Ti, 22 GB, `sm_75`): 15.25 GB, 14.5 ms/token batch-1 decode with CUDA graphs, corpus perplexity within 0.0011 nll of a Q4_K_M GGUF of the same checkpoint that is 3.4 GB larger. The conversion is training-free and starts from the release pack.

This repository holds `inkling_2_mini.ninfer` (16.29 GB: the 15.25 GB text artifact plus the DSpark drafter and the vision tower) and the optional edit file `inkling_2_mini_unbound_attn_edit.bin`.

## Model structure that drives the recipe

Looped MoE: 24 stored layers run as 48 visits (prelude 0–5, core 6–17 three times, coda 18–23). Width 2304; 24 query / 8 KV heads of 128; full attention at layers 5/11/17/23, window 1024 elsewhere; sigmoid top-8-of-128 experts of width 1152; vocabulary 200,058. The release pack stores experts of layers 0–19 as NVFP4 (E4M3 scale per 16 values, per-expert global scale `amax/2688`) and layers 20–23 as MXFP8 (E4M3 codes, UE8M0 scale per 32); all dense tensors are BF16. Attention, router, controller and head weights are read on every one of the 48 visits.

## Formats

| Component | Format | Notes |
|---|---|---|
| Experts, layers 0–19 | NVFP4, lossless repack | nibble values unchanged; bytes permuted per 16-group into the ggml `block_nvfp4` order; gate/up de-interleaved per expert; per-expert global scale carried as two F32 vectors per layer. Decode is integer (byte-permute table + DP4A, IMMA for prefill); no FP4 hardware is used |
| Experts, layers 20–23 | Q4_K gate/up, Q4_0 down | Turing has no FP8 path. The 8-bit baseline stores the E4M3 values as int8 with a power-of-two scale in standard Q8_0 blocks (below); the 4-bit tier is the chosen one. Down banks have K=1152, which is not a multiple of 256, so only Q4_0/Q5_0/Q8_0 are possible there |
| Attention, router, controller, dense glue | Q8_0 (FP32 for small tensors) | |
| LM head | Q4_K | |
| Embedding | Q6_G64 (FP16 scales) | |

**Power-of-two int8.** MXFP8 groups of 32 map to Q8_0 blocks whose FP16 scale is the UE8M0 scale itself (a power of two), with int8 codes obtained by rescaling the E4M3 values. This is an MXINT8-style block: exact for |code| ≥ 32, and measured against the E4M3 source at 0.55% relative error (E4M3's own rounding step is 2.7%); the power-of-two scale gives 0.72–0.80× the error of an amax/127 Q8_0 scale on the same weights. Activations are quantized to q8_1 per consuming group (W8A8 for int8 experts, W4A8 for NVFP4).

## Quality, size and speed

Corpus: first 60,000 tokens of wikitext-2-raw, context 4096, stride 2048, 29 windows, KV cache in MXFP8. Reference: the Q4_K_M GGUF of the same checkpoint (18.67 GB as a text-only artifact in a ggml-derived engine).

| | Size (GB) | ppl | nll | Decode (ms/token) |
|---|---|---|---|---|
| Q4_K_M GGUF reference | 18.67 | 6.3112 | 1.84232 | 14.3 |
| NInfer, 8-bit coda baseline | 17.65 | 6.2972 | 1.84011 | 15.2 |
| **NInfer, released tier set** | **15.25** | **6.3168** | **1.84321** | **14.5** |
| NInfer, plus Q4_K attention | 14.93 | 6.3566 | 1.84950 | 13.3 |

Decode: 128 steps after 16 warm-up, batch 1, CUDA graph, including a host argmax copy of about 0.5 ms (launch and sync alone are 14.06 ms for the released set, 14.72 ms for the baseline); step standard deviation 0.09 to 0.19 ms. Since these were taken, a Q8_0 word-load decode lowered the released set's step by 0.19 ms (13.97 ms in the graph at 512 tokens of context). The reference figure is the reference engine's own benchmark.

## Speculative decoding

Converting with `--components text,dspark` adds the release's DSpark drafter (Q8_0 matrices, 0.40 GB; file 15.65 GB), which `ninfer` and `ninfer-serve` then use by default with 2 drafts per round. Output equals plain decoding token for token for greedy and seeded sampling, including stop tokens, stop strings and the thinking budget; requests with a presence or frequency penalty decode plainly. Decode speed on the 2080 Ti, context 4096, 256 generated tokens, four prompts (reasoning puzzle, Python function, factual explanation, itinerary): 97.0 tokens/s against 71.7 without the drafter (per prompt 88.5 to 110.0 against 71.5 to 71.9; 1.95 to 2.44 tokens per round). A verified row costs 2.6 to 3.7 ms (each row routes to mostly different experts); two drafts is the default. Against the ggml-derived engine ninfer-all (release 2026-11-22.5) on its Q4_K_M conversion of the same official base, same card, same prompts, greedy, 256 tokens, effort medium, three runs each (tokens/s, mean over the four prompts, range over the 12 runs): plain 71.8 (71.6 to 71.9) against 69.5 (69.4 to 69.6); DSpark 97.3 (88.8 to 110.7) with two drafts and 96.5 (80.8 to 116.1) with three, against 95.6 (80.2 to 116.3) for that engine's default of three adaptive drafts and 92.0 with two. Per prompt the other engine is faster on the code and reasoning prompts (116.2 and 104.7 against 110.4 and 99.2 at two drafts), this one on the factual and itinerary prompts. Prefill of a 2,099-token prompt with the default chunk of 2,048 tokens: 1.25k (1.24k to 1.26k) against 1.28k tokens/s; a chunk of 512 gives 0.97k, and the chunk costs 1.2 GiB of planned memory over 512. Peak device memory at context 4096: 15.3 GiB plain and 15.8 GiB with DSpark against 19.5 and 20.1 GiB (nvidia-smi, whole card); files 16.29 GB against 19.42 GB with vision and DSpark. Corpus perplexity 6.3168 against 6.3112.

## Image input

Converting with `--components text,vision` (with or without `dspark`) adds the release's vision tower exactly as stored: 422 objects, BF16 matrices and FP32 vectors, 0.64 GB (file 16.29 GB with the drafter); every text and drafter object is byte-identical to the artifact without it. `ninfer --vision` and `ninfer-serve --vision` then take images (`--image`, message image parts, OpenAI/Anthropic image blocks): one prompt token per 40 x 40 pixel cell, at most 4096 cells an image (larger images are resized to fit).

The tower (23 blocks, width 1024, 2D-rotary heads, layer scales, 2 x 2 merge, two-matrix projector) runs with an FP32 residual and BF16 cuBLAS products. Against an independent float64 forward over the release's safetensors (semantics are llama.cpp's; the release ships no modeling code), the rows of four images (800 x 600, 800 x 600, 960 x 640, 1600 x 1200) differ by 1.02 to 1.48 percent relative RMS, worst row cosine 0.9953 to 0.9990. That is the noise of the BF16 pipeline itself: a float64 forward that rounds to BF16 at the engine's points differs from the unrounded one by 1.0 to 1.4 percent, and from a float32-matmul copy of itself by 1.1 percent. The reference agrees with a second one over llama.cpp's own mmproj (Q8_0 matrices; an independent conversion of the same weights) at 1.48 percent relative RMS, worst row cosine 0.99924 (that residual is the Q8_0 rounding), which fixes the weight mapping and layout. The image preprocessing (decode, pad, normalize, patch layout) is bit-identical to a PIL/numpy implementation on the four images.

Encode time on the 2080 Ti (BF16 products run on the SIMT path, Turing has no BF16 tensor cores; attention is quadratic in patches): 149 ms for 1,200 patches (300 tokens), 190 ms for 1,536, 1.06 s for 4,800 (1,200 tokens), 16.0 s for the 4,096-token maximum. The tower is not on the GPU while unused: its 0.64 GB of weights load from the artifact on the first request with an image (1.2 s from a SATA-class disk, so that image takes 1.4 s instead of 0.15 s) and leave after an idle timeout (10 minutes; `ninfer-serve --vision-idle-seconds`, 0 keeps them), and its buffers (159 MiB at 256 tokens, 278 MiB at 1,024, 631 MiB at 4,096) are acquired per request; the startup plan reserves 2.25 MiB for the tower, which frees 1,252 MiB of an idle server. A 4,096-token image at context 4608 plans 16.6 GiB in total (3.2 GiB slack): vision 16.0 s, text prefill 20.0 s.

Three synthetic images through the CLI (greedy, effort none, 300 tokens): shapes with text, a bar chart and a sunset gradient are each described correctly, including the shapes' colors and order, the printed text and caption, the chart's title, axis ticks, categories and bar values (3, 7, 5, 9), and the sky, sun and horizon. Against the ggml-derived engine on the same prompts, prompt token counts are equal and the first 23 greedy tokens of the shapes image are identical; the descriptions of all three are near-identical, decode runs at 96 against 69 tokens/s and the plan is 16.6 against 19.2 GiB.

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

Cost per GB saved: coda experts 0.0007 nll/GB, head 0.008, attention Q4_K 0.020; the embedding change is free. Single-tier deltas add (released set: sum +0.0032, measured +0.0028; with attention: +0.0097 against +0.0093). Attention Q6_K is dominated: it saves 0.16 GB and decodes 0.6 ms slower than Q8_0. Attention is read on every visit, so it buys speed (1.3 ms for Q4_K) rather than size, at +0.0064 nll; it is left at Q8_0.

Greedy generation, four prompts (reasoning puzzle, Python function, short factual explanation, √2 proof) at 256 tokens for every variant and 1536 tokens for four of them: no degeneration or runaway thinking in any variant.

## Residual edit

The artifact is the unmodified official base. `--residual-edit FILE` applies rank-1 edits at run time, at the residual stream or at the attention output projection (a direction per layer visit, 0.4 MB); without the flag the executor runs the same kernels as before. The edit file `inkling_2_mini_unbound_attn_edit.bin` is a separate, optional download. It carries the per-layer rank-1 directions published with Unbound v1 by nokeepai (strength 3.0, layers 4 to 23, listed at all 44 visits). With it, 0 of 104 held-out harmful requests start with a refusal phrase (keyword screen of greedy answers, thinking capped at 48 tokens; 104 of 104 without it) at ppl +0.66% on the first 14k tokens and +0.0058 nll per token on the full corpus (6.3168 to 6.3536), for 0.13 ms more per decode step. At the residual stream, with the one-sided cap at the harmless prompts' maximum activation along each visit's direction, over layers 4 to 23 at every pass: refusal-phrase answers fall from 104 to 35 of 104 held-out harmful requests (greedy, thinking capped at 48 tokens; a keyword screen), full-corpus ppl rises from 6.3168 to 6.4108 (+0.0148 nll per token, paired per-window +0.0144, SE 0.0012, all 29 windows), and a decode step costs 0.13 ms more (14.06 to 14.19). Lower caps remove more and cost more (14 refusals at +10% ppl on the first 14k tokens, 2 at +33%).
## Two GPUs and 256k context

`--vision-device N` and `--dspark-device N` put the vision tower and the DSpark drafter on a second GPU; `--device-link auto|host|peer` selects the transfer between the cards. With the drafter off the main card, the native 262,144-token context fits one 22 GB card (`--max-context 262144 --prefill-chunk 1024`). The host-staged link is tested on two RTX 2080 Ti; the NVLink (peer) path is implemented but not yet validated on hardware. Details: [Devices](https://github.com/mr-september/ninfer-2080ti-22g/blob/master/docs/cli.md#devices).

## Linux and Docker

Not yet verified on Linux: the Inkling-2 path (the NVFP4 reader, DSpark, vision, `--vision-device`) has been built and run on Windows only. The Qwen path has Linux and Docker records in [Turing port](../../docs/turing-port.md); the Inkling-2 bridge compiles in the same Linux build but has not been run there.

Build with `cmake --preset release` (apps in `build/release/apps`) or the repository [Dockerfile](../../Dockerfile), whose image contains only `ninfer` and `ninfer-serve`. With the artifact on a Linux filesystem, `ninfer` and `ninfer-serve` take the same options as on Windows:

```bash
docker build -t ninfer .
docker run --rm --gpus all -v /srv/models:/models:ro ninfer \
  ninfer /models/inkling_2_mini.ninfer --prompt "What is 17 * 23? Answer briefly." --greedy --max-new 400
docker run --rm --gpus all -v /srv/models:/models:ro -p 8080:8080 ninfer \
  ninfer-serve /models/inkling_2_mini.ninfer --host 0.0.0.0
```

- Select GPUs with `--gpus all` and the engine's `--device`; do not also set `CUDA_VISIBLE_DEVICES`, which makes `--vision-device` and `--dspark-device` indices refer to the reduced set. For a second device add `-e CUDA_DEVICE_ORDER=PCI_BUS_ID` so indices follow the PCI order.
- The loader opens artifacts with `O_DIRECT`. The artifact must live on a native Linux filesystem (ext4, xfs, or a bind mount of one); a WSL2 `/mnt/c` or other 9p/DrvFs path fails to open.
- Pinned host staging counts against VRAM only under Windows WDDM; on Linux it comes out of system RAM alone.

## Engine and verification

- Decode path: fused device-routed MoE (route kernel, up/down vector products with fixed-point expert sum), per-group q8_1 activation quantization with FP32 outputs, key/value 4-tap convolutions, key-split full-attention decode, CUDA graphs with 1,320 nodes per token.
- Artifact-side tests (`tests/convert`): NVFP4 nibble order against the ggml block order, gate/up de-interleave, power-of-two Q8_0 scale exactness and ggml `roundf` rounding, scale vector equals `amax/2688` and ships as a parameter, complete pack coverage with scales on NVFP4 layers only, tier table defaults and rejected choices (K-quants on K=1152), block encoders against an independent decoder (round-trip bound, largest-value reproduction, K%256 rejection).
- Engine gate: windowed corpus nll against the reference engine on the same Q4_K_M weights (the weights are identical, so any difference is the engine): mean per-window delta +0.0002 nll (sd 0.0023) over 29 windows, ppl 6.6536 against 6.6505. The official-pack artifact at 17.65 GB differs from the Q4_K_M reference by −0.0024 mean (sd 0.0031).
