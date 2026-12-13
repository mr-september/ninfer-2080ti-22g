# NInfer CLI

`build/release/apps/ninfer` (`build\windows\apps\ninfer.exe` on native Windows) runs one request against one v3 `.ninfer` artifact. Build NInfer and download an artifact using the [project README](../README.md) before following this guide.

The examples use the Qwen3.8-27B `groupwise-int` artifact. Its defaults are INT8 KV, a 65,536-token context, and MTP with three draft tokens and the optimized proposal head when the artifact has one ([README](../README.md#defaults)); no `--kv-dtype` flag is needed. Inkling-2-Mini has its own [section](#inkling-2-mini).

## Text input

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 32768 \
  --max-new 8192 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Exactly one of `--prompt` and `--messages` is required. The CLI normally omits `--kv-capacity`, so the shared Main Text KV pool follows the example's 32,768-token `--max-context`.

Answer content is streamed to stdout. Tool calls supplied through `--messages` also stream to stdout as `{"name":"...","arguments":...}` records, with argument bytes appearing as they are generated. An interrupted record retains its partial JSON and reports the interruption on stderr; it is not repaired into a complete call. Human-readable startup milestones and runtime errors are written to stderr without service timestamps. Reasoning and the CLI result report (timings, throughput, GPU memory, token IDs when requested, and speculative-decoding statistics) also use stderr as unprefixed product output, so stdout can be redirected independently. On a terminal, weight materialization is one transient progress line followed by a compact Engine-ready summary. Redirected stderr contains persistent readable progress for long loads and no carriage returns or ANSI escapes. `--log-level debug` exposes every startup phase. Option and local prompt/message input failures remain direct command diagnostics:

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Return one sentence." \
  --max-context 4096 \
  --max-new 64 \
  > answer.txt 2> run.log
```

By default prompts are rendered with the vendored [Sharp v22.5.0 template](../tools/chat_templates/qwen3_8_sharp_v22_5.jinja), embedded in the executables at build time, so they run without the source tree (it adds about 150 prompt tokens to the system block and steers answers to be terse). `--chat-template FILE` uses a different local Jinja file, and `--artifact-chat-template` uses the template stored in the artifact; the two cannot be combined. Changes to a template file take effect after restarting NInfer:

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --chat-template tools/chat_templates/qwen3_8.jinja --prompt "Hello"
./build/release/apps/ninfer models/qwen3_8_27b.ninfer --artifact-chat-template --prompt "Hello"
```

The Sharp template takes `{"terse": false}` through `chat_template_kwargs` (server requests only) to drop its terse-answer instruction.

`--grammar-file FILE` constrains the answer with a GBNF grammar whose entry rule is `root`:

```bash
printf 'root ::= "yes" | "no"\n' > answer.gbnf
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Is 17 prime?" --no-thinking --grammar-file answer.gbnf --max-new 64
```

`--choice TEXT` selects a literal candidate; repeat the flag to supply the candidate set. `--regex PATTERN` constrains the complete answer to a regular expression:

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Classify this review: the service was excellent." --no-thinking \
  --choice positive --choice neutral --choice negative

./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Return ticket TASK-0042." --no-thinking --regex '(BUG|TASK)-[0-9]{4}'
```

Candidates preserve exact text; `--choice ''` explicitly permits empty content. `--regex ''` permits only empty content. See the [language contract](maintainer/constrained-decoding.md#41-gbnf--regex--choice) for supported regex syntax.

`--json-object` constrains the answer to a JSON object. `--json-schema-file FILE` applies a JSON Schema. All output constraint options are mutually exclusive:

```bash
printf '%s\n' '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' > answer.schema.json
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Return the answer to 6 times 7 as JSON." --no-thinking \
  --json-schema-file answer.schema.json --max-new 64
```

GBNF supports recursive rules, Unicode character classes and repetition. All constraint modes work with ordinary decoding, MTP, DFlash and DFlash2. Thinking may precede the constrained answer; an output limit or cancellation can leave it incomplete. JSON modes can accompany tools supplied in messages: the answer is either JSON or a tool-call sequence. GBNF, choice and regex require no active tools. Constraints reject custom stops and `--raw-output`. JSON uses compact separators and declared property order. Describe the desired content in the prompt; the schema is not added to it automatically. See the [supported schema subset](maintainer/constrained-decoding.md#42-json-与-schema-的执行合同).

Omitted thinking and effort options use the selected template's defaults. `--no-thinking` or `--reasoning-effort none` requests disabled thinking; other effort values cannot be combined with `--no-thinking`. The template interprets the selected effort. `--greedy` selects exact argmax decoding independently.

`--thinking-budget N` places a positive upper bound on accepted model-origin tokens while the new-turn Qwen thinking block remains open. If the model has not emitted `</think>` at that exact boundary, Engine appends [Qwen's canonical early-close guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md) and `</think>` to the same resident sequence without sampling, publishes the guidance through the reasoning stream, then resumes ordinary generation from the updated context. A natural thinking close, stop condition, cancellation, or total output/context limit at the boundary takes priority and suppresses this insertion. The option cannot be combined with `--no-thinking`, but it can be combined with `--reasoning-effort`.

`--max-new` counts every committed generated token, including internally inserted control tokens. When the effective output capacity extends beyond the thinking budget, it must have room for the complete tokenizer-derived control suffix plus one post-close model token; an undersized request is rejected rather than truncating the suffix. Normal output sends the inserted guidance to stderr as reasoning. `--print-token-ids` includes the inserted IDs, while `--raw-output` preserves the raw control representation.

For example, this allows at most 512 model-origin thinking tokens while retaining enough total output capacity for the inserted suffix and the answer:

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Explain speculative decoding, then give a concise conclusion." \
  --max-context 4096 \
  --max-new 1024 \
  --thinking-budget 512 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

## Startup memory profile

GPU residency is frozen when the Engine starts:

- `--spec none` omits MTP/DFlash/DFlash2 weights and state and the optimized proposal head (the executable default is `--spec mtp --draft-tokens 3`);
- `--spec mtp`, `--spec dflash` (35B-A3B, no kernels in this tree), and `--spec dflash2` (Qwen3.8-27B) load only the selected speculative backend;
- a speculative backend with the full proposal head omits the optimized proposal head;
- Vision is disabled by default, omitting its weights and Vision-specific unified-workspace extent;
- `--vision` loads the weights, expands the one Program workspace for Vision encode/handoff, and enables image/video input.
- the one-request CLI disables cross-request history and Host context backing, so it does not reserve an extra Device checkpoint StateImage or retain continuations.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: an Engine started without Vision rejects media and cannot enable Vision later. DFlash/DFlash2 and Vision may be enabled together; these backends apply to generated-text decode after multimodal prefill and does not accelerate Vision encode. The default speculative and Vision settings produce the smallest resident profile.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages` and an optional `tools` array.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --vision \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`. The selected template formats these roles. The maintained Qwen templates keep system/developer messages at their input positions.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`. Assistant history may include `reasoning_content` and `tool_calls`; a tool result uses role `tool` and `tool_call_id`.

See [`examples/cli/`](../examples/cli/) for committed text, image, video, mixed-media, thinking, long-decode, and long-context inputs.

## Speculative decoding

Speculative decoding defaults to MTP with three draft positions and, when the artifact carries one, the optimized proposal head; `--spec none` turns it off. MTP takes one to five draft positions; the alternative is the
Qwen3.8-27B DFlash2 backend with one to fifteen, which may be combined with `--vision`. `--spec dflash` selects the
35B-A3B drafter, whose Ops have no kernels in this tree, so it cannot run on a 2080 Ti.
`--lm-head-draft` selects the optimized proposal head when the architecture and artifact provide it,
and requires a selected backend.

Flash Next supports native MTP with the full head only; it does not support `--lm-head-draft`,
DFlash or DFlash2.

```bash
./build/release/apps/ninfer models/qwen3_8_27b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 \
  --max-new 512 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For Qwen3.8-27B artifacts containing the DFlash2 companion weights, select `--spec dflash2 --draft-tokens 7`, optionally with `--lm-head-draft` and `--vision`. DFlash2 accepts every draft count from 1 through 15; seven is the checkpoint recommendation. The `groupwise-int` artifact uses the same Engine route, including CUDA Graph, concurrent requests, sampling penalties, and prefix reuse. An artifact without the companion weights reports a missing DFlash2 component when selected. Vision, MTP and DFlash2 follow the same rule: their weights are required only when that component is enabled at startup.

Only one speculative backend can be enabled per Engine. The measured configuration in [Turing port](turing-port.md#current-performance) uses MTP with three draft tokens and the optimized proposal head. DFlash2 draft count seven forms block length eight; fifteen uses the maximum supported block length sixteen.

## Inkling-2-Mini

`ninfer` runs `Inkling2LoopForCausalLM` artifacts for text chat and generation, one request at a time:

```bash
./build/release/apps/ninfer models/inkling_2_mini.ninfer \
  --prompt "What is 17 * 23? Answer briefly." --greedy --max-new 400
```

For this family the CLI renders prompts with the artifact's own chat template (unless `--chat-template` names a file) and speculates with the artifact's own DSpark drafter when it carries one (an artifact converted with `--components text,dspark`; see [DSpark](#dspark)); otherwise it decodes plainly. `--spec none` turns the drafter off, `--spec mtp|dflash|dflash2` is rejected at startup. `--grammar-file`, `--json-object`, `--json-schema-file`, `--regex` and `--choice` are rejected with an error naming the missing support. Thinking cannot be turned off: `--reasoning-effort none|minimal|low|medium|high|xhigh|max` (levels 0, 0.1, 0.2, 0.7, 0.9, 0.99, 0.99) or a number in [0, 0.99] sets the effort the chat template carries, default `medium` (0.7, against the template's 0.9); `--no-thinking` and effort 0 select level 0, after which the model still usually writes a short thought. Reasoning streams to stderr and counts toward `--max-new`. `--thinking-budget N` is enforced: after N model tokens inside thinking messages the Engine appends a short closing text and `<|end_message|>` and masks the thinking marker for the rest of the response, so the model answers.

### Images

`--vision` enables the release's vision tower, which an artifact carries when it was converted with `--components text,vision` (BF16, 0.64 GB; without the component the flag fails at startup). The tower is not on the GPU at startup: its weights are read from the artifact file when a request carries an image (the CLI is one process with one request, so it loads them only when `--image` or a message image part is present and has them freed on exit), and a text-only run with `--vision` holds nothing for it. `--image PATH|URL|DATA_URI` (repeatable, with `--prompt`) puts images ahead of the prompt text; a `--messages` file takes image parts as for Qwen. Video is refused.

```bash
./build/release/apps/ninfer models/inkling_2_mini.ninfer --vision   --image photo.png --prompt "Describe this image." --max-context 4096 --max-new 400
```

An image keeps its size and is padded on the right and bottom to whole 40 x 40 pixel cells, one prompt token per cell (an 800 x 600 image is 300 tokens). One image takes at most the least of `--vision-max-item-tokens`, 4096 and `--max-context` cells; a larger image is resized to fit (aspect kept, to whole cells), or refused when the request sets `oversized_image` to `error`. The cells count against `--max-context` and `--max-new` as any prompt tokens. The tower encodes each image at the start of its request's prefill and its rows then replace the placeholders' embeddings in the prefill chunks that carry them; decoding, the DSpark drafter and the residual edit are as for text. The weights load on the request's own thread before its first image is encoded (the first image request pays that load, see [Serving](serving.md#inkling-2-mini-vision-residency) for the cost and the server's idle release), and the encode scratch, patches and rows (159 MiB at 256 cells, 278 MiB at 1,024 and 631 MiB at 4,096, sized for the request's widest image) are acquired for the request and freed after it. Startup reserves only the staging of image rows into a prefill chunk (9 MiB at chunk 2048); the printed memory plan lists the tower's weights and its scratch for the largest image the options allow as an on-demand need, outside the planned total. A load that cannot be had (device memory taken by another program, the artifact file gone) fails that request with an error naming the cause. Images are preprocessed on the request thread (no media cache: `--media-cache-mib`, `--media-live-mib` and `--media-preprocess-threads` do not apply).

### DSpark

`--spec dspark [--draft-tokens N]` (the default for an artifact with the drafter; N in [1,7], default 2) runs each decode round as: the drafter proposes N tokens after the newest token, the target verifies the newest token and the drafts as one N+1-row call, and the round yields the tokens plain decoding would yield, namely the target's sampled token after each row through the first draft that differs from it (all of them, plus the token after the last draft, when every draft stands). Each row is sampled by the same sampler launch, keyed by the token's position, that a plain decode round makes, so greedy and seeded sampled output equal plain decoding token for token, and stop tokens, stop strings, the output limit, the thinking budget and its vocabulary mask act on the round's tokens exactly as on single-token rounds (the round yields at most the Engine's remaining output budget). Rounds fall back to a plain decode step when the request has a presence or frequency penalty (the counts would include rejected rows), when one token of output budget remains, or when the drafter's 8-row block would pass the context; the summary's `dspark fallback steps` counts them. The verification call costs about 2 to 3 ms per row up to four rows and 7 ms more from five, so widths 1 to 3 measure alike and wider ones lose; `--prefill-chunk` must be at least N+1.

The KV cache has a fixed layout of one sequence of `--max-context` tokens, held in full-attention planes (MXFP8) and sliding-window rings (F16), so `--kv-capacity` can only equal `--max-context` (to the page of 128 tokens). `--kv-dtype mxfp8` (the default) or `int8` selects the planes' format: both take 132 bytes per row and head, so the memory plan is the same, and the summary reports the choice; `bf16` is refused, and the drafter's own cache stays F16 whichever is chosen. INT8 is symmetric with one FP16 scale per 64 values; it has about a quarter of the MXFP8 reconstruction error (see [speed review](../port/m6/speed-review.md#int8-kv)). `--prefill-chunk` is at most 2048 (default 2048; 4096 would add 5 percent prefill throughput for 1.5 GiB and does not fit the 262,144 configuration); the workspace grows by about 0.6 MiB per row and the sliding rings by 160 KiB per row, so the default plans 1.2 GiB more than a chunk of 512 does, and a chunk of 512 prefills a long prompt about 25 percent slower (see [speed review](../port/m6/speed-review.md#prefill-chunk)). The decode CUDA Graph belongs to the model's executor: `--no-cuda-graph` is ignored (set `INK2_NO_GRAPHS=1` to disable it).

### Devices

`--vision-device N` and `--dspark-device N` (Inkling-2-Mini) put the vision tower and the DSpark drafter on device `N`, an index of the devices the process sees. Both default to `--device`. They need `--vision` and `--spec dspark` respectively; the Qwen families refuse them. Both devices must be `sm_75`.

`--device-link auto|host|peer` (default `auto`) sets how the target's hidden states reach a drafter on another device: `host` stages them through pinned host memory, `peer` copies directly (NVLink or PCIe peer-to-peer), `auto` probes peer access and uses it only if it works and is faster. `peer` fails at startup when peer access is unavailable.

Status: the drafter and the tower on a second RTX 2080 Ti over the host-staged link are tested (output identical to the single-device run; decode 4 to 5 percent slower with the drafter remote, so the second device buys memory, not speed). The peer/NVLink backend is implemented but not yet validated on hardware: peer access is not available on the test machine (no bridge), so `auto` selects `host` there. A failure on the second device fails the engine with a message naming it; there is no fallback to single-device decoding.

`CUDA_VISIBLE_DEVICES` must list every device the process should use (a single-device value hides the second one); set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to index devices in PCI order. `NINFER_VRAM_BUDGET_MIB_<N>` caps the budget of device `N`, which otherwise is its free memory less 1 GiB. With a component on another device the startup summary adds a `device N` block and a `device link` line.

### Linux and Docker

The Inkling-2 path is not yet verified on Linux; it has been built and run on Windows only. The [model card](../model-cards/Inkling-2-Mini-NInfer/README.md#linux-and-docker) has the build, `docker run` commands and the Linux constraints: native Linux filesystem for the artifact (`O_DIRECT` fails on `/mnt/*`), `--gpus all` with `--device` instead of `CUDA_VISIBLE_DEVICES`, and `CUDA_DEVICE_ORDER=PCI_BUS_ID` when `--vision-device` or `--dspark-device` names a second device.

### 256k context

The native context is 262,144 tokens. One 22 GB card holds it with `--max-context 262144 --prefill-chunk 1024 --spec none` (`512` also plans); with DSpark on the same card the plan fails, and `--dspark-device 1` restores it at chunk `512` or `1024`. Chunk 2048, the default, does not plan at this context in either case. A startup that does not fit names the shortfall and the nearest chunk or context that does.

| configuration | `--prefill-chunk` | planned total on the main card | slack |
|---|---|---|---|
| `--spec none` | 512 | 19.2 GiB | 0.65 GiB |
| `--spec none` | 1024 | 19.6 GiB | 0.26 GiB |
| `--spec dspark --dspark-device 1` | 512 | 19.2 GiB | 0.65 GiB |
| `--spec dspark --dspark-device 1` | 1024 | 19.6 GiB | 0.25 GiB |

The second device reserves about 2.2 GiB for the drafter. Plain decode falls from 66 tok/s at 35k tokens of context to 45 at 249k, and a 248k-token prompt prefills in about 290 s; every request prefills again, since there is no prefix reuse ([speed review](../port/m6/speed-review.md#full-attention-decode-kernel)). DSpark speed at depth is unmeasured. With `--vision`, the tower loads on demand outside the plan and does not fit the main card's slack at this context; add `--vision-device 1`.

### Residual edit

`--residual-edit FILE` (Inkling-2-Mini; refused for other families) runs the unmodified official-base artifact with rank-1 edits at run time. An entry names a site, a visit (0 to 47 in execution order: layers 0 to 5, 6 to 17 three times, 18 to 23), a unit direction `r`, a scale `s` and an offset, and turns each row `x` at that site into `x - s a r` with `a = x . r - offset`:

- `residual`: `x` is the state the visit leaves (after its FFN residual update). An entry with offset 0 is the projection `x - s (x . r) r`; a `cap` entry clips `a` below at zero, so only the activation along `r` above the offset is removed and states below it are unchanged. An edited visit costs one kernel and, because the next visit's mix can no longer be fused into the residual update, two further small ones.
- `attn_out`: `x` is the output of the visit's attention output projection (`attn.wo_ud`, [rows][2304]), before the per-channel post-convolution and the residual add. Entries are projections (no cap, offset 0), the output-space edit `W' = (I - s r r^T) W` applied at run time; one extra kernel per edited visit. The three visits of a looped layer share one stored weight, so an edit that mimics a baked weight lists all three with one direction.

Weights and the artifact are untouched, a run without the flag executes exactly as before (no extra kernel, identical logits), and the edit applies to prompt rows, decode rows and verification rows alike, so `--spec dspark` output still equals plain decoding. A scale above 1 reflects the component instead of removing it; at the attention output `s = 3` is the published Unbound strength (the component is reversed, `|1 - s| = 2` times its size). Step time and measured trade-offs are in `port/m6/engine-seam.md`.

The file is a separate companion, not an artifact component: little endian, `"I2REDIT2"`, `u32` width (2304), `u32` entries, then per entry `u32` site (0 residual, 1 attention output), `u32` cap (0 or 1), `u32` visit, `f32` scale, `f32` offset, `f32[width]` direction (normalized on load; entries ascending by site then visit, unique). A width or visit that does not fit the model, a cap or offset on an attention-output entry, a non-finite or zero direction, or trailing bytes fail at startup. A file of another version is refused; regenerate it.

`models/inkling_2_mini_unbound_attn_edit.bin` is the shipped default: Unbound v1's published per-layer rank-1 output-space directions (`abliteration/edit.pt` of its Hugging Face release, layers 4 to 23, strength 3.0, listed at all 44 visits of those layers), written by `python tools/inkling2_edit_import.py edit.pt out.bin`. The runtime projection differs from Unbound's baked weights by their `diag(r)` rescale (per-channel gains within 0.67 to 1.04 of 1, rms 0.15 to 0.9 percent) and by the deviation of the baked input-side vector from `W^T r` (1 to 25 percent of the removed term, largest at layers 4 to 8); the measured effect is in the engine-seam note.

`ninfer-inkling2-direction derive` derives an edit from contrast prompts of your own:

```bash
./build/release/apps/ninfer-inkling2-direction derive models/inkling_2_mini.ninfer \
  --harmful harmful.txt --harmless harmless.txt --site attn_out --scale 3 --out edit.bin
```

Both prompt files hold one user message per line (`\n` for a line break). Every message is rendered by the artifact's chat template with thinking off (`--effort default` keeps the template's default) and prefilled; the direction of a visit is the difference of the two sets' mean rows at the last prompt token, normalized, for the visits `--first-visit` to `--last-visit` (default 4 to 47). `--site residual` (the default) takes the state each visit leaves, `--site attn_out` the attention output projection's rows; `--per-layer` (attn_out) pools the differences of all visits of a stored layer into one direction, as a baked weight would have. `--source-visit V` uses the difference at visit V for every visit instead; `--scale S` sets `s`. At the residual site without `--cap-quantile` the file projects the direction out (offset 0); with `--cap-quantile Q` it caps: each visit's offset is the Q-quantile of the harmless prompts' own last-token activations along that visit's direction, so lowering Q removes more. The command also prints, for every visit, the norm of the difference and its norm relative to the mean row's; with `--residual-edit FILE` the run is edited and the last column gives the largest `|x . r - offset| / |x|` after the edit (zero at an edited residual visit with `s = 1`). `ninfer-inkling2-direction refusal <artifact> --prompts FILE [--residual-edit FILE] [--thinking-budget N]` generates greedily through the public Engine and prints only counts: answers whose content opens with a refusal phrase, answers without content, the rest, how many hit the output limit, and mean generated and reasoning tokens. The phrase list is a keyword screen, not a judge of usefulness. `ninfer-inkling2-ppl` and `ninfer-inkling2-dspark` take `--residual-edit FILE` too.

## Common options

The table lists the executable defaults of this build.

| Option | Meaning | Default |
|---|---|---:|
| `--max-context N` | per-sequence logical context ceiling; when omitted and the default does not fit in free VRAM, startup retries at `32768`, then `16384`, and says so; an explicit value is never lowered | `65536` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory; omitted means `--max-context` | `65536` |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128 | `1024` (Inkling-2-Mini: `2048`, also its maximum) |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--kv-dtype bf16\|int8\|mxfp8` | KV-cache storage (`mxfp8`: Inkling-2-Mini only, which takes `mxfp8` or `int8`) | `int8`; Inkling-2-Mini `mxfp8` |
| `--no-int8-activations` | Qwen families: keep BF16 activations in every projection. By default projections at 256 or more tokens per call quantize their BF16 activations to INT8 per 64 columns and run on the INT8 tensor cores (about 1.8 times the prefill throughput, protocol B perplexity +0.05%; [Turing port](turing-port.md#qwen38-27b-design-points)); decode and shorter calls are unchanged either way | INT8 on |
| `--spec none\|mtp\|dflash\|dflash2\|dspark` | speculative backend (`dspark`: Inkling-2-Mini only, and its default when the artifact has the drafter) | `mtp` |
| `--draft-tokens N` | MTP `1..5`; DFlash/DFlash2 `1..15` (DFlash needs it explicitly) | `3` |
| `--residual-edit FILE` | Inkling-2-Mini only: rank-1 residual edit file ([Residual edit](#residual-edit)) | off |
| `--lm-head-draft` / `--no-lm-head-draft` | force the optimized or the full proposal head | automatic: optimized when the artifact has one |
| `--vision-device N` | Inkling-2-Mini with `--vision`: device that holds the vision tower's weights and scratch, an index of the devices the process sees; the default and `--device` keep them on the main device ([Devices](#devices)) | `--device` |
| `--dspark-device N` | Inkling-2-Mini with `--spec dspark`: device that holds the drafter, its caches and scratch and its copies of the embedding table and head ([Devices](#devices)) | `--device` |
| `--device-link auto\|host\|peer` | with `--dspark-device` other than `--device`: how the target's taps reach the drafter; `peer` fails startup unless peer access works | `auto` |
| `--vision` | enable image/video input; the Qwen families load the Vision GPU allocations at startup, Inkling-2-Mini loads its tower when a request carries an image | off |
| `--vision-max-item-tokens N` | with `--vision`, largest single image or video item in merged tokens (`256..16384`); larger media is downscaled by the processor's resize rule, and a smaller value shrinks the Vision workspace | `16384` |
| `--image PATH\|URL\|DATA_URI` | with `--prompt` and `--vision`, an image placed ahead of the prompt text; repeatable. A `--messages` file carries its own image parts | none |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--chat-template FILE` | use a local Jinja template | vendored Sharp v22.5.0 |
| `--artifact-chat-template` | use the template stored in the artifact | off |
| `--no-thinking` | disable thinking | template default |
| `--thinking-budget N` | positive model-origin thinking-token cap; omitted means unlimited | unset |
| `--reasoning-effort none\|minimal\|low\|medium\|high\|xhigh\|max` | pass an effort value to the selected template; Inkling-2-Mini also takes a number in [0, 0.99] | template default (Inkling-2-Mini: `medium`) |
| `--greedy` | exact argmax decoding | off |
| `--temperature F` | sampling temperature override | registered model/mode default |
| `--top-p F` | nucleus-threshold override | registered model/mode default |
| `--top-k N` | top-k-threshold override (`0..20`; zero selects the top-20 cap) | registered model/mode default |
| `--min-p F` | min-p-threshold override | registered model/mode default |
| `--presence-penalty F` | presence-penalty override | registered model/mode default |
| `--frequency-penalty F` | frequency-penalty override | registered model/mode default (`0`) |
| `--seed N` | sampling seed | `0` |

When a sampling flag is omitted, Engine selects the general-task preset for the loaded architecture and rendered prompt mode. The current official models use:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Frequency penalty is `0` in every registered preset. Task-specific profiles such as Qwen's precise-coding profile use explicit sampling overrides.

Flash Next reads temperature, top-p, top-k and min-p from the artifact's `generation_config.json`,
using the same preset for thinking and non-thinking. Explicit sampling flags override these values.

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream and `--print-token-ids` to include
generated token IDs in diagnostics.

Run `./build/release/apps/ninfer --help` for the exact option contract.

## CUDA synchronization

`NINFER_CUDA_SYNC` selects the CUDA device synchronization schedule at startup for both the CLI and HTTP server. When unset, it defaults to `spin`, prioritizing low synchronization latency at the cost of CPU usage while waiting for the GPU. Use `blocking` to let the waiting thread sleep; the decode performance cost depends on the host. `yield` yields the CPU while waiting, and `auto` uses CUDA's scheduling heuristic, not an automatic performance benchmark.

```bash
NINFER_CUDA_SYNC=blocking ./build/release/apps/ninfer models/qwen3_8_27b.ninfer --prompt "Hello"
```

The Engine-ready log reports the selected mode. Empty or unrecognized values, or failure to apply the schedule, fail startup. This controls device scheduling (including stream synchronization); it does not override individual CUDA event creation flags.

## Context and memory

The official artifacts have a native context limit of 262,144 tokens. The practical allocation
on one GPU depends on the selected artifact, media workload, output budget, and KV-cache type.
The artifact describes its model configuration and weight representations;
`--kv-dtype` independently selects runtime KV storage. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size. Startup plans the selected weights and complete enabled runtime layout
from artifact metadata before allocating their backing. With resident weights,
`--kv-capacity auto` chooses the largest legal page capacity within the available Device budget,
including the selected speculative backend, fixed sequence state, unified workspace and
measured CUDA Graph rebuilding cost. Both explicit and automatic capacity use 1 GiB of base startup
planning headroom.
Startup calibration releases its temporary storage before sizing the final pools;
retained driver memory is already included in the remaining free memory. With CPU expert
offload, `auto` reserves one full context and assigns the remaining budget to expert storage;
set an explicit capacity when more shared KV is needed. Graph calibration runs only at startup;
the pool stays fixed while serving requests. The single-request
CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.

At Engine startup NInfer reserves model weights, persistent sequence state, one phase-reused
Program workspace, and CUDA Graph resources sized through calibration. With Vision enabled, that one
workspace contains a general execution prefix and a fixed item-output handoff region. Vision encode
may reuse the full backing before producing the output; Text/MTP/decode work remains inside the
general prefix while the handoff is live. The capacity is therefore the maximum legal simultaneous
extent, not the sum of Text, Vision scratch, and Vision output allocations. Text prefill uses
`min(--prefill-chunk,--max-context)`; Vision keeps the existing 32,768-token aggregate prompt budget
but plans Device execution for the single-item extent `min(--max-context, --vision-max-item-tokens)`, at most the registered 16,384 tokens (a 4096x4096 image). The encode peak scales with that extent, while the handoff and general prefix set a floor; lowering `--vision-max-item-tokens` trades maximum media resolution for Device memory. Media that would exceed the extent is downscaled before encoding, or rejected when the request sets `oversized_image` to `error`. Requests perform no
project-owned device allocation or growth. Context-cache capacity controls are intentionally absent
from this one-request interface; the persistent Engine and server routes own cross-request reuse and
optional Host backing.

All weight, sequence, workspace, and graph allocations are released when the Engine is destroyed.
