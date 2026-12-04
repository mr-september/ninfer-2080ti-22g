# M6 — Inkling-2-Mini through the public Engine (scoping, 2026-12-04)

Today the family runs only through `apps/logit_compare/inkling2_ppl.cpp` and a decode driver on `execution::Executor`. `registry.cpp` resolves `Inkling2LoopForCausalLM`, `construct_model` has no route, and `engine.cpp` hard-codes `qwen::Frontend` / `qwen::PreparedPrompt`.

## Scope, batch 1 first
Supply `inkling2::RuntimeTypes`: Model, Parameters, Profile, Startup (`supports_graph=false`, one Resident placement, rejects concurrency above 1, vision, speculative), SequencePlanner (linear KV curve), single-lane SequenceHandle/ExecutionUnit, Program (token-loop prefill over `decode_step`, sampler on the bf16 logits, commit/abort/finish), Frontend. Deferred: context/prefix cache, preemption, vision, DSpark, grammar masks, CausalScoring (ppl app keeps using the executor), tool calls.

## Frontend facts
The artifact already stores tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json (verify with the reader). Gaps: the Qwen tokenizer hard-requires the Qwen split pattern, Inkling needs an o200k-style Split plus ByteLevel; the template uses `namespace`, `dictsort`, `tojson(sort_keys)`, `{% generation %}`, support unverified. Output is token-level messages ending `<|end_message|>`: thinking `<|message_model|><|content_thinking|>`, text `<|content_text|>`, tool `NAME<|content_invoke_tool_json|>`; stop `<|content_model_end_sampling|>` (200006); template default `reasoning_effort` 0.9.

## Stages (one concern each, ~3.5-4k lines)
1. Model/Parameters/Profile/Startup skeleton, loader out of the ppl app; ppl 6.3168 unchanged. 2. o200k splitter + tokenizer parameterization; golden tokens vs HF. 3. Inkling Frontend (template, special tokens, effort); render equality vs transformers. 4. OutputSession channel state machine. 5. Engine genericization (Frontend/PreparedPrompt via Types, `if constexpr` cache gating); Qwen behavior-preserving gates apply. 6. Program + Startup.plan; greedy CLI equals the decode driver. 7. Enable in `construct_model`, CLI and server smoke. 8. Tool calls.

Stage 2 (done): `qwen::frontend::Tokenizer` takes a `TokenizerSpec` (split pattern, pre-token splitter, NFC, `ignore_merges`), Qwen by default; `inkling2::frontend::tokenizer_spec()` supplies the o200k splitter, no normalizer and `ignore_merges`. The splitter classifies code points with utf8proc plus a 28-range table that reproduces the Unicode 16 tables of the HF tokenizers library; ids, decodes and pre-token boundaries equal HF on the goldens, a full code-point sweep and a seeded fuzz. Test: `ninfer_inkling2_tokenizer_test` (`NINFER_INKLING2_PACK`).

## Decisions (recommendation first)
Separate `inkling2::Frontend`, sharing only Tokenizer internals, Jinja engine and public types; `if constexpr` cache gating over ~30 stub methods; fixed-size linear KV with small default max_context (32k); token-by-token prefill first; map the public thinking option to `reasoning_effort`; keep the executor's private graph and ignore engine graph calibration.

## Findings from the DSpark probe (2026-12-04) that change the plan
Measured on the donor engine with its Unbound artifact (the official donor artifact has no DSpark component), greedy, 300 tokens, 4 prompts: plain 64.3 t/s mean; default adaptive width 3 gives 80.1 t/s at 1.8–2.5 tokens per round; fixed width 7 is slower than plain (49.1). Outputs are byte-identical to plain decoding. Derived (assumes the donor's round-cost ratio transfers): about 87 t/s on our engine, so DSpark is parity with the donor's 85.0, not a clear win, and prompt-dependent (65–107).

The executor is single-column everywhere (`decode_step`, `tokens=1` in mix, controller, query, route and the vector products; `kHistory=4`; window rings exactly `window` slots). DSpark needs a multi-column verify (up to 8 rows) with `kHistory` ≥ width+3, rings of window+8 slots, tap capture at visits 5/23/41/48, and no rollback machinery (everything is position-indexed and overwritten). Batched prefill needs the same multi-row executor. Token-by-token prefill runs at decode speed (about 68 t/s), against the donor's 1173 t/s at pp512: a 2k-token prompt would take about 30 s. That makes the multi-row executor a prerequisite of a usable serve route, not a later perf project.

Revised order: (a) multi-row executor (rows, positions, per-row state indexing; prefill first, verify second); (b) tokenizer, Frontend, OutputSession; (c) Engine genericization; (d) Program on the multi-row executor; (e) serve smoke; (f) DSpark inside Program.
