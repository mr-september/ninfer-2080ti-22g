# M6 — Inkling-2-Mini through the public Engine (scoping, 2026-12-04)

Today the family runs only through `apps/logit_compare/inkling2_ppl.cpp` and a decode driver on `execution::Executor`. `registry.cpp` resolves `Inkling2LoopForCausalLM`, `construct_model` has no route, and `engine.cpp` hard-codes `qwen::Frontend` / `qwen::PreparedPrompt`.

## Scope, batch 1 first
Supply `inkling2::RuntimeTypes`: Model, Parameters, Profile, Startup (`supports_graph=false`, one Resident placement, rejects concurrency above 1, vision, speculative), SequencePlanner (linear KV curve), single-lane SequenceHandle/ExecutionUnit, Program (token-loop prefill over `decode_step`, sampler on the bf16 logits, commit/abort/finish), Frontend. Deferred: context/prefix cache, preemption, vision, DSpark, grammar masks, CausalScoring (ppl app keeps using the executor), tool calls.

## Frontend facts
The artifact already stores tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json (verify with the reader). Gaps: the Qwen tokenizer hard-requires the Qwen split pattern, Inkling needs an o200k-style Split plus ByteLevel; the template uses `namespace`, `dictsort`, `tojson(sort_keys)`, `{% generation %}`, support unverified. Output is token-level messages ending `<|end_message|>`: thinking `<|message_model|><|content_thinking|>`, text `<|content_text|>`, tool `NAME<|content_invoke_tool_json|>`; stop `<|content_model_end_sampling|>` (200006); template default `reasoning_effort` 0.9.

## Stages (one concern each, ~3.5-4k lines)
1. Model/Parameters/Profile/Startup skeleton, loader out of the ppl app; ppl 6.3168 unchanged. 2. o200k splitter + tokenizer parameterization; golden tokens vs HF. 3. Inkling Frontend (template, special tokens, effort); render equality vs transformers. 4. OutputSession channel state machine. 5. Engine genericization (Frontend/PreparedPrompt via Types, `if constexpr` cache gating); Qwen behavior-preserving gates apply. 6. Program + Startup.plan; greedy CLI equals the decode driver. 7. Enable in `construct_model`, CLI and server smoke. 8. Tool calls.

## Decisions (recommendation first)
Separate `inkling2::Frontend`, sharing only Tokenizer internals, Jinja engine and public types; `if constexpr` cache gating over ~30 stub methods; fixed-size linear KV with small default max_context (32k); token-by-token prefill first; map the public thinking option to `reasoning_effort`; keep the executor's private graph and ignore engine graph calibration.
