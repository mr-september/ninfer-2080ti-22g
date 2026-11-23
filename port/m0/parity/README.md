# Inkling-2-Mini parity harness — server side (M0)

Reference server: `http://127.0.0.1:8191/v1`, model id `inkling-2-mini` (NInfer).
This directory is the SERVER-SIDE half of the parity harness: it pins the reference behavior so a future C++ port can be checked against it.

## Files
- `CAPABILITIES.md` — what the server supports (token ids NOT returned; echo works; no logprobs).
- `corpus.jsonl` — 60,000 token IDs (one JSON object per line: `{"i": n, "id": token_id}`), from `<path>` (real corpus, reused for continuity). sha256: `9ff6aa603cb6958b70d3bf097e95aafc0b7eef13cd5c6d347319476c75282c57`.
- `prompts.json` — 20 short prompts (factual/code/math/instruction-following/multilingual), temperature 0.
- `reference_baseline.json` — greedy 64-token continuation per prompt, captured 2026-11-23.
- `build_corpus.py`, `run_baseline.py` — reproducible builders.

## Contract for the port
- Input: token IDs (from the HF tokenizer at `<path>`, `add_special_tokens=False`) — reference IDs, not server-internal IDs (the server returns none; re-tokenized boundaries can differ from the server's actual segmentation).
- Output: greedy continuation TEXT (temperature 0, max_tokens 64). Comparison is on decoded text first; re-tokenized token IDs are a convenience view, not authoritative.
- These continuations are behavioral evidence (a smoke test), not numerical qualification. They establish gross behavioral agreement; they cannot establish mathematical correctness.

## First-divergent-token report format
```
prompt_id: <id>
first_divergent_token_index: <k>   # 0-based index into continuation
reference_id: <int>
port_id: <int>
prefix_match_length: <k>
```
If the port diverges at token k, all tokens before k must match; tokens after k are reported but not required to match.

## How to re-run
```
<path> run_baseline.py   # re-capture baseline (server must be up)
<path> build_corpus.py   # rebuild corpus (deterministic)
```

## What "matched effective weights" means
Two weight sets match when their **decoded tensor values are equal** (element-wise, after dequantization to a common FP type), independent of any generated output. Greedy agreement neither defines nor proves weight matching. Because this port requantizes the source GGUF into groupwise-int formats, effective weights differ from the server's by construction; exact numerical comparisons therefore require a reference with demonstrably matched effective weights and identical token inputs (e.g. a FP32 torch reference fed the same decoded values). The port's numerical qualification is the repository's own route — independent mathematical references per Op plus perplexity on the pinned corpus; the 20-prompt baseline stays a behavioral smoke test.

## Known limitations
- No per-token logprobs from the server (NInfer does not provide them); `logprobs` in baseline entries is null.
- Token IDs are derived by re-tokenizing echo text with the HF tokenizer, not from server-internal tokenization.
- Corpus is the first 60,000 tokens of the source file (not a stratified sample).
