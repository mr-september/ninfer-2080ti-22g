# M2 reference server and evidence (closed 2026-11-24)

FP32 torch mirror of the Inkling-2-Mini decode math — the oracle used to root-cause the
M2 anchored-parity failure. Conclusion (full record: `../m0/parity/README.md` parity
contract): the miss is greedy-trajectory
chaos (FP32 matmul tiling ~1e-7, amplified ~2.5x per visit x 48 visits), not a math
bug; the mirror reproduces the donor int8 server bit-for-bit once it mirrors the
engine's Int8G64 full-layer KV coding (`INK2_KV_CODING=int8`, the default here).

Canonical files:
- `reference.py` — the mirror server (port 8193), with the int8-coding fix.
- `m2_results.json`, `m2_anchored*.json` — probe outcomes (F16 and int8 mirrors both
  miss at step 0 on long anchors; length bisect matches the int8 server at 28-32 tokens).
- The probe and run scripts of the session (`run_m2`, `m2_bisect2`, `probe_*`) were deleted 2026-12-05:
  they loaded the Unbound v2 GGUF, which is gone; their outputs are the files above and below.
- `inkling2_vision.py` — the float64 reference of the vision tower the model card cites.
- `traces/` — per-layer trace dumps from the root-cause session (port vs donor F16 and
  int8-KV servers), kept for durability.
- `m2_bisect.log`, `inv_dbg.txt`, `expert7.pt` —
  raw session logs kept as experiment evidence; do not prune.
