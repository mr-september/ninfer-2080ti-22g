"""Requant slice arbiter: reference corpus-NLL on a fixed token window, RAW vs TIER-ROUNDTRIPPED.

Purpose: split the port's residual corpus gap (+0.085 nats/token, port 1.979215 vs
donor 1.894692 on the pinned 60K corpus) into
  requant cost   ~ REQUANT_ref - RAW_ref      (paired; artifact-tier choice)
  port residual  ~ port - REQUANT_ref        (engine math on our own artifact)

Arms run in SEPARATE processes (Experts.CACHE is process-global; one process per arm
guarantees no cross-arm cache bleed). Semantics match the PPL runner: one window of
CTX tokens, scored positions = window[1:].

Usage: probe_requant_slice.py <raw|requant> <ids-file> [max_tokens]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402

from reference import Inkling2Reference  # noqa: E402
from tools.convert.quantization.groupwise import quantize_matrix  # noqa: E402
from tools.artifact.formats import get_format  # noqa: E402

GGUF = "E:/AI_Models/LLM/nokeepai/Inkling-2-Mini-Unbound-v2-Q4_K_M.gguf"

# Same tiers/encoder as the artifact (probe_requant_arbiter.py).
TIERS = [
    ("ffn_gate_up_exps.weight", "q4_g64_fp16"),
    ("ffn_down_exps.weight", "q5_g64_fp16"),
    ("attn_output.weight", "q8_g32_fp16"),
    ("attn_rel.weight", "q8_g32_fp16"),
    ("token_embd.weight", "q8_g32_fp16"),
    ("output.weight", "q6_g64_fp16"),
]


def tier_for(name):
    for suffix, fmt in TIERS:
        if name.endswith(suffix):
            return fmt
    return None


def roundtrip(matrix, fmt):
    spec = get_format(fmt)
    n, k = matrix.shape
    q = quantize_matrix(matrix, fmt, device="cpu")
    g = spec.group_size
    out = (q.codes.float().reshape(n, -1, g) * q.scales.float().unsqueeze(-1)).reshape(n, -1)
    return out[:, :k]


class RequantProxy:
    def __init__(self, src, fmt):
        self.src, self.fmt = src, fmt
        self.shape = src.shape

    def values(self, begin=0, end=None):
        flat = self.src.values(begin, end)
        k = self.shape[-1]
        rows = flat.numel() // k
        if rows * k != flat.numel() or begin % k:
            raise ValueError(f"window {begin}:{end} is not row-aligned for {self.name}")
        return roundtrip(flat.reshape(rows, k).float(), self.fmt).reshape(-1)


def patch(store):
    orig = store.tensor

    def tensor(name):
        src = orig(name)
        fmt = tier_for(name)
        if fmt is None:
            return src
        p = RequantProxy(src, fmt)
        p.name = name
        return p

    store.tensor = tensor

mode = sys.argv[1]
ids_file = sys.argv[2]
max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 2048

ids = [int(x) for x in Path(ids_file).read_text(encoding="utf-8").split()][:max_tokens]
print(f"arm={mode} window={len(ids)} tokens", flush=True)

m = Inkling2Reference(GGUF)
if mode == "requant":
    patch(m.store)
m.reset()

total = 0.0
n = 0
logits = m([ids[0]])
for t in ids[1:]:
    lf = logits.detach().float().cpu()
    total += float(torch.logsumexp(lf, dim=-1) - lf[t])
    n += 1
    if n % 128 == 0:
        print(f"  {n} tokens, mean_nll so far {total/n:.4f}", flush=True)
    logits = m([t])

mean = total / n
print(f"ARM {mode}: tokens={n} mean_nll={mean:.6f} ppl={torch.exp(torch.tensor(mean)):.6f}", flush=True)
