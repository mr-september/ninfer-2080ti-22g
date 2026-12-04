"""GGML block encoders for the Inkling-2 official-pack path.

`q8_0_blocks` follows ggml's `quantize_row_q8_0_ref` (d = amax/127 stored as binary16, quants
`roundf(x * (1/d))` with ties away from zero), or with `pow2=True` rounds d up to a power of two so
that scaled E4M3 x UE8M0 inputs keep their exponent structure. `nvfp4_blocks` permutes the
checkpoint's NVFP4 nibbles into ggml's `block_nvfp4` order without changing any value.
"""

from __future__ import annotations

import torch


def _round_half_away(x: torch.Tensor) -> torch.Tensor:
    whole = torch.trunc(x)
    return whole + torch.sign(x) * ((x - whole).abs() >= 0.5)


def q8_0_blocks(values: torch.Tensor, *, pow2: bool = False) -> torch.Tensor:
    """[rows, k] floats -> [rows, k/32*34] uint8 Q8_0 blocks (binary16 d, then 32 int8)."""
    rows, k = values.shape
    if k % 32:
        raise ValueError(f"Q8_0 rows need K divisible by 32, got {k}")
    x = values.to(torch.float32).reshape(rows, k // 32, 32)
    amax = x.abs().amax(-1, keepdim=True)
    if not bool(torch.isfinite(amax).all()):
        raise ValueError("Q8_0 source contains NaN or infinity")
    d = amax / 127.0
    if pow2:
        mantissa, exponent = torch.frexp(d)
        d = torch.ldexp(torch.ones_like(d), exponent - (mantissa == 0.5).to(exponent.dtype))
        d = torch.where(amax == 0, torch.zeros_like(d), d)
    d16 = d.to(torch.float16)
    if pow2 and not torch.equal(d16.to(torch.float32), d):
        raise ValueError("power-of-two Q8_0 scale is not representable in binary16")
    inverse = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    quants = _round_half_away(x * inverse).clamp(-127, 127).to(torch.int8)
    out = torch.cat((d16.view(torch.uint8).reshape(rows, k // 32, 2), quants.view(torch.uint8)), -1)
    return out.reshape(rows, k // 32 * 34)


def nvfp4_blocks(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Checkpoint NVFP4 rows -> [rows, k/64*36] uint8 ggml `block_nvfp4` bytes.

    codes [rows, k/2]: value 2i in the low nibble of byte i, 2i+1 in the high nibble. scales
    [rows, k/16]: UE4M3 bytes. Per 16-value sub-block ggml pairs value j with value j + 8 in one byte.
    """
    rows, half = codes.shape
    k = 2 * half
    if k % 64 or scales.shape != (rows, k // 16):
        raise ValueError(f"NVFP4 rows need K divisible by 64 with K/16 scales, got {codes.shape}, {scales.shape}")
    if bool(((scales & 0x80) != 0).any()) or bool((scales == 0x7F).any()):
        raise ValueError("NVFP4 block scale with the sign bit set or the NaN code 0x7F")
    nibbles = torch.stack((codes & 15, codes >> 4), -1).reshape(rows, k // 16, 16)
    quants = (nibbles[..., :8] | (nibbles[..., 8:] << 4)).reshape(rows, k // 64, 32)
    blocks = torch.cat((scales.reshape(rows, k // 64, 4), quants), -1)
    return blocks.reshape(rows, k // 64 * 36)


# --- reference encoders without an importance matrix -------------------------------------------
# Written from the published ggml algorithms (quantize_row_q{4_0,5_0,4_K,5_K,6_K}_ref with
# make_qkx2_quants / make_qx_quants), vectorised over blocks in binary32. `nearest_int` is
# round-half-even, as in ggml. They are not bit-exact against llama.cpp output, which also differs
# by the importance matrix and float summation order.

BLOCKS = {  # name -> (values per block, bytes per block), as gguf_block_shape in src/core/qtype.h
    "q4_0": (32, 18),
    "q5_0": (32, 22),
    "q8_0": (32, 34),
    "q4_k": (256, 144),
    "q5_k": (256, 176),
    "q6_k": (256, 210),
}
_CHUNK_VALUES = 1 << 18  # cache-sized: 1.9x the throughput of 1 << 22 on the K-quant search


def require_block_k(name: str, k: int) -> None:
    if name not in BLOCKS:
        raise ValueError(f"no encoder for GGML block type {name!r}; have {sorted(BLOCKS)}")
    elements = BLOCKS[name][0]
    if k % elements:
        raise ValueError(f"{name} rows need K divisible by {elements}, got K={k} ({k / elements:g} blocks)")


def _fp16_bytes(d: torch.Tensor) -> torch.Tensor:
    return d.to(torch.float16).view(torch.uint8).reshape(d.shape[0], 2)


def _safe(x: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
    return torch.where(ok, x, torch.ones_like(x))


def _q4_0_q5_0(x: torch.Tensor, bits: int) -> torch.Tensor:
    n = x.shape[0]
    top = 1 << (bits - 1)  # 8 or 16
    signed_max = x.gather(1, x.abs().argmax(-1, keepdim=True))
    d = signed_max / -float(top)
    inverse = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = torch.floor(x * inverse + (top + 0.5)).clamp(0, 2 * top - 1).to(torch.int64)
    low, high = q[:, :16], q[:, 16:]
    qs = ((low & 15) | ((high & 15) << 4)).to(torch.uint8)
    head = _fp16_bytes(d[:, 0])
    if bits == 4:
        return torch.cat((head, qs), -1)
    shifts = torch.arange(16, dtype=torch.int64)
    qh = (((low >> 4) & 1) << shifts).sum(-1) | (((high >> 4) & 1) << (shifts + 16)).sum(-1)
    qh_bytes = torch.stack([((qh >> (8 * i)) & 255).to(torch.uint8) for i in range(4)], -1)
    return torch.cat((head, qh_bytes, qs), -1)


def _q4_0_blocks(x: torch.Tensor) -> torch.Tensor:
    return _q4_0_q5_0(x, 4)


def _q5_0_blocks(x: torch.Tensor) -> torch.Tensor:
    return _q4_0_q5_0(x, 5)


def _qkx2(x, w, nmax, rmin, rdelta, nstep):
    """ggml make_qkx2_quants (use_mad = false) over rows of x [N, n]; returns scale, -min, levels."""
    mn = torch.clamp(x.amin(-1), max=0.0)
    mx = x.amax(-1)
    sum_w = w.sum(-1)
    sum_x = (w * x).sum(-1)
    flat = mx == mn
    iscale = nmax / _safe(mx - mn, ~flat)
    scale = 1.0 / iscale
    levels = torch.clamp(torch.round(iscale[:, None] * (x - mn[:, None])), 0, nmax)
    diff = scale[:, None] * levels + mn[:, None] - x
    best = (w * diff * diff).sum(-1)
    for step in range(nstep + 1):  # `min` follows the best candidate so far, as in ggml
        span = _safe(mx - mn, ~flat)
        trial = torch.clamp(torch.round(((rmin + rdelta * step + nmax) / span)[:, None] * (x - mn[:, None])), 0, nmax)
        wl = w * trial
        sum_l, sum_l2, sum_xl = wl.sum(-1), (wl * trial).sum(-1), (wl * x).sum(-1)
        det = sum_w * sum_l2 - sum_l * sum_l
        ok = det > 0
        det = _safe(det, ok)
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / det
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det
        clipped = this_min > 0
        this_min = torch.where(clipped, torch.zeros_like(this_min), this_min)
        this_scale = torch.where(clipped, sum_xl / _safe(sum_l2, sum_l2 > 0), this_scale)
        err = this_scale[:, None] * trial + this_min[:, None] - x
        better = ok & ~flat & ((w * err * err).sum(-1) < best)
        levels = torch.where(better[:, None], trial, levels)
        best = torch.where(better, (w * err * err).sum(-1), best)
        scale = torch.where(better, this_scale, scale)
        mn = torch.where(better, this_min, mn)
    return torch.where(flat, torch.zeros_like(scale), scale), -mn, torch.where(flat[:, None], torch.zeros_like(levels), levels)


def _pack_scales_k4(ls: torch.Tensor, lm: torch.Tensor) -> torch.Tensor:
    """6-bit scales and mins of 8 sub-blocks -> ggml's 12 bytes (get_scale_min_k4 layout)."""
    ls, lm = ls.to(torch.int32), lm.to(torch.int32)
    out = torch.cat((ls[:, :4] | ((ls[:, 4:] >> 4) << 6), lm[:, :4] | ((lm[:, 4:] >> 4) << 6), (ls[:, 4:] & 15) | ((lm[:, 4:] & 15) << 4)), -1)
    return out.to(torch.uint8)


def _q4_k_q5_k(x: torch.Tensor, five: bool) -> torch.Tensor:
    n = x.shape[0]
    nmax = 31 if five else 15
    sub = x.reshape(n, 8, 32)
    weights = torch.sqrt((x * x).sum(-1) / 256.0)[:, None, None] + sub.abs()
    scale, minimum, levels = _qkx2(
        sub.reshape(n * 8, 32), weights.reshape(n * 8, 32), nmax, -0.5 if five else -1.0, 0.1, 15 if five else 20
    )
    scale, minimum, levels = scale.reshape(n, 8), minimum.reshape(n, 8), levels.reshape(n, 8, 32)
    max_scale, max_min = scale.amax(-1), minimum.amax(-1)
    inv_scale = torch.where(max_scale > 0, 63.0 / _safe(max_scale, max_scale > 0), torch.zeros_like(max_scale))
    inv_min = torch.where(max_min > 0, 63.0 / _safe(max_min, max_min > 0), torch.zeros_like(max_min))
    ls = torch.round(inv_scale[:, None] * scale).clamp(0, 63)  # ggml clamps only the top
    lm = torch.round(inv_min[:, None] * minimum).clamp(0, 63)
    d16, dmin16 = (max_scale / 63.0).to(torch.float16), (max_min / 63.0).to(torch.float16)
    d = d16.to(torch.float32)[:, None] * ls
    dm = dmin16.to(torch.float32)[:, None] * lm
    requant = torch.clamp(torch.round((sub + dm[..., None]) / _safe(d, d != 0)[..., None]), 0, nmax)
    levels = torch.where((d == 0)[..., None], levels, requant).to(torch.int32)
    header = torch.cat((_fp16_bytes(d16), _fp16_bytes(dmin16), _pack_scales_k4(ls, lm)), -1)
    chunks = levels.reshape(n, 4, 2, 32)  # four 64-value chunks: low half, high half
    low, high = chunks[:, :, 0], chunks[:, :, 1]
    qs = ((low & 15) | ((high & 15) << 4)).to(torch.uint8).reshape(n, 128)
    if not five:
        return torch.cat((header, qs), -1)
    shift = torch.arange(4, dtype=torch.int32)[None, :, None] * 2
    qh = ((((low >> 4) & 1) << shift) | (((high >> 4) & 1) << (shift + 1))).sum(1).to(torch.uint8)
    return torch.cat((header, qh, qs), -1)


def _q4_k_blocks(x: torch.Tensor) -> torch.Tensor:
    return _q4_k_q5_k(x, False)


def _q5_k_blocks(x: torch.Tensor) -> torch.Tensor:
    return _q4_k_q5_k(x, True)


def _q6_k_blocks(x: torch.Tensor) -> torch.Tensor:
    n = x.shape[0]
    g = x.reshape(n * 16, 16)
    signed_max = g.gather(1, g.abs().argmax(-1, keepdim=True))[:, 0]
    dead = signed_max.abs() < 1e-15
    safe_max = _safe(signed_max, ~dead)
    w = g * g  # make_qx_quants rmse_type 1

    def trial(iscale):
        l = torch.clamp(torch.round(iscale[:, None] * g), -32, 31)
        return l, (w * g * l).sum(-1), (w * l * l).sum(-1)

    _, sumlx, suml2 = trial(-32.0 / safe_max)
    scale = torch.where(suml2 > 0, sumlx / _safe(suml2, suml2 > 0), torch.zeros_like(suml2))
    best = scale * sumlx
    for step in range(-9, 10):
        if step == 0:
            continue
        _, sumlx, suml2 = trial(-(32 + 0.1 * step) / safe_max)
        better = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        scale = torch.where(better, sumlx / _safe(suml2, suml2 > 0), scale)
        best = torch.where(better, scale * sumlx, best)
    scale = torch.where(dead, torch.zeros_like(scale), scale).reshape(n, 16)
    max_scale = scale.gather(1, scale.abs().argmax(-1, keepdim=True))[:, 0]
    empty = max_scale.abs() < 1e-15
    iscale = -128.0 / _safe(max_scale, ~empty)
    d16 = torch.where(empty, torch.zeros_like(iscale), 1.0 / iscale).to(torch.float16)
    sc = torch.round(iscale[:, None] * scale).clamp(-128, 127)
    d = d16.to(torch.float32)[:, None] * sc
    xg = x.reshape(n, 16, 16)
    q = torch.where((d == 0)[..., None], torch.zeros_like(xg), torch.round(xg / _safe(d, d != 0)[..., None]))
    q = (q.clamp(-32, 31).to(torch.int32) + 32).reshape(n, 2, 4, 32)
    ql = torch.cat(((q[:, :, 0] & 15) | ((q[:, :, 2] & 15) << 4), (q[:, :, 1] & 15) | ((q[:, :, 3] & 15) << 4)), -1)
    qh = (q[:, :, 0] >> 4) | ((q[:, :, 1] >> 4) << 2) | ((q[:, :, 2] >> 4) << 4) | ((q[:, :, 3] >> 4) << 6)
    return torch.cat(
        (ql.to(torch.uint8).reshape(n, 128), qh.to(torch.uint8).reshape(n, 64), sc.to(torch.int8).view(torch.uint8), _fp16_bytes(d16)), -1
    )


_ENCODERS = {
    "q4_0": _q4_0_blocks,
    "q5_0": _q5_0_blocks,
    "q4_k": _q4_k_blocks,
    "q5_k": _q5_k_blocks,
    "q6_k": _q6_k_blocks,
}


def encode_blocks(name: str, values: torch.Tensor) -> torch.Tensor:
    """[rows, k] floats -> [rows, k/elements*bytes] uint8 GGML blocks of type `name` (no imatrix)."""
    rows, k = values.shape
    require_block_k(name, k)
    if name == "q8_0":
        return q8_0_blocks(values)
    elements, nbytes = BLOCKS[name]
    flat = values.to(torch.float32).reshape(-1, elements)
    if not bool(torch.isfinite(flat).all()):
        raise ValueError(f"{name} source contains NaN or infinity")
    step = max(1, _CHUNK_VALUES // elements)
    out = torch.cat([_ENCODERS[name](flat[i : i + step]) for i in range(0, flat.shape[0], step)])
    return out.reshape(rows, k // elements * nbytes)
