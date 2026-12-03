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
