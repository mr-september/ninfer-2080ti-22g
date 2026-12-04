from __future__ import annotations

import numpy as np
import pytest
import torch

from tools.convert.quantization.ggml_blocks import BLOCKS, encode_blocks, q8_0_blocks, require_block_k


# Independent decoders written from the ggml block specification (dequantize_row_*), one block at a time.
def _f16(b) -> float:
    return float(np.frombuffer(bytes(b), np.float16)[0])


def _scale_min(j: int, s: np.ndarray) -> tuple[int, int]:
    if j < 4:
        return int(s[j] & 63), int(s[j + 4] & 63)
    return int(s[j + 4] & 15) | (int(s[j - 4] >> 6) << 4), int(s[j + 4] >> 4) | (int(s[j] >> 6) << 4)


def decode_block(name: str, b: np.ndarray) -> np.ndarray:
    f32 = np.float32
    if name == "q8_0":
        return f32(_f16(b[:2])) * b[2:34].view(np.int8).astype(f32)
    if name in ("q4_0", "q5_0"):
        d, out = f32(_f16(b[:2])), np.empty(32, f32)
        qs = b[2:18] if name == "q4_0" else b[6:22]
        qh = 0 if name == "q4_0" else int.from_bytes(bytes(b[2:6]), "little")
        for j in range(16):
            lo, hi = int(qs[j] & 15), int(qs[j] >> 4)
            if name == "q5_0":
                lo |= ((qh >> j) & 1) << 4
                hi |= ((qh >> (j + 16)) & 1) << 4
            out[j], out[j + 16] = d * f32(lo - (8 if name == "q4_0" else 16)), d * f32(hi - (8 if name == "q4_0" else 16))
        return out
    if name in ("q4_k", "q5_k"):
        d, dmin, scales = f32(_f16(b[:2])), f32(_f16(b[2:4])), b[4:16]
        five = name == "q5_k"
        qh, ql = (b[16:48], b[48:176]) if five else (None, b[16:144])
        out, u1, u2, index = np.empty(256, f32), 1, 2, 0
        for j in range(0, 256, 64):
            qs = ql[j // 2 : j // 2 + 32]
            (s1, m1), (s2, m2) = _scale_min(index, scales), _scale_min(index + 1, scales)
            for l in range(32):
                lo, hi = int(qs[l] & 15), int(qs[l] >> 4)
                if five:
                    lo += 16 if qh[l] & u1 else 0
                    hi += 16 if qh[l] & u2 else 0
                out[j + l] = d * s1 * f32(lo) - dmin * m1
                out[j + l + 32] = d * s2 * f32(hi) - dmin * m2
            index += 2
            u1, u2 = u1 << 2, u2 << 2
        return out
    if name == "q6_k":
        ql, qh, sc, d = b[:128], b[128:192], b[192:208].view(np.int8), f32(_f16(b[208:210]))
        out = np.empty(256, f32)
        for half in range(2):
            lo, hi, s = ql[64 * half : 64 * half + 64], qh[32 * half : 32 * half + 32], sc[8 * half : 8 * half + 8]
            for l in range(32):
                i = l // 16
                quad = (
                    (int(lo[l] & 15) | ((int(hi[l] >> 0) & 3) << 4)) - 32,
                    (int(lo[l + 32] & 15) | ((int(hi[l] >> 2) & 3) << 4)) - 32,
                    (int(lo[l] >> 4) | ((int(hi[l] >> 4) & 3) << 4)) - 32,
                    (int(lo[l + 32] >> 4) | ((int(hi[l] >> 6) & 3) << 4)) - 32,
                )
                for part in range(4):
                    out[128 * half + 32 * part + l] = d * f32(s[i + 2 * part]) * f32(quad[part])
        return out
    raise AssertionError(name)


def decode_rows(name: str, blocks: torch.Tensor, rows: int) -> np.ndarray:
    nbytes = BLOCKS[name][1]
    raw = blocks.numpy().reshape(-1, nbytes)
    return np.concatenate([decode_block(name, row) for row in raw]).reshape(rows, -1)


def _rel(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# Layout errors (wrong nibble, high-bit or scale placement) leave a relative error near 1; a correct
# encoder with the ggml search lands near the bound of its bit width on Gaussian data.
@pytest.mark.parametrize("name,bound", [("q4_0", 0.13), ("q5_0", 0.07), ("q4_k", 0.11), ("q5_k", 0.055), ("q6_k", 0.03)])
def test_encoded_blocks_decode_to_a_close_copy_through_the_independent_decoder(name, bound):
    torch.manual_seed(0)
    values = torch.randn(3, 512)
    values[1, :256] *= 40.0  # rows with unequal sub-block ranges exercise scale and min packing
    values[2, 7] = 0.0
    decoded = decode_rows(name, encode_blocks(name, values), 3)
    assert decoded.shape == (3, 512)
    assert _rel(decoded, values.numpy()) < bound
    assert BLOCKS[name][1] * (512 // BLOCKS[name][0]) == encode_blocks(name, values).shape[1]


@pytest.mark.parametrize("name", ["q4_0", "q5_0", "q8_0"])
def test_symmetric_types_reproduce_each_blocks_largest_value_and_bound_the_rest(name):
    # d = max / -(2^(bits-1)) puts the signed maximum on the grid end (to binary16 rounding of d), and
    # every other value lies within one step of its source.
    torch.manual_seed(1)
    values = torch.randn(4, 256) * torch.logspace(-2, 2, 8).repeat_interleave(32)  # blocks of unequal range
    decoded = decode_rows(name, encode_blocks(name, values), 4).reshape(-1, 32)
    blocks = values.numpy().reshape(-1, 32)
    peak = np.abs(blocks).argmax(-1)
    rows = np.arange(len(blocks))
    assert np.allclose(decoded[rows, peak], blocks[rows, peak], rtol=2e-3)
    step = np.abs(blocks[rows, peak]) / {"q4_0": 8, "q5_0": 16, "q8_0": 127}[name]
    assert (np.abs(decoded - blocks) <= 1.01 * step[:, None]).all()


def test_pow2_q8_0_and_reference_q8_0_share_the_block_layout():
    values = torch.randn(2, 64)
    assert encode_blocks("q8_0", values).equal(q8_0_blocks(values))
    assert decode_rows("q8_0", q8_0_blocks(values, pow2=True), 2).shape == (2, 64)


def test_k_quants_reject_rows_that_are_not_whole_256_blocks():
    # The coda experts' down bank has K = 1152 = 4.5 x 256: only the 32-value types can hold it.
    for name in ("q4_k", "q5_k", "q6_k"):
        with pytest.raises(ValueError, match=r"divisible by 256, got K=1152 \(4\.5 blocks\)"):
            require_block_k(name, 1152)
        with pytest.raises(ValueError, match="divisible by 256"):
            encode_blocks(name, torch.zeros(1, 1152))
    for name in ("q4_0", "q5_0", "q8_0"):
        require_block_k(name, 1152)
        assert encode_blocks(name, torch.zeros(1, 1152)).shape == (1, 36 * BLOCKS[name][1])
    with pytest.raises(ValueError, match="no encoder"):
        require_block_k("q3_k", 256)
