"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class Fp8BlockFormat:
    """E4M3FN weights with one BF16 multiplier per 128-by-128 block."""

    name: str
    block_rows: int = 128
    block_columns: int = 128


@dataclass(frozen=True, slots=True)
class Nf4Format:
    """Fixed NF4 codebook, K16 E4M3FN scales and an FP32 divisor."""

    name: str
    group_size: int = 16


@dataclass(frozen=True, slots=True)
class GgufBlockFormat:
    """GGML block-coded weights: inline super-blocks along the contiguous axis.

    Geometry mirrors ``gguf_block_shape()`` in ``src/core/qtype.h`` (the engine is
    the source of truth): each block covers ``elements_per_block`` values in
    ``block_bytes`` bytes with scales inline. Names match ``src/artifact/formats.cpp``.
    """

    name: str
    elements_per_block: int
    block_bytes: int


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Fp8RowFormat
    | Fp8BlockFormat
    | Nf4Format
    | GgufBlockFormat
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)

Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -127, 127)
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")
FP8_E4M3FN_BLOCK128X128_BF16 = Fp8BlockFormat("fp8_e4m3fn_block128x128_bf16")
NF4_G16_E4M3FN = Nf4Format("nf4_g16_e4m3fn")
NF4_CODEBOOK_WORDS = (
    0xBF800000,
    0xBF3239B1,
    0xBF066B30,
    0xBECA32A0,
    0xBE91A24D,
    0xBE3D353F,
    0xBDBA7871,
    0x00000000,
    0x3DA2FAFF,
    0x3E24CAE3,
    0x3E7C04DD,
    0x3EAD033A,
    0x3EE1A4B8,
    0x3F1007AB,
    0x3F3913B3,
    0x3F800000,
)
NF4_CODEBOOK = tuple(
    struct.unpack("<f", struct.pack("<I", w))[0] for w in NF4_CODEBOOK_WORDS
)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, INT32)})
QUANT_FORMATS = MappingProxyType(
    {item.name: item for item in (Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, Q8_G32_FP16)}
)
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16.name: FP8_E4M3FN_ROW_BF16})
FP8_BLOCK_FORMATS = MappingProxyType(
    {FP8_E4M3FN_BLOCK128X128_BF16.name: FP8_E4M3FN_BLOCK128X128_BF16}
)
NF4_FORMATS = MappingProxyType({NF4_G16_E4M3FN.name: NF4_G16_E4M3FN})
GGUF_Q4_0 = GgufBlockFormat("gguf_q4_0", 32, 18)
GGUF_Q5_0 = GgufBlockFormat("gguf_q5_0", 32, 22)
GGUF_Q8_0 = GgufBlockFormat("gguf_q8_0", 32, 34)
GGUF_Q2_0 = GgufBlockFormat("gguf_q2_0", 64, 18)
GGUF_Q2_K = GgufBlockFormat("gguf_q2_k", 256, 84)
GGUF_Q3_K = GgufBlockFormat("gguf_q3_k", 256, 110)
GGUF_Q4_K = GgufBlockFormat("gguf_q4_k", 256, 144)
GGUF_Q5_K = GgufBlockFormat("gguf_q5_k", 256, 176)
GGUF_Q6_K = GgufBlockFormat("gguf_q6_k", 256, 210)
GGUF_MXFP4 = GgufBlockFormat("gguf_mxfp4", 32, 17)
GGUF_NVFP4 = GgufBlockFormat("gguf_nvfp4", 64, 36)
GGUF_BLOCK_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (
            GGUF_Q4_0,
            GGUF_Q5_0,
            GGUF_Q8_0,
            GGUF_Q2_0,
            GGUF_Q2_K,
            GGUF_Q3_K,
            GGUF_Q4_K,
            GGUF_Q5_K,
            GGUF_Q6_K,
            GGUF_MXFP4,
            GGUF_NVFP4,
        )
    }
)
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **FP8_ROW_FORMATS,
        **FP8_BLOCK_FORMATS,
        **NF4_FORMATS,
        **GGUF_BLOCK_FORMATS,
    }
)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "FP8_E4M3FN_ROW_BF16",
    "FP8_E4M3FN_BLOCK128X128_BF16",
    "NF4_G16_E4M3FN",
    "NF4_CODEBOOK_WORDS",
    "NF4_CODEBOOK",
    "NF4_FORMATS",
    "Nf4Format",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "FP8_ROW_FORMATS",
    "FP8_BLOCK_FORMATS",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Fp8RowFormat",
    "Fp8BlockFormat",
    "NumericFormat",
    "get_format",
    "decode_e4m3fn_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_positive_fp32_word",
]
