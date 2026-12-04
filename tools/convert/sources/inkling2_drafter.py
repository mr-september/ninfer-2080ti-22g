"""The DSpark drafter of Inkling-2-Mini presented under the tensor names `inkling2.py` reads.

Two sources give the same names (llama.cpp's `dflash` architecture) and the same `config`:
`Inkling2Drafter`, the release's `mtp.safetensors` (BF16; its matrices leave as GGML blocks of the
chosen tier, Q8_0 by default, vectors stay values), and `GgufDrafter`, a llama.cpp `dflash` GGUF
(Q8_0 matrices as stored). `config` is the `dspark` component's record without the checks against
the text model, which `inkling2.dspark_config` makes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .gguf import GGUFSource
from .inkling2_pack import block_source
from .logical import LogicalSource
from .safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "Inkling2DSpark"

# release name -> (dflash GGUF name, is a matrix of the drafter blocks)
_GLOBAL = {
    "fuse_weight": ("dspark_fuse.weight", False),
    "mask_embed": ("mask_embd.weight", False),
    "norm.weight": ("output_norm.weight", False),
    "markov_head.dflare_norm.weight": ("dspark_norm.weight", False),
    "markov_head.markov_w1.weight": ("markov_w1.weight", False),
    "markov_head.rnn_proj.weight": ("joint_proj.weight", False),
    "markov_head.rnn_proj.bias": ("joint_proj.bias", False),
    "markov_head.hidden_out.weight": ("dspark_hidden_out.weight", False),
    "markov_head.hidden_out.bias": ("dspark_hidden_out.bias", False),
}
_LAYER = {
    "dflare_norm.weight": ("dflare_norm.weight", False),
    "input_layernorm.weight": ("attn_norm.weight", False),
    "post_attention_layernorm.weight": ("ffn_norm.weight", False),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", False),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", False),
    "self_attn.k_norm_ctx.weight": ("attn_k_ctx_norm.weight", False),
    "self_attn.q_proj.weight": ("attn_q.weight", True),
    "self_attn.k_proj.weight": ("attn_k.weight", True),
    "self_attn.v_proj.weight": ("attn_v.weight", True),
    "self_attn.o_proj.weight": ("attn_output.weight", True),
    "self_attn.k_proj_ctx.weight": ("attn_k_ctx.weight", True),
    "self_attn.v_proj_ctx.weight": ("attn_v_ctx.weight", True),
    "mlp.gate_proj.weight": ("ffn_gate.weight", True),
    "mlp.up_proj.weight": ("ffn_up.weight", True),
    "mlp.down_proj.weight": ("ffn_down.weight", True),
}
_GEOMETRY = ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
             "intermediate_size", "block_size", "markov_rank")


def _integer(value, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label}: expected a positive integer")
    return value


def _config(geometry: dict, rope_theta: float, eps: float, sliding: int, local: list[bool],
            targets: list[int]) -> dict:
    out = {"architectures": [ARCHITECTURE], "model_type": "inkling2_dspark"}
    for key in _GEOMETRY:
        out[key] = _integer(geometry[key], key)
    out["sliding_window_size"] = _integer(sliding, "sliding_window_size")
    out["rope_theta"] = float(np.float32(rope_theta))  # as binary32, which the kernels read
    out["rms_norm_eps"] = float(np.float32(eps))
    if len(local) != out["num_hidden_layers"]:
        raise ValueError("the drafter's layer kinds must name every layer")
    out["layer_types"] = ["sliding_attention" if kind else "full_attention" for kind in local]
    out["target_layer_ids"] = [int(t) for t in targets]
    if out["num_attention_heads"] % out["num_key_value_heads"]:
        raise ValueError("drafter query heads must be a multiple of its key/value heads")
    return out


class Inkling2Drafter:
    """The release's `mtp.safetensors`; its config.json (`mtp_config`) sits beside it."""

    def __init__(self, path: str | Path, tier: str = "q8_0"):
        self.path = Path(path)
        self.store = SafetensorsSource(self.path)
        raw = self.store.config.get("mtp_config")
        if not isinstance(raw, dict) or raw.get("markov_head_type") != "rnn_hidden":
            raise ValueError(f"{self.path}: config.json has no mtp_config with a recurrent Markov head")
        if raw.get("q_bias") or raw.get("o_bias"):
            raise ValueError("the drafter has biases")
        local = raw.get("local_layer_ids")
        layers = _integer(raw.get("num_hidden_layers"), "mtp_config.num_hidden_layers")
        if not isinstance(local, list) or any(type(i) is not int or not 0 <= i < layers for i in local):
            raise ValueError("mtp_config.local_layer_ids must be drafter layer indices")
        self.hidden_size = _integer(raw.get("hidden_size"), "mtp_config.hidden_size")
        self.config = _config(raw, raw["rope_theta"], raw["rms_norm_eps"], raw["sliding_window_size"],
                              [i in local for i in range(layers)], raw["target_layer_ids"])
        self.tier = tier
        self.tensors: dict[str, LogicalSource] = {}
        consumed = set()

        def add(name: str, gguf: str, matrix: bool) -> None:
            consumed.add(name)
            source = tensor_source(self.store, name, self.store.describe(name).shape)
            self.tensors[gguf] = block_source(source, tier) if matrix else source

        for name, (gguf, matrix) in _GLOBAL.items():
            add(name, gguf, matrix)
        for layer in range(layers):
            for suffix, (gguf, matrix) in _LAYER.items():
                add(f"layers.{layer}.{suffix}", f"blk.{layer}.{gguf}", matrix)
        unmapped = sorted(set(self.store.weight_map) - consumed)
        if unmapped:
            raise ValueError("drafter tensors with no mapping: " + ", ".join(unmapped[:8]))

    def tensor(self, name: str) -> LogicalSource:
        if name not in self.tensors:
            raise ValueError(f"{self.path}: no tensor {name}")
        return self.tensors[name]

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Inkling2Drafter":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class GgufDrafter:
    """A llama.cpp `dflash` GGUF of the drafter."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.store = GGUFSource(self.path)
        kv, f = self.store.metadata, "dflash."
        if kv.get("general.architecture") != "dflash":
            raise ValueError(f"{self.path}: expected the release's DSpark drafter (dflash) GGUF")
        for key, want in (("attention.causal", False), ("has_confidence_head", False),
                          ("sample_from_anchor", False)):
            if kv.get(f + key) != want:
                raise ValueError(f"{self.path}: {f + key} is {kv.get(f + key)!r}, expected {want!r}")
        self.hidden_size = kv[f + "embedding_length"]
        geometry = {"num_hidden_layers": kv[f + "block_count"],
                    "num_attention_heads": kv[f + "attention.head_count"],
                    "num_key_value_heads": kv[f + "attention.head_count_kv"],
                    "head_dim": kv[f + "attention.key_length"],
                    "intermediate_size": kv[f + "feed_forward_length"],
                    "block_size": kv[f + "block_size"], "markov_rank": kv[f + "dspark.markov_rank"]}
        if kv[f + "attention.value_length"] != geometry["head_dim"]:
            raise ValueError("the drafter's key and value widths differ")
        self.config = _config(geometry, kv[f + "rope.freq_base"],
                              kv[f + "attention.layer_norm_rms_epsilon"],
                              kv[f + "attention.sliding_window"],
                              [bool(v) for v in kv[f + "attention.sliding_window_pattern"]],
                              list(kv[f + "target_layers"]))

    def tensor(self, name: str) -> LogicalSource:
        return self.store.tensor(name)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "GgufDrafter":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def open_drafter(path: str | Path, tier: str = "q8_0"):
    """A `.gguf` file is a llama.cpp dflash GGUF; anything else is the release's safetensors."""
    if Path(path).suffix == ".gguf":
        if tier != "q8_0":
            raise ValueError("a GGUF drafter keeps its stored blocks; --tier drafter applies to the release's safetensors")
        return GgufDrafter(path)
    return Inkling2Drafter(path, tier)
