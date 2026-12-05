"""Official Inkling-2-Mini checkpoint presented under the GGUF tensor names `inkling2.py` reads.

`metadata` carries the `inkling2_loop.*` keys of the GGUF path (real values rounded through
binary32 as a GGUF stores them), `tensors` maps GGUF names to logical sources. Layout differences
from the GGUF are resolved here: depthwise convolutions and the static K/V taps become
[channel, tap], the relative-bias table is transposed, the four loop message queries are stacked
per core layer, and the vocabulary is cut to the unpadded rows. Experts are encoded-only sources:
NVFP4 layers (a per-expert scale rides beside the blocks as `blk.N.ffn_{gate_up,down}_exps.scale`)
yield ggml `block_nvfp4`. The other tensors' formats follow TIERS: the MXFP8 (coda) experts, the
dense attention projections and the head yield GGML blocks of the tier's type (defaults:
power-of-two-scaled Q8_0 for the experts, reference Q8_0 for the dense ones); the embedding tier
names the converter format the recipe assigns. Every checkpoint tensor outside `model.visual.`
must be consumed. The vision tower (`model.visual.`) is presented as `vision`, the name each
parameter takes in the artifact's `vision` component (see `_VISION_GLOBAL`, `_VISION_LAYER`) with
its stored format: BF16 matrices, FP32 vectors.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import struct

import torch

from ..quantization.ggml_blocks import BLOCKS, encode_blocks, nvfp4_blocks, q8_0_blocks, require_block_k
from .logical import EncodedRows, LogicalSource, array_source, transpose_source
from .safetensors import SafetensorsSource, tensor_source

_EMPTY = torch.empty(0, dtype=torch.uint8)
_E4M3 = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)

# Tier table: role -> (default, allowed values). Dense and expert tiers name a GGML block type the
# engine's vendored readers execute (K-quants need K divisible by 256; the coda down bank has
# K = 1152 and only takes the 32-value types, which the encoder's K check enforces before any row is
# read). "q8_0_pow2" is Q8_0 with power-of-two scales, exact for the checkpoint's E4M3 x UE8M0 values.
# The embedding is a converter format because ops::embedding gathers only BF16 / Q6_G64_FP16 /
# Q8_G32_FP16 tables.
_DENSE = tuple(BLOCKS)
_CODA = ("q8_0_pow2", *(t for t in _DENSE if t != "q8_0"))
TIERS = {
    "attention": ("q8_0", _DENSE),
    "head": ("q8_0", _DENSE),
    "embedding": ("q8_g32_fp16", ("q8_g32_fp16", "q6_g64_fp16")),
    "coda_gate_up": ("q8_0_pow2", _CODA),
    "coda_down": ("q8_0_pow2", _CODA),
}


def resolve_tiers(choice: dict[str, str] | None = None) -> dict[str, str]:
    """TIERS defaults overridden by `choice`; unknown roles or values raise."""
    chosen = {role: default for role, (default, _) in TIERS.items()}
    for role, value in (choice or {}).items():
        if role not in TIERS:
            raise ValueError(f"unknown tier {role!r}; roles are {sorted(TIERS)}")
        if value not in TIERS[role][1]:
            raise ValueError(f"tier {role}={value!r}; allowed {list(TIERS[role][1])}")
        chosen[role] = value
    return chosen


# pack suffix after `model.llm.layers.N.` -> (GGUF suffix after `blk.N.`, transform, tier role or None)
_LAYER = {
    "attn.wq_du.weight": ("attn_q.weight", None, "attention"),
    "attn.wk_dv.weight": ("attn_k.weight", None, "attention"),
    "attn.wv_dv.weight": ("attn_v.weight", None, "attention"),
    "attn.wr_du.weight": ("attn_rel.weight", None, "attention"),
    "attn.gate_attn.weight": ("attn_gate.weight", None, "attention"),
    "attn.wo_ud.weight": ("attn_output.weight", None, "attention"),
    "attn.attn_sink_proj.weight": ("attn_sink_proj.weight", None, False),
    "attn.q_l2_clip.scale": ("attn_q_clip.weight", None, False),
    "attn.rel_l2_clip.scale": ("attn_rel_clip.weight", None, False),
    "attn.rel_logits_proj.proj": ("attn_rel_bias.weight", "transpose", False),
    "attn.k_sconv.weight": ("attn_k_conv.weight", "conv", False),
    "attn.v_sconv.weight": ("attn_v_conv.weight", "conv", False),
    "attn.k_sconv.static_w": ("attn_k_conv.weight", "flip", False),
    "attn.v_sconv.static_w": ("attn_v_conv.weight", "flip", False),
    "attn.k_sconv.weight_proj": ("attn_k_conv_proj.weight", None, False),
    "attn.v_sconv.weight_proj": ("attn_v_conv_proj.weight", None, False),
    "attn_norm.weight": ("attn_norm.weight", None, False),
    "q_input_norm.weight": ("attn_q_inp_norm.weight", None, False),
    "k_input_norm.weight": ("attn_k_inp_norm.weight", None, False),
    "v_input_norm.weight": ("attn_v_inp_norm.weight", None, False),
    "attn_sconv.weight": ("attn_post_conv.weight", "conv", False),
    "mlp_sconv.weight": ("ffn_post_conv.weight", "conv", False),
    "mlp_norm.weight": ("ffn_norm.weight", None, False),
    "mlp.gate.weight": ("ffn_gate_inp.weight", None, False),
    "mlp.gate.bias": ("exp_probs_b.bias", None, False),
}
for _source, _target in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
    for _part in ("down", "gain", "forget"):
        _LAYER[f"controllers.{_source}.{_part}_weight"] = (
            f"loop_{_target}_ctrl_{_part}.weight",
            None,
            False,
        )
_GLOBAL = {
    "model.llm.embed.weight": ("token_embd.weight", "vocab", False),
    "model.llm.unembed.weight": ("output.weight", "vocab", "head"),
    "model.llm.embed_norm.weight": ("token_embd_norm.weight", None, False),
    "model.llm.norm.weight": ("output_norm.weight", None, False),
    "model.llm.attn_res.output_query": ("output_res_query.weight", None, False),
}


# Vision tower: checkpoint name (after `model.visual.`) -> (artifact parameter, "matrix" or "vector").
# Matrices keep the checkpoint's BF16 values; vectors, the class and position rows and the layer
# scales are exact in FP32. `backbone.embeddings.patch_embedding.weight` is the Linear over a patch's
# (y, x, channel) values (llama.cpp's conv layout is (channel, y, x): its converter permutes them), `position_embedding` the [32 * 32, hidden] rows of a 32 x 32 grid (row y * 32
# + x), `proj_in` / `proj_out` the projector over a 2 x 2 cell's four hidden rows.
_VISION_GLOBAL = {
    "backbone.embeddings.class_embedding": ("vision/class_embedding", "vector"),
    "backbone.embeddings.cls_position_embedding": ("vision/class_position", "vector"),
    "backbone.embeddings.patch_embedding.weight": ("vision/patch_embedding", "matrix"),
    "backbone.embeddings.position_embedding": ("vision/positions", "vector"),
    "backbone.ln_pre.weight": ("vision/pre_norm", "vector"),
    "backbone.ln_pre.bias": ("vision/pre_norm_bias", "vector"),
    "proj_in.weight": ("vision/projector/up", "matrix"),
    "proj_out.weight": ("vision/projector/out", "matrix"),
}
_VISION_LAYER = {
    "ln_1.weight": ("attention_norm", "vector"),
    "ln_1.bias": ("attention_norm_bias", "vector"),
    "self_attn.q_proj.weight": ("attention/query", "matrix"),
    "self_attn.q_proj.bias": ("attention/query_bias", "vector"),
    "self_attn.k_proj.weight": ("attention/key", "matrix"),
    "self_attn.k_proj.bias": ("attention/key_bias", "vector"),
    "self_attn.v_proj.weight": ("attention/value", "matrix"),
    "self_attn.v_proj.bias": ("attention/value_bias", "vector"),
    "self_attn.out_proj.weight": ("attention/output", "matrix"),
    "self_attn.out_proj.bias": ("attention/output_bias", "vector"),
    "ls_1.gamma": ("attention_scale", "vector"),
    "ln_2.weight": ("mlp_norm", "vector"),
    "ln_2.bias": ("mlp_norm_bias", "vector"),
    "mlp.c_fc.weight": ("mlp/up", "matrix"),
    "mlp.c_fc.bias": ("mlp/up_bias", "vector"),
    "mlp.c_proj.weight": ("mlp/down", "matrix"),
    "mlp.c_proj.bias": ("mlp/down_bias", "vector"),
    "ls_2.gamma": ("mlp_scale", "vector"),
}


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def block_source(source: LogicalSource, block: str) -> LogicalSource:
    """GGML blocks of type `block` over a floating-point matrix, imported as `gguf_<block>` rows."""
    require_block_k(block, source.shape[-1])
    name = f"gguf_{block}"

    def encoded(begin: int, end: int) -> EncodedRows:
        return EncodedRows(name, encode_blocks(block, source.rows(begin, end)), _EMPTY)

    return replace(source, read_encoded=encoded, encoded_format=name)


def _expert_source(store, layer: int, which: str, rows: int, k: int, experts: int, coda: str) -> LogicalSource:
    """Encoded-only [experts * rows, k] source; w13 rows leave as per-expert [gate; up]. `coda` is the
    block type of an MXFP8 layer (a TIERS value)."""
    prefix = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    nvfp4 = store.describe(prefix).dtype == "U8"
    if not nvfp4 and coda != "q8_0_pow2":
        require_block_k(coda, k)
    format = "gguf_nvfp4" if nvfp4 else "gguf_q8_0" if coda == "q8_0_pow2" else f"gguf_{coda}"
    cache: list = [None, None]

    def blocks(expert: int) -> torch.Tensor:
        if cache[0] != expert:
            codes_per, scales_per = (rows * k // 2, rows * k // 16) if nvfp4 else (rows * k, rows * k // 32)
            codes = store.read_flat(prefix, expert * codes_per, (expert + 1) * codes_per).view(torch.uint8)
            scales = store.read_flat(prefix + "_scale", expert * scales_per, (expert + 1) * scales_per)
            scales = scales.view(torch.uint8)
            if nvfp4:
                out = nvfp4_blocks(codes.reshape(rows, k // 2), scales.reshape(rows, k // 16))
            else:
                if bool((scales == 255).any()) or bool(((codes & 0x7F) == 0x7F).any()):
                    raise ValueError(f"{prefix}[{expert}]: UE8M0 scale 255 or E4M3 NaN code")
                steps = torch.exp2(scales.to(torch.float32) - 127).reshape(rows, k // 32, 1)
                values = (_E4M3[codes.long()].reshape(rows, k // 32, 32) * steps).reshape(rows, k)
                out = q8_0_blocks(values, pow2=True) if coda == "q8_0_pow2" else encode_blocks(coda, values)
            if which == "w13":  # the checkpoint interleaves gate (even) and up (odd) rows
                out = torch.cat((out[0::2], out[1::2]))
            cache[:] = [expert, out]
        return cache[1]

    def encoded(begin: int, end: int) -> EncodedRows:
        parts = []
        while begin < end:
            expert, row = divmod(begin, rows)
            count = min(end - begin, rows - row)
            parts.append(blocks(expert)[row : row + count])
            begin += count
        return EncodedRows(format, torch.cat(parts), _EMPTY)

    def values(begin: int, end: int) -> torch.Tensor:
        raise ValueError(f"{prefix}: expert sources are encoded-only")

    return LogicalSource(
        (experts * rows, k),
        f"{store.path}:{prefix}",
        values,
        encoded,
        encoded_format=format,
    )


def _scale_source(store, layer: int, which: str, experts: int) -> LogicalSource:
    """Per-expert FP32 amax / outer-scale denominator of an NVFP4 weight."""
    prefix = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"

    def read(begin: int, end: int) -> torch.Tensor:
        amax = store.read_flat(prefix + "_amax", begin, end)
        scale = amax / store.read_flat(prefix + "_outer_scale_denominator")
        if not bool((torch.isfinite(scale) & (scale > 0)).all()):
            raise ValueError(f"{prefix}: amax / denominator is not finite and positive")
        return scale

    return LogicalSource((experts,), f"{store.path}:{prefix}_amax/denominator", read)


class Inkling2Pack:
    def __init__(self, path: str | Path, tiers: dict[str, str] | None = None):
        self.path = Path(path)
        self.tiers = resolve_tiers(tiers)
        self.store = SafetensorsSource(self.path)
        config = self.store.config
        text = config["text_config"]
        if config.get("model_type") != "inkling2_loop" or text.get("model_type") != "inkling2_loop_text":
            raise ValueError(f"{self.path}: not an Inkling-2 loop checkpoint")
        layers, loop = text["num_hidden_layers"], text["loop_config"]
        local = set(text["local_layer_ids"])
        if (text["swa_num_attention_heads"], text["swa_num_key_value_heads"], text["swa_head_dim"]) != (
            text["num_attention_heads"],
            text["num_key_value_heads"],
            text["head_dim"],
        ):
            raise ValueError("this port requires equal head geometry on both attention tiers")
        self.metadata = {
            "general.architecture": "inkling2_loop",
            "tokenizer.ggml.eos_token_id": config["eos_token_id"],
            **{
                f"inkling2_loop.{key}": value
                for key, value in {
                    "block_count": layers,
                    "context_length": text["model_max_length"],
                    "embedding_length": text["hidden_size"],
                    "attention.head_count": [text["num_attention_heads"]] * layers,
                    "attention.head_count_kv": [text["num_key_value_heads"]] * layers,
                    "attention.layer_norm_rms_epsilon": _f32(text["rms_norm_eps"]),
                    "expert_count": text["n_routed_experts"],
                    "expert_used_count": text["num_experts_per_tok"],
                    "attention.key_length": text["head_dim"],
                    "attention.value_length": text["head_dim"],
                    "vocab_size": text["unpadded_vocab_size"],
                    "vocab_size_unpadded": text["unpadded_vocab_size"],
                    "expert_feed_forward_length": text["intermediate_size"],
                    "attention.key_length_swa": text["swa_head_dim"],
                    "rope.dimension_count": 0,
                    "attention.sliding_window": text["sliding_window_size"],
                    "attention.sliding_window_pattern": [i in local for i in range(layers)],
                    "shortconv.l_cache": text["sconv_kernel_size"],
                    "expert_weights_scale": _f32(text["route_scale"]),
                    "activation.situ_beta": _f32(text["mlp_gate_softcap"]),
                    "activation.situ_linear_beta": _f32(text["mlp_up_softcap"]),
                    "attn_res.block_size": text["n_layers_per_attn_res_block"],
                    "final_logit_softcapping": _f32(text["final_logit_softcapping"]),
                    "attention.relative_length": text["d_rel"],
                    "attention.relative_extent": text["rel_extent"],
                    "attention.qk_clip": _f32(text["qk_l2_clip_threshold"]),
                    "attention.relative_clip": _f32(text["rel_l2_clip_threshold"]),
                    "attention.log_scale_floor": text["log_scaling_n_floor"],
                    "attention.log_scale_alpha": _f32(text["log_scaling_alpha"]),
                    "loop.start": loop["core_start"],
                    "loop.end": loop["core_end"],
                    "loop.count": loop["num_passes"],
                    "loop.gate_rank": loop["gate_rank"],
                    "loop.varying": loop["is_varloop"],
                }.items()
            },
        }
        self.tensors: dict[str, LogicalSource] = {}
        self.vision: dict[str, tuple[LogicalSource, str]] = {}
        self._consumed: set[str] = set()
        self._index(text, layers, loop["core_start"], loop["core_end"])
        self._index_vision(config.get("vision_config"))
        unmapped = sorted(name for name in self.store.weight_map if name not in self._consumed)
        if unmapped:
            raise ValueError("checkpoint tensors with no mapping: " + ", ".join(unmapped[:8]))

    def _source(self, name, shape=None, *, source_shape=None) -> LogicalSource:
        self._consumed.add(name)
        info = self.store.describe(name)
        if info.dtype not in ("BF16", "F32"):
            raise ValueError(f"{name}: unexpected dtype {info.dtype}")
        return tensor_source(self.store, name, info.shape if shape is None else shape, source_shape=source_shape)

    def _add(self, gguf: str, source: LogicalSource) -> None:
        if gguf in self.tensors:
            raise ValueError(f"two checkpoint tensors map to {gguf}")
        self.tensors[gguf] = source

    def _index(self, text, layers, core_start, core_end) -> None:
        vocab = text["unpadded_vocab_size"]
        for name, (gguf, how, role) in _GLOBAL.items():
            info = self.store.describe(name)
            source = self._source(name, (vocab, info.shape[1]), source_shape=info.shape) if how else self._source(name)
            self._add(gguf, block_source(source, self.tiers[role]) if role else source)
        for layer in range(layers):
            prefix = f"model.llm.layers.{layer}."
            for suffix, (gguf, how, role) in _LAYER.items():
                name = prefix + suffix
                if not self.store.has(name):
                    continue
                shape = self.store.describe(name).shape
                if how == "conv":
                    source = self._source(name, (shape[0], shape[2]), source_shape=shape)
                elif how == "flip":
                    base = self._source(name)

                    def flipped(begin, end, base=base):
                        return base.values().reshape(base.shape).flip(0).T.contiguous().reshape(-1)[begin:end]

                    source = LogicalSource((shape[1], shape[0]), f"flip({base.label})", flipped)
                elif how == "transpose":
                    source = transpose_source(self._source(name), (1, 0), shape[::-1])
                else:
                    source = self._source(name)
                self._add(f"blk.{layer}.{gguf}", block_source(source, self.tiers[role]) if role else source)
            for query, target in (("attn", "attn"), ("mlp", "ffn")):
                index = layer - (query == "attn")  # attn_queries.i feeds layer i + 1
                name = f"model.llm.attn_res.{query}_queries.{index}"
                if self.store.has(name):
                    self._add(f"blk.{layer}.{target}_res_query.weight", self._source(name))
            if core_start <= layer < core_end:
                self._add(f"blk.{layer}.loop_msg_query.weight", self._message_queries(layer - core_start))
            self._experts(text, layer)

    def _index_vision(self, raw) -> None:
        """The tower's tensors under their artifact names, each checked against vision_config."""
        if not isinstance(raw, dict) or raw.get("model_type") != "inkling2_vision":
            raise ValueError(f"{self.path}: config.json has no inkling2_vision vision_config")
        h, depth = raw["hidden_size"], raw["num_hidden_layers"]
        width = int(round(h * float(raw["mlp_ratio"])))
        patch = 3 * raw["native_patch_size"] ** 2
        merged, big = h * raw["adapter_merge_size"] ** 2, raw["projection_hidden_dim"]
        grid = raw["posemb_grid_size"]
        shapes = {
            "backbone.embeddings.class_embedding": (h,),
            "backbone.embeddings.cls_position_embedding": (h,),
            "backbone.embeddings.patch_embedding.weight": (h, patch),
            "backbone.embeddings.position_embedding": (grid * grid, h),
            "proj_in.weight": (big, merged),
            "proj_out.weight": (raw["text_hidden_size"], big),
        }
        layer_shapes = {
            "self_attn.q_proj.weight": (h, h), "self_attn.k_proj.weight": (h, h),
            "self_attn.v_proj.weight": (h, h), "self_attn.out_proj.weight": (h, h),
            "mlp.c_fc.weight": (width, h), "mlp.c_fc.bias": (width,),
            "mlp.c_proj.weight": (h, width),
        }

        def add(name: str, artifact: str, kind: str, shape: tuple[int, ...] | None) -> None:
            info = self.store.describe("model.visual." + name)
            if info.dtype not in ("BF16", "F32"):
                raise ValueError(f"model.visual.{name}: unexpected dtype {info.dtype}")
            if shape is not None and info.shape != shape:
                raise ValueError(f"model.visual.{name}: shape {info.shape}, expected {shape}")
            if artifact in self.vision:
                raise ValueError(f"two checkpoint tensors map to {artifact}")
            self.vision[artifact] = (self._source("model.visual." + name), kind)

        for name, (artifact, kind) in _VISION_GLOBAL.items():
            add(name, artifact, kind, shapes.get(name, (h,)))
        for layer in range(depth):
            for name, (artifact, kind) in _VISION_LAYER.items():
                add(f"backbone.layers.{layer}.{name}", f"vision/layers/{layer}/{artifact}", kind,
                    layer_shapes.get(name, (h,)))

    def _message_queries(self, step: int) -> LogicalSource:
        """Core layer `step` mixes its q, k, v and mlp messages with these four queries."""
        names = ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries")
        queries, kv = (self._source(name) for name in names)
        stacked = torch.stack(
            (
                queries.rows(2 * step, 2 * step + 1)[0],
                kv.rows(2 * step, 2 * step + 1)[0],
                kv.rows(2 * step + 1, 2 * step + 2)[0],
                queries.rows(2 * step + 1, 2 * step + 2)[0],
            )
        ).to(torch.float32)
        return array_source(stacked, f"message queries of core layer step {step}")

    def _experts(self, text, layer) -> None:
        experts, h, ff = text["n_routed_experts"], text["hidden_size"], text["intermediate_size"]
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        nvfp4 = self.store.describe(prefix + "w13_weight").dtype == "U8"
        for which, rows, k, gguf in (("w13", 2 * ff, h, "gate_up"), ("w2", h, ff, "down")):
            code, scale = self.store.describe(prefix + which + "_weight"), self.store.describe(prefix + which + "_weight_scale")
            width = (k // 2, k // 16) if nvfp4 else (k, k // 32)
            if (code.shape, scale.shape) != ((experts, rows, width[0]), (experts, rows, width[1])):
                raise ValueError(f"{prefix}{which}: unexpected expert shapes {code.shape}, {scale.shape}")
            if (code.dtype, scale.dtype) != (("U8", "F8_E4M3") if nvfp4 else ("F8_E4M3", "U8")):
                raise ValueError(f"{prefix}{which}: unexpected expert dtypes {code.dtype}, {scale.dtype}")
            self._consumed.update((prefix + which + "_weight", prefix + which + "_weight_scale"))
            self._add(f"blk.{layer}.ffn_{gguf}_exps.weight", _expert_source(self.store, layer, which, rows, k, experts, self.tiers["coda_" + gguf]))
            if nvfp4:
                self._consumed.update((prefix + which + "_weight_amax", prefix + which + "_weight_outer_scale_denominator"))
                self._add(f"blk.{layer}.ffn_{gguf}_exps.scale", _scale_source(self.store, layer, which, experts))

    def tensor(self, name: str) -> LogicalSource:
        if name not in self.tensors:
            raise ValueError(f"{self.path}: no tensor {name}")
        return self.tensors[name]

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "Inkling2Pack":
        return self

    def __exit__(self, *args) -> None:
        self.close()
