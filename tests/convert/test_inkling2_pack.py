from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools.convert.inkling2 import _Builder
from tools.convert.model import Model
from tools.convert.quantization.ggml_blocks import nvfp4_blocks, q8_0_blocks
from tools.convert.sources.inkling2_pack import Inkling2Pack, _expert_source, _scale_source, resolve_tiers
from tools.convert.sources.logical import array_source

PACK = Path(os.environ.get("NINFER_INKLING2_PACK", "Inkling-2-Mini-pack-not-set"))


class FakeStore:
    path = "fake"

    def __init__(self, **tensors):
        self.t = tensors

    def describe(self, name):
        value = self.t[name]
        return SimpleNamespace(dtype="U8" if value.dtype is torch.uint8 else "F32", shape=tuple(value.shape))

    def read_flat(self, name, begin=0, end=None):
        return self.t[name].reshape(-1)[begin:end]


def test_nvfp4_nibbles_follow_ggml_block_order():
    # ggml: sub-block value j (j < 8) is the low nibble of byte j, j >= 8 the high nibble of byte j - 8;
    # the checkpoint packs value 2i low, 2i + 1 high in byte i.
    values = torch.arange(64, dtype=torch.uint8).reshape(1, 64) % 16
    codes = (values[:, 0::2] | (values[:, 1::2] << 4)).to(torch.uint8)
    scales = torch.tensor([[1, 2, 3, 4]], dtype=torch.uint8)
    block = nvfp4_blocks(codes, scales)[0]
    assert block[:4].tolist() == [1, 2, 3, 4] and block.numel() == 36
    decoded = torch.empty(64, dtype=torch.uint8)
    for s in range(4):
        qs = block[4 + 8 * s : 12 + 8 * s]
        decoded[16 * s : 16 * s + 8] = qs & 15
        decoded[16 * s + 8 : 16 * s + 16] = qs >> 4
    assert torch.equal(decoded, values[0])
    with pytest.raises(ValueError, match="NaN"):
        nvfp4_blocks(codes, torch.tensor([[1, 2, 3, 0x7F]], dtype=torch.uint8))
    with pytest.raises(ValueError, match="sign"):
        nvfp4_blocks(codes, torch.tensor([[1, 2, 3, 0x81]], dtype=torch.uint8))


def test_w13_rows_leave_as_gate_then_up_per_expert():
    experts, ff, h = 2, 2, 64
    rows = 2 * ff
    scales = (torch.arange(experts * rows, dtype=torch.uint8) + 1).reshape(experts, rows, 1).expand(-1, -1, h // 16)
    store = FakeStore(
        **{
            "model.llm.layers.0.mlp.experts.w13_weight": torch.zeros(experts, rows, h // 2, dtype=torch.uint8),
            "model.llm.layers.0.mlp.experts.w13_weight_scale": scales.contiguous(),
        }
    )
    source = _expert_source(store, 0, "w13", rows, h, experts, "q8_0_pow2")
    blocks = source.read_encoded(0, experts * rows).codes
    # pack row r of expert e carries scale byte e * rows + r + 1; gate = even rows, up = odd rows
    expected = [e * rows + r + 1 for e in range(experts) for r in (0, 2, 1, 3)]
    assert blocks[:, 0].tolist() == expected
    assert source.read_encoded(1, 3).codes[:, 0].tolist() == expected[1:3]  # spans an expert boundary


def test_pow2_q8_0_scale_is_exact_and_rounding_is_ggml_roundf():
    block = torch.zeros(1, 32)
    block[0, :4] = torch.tensor([448.0, 32.0, -36.0, 4.0]) * 2.0**-9  # E4M3 values times a UE8M0 step
    out = q8_0_blocks(block, pow2=True)
    d = out[0, :2].view(torch.float16).item()
    assert d == 2.0**-7 and torch.equal(out[0, 2:].view(torch.int8)[:4].float() * d, block[0, :4])
    # d = 127/127 = 1: ggml rounds the ties 2.5, -2.5 away from zero (not to even)
    tie = torch.zeros(1, 32)
    tie[0, :4] = torch.tensor([127.0, 2.5, -2.5, 3.5])
    assert q8_0_blocks(tie)[0, 2:6].view(torch.int8).tolist() == [127, 3, -3, 4]


def test_nvfp4_scale_vector_is_amax_over_denominator_and_rides_as_parameter():
    amax = torch.tensor([2.0, 5.376, 0.5])
    store = FakeStore(
        **{
            "model.llm.layers.0.mlp.experts.w2_weight_amax": amax,
            "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor([2688.0]),
        }
    )
    assert torch.equal(_scale_source(store, 0, "w2", 3).values(), amax / 2688.0)
    experts, h, ff = 3, 64, 64
    tensors = {
        "blk.0.ffn_gate_inp.weight": array_source(torch.zeros(experts, h), "r"),
        "blk.0.exp_probs_b.bias": array_source(torch.zeros(experts), "b"),
        "blk.0.ffn_gate_up_exps.weight": array_source(torch.zeros(experts * 2 * ff, h), "gu"),
        "blk.0.ffn_down_exps.weight": array_source(torch.zeros(experts * h, ff), "d"),
        "blk.0.ffn_gate_up_exps.scale": array_source(torch.ones(experts), "s"),
    }
    model = Model({"text": {"config": {}}})
    _Builder(model, SimpleNamespace(tensors=tensors, tensor=tensors.__getitem__)).moe(
        "text/layers/0/", 0, {"hidden_size": h, "num_experts": experts, "moe_intermediate_size": ff}
    )
    scale = model.parameters["text/layers/0/moe/gate_up_scale"]
    assert scale.shape == (experts,) and scale.direct_format == "fp32"
    assert "text/layers/0/moe/down_scale" not in model.parameters


@pytest.mark.skipif(not PACK.is_dir(), reason="official Inkling-2-Mini checkpoint not present")
def test_official_pack_maps_completely_with_scales_on_nvfp4_layers_only():
    from tools.convert.inkling2 import build_model

    with Inkling2Pack(PACK) as pack:  # raises on any unmapped non-visual checkpoint tensor
        model = build_model(pack, resource_dir=PACK)  # shape-checks every port parameter
    scaled = {int(n.split("/")[2]) for n in model.parameters if n.endswith("/moe/gate_up_scale")}
    assert scaled == set(range(20))
    assert model.parameters["text/token_embedding"].shape == (200058, 2304)
    # the cut is the pack's own unpadded_vocab_size (config.json vocab_size is the padded 201024)
    assert model.config["unpadded_vocab_size"] == 200058 == model.config["vocab_size"]


@pytest.mark.skipif(not PACK.is_dir(), reason="official Inkling-2-Mini checkpoint not present")
def test_official_pack_vision_component_adds_the_tower_and_leaves_the_text_parameters_alone():
    from tools.convert.inkling2 import build_model

    with Inkling2Pack(PACK) as pack:  # every checkpoint tensor, the tower's included, must be mapped
        plain = build_model(pack, resource_dir=PACK)
        with_vision = build_model(pack, resource_dir=PACK, vision=True)
    assert list(with_vision.parameters)[: len(plain.parameters)] == list(plain.parameters)
    tower = {n: p for n, p in with_vision.parameters.items() if n.startswith("vision/")}
    assert len(tower) == 422 and all(p.residency == "vision" and not p.projection for p in tower.values())
    config = with_vision.components["vision"]["config"]
    assert (config["hidden_size"], config["num_hidden_layers"], config["intermediate_size"]) == (1024, 23, 4096)
    assert config["image_token"] == "<|unused_200054|>" and with_vision.components["vision"]["target"] == "text"
    assert tower["vision/patch_embedding"].shape == (1024, 1200) and tower["vision/patch_embedding"].direct_format == "bf16"
    assert tower["vision/positions"].shape == (1024, 1024) and tower["vision/positions"].direct_format == "fp32"
    assert tower["vision/projector/up"].shape == (4096, 4096) and tower["vision/projector/out"].shape == (2304, 4096)
    assert tower["vision/layers/22/attention_scale"].shape == (1024,)
    assert "vision" not in plain.components


def test_tier_table_defaults_are_the_baseline_and_bad_choices_raise():
    assert resolve_tiers() == {
        "attention": "q8_0",
        "head": "q8_0",
        "embedding": "q8_g32_fp16",
        "coda_gate_up": "q8_0_pow2",
        "coda_down": "q8_0_pow2",
    }
    assert resolve_tiers({"attention": "q6_k", "coda_down": "q4_0"})["attention"] == "q6_k"
    with pytest.raises(ValueError, match="unknown tier"):
        resolve_tiers({"experts": "q4_0"})
    with pytest.raises(ValueError, match="allowed"):
        resolve_tiers({"embedding": "q4_g64_fp16"})  # ops::embedding cannot gather Q4


def test_mxfp8_coda_tier_selects_the_block_type_and_k_quants_fail_before_any_read():
    experts, rows, h = 2, 4, 256
    store = FakeStore(
        **{
            "model.llm.layers.20.mlp.experts.w13_weight": torch.zeros(experts, rows, h, dtype=torch.uint8),
            "model.llm.layers.20.mlp.experts.w13_weight_scale": torch.full((experts, rows, h // 32), 127, dtype=torch.uint8),
        }
    )
    store.describe = lambda name: SimpleNamespace(dtype="F8_E4M3", shape=())
    source = _expert_source(store, 20, "w13", rows, h, experts, "q4_0")
    assert source.encoded_format == "gguf_q4_0"
    assert source.read_encoded(0, experts * rows).codes.shape == (experts * rows, h // 32 * 18)
    # the down bank's K = 1152 is 4.5 super-blocks: raised at construction, not at the first chunk
    with pytest.raises(ValueError, match="divisible by 256, got K=1152"):
        _expert_source(store, 20, "w2", 4, 1152, experts, "q4_k")


@pytest.mark.skipif(not PACK.is_dir(), reason="official Inkling-2-Mini checkpoint not present")
def test_recipe_follows_the_tier_table_on_the_official_pack():
    from tools.convert.inkling2 import build_model
    from tools.convert.official_recipes import inkling_2_mini_gguf_blocks
    from tools.convert.recipe import Recipe

    tiers = {"attention": "q6_k", "head": "q4_k", "embedding": "q6_g64_fp16", "coda_gate_up": "q4_k", "coda_down": "q4_0"}
    with Inkling2Pack(PACK, tiers) as pack:
        model = build_model(pack, resource_dir=PACK)
        recipe = Recipe(model)
        inkling_2_mini_gguf_blocks(model, recipe, {"tiers": pack.tiers})
    chosen = {name: recipe.selections[name][0].format for name in recipe.selections}
    assert chosen["text/token_embedding"] == "q6_g64_fp16" and chosen["text/output_head"] == "gguf_q4_k"
    assert chosen["text/layers/3/attention/query"] == "gguf_q6_k" and chosen["text/layers/23/attention/output"] == "gguf_q6_k"
    assert chosen["text/layers/21/moe/experts/0/gate"] == "gguf_q4_k" and chosen["text/layers/21/moe/experts/9/down"] == "gguf_q4_0"
    assert chosen["text/layers/19/moe/experts/0/gate"] == "gguf_nvfp4" and chosen["text/layers/19/moe/experts/0/down"] == "gguf_nvfp4"
    assert recipe.provenance["tiers"] == tiers
