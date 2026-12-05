"""Independent reference of Inkling-2-Mini's vision tower over the release's safetensors.

python port/reference/inkling2_vision.py PACK_DIR --patches patches.bin --grid W H --out rows.npy [--emulate-bf16]
python port/reference/inkling2_vision.py PACK_DIR --image FILE --patches-out patches.bin   (preprocessing only)

Written from the architecture, not from the engine's code: the semantics (class row, bilinear resize
of the 32 x 32 position grid, pre-LayerNorm, layer-scaled attention and GELU blocks, 2D rotary heads
over adjacent pairs, 2 x 2 merge, projector) are llama.cpp's inkling2v graph, since the release ships
no modeling code; weights are read straight from the checkpoint by their release names.

Patches are BF16 words [H * W][20 * 20 * 3] (each patch's values by row, column, channel, the
order of the checkpoint's patch projection; patches row by row). Everything is float64 unless --emulate-bf16, which rounds to BF16 at the points where
the engine does (matrix inputs, the rotated Q/K/V, the softmax probabilities, the attended rows, the
GELU outputs, the projector's output) and keeps float64 elsewhere: its residual to the engine is
accumulation order, not precision.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

PATCH, MERGE, THETA = 20, 2, 10000.0


def bf16(x: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even BF16 of float64 values (through float32, as the engine's values are)."""
    return x.to(torch.float32).to(torch.bfloat16).to(torch.float64)


def load(pack: Path) -> tuple[dict, dict]:
    config = json.loads((pack / "config.json").read_text())["vision_config"]
    out = {}
    with safe_open(str(pack / "model-00001-of-00001.safetensors"), framework="pt") as f:
        for name in f.keys():
            if name.startswith("model.visual."):
                out[name[len("model.visual."):]] = f.get_tensor(name).to(torch.float64)
    return config, out


def resize_positions(table: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """[grid, grid, hidden] -> [h * w, hidden], bilinear, half-pixel centres (align_corners=False)."""
    grid = table.shape[0]
    if (w, h) == (grid, grid):
        return table.reshape(grid * grid, -1)
    chw = table.permute(2, 0, 1)[None]
    out = torch.nn.functional.interpolate(chw, size=(h, w), mode="bilinear", align_corners=False)
    return out[0].permute(1, 2, 0).reshape(h * w, -1)


def rotate(t: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """2D rotary over adjacent pairs of each head [rows, heads, D]: pairs i < D/4 by the column
    position, the next D/4 by the row position, frequency theta^(-2 i / (D / 2)) of the pair's index
    within its half."""
    rows, heads, d = t.shape
    quarter = d // 4
    freq = THETA ** (-2.0 * torch.arange(quarter, dtype=torch.float64) / (d // 2))
    angle = torch.cat([px[:, None] * freq, py[:, None] * freq], dim=1)  # [rows, D/2]
    pair = t.reshape(rows, heads, d // 2, 2)
    x, y = pair[..., 0], pair[..., 1]
    c, s = angle.cos()[:, None, :], angle.sin()[:, None, :]
    return torch.stack([x * c - y * s, x * s + y * c], dim=-1).reshape(rows, heads, d)


def tower(config: dict, w: dict, patches: torch.Tensor, grid_w: int, grid_h: int, emulate: bool) -> torch.Tensor:
    r = bf16 if emulate else (lambda x: x)
    h, heads, eps = config["hidden_size"], config["num_attention_heads"], float(config["layer_norm_eps"])
    d = h // heads
    n = grid_w * grid_h
    ln = lambda x, name: torch.nn.functional.layer_norm(x, (h,), w[name + ".weight"], w[name + ".bias"], eps)
    emb = "backbone.embeddings."
    x = r(patches) @ w[emb + "patch_embedding.weight"].T
    grid = config["posemb_grid_size"]
    x = x + resize_positions(w[emb + "position_embedding"].reshape(grid, grid, h), grid_w, grid_h)
    cls = (w[emb + "class_embedding"] + w[emb + "cls_position_embedding"])[None]
    x = ln(torch.cat([cls, x]), "backbone.ln_pre")
    px = torch.cat([torch.zeros(1, dtype=torch.float64), (torch.arange(n) % grid_w + 1).to(torch.float64)])
    py = torch.cat([torch.zeros(1, dtype=torch.float64), (torch.arange(n) // grid_w + 1).to(torch.float64)])
    for i in range(config["num_hidden_layers"]):
        p = f"backbone.layers.{i}."
        a = ln(x, p + "ln_1")
        a = r(a)
        q, k, v = (a @ w[p + f"self_attn.{t}_proj.weight"].T + w[p + f"self_attn.{t}_proj.bias"] for t in "qkv")
        q, k, v = (t.reshape(n + 1, heads, d) for t in (q, k, v))
        q, k = r(rotate(q, px, py)), r(rotate(k, px, py))
        v = r(v)
        scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
        prob = r(torch.softmax(scores, dim=-1))
        o = r(torch.einsum("hqk,khd->qhd", prob, v).reshape(n + 1, h))
        x = x + (o @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]) * w[p + "ls_1.gamma"]
        m = r(ln(x, p + "ln_2"))
        up = m @ w[p + "mlp.c_fc.weight"].T + w[p + "mlp.c_fc.bias"]
        mid = r(torch.nn.functional.gelu(up))
        x = x + (mid @ w[p + "mlp.c_proj.weight"].T + w[p + "mlp.c_proj.bias"]) * w[p + "ls_2.gamma"]
    x = x[1:].reshape(grid_h // MERGE, MERGE, grid_w // MERGE, MERGE, h)  # [Y, dy, X, dx, c]
    cells = r(x.permute(0, 2, 1, 3, 4).reshape(-1, MERGE * MERGE * h))
    mid = r(torch.nn.functional.gelu(cells @ w["proj_in.weight"].T))
    return r(mid @ w["proj_out.weight"].T)


def plan(width: int, height: int, budget: int) -> tuple[int, int]:
    """The pixel size under a budget of merged cells: the image itself, else the cell-aligned size
    with the aspect kept (llama.cpp's calc_size_preserved_ratio, in float32)."""
    align = PATCH * MERGE
    if math.ceil(width / align) * math.ceil(height / align) <= budget:
        return width, height
    f = np.float32
    max_pixels = budget * align * align
    rnd = lambda side: max(align, int(math.floor(float(f(side) / f(align)) + 0.5)) * align)
    w, h = rnd(width), rnd(height)
    if w * h > max_pixels:
        beta = np.sqrt(f(height) * f(width) / f(max_pixels))
        h = max(align, int(np.floor(f(height) / beta / f(align))) * align)
        w = max(align, int(np.floor(f(width) / beta / f(align))) * align)
    return w, h


def image_patches(path: Path, budget: int) -> tuple[np.ndarray, int, int]:
    """BF16 words [grid_h * grid_w][1200] of an image and its grid (W, H): padded on the right and
    bottom to whole cells with the raw value -1, then (x - 127.5) / 127.5 in float32."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    w, h = plan(image.width, image.height, budget)
    if (w, h) != image.size:
        image = image.resize((w, h), Image.Resampling.BICUBIC)
    align = PATCH * MERGE
    pw, ph = -(-w // align) * align, -(-h // align) * align
    raw = np.full((ph, pw, 3), -1.0, dtype=np.float32)
    raw[:h, :w] = np.asarray(image, dtype=np.float32)
    x = (raw - np.float32(127.5)) / np.float32(127.5)
    gh, gw = ph // PATCH, pw // PATCH
    x = x.reshape(gh, PATCH, gw, PATCH, 3).transpose(0, 2, 1, 3, 4).reshape(gh * gw, -1)
    words = (torch.from_numpy(np.ascontiguousarray(x)).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16))
    return words, gw, gh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pack", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--patches", type=Path)
    parser.add_argument("--grid", type=int, nargs=2, metavar=("W", "H"))
    parser.add_argument("--patches-out", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--emulate-bf16", action="store_true")
    args = parser.parse_args()
    if args.image is not None:
        words, gw, gh = image_patches(args.image, args.budget)
        print(f"{args.image}: grid {gw} x {gh} patches")
        if args.patches_out is not None:
            words.astype("<u2").tofile(args.patches_out)
        if args.out is None:
            return
    else:
        words = np.fromfile(args.patches, dtype="<u2").reshape(-1, 3 * PATCH * PATCH)
        gw, gh = args.grid
    patches = torch.from_numpy(words.astype(np.int16)).view(torch.bfloat16).to(torch.float64)
    config, w = load(args.pack)
    rows = tower(config, w, patches, gw, gh, args.emulate_bf16)
    print(f"rows {tuple(rows.shape)}, mean |v| {rows.abs().mean():.6g}")
    if args.out is not None:
        np.save(args.out, rows.numpy())


if __name__ == "__main__":
    main()
