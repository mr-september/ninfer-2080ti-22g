"""Writes an Inkling-2-Mini --residual-edit file (I2REDIT2) from Unbound's published edit.pt.

    python tools/inkling2_edit_import.py <abliteration/edit.pt> <out.bin>

edit.pt (format inkling-abl-edit/1) bakes a rank-1 edit into attn.wo_ud of layers 4 to 23:
W' = bf16(diag(r)(W + A B^T)), with A B^T close to -s q q^T W for the published output-space
direction q = directions[layer][:, 0] and strength s = strengths[layer]. The runtime attention-output
edit y' = y - s q (q^T y) is that edit without the diag(r) rescale and without the small deviation of
B from W^T q (relative 1 to 25 percent of the removed term, largest at layers 4 to 8). Each stored
layer's direction is listed at every visit of that layer (layers 0 to 5, 6 to 17 three times, 18 to
23: visits 0 to 47), because the baked weight is shared by a looped layer's visits.
"""
import struct
import sys

import torch

LAYER_OF_VISIT = list(range(6)) + [6 + i for _ in range(3) for i in range(12)] + list(range(18, 24))
SITE_ATTN_OUT = 1


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    edit = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
    if edit["format"] != "inkling-abl-edit/1":
        raise SystemExit(f"unexpected edit format {edit['format']!r}")
    directions, strengths = edit["directions"], edit["strengths"]
    entries = []
    for visit, layer in enumerate(LAYER_OF_VISIT):
        if layer not in directions:
            continue
        q = directions[layer][:, 0].double()
        q = (q / q.norm()).float().numpy().astype("<f4")
        entries.append((visit, float(strengths[layer]), q))
    hidden = entries[0][2].shape[0]
    with open(sys.argv[2], "wb") as out:
        out.write(b"I2REDIT2" + struct.pack("<II", hidden, len(entries)))
        for visit, scale, q in entries:
            out.write(struct.pack("<IIIff", SITE_ATTN_OUT, 0, visit, scale, 0.0))
            out.write(q.tobytes())
    print(f"wrote {sys.argv[2]}: {len(entries)} attention-output entries, visits {entries[0][0]} to {entries[-1][0]}")


if __name__ == "__main__":
    main()
