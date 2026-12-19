"""Diagram for "Shrinking π0.5's action expert, prologue": the passes the original, pruned and looped experts make
per denoising step, coloured by which stored weights each pass uses. Writes docs/assets/figures/pi05-expert-designs.svg.
    python code/pi05_expert_designs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets" / "figures"
L, KEEP = 18, (5, 11, 17)
BLOCKS = (V.PURPLE, V.TEAL, V.AMBER)
x0, cell, gap, box = V.X0 - 60, 25, 5, 23        # 18 passes from x0, one every 30 units


def row(c: V.Chart, y: float, label: str, fill, note: str):
    c.text(V.LABEL_R - 60, y + box / 2, label, size=V.LABEL, fill=V.INK, weight=700, anchor="end", middle=True)
    for i in range(L):
        x = x0 + i * (cell + gap)
        f = fill(i)
        if f is None:
            c.rect(x, y, cell, box, "none", rx=4, stroke=V.GRID, stroke_width=1.5)
        else:
            c.rect(x, y, cell, box, f, rx=4)
    c.text(x0 + L * (cell + gap) + 14, y + box / 2, note, size=V.NOTE, fill=V.INK, middle=True)


c = V.Chart(250)
c.text(x0, 22, "Passes through the expert per denoising step", size=V.NOTE, middle=True)
row(c, 50, "Original", lambda i: V.SLATE, "311M weights, 18 passes")
row(c, 110, "Pruned", lambda i: V.SLATE if i in KEEP else None, "52M weights, 3 passes")
row(c, 170, "Looped", lambda i: BLOCKS[i % 3], "52M weights, 18 passes")
c.text(x0, 228, "Same colour = same weights. The looped expert reuses 3 blocks, so each is read 6 times per step.",
       size=V.NOTE, middle=True)
c.save(OUT / "pi05-expert-designs.svg")
