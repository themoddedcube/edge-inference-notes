"""Figures for "Thor's roofline, measured".

Reads data/thor-roofline/{bandwidth,gemm}.csv and writes four hand-built SVGs (code/svg_charts.py, the site's
shared figure style) to docs/assets/figures/. Run from the repository root:
    python code/make_figures.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "thor-roofline"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

DRAM_C, L2_C, FP8_C, SPEC_C = V.PURPLE, V.AMBER, V.PINK, V.LIGHT

# Spec values (NVIDIA): 273 GB/s LPDDR5X and 2,070 TFLOPS sparse FP4.
# Dense FP8 and BF16 are derived: halve per precision step, halve again for sparsity.
SPEC_DRAM_GBS = 273.0
SPEC_FP8_TFLOPS = 2070.0 / 4
SPEC_BF16_TFLOPS = 2070.0 / 8
L2_MIB = 32


def read(name: str) -> list[dict]:
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


bw = read("bandwidth.csv")
gemm = read("gemm.csv")

# Measured roofs: medians of the plateaus.
dram = float(np.median([float(r["median_gbps"]) for r in bw
                        if r["kernel"] == "triad" and int(r["ws_bytes"]) >= 512 << 20]))
l2 = float(np.median([float(r["median_gbps"]) for r in bw
                      if r["kernel"] == "triad" and (16 << 20) <= int(r["ws_bytes"]) <= (32 << 20)]))
bf16 = float(next(r["median_tflops"] for r in gemm if r["precision"] == "bf16" and r["n"] == "8192"))
fp8 = float(np.median([float(r["median_tflops"]) for r in gemm if r["precision"] == "fp8_e4m3"]))


def fig_share_of_spec() -> V.Chart:
    rows = [("DRAM bandwidth", dram / SPEC_DRAM_GBS, DRAM_C),
            ("FP8 dense GEMM", fp8 / SPEC_FP8_TFLOPS, FP8_C),
            ("BF16 dense GEMM", bf16 / SPEC_BF16_TFLOPS, DRAM_C)]
    c = V.Chart(260)
    x = V.lin(0, 100, 250, 900)
    top, row, bar = 24, 58, 36
    bottom = top + row * len(rows) - (row - bar)
    for t in (0, 25, 50, 75, 100):
        c.line(x(t), top - 10, x(t), bottom + 10)
        c.text(x(t), bottom + 34, f"{t}%" if t == 100 else str(t), anchor="middle")
    for k, (name, share, color) in enumerate(rows):
        y = top + k * row
        c.text(x(0) - 14, y + bar / 2 + 5, name, size=V.LABEL, fill=V.INK, weight=700, anchor="end")
        c.rect(x(0), y, x(100) - x(0), bar, V.TRACK)
        c.rect(x(0), y, x(100 * share) - x(0), bar, color)
        c.text(x(100 * share) + 10, y + bar / 2 + 6, f"{100 * share:.0f}%", size=V.VALUE, fill=V.INK, weight=700)
    c.text(x(50), bottom + 66, "Measured, as a share of the spec value", size=V.AXIS, anchor="middle")
    return c


def fig_memory_path() -> V.Chart:
    """Block diagram: the two paths a byte takes to the SMs, with measured rates."""
    c = V.Chart(210)
    y0, h = 50, 110

    def box(x, w, title, sub, color):
        c.rect(x, y0, w, h, color, rx=14, opacity=0.12)
        c.rect(x, y0, w, h, "none", rx=14, stroke=color, stroke_width=2.5)
        c.text(x + w / 2, y0 + 50, title, size=20, fill=V.INK, weight=700, anchor="middle")
        c.text(x + w / 2, y0 + 80, sub, size=V.LABEL, anchor="middle")

    def link(x0, x1, rate, note, color):
        c.arrow(x0, y0 + h / 2, x1, color)
        c.text((x0 + x1) / 2, y0 + h / 2 - 16, rate, size=V.VALUE, fill=V.INK, weight=700, anchor="middle")
        c.text((x0 + x1) / 2, y0 + h / 2 + 30, note, size=V.NOTE, anchor="middle")

    box(20, 240, "DRAM", "128 GB LPDDR5X", DRAM_C)
    box(380, 240, "L2 cache", "32 MiB, shared", L2_C)
    box(740, 240, "20 SMs", "Tensor Cores", FP8_C)
    link(272, 368, f"{dram:.0f} GB/s", "spec 273", DRAM_C)
    link(632, 728, f"{l2:,.0f} GB/s", f"{l2 / dram:.1f}x DRAM", L2_C)
    return c


def fig_working_set() -> V.Chart:
    c = V.Chart(500)
    x0, x1, yt, yb = 110, 960, 70, 410
    x = lambda mib: x0 + (x1 - x0) * (np.log2(mib) - np.log2(0.8)) / (np.log2(5500) - np.log2(0.8))
    y = V.log(150, 3000, yb, yt)
    c.legend([("Triad (2 reads, 1 write)", DRAM_C), ("Copy (1 read, 1 write)", L2_C)])
    c.rect(x0, yt, x(L2_MIB) - x0, yb - yt, L2_C, rx=0, opacity=0.07)
    for t, lab in zip([1, 4, 16, 64, 256, 1024, 4096], ["1 MiB", "4 MiB", "16 MiB", "64 MiB", "256 MiB", "1 GiB", "4 GiB"]):
        c.line(x(t), yt, x(t), yb)
        c.text(x(t), yb + 26, lab, anchor="middle")
    for t, lab in zip([200, 500, 1000, 2000], ["200", "500", "1,000", "2,000"]):
        c.line(x0, y(t), x1, y(t))
        c.text(x0 - 12, y(t) + 5, lab, anchor="end")
    c.line(x(L2_MIB), yt, x(L2_MIB), yb, stroke=V.MUTED, width=1.5, dash="2 4")
    c.text(x(L2_MIB) - 10, yt + 22, "Fits in L2 (32 MiB)", size=V.NOTE, anchor="end")
    c.text(x(L2_MIB) + 10, yt + 22, "Spills to DRAM", size=V.NOTE)
    c.line(x0, y(SPEC_DRAM_GBS), x1, y(SPEC_DRAM_GBS), stroke=V.INK, width=2, dash="6 5")
    c.text(x1, y(SPEC_DRAM_GBS) - 10, "DRAM spec 273 GB/s", size=V.NOTE, fill=V.INK, anchor="end")
    for kern, color in (("triad", DRAM_C), ("copy", L2_C)):
        rows = [r for r in bw if r["kernel"] == kern]
        xs = [x(int(r["ws_bytes"]) / 2**20) for r in rows]
        lo = [y(float(r["p01_gbps"])) for r in rows]
        hi = [y(float(r["p99_gbps"])) for r in rows]
        c.path(list(zip(xs, hi)) + list(zip(xs[::-1], lo[::-1])), stroke=None, fill=color, opacity=0.18)
        pts = [(xi, y(float(r["median_gbps"]))) for xi, r in zip(xs, rows)]
        c.path(pts, color, width=2.5)
        for px, py in pts:
            c.circle(px, py, 4.5, color, ring_width=1.5)
    c.text((x0 + x1) / 2, yb + 62, "Working-set size", size=V.AXIS, anchor="middle")
    c.text(36, (yt + yb) / 2, "Bandwidth (GB/s)", size=V.AXIS, anchor="middle", rotate=-90)
    return c


def fig_roofline() -> V.Chart:
    c = V.Chart(600)
    x0, x1, yt, yb = 110, 960, 100, 500
    x, y = V.log(0.1, 1e4, x0, x1), V.log(0.05, 1000, yb, yt)
    c.legend([(f"Measured DRAM {dram:.0f} GB/s, BF16 {bf16:.0f} TFLOPS", DRAM_C),
              (f"Measured L2 {l2:,.0f} GB/s, BF16", L2_C)], y=28)
    c.legend([(f"Measured DRAM, FP8 {fp8:.0f} TFLOPS (power-capped)", FP8_C),
              (f"Spec {SPEC_DRAM_GBS:.0f} GB/s, BF16 {SPEC_BF16_TFLOPS:.0f} TFLOPS", SPEC_C)], y=56)
    for t, lab in zip([0.1, 1, 10, 100, 1e3, 1e4], ["0.1", "1", "10", "100", "1,000", "10,000"]):
        c.line(x(t), yt, x(t), yb)
        c.text(x(t), yb + 26, lab, anchor="middle")
    for t, lab in zip([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1,000"]):
        c.line(x0, y(t), x1, y(t))
        c.text(x0 - 12, y(t) + 5, lab, anchor="end")
    c.text(x(0.1) + 10, yt + 22, "Tokens per BF16 weight read:", size=V.NOTE)
    for t, lab in ((1, "1 token"), (10, "10"), (100, "100")):
        c.line(x(t), yt + 34, x(t), yb, stroke=V.MUTED, width=1.2, dash="2 4")
        c.text(x(t) + 8, yt + 52, lab, size=V.NOTE)

    def roof(bw_gbs, tflops, color, width, dash=None):
        knee = tflops * 1e3 / bw_gbs
        lo = 0.1 if 0.1 * bw_gbs / 1e3 >= 0.05 else 0.05 * 1e3 / bw_gbs
        c.path([(x(lo), y(lo * bw_gbs / 1e3)), (x(knee), y(tflops)), (x(1e4), y(tflops))], color, width, dash=dash)

    roof(SPEC_DRAM_GBS, SPEC_BF16_TFLOPS, SPEC_C, 2.5, dash="8 6")
    roof(dram, fp8, FP8_C, 2)
    roof(l2, bf16, L2_C, 3)
    roof(dram, bf16, DRAM_C, 3.5)
    r_dram, r_l2 = bf16 * 1e3 / dram, bf16 * 1e3 / l2
    c.circle(x(r_dram), y(bf16), 7, DRAM_C)
    c.circle(x(r_l2), y(bf16), 7, L2_C)
    c.text(x(r_dram) + 14, y(bf16) + 30, f"Ridge {r_dram:.0f} FLOP/B", size=V.NOTE, fill=DRAM_C, weight=700)
    c.text(x(r_l2), y(bf16) - 18, f"Ridge {r_l2:.0f}", size=V.NOTE, fill="#b07800", weight=700, anchor="middle")
    c.text((x0 + x1) / 2, yb + 62, "Arithmetic intensity (FLOP per byte from memory)", size=V.AXIS, anchor="middle")
    c.text(36, (yt + yb) / 2, "Attainable TFLOPS", size=V.AXIS, anchor="middle", rotate=-90)
    return c


if __name__ == "__main__":
    for name, fig in {"thor-share-of-spec.svg": fig_share_of_spec(), "thor-memory-path.svg": fig_memory_path(),
                      "thor-working-set.svg": fig_working_set(), "thor-roofline.svg": fig_roofline()}.items():
        fig.save(OUT / name)
    print(f"DRAM {dram:.1f} GB/s, L2 {l2:.1f} GB/s, BF16 {bf16:.1f}, FP8 {fp8:.1f} TFLOPS")
    print(f"share of spec: DRAM {100 * dram / SPEC_DRAM_GBS:.1f}%, "
          f"BF16 {100 * bf16 / SPEC_BF16_TFLOPS:.1f}%, FP8 {100 * fp8 / SPEC_FP8_TFLOPS:.1f}%")
    print(f"ridges: DRAM/BF16 {bf16 * 1e3 / dram:.0f}, L2/BF16 {bf16 * 1e3 / l2:.0f}, "
          f"DRAM/FP8 {fp8 * 1e3 / dram:.0f}, spec BF16 {SPEC_BF16_TFLOPS * 1e3 / SPEC_DRAM_GBS:.0f} FLOP/B")
