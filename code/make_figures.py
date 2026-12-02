"""Figures for "Thor's roofline, measured".

Reads data/thor-roofline/{bandwidth,gemm}.csv and writes two PNGs to
docs/assets/figures/. Run from the repository root:
    python code/make_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "thor-roofline"
OUT = ROOT / "docs" / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200,
})
BLUE, ORANGE, GREY = "#1f5f99", "#c8602a", "#777777"

# Spec values (NVIDIA): 273 GB/s LPDDR5X; dense BF16 inferred as 2,070 sparse FP4 / 8.
SPEC_DRAM_GBS = 273.0
SPEC_BF16_TFLOPS = 2070.0 / 8
L2_MIB = 32


def read(name: str) -> list[dict]:
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


bw = read("bandwidth.csv")
gemm = read("gemm.csv")

# Measured roofs: medians of the plateaus.
dram = np.median([float(r["median_gbps"]) for r in bw
                  if r["kernel"] == "triad" and int(r["ws_bytes"]) >= 512 << 20])
l2 = np.median([float(r["median_gbps"]) for r in bw
                if r["kernel"] == "triad" and (16 << 20) <= int(r["ws_bytes"]) <= (32 << 20)])
bf16 = float(next(r["median_tflops"] for r in gemm if r["precision"] == "bf16" and r["n"] == "8192"))
fp8 = np.median([float(r["median_tflops"]) for r in gemm if r["precision"] == "fp8_e4m3"])


def fig_working_set():
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for kern, color, label in (("triad", BLUE, "triad (2 reads, 1 write)"),
                               ("copy", ORANGE, "copy (1 read, 1 write)")):
        rows = [r for r in bw if r["kernel"] == kern]
        x = np.array([int(r["ws_bytes"]) / 2**20 for r in rows])
        y = np.array([float(r["median_gbps"]) for r in rows])
        lo = np.array([float(r["p01_gbps"]) for r in rows])
        hi = np.array([float(r["p99_gbps"]) for r in rows])
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y, "o-", color=color, ms=3.5, lw=1.4, label=label)
    ax.axvline(L2_MIB, color=GREY, ls=":", lw=1)
    ax.text(L2_MIB * 0.9, 2600, "L2 = 32 MiB", ha="right", va="top", color=GREY, fontsize=9)
    ax.axhline(SPEC_DRAM_GBS, color=GREY, ls="--", lw=1)
    ax.text(1.05, SPEC_DRAM_GBS * 1.12, "DRAM spec 273 GB/s", color=GREY, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.8, 5500)
    ax.set_ylim(150, 3000)
    ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax.set_xticklabels(["1 MiB", "4 MiB", "16 MiB", "64 MiB", "256 MiB", "1 GiB", "4 GiB"])
    ax.set_yticks([200, 500, 1000, 2000])
    ax.set_yticklabels(["200", "500", "1,000", "2,000"])
    ax.set_xlabel("Working-set size")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def fig_roofline():
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    x = np.logspace(-1, 4, 400)

    def roof(bw_gbs, tflops):
        return np.minimum(x * bw_gbs / 1e3, tflops)

    ax.plot(x, roof(SPEC_DRAM_GBS, SPEC_BF16_TFLOPS), "--", color=GREY, lw=1.2,
            label=f"spec: {SPEC_DRAM_GBS:.0f} GB/s, BF16 {SPEC_BF16_TFLOPS:.0f} TFLOPS")
    ax.plot(x, roof(dram, bf16), "-", color=BLUE, lw=2,
            label=f"measured DRAM {dram:.0f} GB/s, BF16 {bf16:.0f} TFLOPS")
    ax.plot(x, roof(dram, fp8), "-", color=BLUE, lw=1, alpha=0.6,
            label=f"measured DRAM, FP8 {fp8:.0f} TFLOPS (power-capped)")
    ax.plot(x, roof(l2, bf16), "-", color=ORANGE, lw=1.6,
            label=f"measured L2 {l2:,.0f} GB/s, BF16")

    for ridge, color in ((bf16 * 1e3 / dram, BLUE), (bf16 * 1e3 / l2, ORANGE)):
        ax.plot([ridge], [bf16], "o", color=color, ms=5, zorder=5)
    ax.annotate(f"ridge {bf16 * 1e3 / dram:.0f} FLOP/B", (bf16 * 1e3 / dram, bf16),
                xytext=(bf16 * 1e3 / dram * 1.4, bf16 * 0.45), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8))
    ax.annotate(f"ridge {bf16 * 1e3 / l2:.0f}", (bf16 * 1e3 / l2, bf16),
                xytext=(bf16 * 1e3 / l2 * 0.2, bf16 * 1.7), fontsize=9, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))

    for t, label in ((1, "1 token"), (10, "10"), (100, "100")):
        ax.axvline(t, color=GREY, lw=0.6, ls=":")
        ax.text(t * 1.08, 330, label, color=GREY, fontsize=8.5)
    ax.text(0.12, 600, "tokens per BF16 weight read:", color=GREY, fontsize=8.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(0.05, 1000)
    ax.set_xlabel("Arithmetic intensity (FLOP per byte from memory)")
    ax.set_ylabel("Attainable TFLOPS")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    figs = {"thor-working-set.png": fig_working_set(), "thor-roofline.png": fig_roofline()}
    for name, fig in figs.items():
        fig.savefig(OUT / name)
    print(f"DRAM {dram:.1f} GB/s, L2 {l2:.1f} GB/s, BF16 {bf16:.1f}, FP8 {fp8:.1f} TFLOPS")
    print(f"ridges: DRAM/BF16 {bf16 * 1e3 / dram:.0f}, L2/BF16 {bf16 * 1e3 / l2:.0f}, "
          f"DRAM/FP8 {fp8 * 1e3 / dram:.0f}, spec BF16 {SPEC_BF16_TFLOPS * 1e3 / SPEC_DRAM_GBS:.0f} FLOP/B")
