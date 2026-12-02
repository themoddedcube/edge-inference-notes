"""Figures for "Thor's roofline, measured".

Reads data/thor-roofline/{bandwidth,gemm}.csv and writes three PNGs to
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

# One style for every figure on the site.
# Slate neutrals and a purple/amber/pink palette, matching the site theme.
INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
DRAM_C, L2_C, FP8_C, SPEC_C = "#6250d6", "#eda100", "#e87ba4", "#94a3b8"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "legend.frameon": False, "svg.fonttype": "none",
})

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


def fig_share_of_spec():
    rows = [
        ("DRAM bandwidth", dram, SPEC_DRAM_GBS, "GB/s", DRAM_C),
        ("FP8 dense GEMM", fp8, SPEC_FP8_TFLOPS, "TFLOPS", FP8_C),
        ("BF16 dense GEMM", bf16, SPEC_BF16_TFLOPS, "TFLOPS", DRAM_C),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.3), layout="constrained")
    y = np.arange(len(rows))[::-1]
    for yi, (name, meas, spec, unit, color) in zip(y, rows):
        share = 100 * meas / spec
        ax.barh(yi, 100, color=GRID, height=0.55)
        ax.barh(yi, share, color=color, height=0.55)
        ax.text(share + 1.5, yi, f"{share:.0f}%", va="center", fontsize=10, fontweight="bold")
        ax.text(share + 10, yi, f"{meas:,.0f} of {spec:,.0f} {unit}", va="center",
                fontsize=9, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlim(0, 140)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Measured, as a share of the spec value")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    return fig


def fig_memory_path():
    """Block diagram: the two paths a byte takes to the SMs, with measured rates."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(6.4, 2.2), layout="constrained")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, w, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, 10), w, 16, boxstyle="round,pad=0,rounding_size=2",
                                    fc=color + "1f", ec=color, lw=1.4))
        ax.text(x + w / 2, 20.5, title, ha="center", va="center", fontsize=12,
                fontweight="bold", color=INK)
        ax.text(x + w / 2, 14.5, sub, ha="center", va="center", fontsize=9.5, color=MUTED)

    box(1, 25, "DRAM", "128 GB LPDDR5X", DRAM_C)
    box(38, 24, "L2 cache", "32 MiB, shared", L2_C)
    box(74, 25, "20 SMs", "Tensor Cores", FP8_C)

    def arrow(x0, x1, rate, note, color):
        ax.add_patch(FancyArrowPatch((x0, 18), (x1, 18), arrowstyle="-|>", mutation_scale=12,
                                     lw=1.6, color=color))
        ax.text((x0 + x1) / 2, 30, rate, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=INK)
        ax.text((x0 + x1) / 2, 5, note, ha="center", va="center", fontsize=9, color=MUTED)

    arrow(26.5, 37.5, f"{dram:.0f} GB/s", "spec 273", DRAM_C)
    arrow(62.5, 73.5, f"{l2:,.0f} GB/s", f"{l2 / dram:.1f}x DRAM", L2_C)
    return fig


def fig_working_set():
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
    for kern, color, label in (("triad", DRAM_C, "triad (2 reads, 1 write)"),
                               ("copy", L2_C, "copy (1 read, 1 write)")):
        rows = [r for r in bw if r["kernel"] == kern]
        x = np.array([int(r["ws_bytes"]) / 2**20 for r in rows])
        y = np.array([float(r["median_gbps"]) for r in rows])
        lo = np.array([float(r["p01_gbps"]) for r in rows])
        hi = np.array([float(r["p99_gbps"]) for r in rows])
        ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y, "o-", color=color, ms=3.5, lw=1.6, label=label)
    ax.axvspan(0.8, L2_MIB, color=L2_C, alpha=0.06, lw=0)
    ax.axvline(L2_MIB, color=MUTED, ls=":", lw=1)
    ax.text(L2_MIB * 0.9, 2650, "fits in L2 (32 MiB)", ha="right", va="top", color=MUTED, fontsize=9)
    ax.text(L2_MIB * 1.15, 2650, "spills to DRAM", ha="left", va="top", color=MUTED, fontsize=9)
    ax.axhline(SPEC_DRAM_GBS, color=MUTED, ls="--", lw=1)
    ax.text(5000, SPEC_DRAM_GBS * 1.1, "DRAM spec 273 GB/s", color=MUTED, fontsize=9, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.8, 5500)
    ax.set_ylim(150, 3000)
    ax.set_xticks([1, 4, 16, 64, 256, 1024, 4096])
    ax.set_xticklabels(["1 MiB", "4 MiB", "16 MiB", "64 MiB", "256 MiB", "1 GiB", "4 GiB"])
    ax.set_yticks([200, 500, 1000, 2000])
    ax.set_yticklabels(["200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xlabel("Working-set size")
    ax.set_ylabel("Bandwidth (GB/s)")
    ax.legend(loc="lower left", fontsize=9)
    return fig


def fig_roofline():
    fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
    x = np.logspace(-1, 4, 400)

    def roof(bw_gbs, tflops):
        return np.minimum(x * bw_gbs / 1e3, tflops)

    ax.plot(x, roof(SPEC_DRAM_GBS, SPEC_BF16_TFLOPS), "--", color=SPEC_C, lw=1.4,
            label=f"spec: {SPEC_DRAM_GBS:.0f} GB/s, BF16 {SPEC_BF16_TFLOPS:.0f} TFLOPS")
    ax.plot(x, roof(dram, fp8), "-", color=FP8_C, lw=1.2,
            label=f"measured DRAM, FP8 {fp8:.0f} TFLOPS (power-capped)")
    ax.plot(x, roof(l2, bf16), "-", color=L2_C, lw=1.8,
            label=f"measured L2 {l2:,.0f} GB/s, BF16")
    ax.plot(x, roof(dram, bf16), "-", color=DRAM_C, lw=2.2,
            label=f"measured DRAM {dram:.0f} GB/s, BF16 {bf16:.0f} TFLOPS")

    r_dram, r_l2 = bf16 * 1e3 / dram, bf16 * 1e3 / l2
    ax.plot([r_dram], [bf16], "o", color=DRAM_C, ms=5, zorder=5)
    ax.plot([r_l2], [bf16], "o", color=L2_C, ms=5, zorder=5)
    ax.annotate(f"ridge {r_dram:.0f} FLOP/B", (r_dram, bf16),
                xytext=(r_dram * 1.4, bf16 * 0.45), fontsize=9, color=DRAM_C,
                arrowprops=dict(arrowstyle="-", color=DRAM_C, lw=0.8))
    ax.annotate(f"ridge {r_l2:.0f}", (r_l2, bf16),
                xytext=(r_l2 * 0.2, bf16 * 1.7), fontsize=9, color=L2_C,
                arrowprops=dict(arrowstyle="-", color=L2_C, lw=0.8))

    for t, label in ((1, "1 token"), (10, "10"), (100, "100")):
        ax.axvline(t, color=MUTED, lw=0.6, ls=":")
        ax.text(t * 1.08, 330, label, color=MUTED, fontsize=8.5)
    ax.text(0.12, 600, "tokens per BF16 weight read:", color=MUTED, fontsize=8.5)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.1, 1e4)
    ax.set_ylim(0.05, 1000)
    ax.minorticks_off()
    ax.set_xlabel("Arithmetic intensity (FLOP per byte from memory)")
    ax.set_ylabel("Attainable TFLOPS")
    handles, labels = ax.get_legend_handles_labels()
    order = [3, 2, 1, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower right", fontsize=8.5)
    return fig


if __name__ == "__main__":
    figs = {
        "thor-share-of-spec.svg": fig_share_of_spec(),
        "thor-memory-path.svg": fig_memory_path(),
        "thor-working-set.svg": fig_working_set(),
        "thor-roofline.svg": fig_roofline(),
    }
    for name, fig in figs.items():
        fig.savefig(OUT / name)
    print(f"DRAM {dram:.1f} GB/s, L2 {l2:.1f} GB/s, BF16 {bf16:.1f}, FP8 {fp8:.1f} TFLOPS")
    print(f"share of spec: DRAM {100 * dram / SPEC_DRAM_GBS:.1f}%, "
          f"BF16 {100 * bf16 / SPEC_BF16_TFLOPS:.1f}%, FP8 {100 * fp8 / SPEC_FP8_TFLOPS:.1f}%")
    print(f"ridges: DRAM/BF16 {bf16 * 1e3 / dram:.0f}, L2/BF16 {bf16 * 1e3 / l2:.0f}, "
          f"DRAM/FP8 {fp8 * 1e3 / dram:.0f}, spec BF16 {SPEC_BF16_TFLOPS * 1e3 / SPEC_DRAM_GBS:.0f} FLOP/B")
