"""Analysis and figure for "4-bit weights and π0.5 on LIBERO".

Reads data/pi05-weight-quant/<config>/<suite>-success.txt (one "Success: True/False" line per
episode, in LIBERO's fixed task/trial order, 20 trials x 10 tasks per suite) and writes
data/pi05-weight-quant/summary.json and docs/assets/figures/pi05-weight-quant-drop.svg.
Drop = BF16 success minus config success (points, 4-suite mean), 95% CI from a paired bootstrap
over (task, trial), stratified by suite, 10,000 resamples. Run from the repository root:
    python code/pi05_quant_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-weight-quant"
OUT = ROOT / "docs" / "assets" / "figures"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CONFIGS = ["fp8", "mixed", "nvfp4", "int4"]
LABELS = {"fp8": "FP8 (E4M3, per channel)", "mixed": "Mixed (NVFP4, 10% FP8)",
          "nvfp4": "NVFP4", "int4": "INT4 (g128)"}

INK, MUTED, GRID, MARK = "#0f172a", "#64748b", "#e2e8f0", "#6250d6"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.axisbelow": True, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "svg.fonttype": "path",
})


def load(cfg: str) -> np.ndarray:
    """(4 suites, 200 episodes) of 0/1."""
    out = []
    for s in SUITES:
        lines = (DATA / cfg / f"{s}-success.txt").read_text().split("\n")
        v = [1.0 if "Success: True" in l else 0.0 for l in lines if "Success:" in l]
        assert len(v) == 200, (cfg, s, len(v))
        out.append(v)
    return np.array(out)


rng = np.random.default_rng(0)
ref = load("bf16")
summary = {"bf16": {"per_suite": dict(zip(SUITES, (100 * ref.mean(1)).round(2).tolist())),
                    "mean": float(100 * ref.mean())}}
for c in CONFIGS:
    x = load(c)
    d = ref - x                                   # per-episode paired difference
    idx = rng.integers(0, 200, (10000, 4, 200))   # resample within each suite
    boot = 100 * np.take_along_axis(np.broadcast_to(d, (10000, 4, 200)), idx, 2).mean((1, 2))
    summary[c] = {"per_suite": dict(zip(SUITES, (100 * x.mean(1)).round(2).tolist())),
                  "mean": float(100 * x.mean()), "drop": float(100 * d.mean()),
                  "drop_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                  "discordant": int((d != 0).sum())}
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

fig, ax = plt.subplots(figsize=(7.2, 3.0))
ys = np.arange(len(CONFIGS))[::-1]
for y, c in zip(ys, CONFIGS):
    lo, hi = summary[c]["drop_ci95"]
    ax.plot([lo, hi], [y, y], color=MARK, lw=3, solid_capstyle="round", alpha=0.45)
    ax.plot(summary[c]["drop"], y, "o", ms=9, color=MARK, mec="white", mew=2, zorder=3)
    ax.text(hi + 0.12, y, f"{summary[c]['drop']:+.2f}".replace("-", "\u2212"), va="center", color=INK,
            fontsize=10, fontweight="bold")
ax.axvline(0, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
ax.set_yticks(ys, [LABELS[c] for c in CONFIGS], fontweight="bold", color=INK, fontsize=10.5)
ax.set_ylim(-0.6, len(CONFIGS) - 0.4)
ax.annotate("Weights only, LIBERO's four standard suites", xy=(0, 1), xycoords="axes fraction",
            xytext=(0, 24), textcoords="offset points", fontsize=11.5, fontweight="bold", color=INK, va="bottom")
ax.annotate(f"BF16 succeeds {summary['bf16']['mean']:.2f}%; 800 episodes per format", xy=(0, 1),
            xycoords="axes fraction", xytext=(0, 8), textcoords="offset points", fontsize=9.5, color=MUTED,
            va="bottom")
ax.set_xlabel("drop in success vs BF16, points (95% interval)   \u2190 better    worse \u2192", color=MUTED,
              fontsize=9.5)
ax.set_xlim(-3, 4)
ax.set_xticks(range(-3, 5), [f"{t:+d}".replace("-", "\u2212") if t else "0\nBF16" for t in range(-3, 5)])
ax.grid(axis="y", visible=False)
fig.subplots_adjust(left=0.3, right=0.96, bottom=0.24, top=0.80)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "pi05-weight-quant-drop.svg")
print(json.dumps({c: {k: summary[c][k] for k in ("drop", "drop_ci95")} for c in CONFIGS}, indent=1))
