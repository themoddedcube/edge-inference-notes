"""Analysis and figure for "4-bit π0.5, part 2: activations too, and tasks it can fail".

Reads one "Success: True/False" line per episode:
  data/pi05-w4a4/standard/<config>/<suite>-success.txt  (LIBERO's 4 suites, 10 tasks x 10 trials, fixed order)
  data/pi05-w4a4/harder/<config>-success.txt            (14 LIBERO-90 tasks x 45 trials, order of harder/tasks.tsv)
Drop = BF16 success minus config success, in points (positive = worse than BF16).
  Standard suites: paired bootstrap over episodes, stratified by suite, 10,000 resamples, seed 0.
  Harder tasks: paired bootstrap clustered by task (resample tasks, then trials within each task), 10,000
  resamples, seed 0, because the format's effect varies from task to task.
Writes data/pi05-w4a4/summary.json and docs/assets/figures/pi05-w4a4-drop.svg. Run from the repository root:
    python code/pi05_w4a4_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-w4a4"
OUT = ROOT / "docs" / "assets" / "figures"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
STD = ["nvfp4_dynamic", "nvfp4_static", "mxfp4_rotated", "mxfp4"]
HARD = ["nvfp4_static", "mxfp4_rotated"]
LABELS = {"nvfp4_dynamic": "NVFP4, dynamic", "nvfp4_static": "NVFP4, static",
          "mxfp4_rotated": "MXFP4, rotated", "mxfp4": "MXFP4"}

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


def read(path: Path) -> np.ndarray:
    lines = path.read_text().split("\n")
    return np.array([1.0 if "Success: True" in l else 0.0 for l in lines if "Success:" in l])


def load_std(cfg: str) -> np.ndarray:
    """(4 suites, 100 episodes) of 0/1."""
    x = np.array([read(DATA / "standard" / cfg / f"{s}-success.txt") for s in SUITES])
    assert x.shape == (4, 100), (cfg, x.shape)
    return x


def load_hard(cfg: str) -> np.ndarray:
    """(14 tasks, 45 trials) of 0/1."""
    x = read(DATA / "harder" / f"{cfg}-success.txt")
    assert x.size == 14 * 45, (cfg, x.size)
    return x.reshape(14, 45)


def boot_std(d: np.ndarray, B: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(0)
    idx = rng.integers(0, d.shape[1], (B, d.shape[0], d.shape[1]))
    return 100 * np.take_along_axis(np.broadcast_to(d, (B,) + d.shape), idx, 2).mean((1, 2))


def boot_hard(d: np.ndarray, B: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(0)
    T, N = d.shape
    out = np.empty(B)
    for b in range(B):
        ts = rng.integers(0, T, T)
        tr = rng.integers(0, N, (T, N))
        out[b] = d[ts[:, None], tr].mean()
    return 100 * out


def row(ref: np.ndarray, x: np.ndarray, boot) -> dict:
    d = ref - x
    bs = boot(d)
    return {"success": float(100 * x.mean()), "drop": float(100 * d.mean()),
            "drop_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "drop_ci90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
            "only_bf16": int((d > 0).sum()), "only_config": int((d < 0).sum())}


ref_s, ref_h = load_std("bf16"), load_hard("bf16")
summary = {
    "standard": {"bf16": {"success": float(100 * ref_s.mean()),
                          "per_suite": dict(zip(SUITES, (100 * ref_s.mean(1)).round(2).tolist()))}},
    "harder": {"bf16": {"success": float(100 * ref_h.mean())}},
}
for c in STD:
    x = load_std(c)
    summary["standard"][c] = row(ref_s, x, boot_std) | {
        "per_suite": dict(zip(SUITES, (100 * x.mean(1)).round(2).tolist()))}
for c in HARD:
    summary["harder"][c] = row(ref_h, load_hard(c), boot_hard)
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

NV, MX = "#6250d6", "#0e9aa7"
COLOR = {"nvfp4_dynamic": NV, "nvfp4_static": NV, "mxfp4_rotated": MX, "mxfp4": MX}
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                         gridspec_kw={"height_ratios": [len(STD), len(HARD)], "hspace": 0.75})
panels = [("LIBERO's four standard suites", "BF16 succeeds 97.0%; 400 episodes per format", "standard", STD),
          ("14 harder LIBERO-90 tasks", "BF16 succeeds 58.9%; 630 episodes per format", "harder", HARD)]
for ax, (title, sub, key, cfgs) in zip(axes, panels):
    ys = np.arange(len(cfgs))[::-1]
    for y, c in zip(ys, cfgs):
        r = summary[key][c]
        lo, hi = r["drop_ci95"]
        ax.plot([lo, hi], [y, y], color=COLOR[c], lw=3, solid_capstyle="round", alpha=0.45)
        ax.plot(r["drop"], y, "o", ms=9, color=COLOR[c], mec="white", mew=2, zorder=3)
        ax.text(hi + 0.35, y, f"{r['drop']:+.2f}".replace("-", "\u2212"), va="center", color=INK,
                fontsize=10, fontweight="bold")
    ax.axvline(0, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ys, [LABELS[c] for c in cfgs], fontweight="bold", color=INK, fontsize=10.5)
    ax.set_ylim(-0.7, len(cfgs) - 0.3)
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                fontsize=9.5, color=MUTED, va="bottom")
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(key == "harder")
axes[-1].set_xlabel("drop in success vs BF16, points (95% interval)   \u2190 better    worse \u2192",
                    color=MUTED, fontsize=9.5)
axes[-1].set_xlim(-8, 12)
axes[-1].set_xticks(range(-8, 11, 2), [f"{t:+d}".replace("-", "\u2212") if t else "0\nBF16" for t in range(-8, 11, 2)])
handles = [plt.Line2D([], [], marker="s", ls="", ms=10, color=NV), plt.Line2D([], [], marker="s", ls="", ms=10, color=MX)]
fig.legend(handles, ["NVFP4 family", "MXFP4 family"], loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2,
           frameon=False, fontsize=10, handletextpad=0.4, columnspacing=1.6)
fig.subplots_adjust(left=0.2, right=0.96, bottom=0.15, top=0.80)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "pi05-w4a4-drop.svg")
print(json.dumps({k: {c: {f: v for f, v in r.items() if f != "per_suite"} for c, r in summary[k].items()}
                  for k in summary}, indent=1))
