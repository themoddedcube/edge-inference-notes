"""Analysis and figures for "π0.5 at 4 bits, part 4": NVFP4 vs rotated MXFP4 on 1,200 perturbed LIBERO-Plus tasks.

Reads data/pi05-nvfp4-vs-mxfp4/episodes.csv (one row per episode: model, suite, task, base_task, category, success,
steps, repeat; every model runs the same tasks in the same order; repeat = 1 marks the 44 lighting tasks that replay
an earlier task's episode exactly, because the two render the same image) and writes data/pi05-nvfp4-vs-mxfp4/summary.json and two
figures in docs/assets/figures/.

Intervals: paired bootstrap clustered on the 40 original LIBERO tasks that the perturbed tasks are built from
(resample original tasks, then perturbed tasks within each; 10,000 resamples, seed 0, percentile intervals).
Run from the repository root:
    python code/pi05_nvfp4_vs_mxfp4.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-nvfp4-vs-mxfp4"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

rows = list(csv.DictReader(open(DATA / "episodes.csv")))
MODELS = list(dict.fromkeys(r["model"] for r in rows))
ep = {m: [r for r in rows if r["model"] == m] for m in MODELS}
ref = [(r["suite"], r["task"]) for r in ep[MODELS[0]]]
for m in MODELS:
    assert [(r["suite"], r["task"]) for r in ep[m]] == ref, f"{m}: episodes not in the same order"
meta = ep[MODELS[0]]
Y = {m: np.array([int(r["success"]) for r in ep[m]], float) for m in MODELS}
bases = sorted({(r["suite"], r["base_task"]) for r in meta})
groups = [np.array([i for i, r in enumerate(meta) if (r["suite"], r["base_task"]) == b]) for b in bases]
CATS = sorted({r["category"] for r in meta})
NICE = {"Background Textures": "Background texture", "Camera Viewpoints": "Camera viewpoint",
        "Language Instructions": "Reworded instruction", "Light Conditions": "Lighting", "Objects Layout": "Object layout",
        "Robot Initial States": "Robot start pose", "Sensor Noise": "Camera noise"}
SUITES = list(dict.fromkeys(r["suite"] for r in meta))


def boot(d: np.ndarray, idx: np.ndarray | None = None, B: int = 10000, seed: int = 0) -> np.ndarray:
    g = groups if idx is None else [x[np.isin(x, idx)] for x in groups]
    g = [x for x in g if len(x)]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        pick = [g[k] for k in rng.integers(0, len(g), len(g))]
        out[b] = d[np.concatenate([x[rng.integers(0, len(x), len(x))] for x in pick])].mean()
    return 100 * out


def summ(d: np.ndarray, idx: np.ndarray | None = None) -> dict:
    sel = np.arange(len(d)) if idx is None else idx
    bs = boot(d, idx)
    return {"points": round(float(100 * d[sel].mean()), 2), "n": int(len(sel)),
            "ci95": [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
            "ci90": [round(float(x), 2) for x in np.percentile(bs, [5, 95])]}


d = Y["nvfp4"] - Y["mxfp4_rotated"]
cat_idx = {k: np.array([i for i, r in enumerate(meta) if r["category"] == k]) for k in CATS}
summary = {
    "episodes_per_model": len(meta), "original_tasks": len(bases),
    "success_pct": {m: round(float(100 * Y[m].mean()), 2) for m in MODELS},
    "nvfp4_minus_mxfp4": summ(d),
    "only_nvfp4_succeeds": int(((Y["nvfp4"] == 1) & (Y["mxfp4_rotated"] == 0)).sum()),
    "only_mxfp4_succeeds": int(((Y["nvfp4"] == 0) & (Y["mxfp4_rotated"] == 1)).sum()),
    "nvfp4_minus_mxfp4_by_category": {k: summ(d, cat_idx[k]) for k in CATS},
    "nvfp4_minus_mxfp4_by_suite": {s: summ(d, np.array([i for i, r in enumerate(meta) if r["suite"] == s])) for s in SUITES},
    "success_by_category": {k: {m: round(float(100 * Y[m][cat_idx[k]].mean()), 2) for m in MODELS} for k in CATS},
}
if "bf16" in Y:
    summary["vs_bf16"] = {m: summ(Y[m] - Y["bf16"]) for m in ("nvfp4", "mxfp4_rotated")}
keep = np.array([r["repeat"] == "0" for r in meta])
K = np.where(keep)[0]
summary["without_repeats"] = {"tasks": int(len(K)), "nvfp4_minus_mxfp4": summ(d, K),
                              **({f"{m}_minus_bf16": summ(Y[m] - Y["bf16"], K) for m in ("nvfp4", "mxfp4_rotated")} if "bf16" in Y else {})}
if "bf16" in Y:
    summary["minus_bf16_by_category"] = {m: {k: summ(Y[m] - Y["bf16"], cat_idx[k]) for k in CATS} for m in ("nvfp4", "mxfp4_rotated")}
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

NV, MX = V.PURPLE, V.TEAL


def fig_difference() -> V.Chart:
    """NVFP4 minus MXFP4: all tasks, then each perturbation type."""
    lo, hi = -10, 14
    x = V.lin(lo, hi, V.X0, V.X1)
    row = 44
    items = [("All 1,200 tasks", summary["nvfp4_minus_mxfp4"])] + \
            [(f"{NICE[k]} ({summary['nvfp4_minus_mxfp4_by_category'][k]['n']})", summary["nvfp4_minus_mxfp4_by_category"][k])
             for k in CATS]
    top = 66
    bottom = top + row * len(items)
    c = V.Chart(bottom + 96)
    c.rect(x(-3), top - 26, x(3) - x(-3), bottom - top + 52, fill="#eef0f3", rx=0)
    V.grid_x(c, x, range(lo, hi + 1, 2), top - 26, bottom + 26, fmt=lambda t: V.num(t, "+d") if t else "0")
    V.reference(c, x(0), top - 26, bottom + 26, "No difference")
    V.interval_rows(c, [(n, s["points"], *s["ci95"], NV) for n, s in items], x, top, row=row)
    V.axis_title(c, bottom + 80, "NVFP4 minus MXFP4, success in points (right favours NVFP4; shaded: within 3 points)")
    return c


def fig_vs_bf16() -> V.Chart:
    """Each format's change in success against BF16, all 1,200 tasks."""
    x = V.lin(-6, 6, V.X0, V.X1)
    top, row = 66, 52
    bottom = top + row  # centre of the last row
    c = V.Chart(bottom + 96)
    V.grid_x(c, x, range(-6, 7, 2), top - 26, bottom + 26, fmt=lambda t: V.num(t, "+d") if t else "0")
    V.reference(c, x(0), top - 26, bottom + 26, f"BF16 ({summary['success_pct']['bf16']:.1f}%)")
    v = summary["vs_bf16"]
    V.interval_rows(c, [("NVFP4", v["nvfp4"]["points"], *v["nvfp4"]["ci95"], NV),
                        ("MXFP4, rotated", v["mxfp4_rotated"]["points"], *v["mxfp4_rotated"]["ci95"], MX)], x, top, row=row)
    V.axis_title(c, bottom + 80, "Change in success vs BF16, points (left is worse)")
    return c


fig_difference().save(OUT / "pi05-nvfp4-vs-mxfp4.svg")
if "bf16" in Y:
    fig_vs_bf16().save(OUT / "pi05-nvfp4-mxfp4-vs-bf16.svg")
print(json.dumps({k: summary[k] for k in ("success_pct", "nvfp4_minus_mxfp4", "without_repeats") + (("vs_bf16",) if "bf16" in Y else ())}, indent=1))
