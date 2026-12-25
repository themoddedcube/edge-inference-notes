"""Analysis and figure for "Shrinking π0.5's action expert, part 2".

Reads data/pi05-looped-expert-part2/:
  episodes.csv      one row per episode: model, suite, task, base_task, category, success, steps, repeat. Five models
                    run the same 1,200 LIBERO-Plus tasks in the same order (the original expert's episodes are the
                    BF16 run of the 4-bit series, part 4). repeat = 1 marks the 44 lighting tasks that replay an
                    earlier task's episode exactly.
Writes data/pi05-looped-expert-part2/summary.json and one figure in docs/assets/figures/.

Intervals: paired bootstrap clustered on the 40 original LIBERO tasks (resample original tasks, then perturbed tasks
within each; 10,000 resamples, seed 0, percentile intervals), as in the 4-bit series, part 4. Run from the repository root:
    python code/pi05_looped_expert_part2.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-looped-expert-part2"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

rows = list(csv.DictReader(open(DATA / "episodes.csv")))
MODELS = list(dict.fromkeys(r["model"] for r in rows))
ep = {m: [r for r in rows if r["model"] == m] for m in MODELS}
ref = [(r["suite"], r["task"]) for r in ep["original"]]
for m in MODELS:
    assert [(r["suite"], r["task"]) for r in ep[m]] == ref, f"{m}: episodes not in the same order"
meta = ep["original"]
Y = {m: np.array([int(r["success"]) for r in ep[m]], float) for m in MODELS}
bases = sorted({f'{r["suite"]}/{r["base_task"]}' for r in meta})
groups = [np.array([i for i, r in enumerate(meta) if f'{r["suite"]}/{r["base_task"]}' == b]) for b in bases]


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


tied = (Y["tied_norms_seed0"] + Y["tied_norms_seed1"]) / 2
STUDENTS = {"per_pass_norms": Y["per_pass_norms"], "per_pass_norms_lora64": Y["per_pass_norms_lora64"],
            "tied_norms_seed_mean": tied}
K = np.where(np.array([r["repeat"] == "0" for r in meta]))[0]
summary = {
    "episodes_per_model": len(meta), "original_tasks": len(bases),
    "success_pct": {m: round(float(100 * Y[m].mean()), 2) for m in MODELS},
    "minus_original": {k: summ(v - Y["original"]) for k, v in STUDENTS.items()},
    "minus_original_per_seed": {m: summ(Y[m] - Y["original"]) for m in ("tied_norms_seed0", "tied_norms_seed1")},
    "per_pass_minus_tied_seed0": summ(Y["per_pass_norms"] - Y["tied_norms_seed0"]),
    "adapters_minus_per_pass": summ(Y["per_pass_norms_lora64"] - Y["per_pass_norms"]),
    "disagree_with_original_pct": {m: round(float(100 * (Y[m] != Y["original"]).mean()), 1) for m in MODELS[1:]},
    "without_repeats": {"tasks": int(len(K)), **{k: summ(v - Y["original"], K) for k, v in STUDENTS.items()}},
}

(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

LABEL = {"per_pass_norms": "Per-pass norms", "per_pass_norms_lora64": "Per-pass norms + adapters",
         "tied_norms_seed_mean": "Tied norms (part 1)"}


def fig_vs_original() -> V.Chart:
    """Each looped expert's change in success against the original, all 1,200 tasks."""
    lo, hi = -10, 6
    x = V.lin(lo, hi, V.X0, V.X1)
    top, row = 66, 52
    bottom = top + row * (len(LABEL) - 1)
    c = V.Chart(bottom + 96)
    c.rect(x(-3), top - 26, x(3) - x(-3), bottom - top + 52, fill="#eef0f3", rx=0)
    V.grid_x(c, x, range(lo, hi + 1, 2), top - 26, bottom + 26, fmt=lambda t: V.num(t, "+d") if t else "0")
    V.reference(c, x(0), top - 26, bottom + 26, f"Original ({summary['success_pct']['original']:.1f}%)")
    v = summary["minus_original"]
    V.interval_rows(c, [(LABEL[k], v[k]["points"], *v[k]["ci95"], V.PURPLE) for k in LABEL], x, top, row=row)
    V.axis_title(c, bottom + 80, "Change in success vs the original expert, points (left is worse; shaded: within 3)")
    return c


fig_vs_original().save(OUT / "pi05-looped-part2-vs-original.svg")
print(json.dumps({k: summary[k] for k in ("success_pct", "minus_original", "without_repeats")},
                 indent=1))
