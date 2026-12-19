"""Analysis and figures for "Shrinking π0.5's action expert, part 1".

Reads data/pi05-loop-vs-prune/episodes.csv (one row per episode: model, task set, suite, task, initial state,
success, steps; identical tasks, initial states and order for every model) and writes
data/pi05-loop-vs-prune/summary.json and two figures in docs/assets/figures/.

Intervals: task-clustered paired bootstrap (resample tasks, then trials within each task; 10,000 resamples, seed 0,
percentile 95% interval), on per-episode differences between models. "Looped" and "pruned" without a seed are the
average of the two training seeds' episodes. Run from the repository root:
    python code/pi05_loop_vs_prune.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-loop-vs-prune"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

MODELS = ["original", "looped_seed0", "looped_seed1", "pruned_seed0", "pruned_seed1"]
SETS = {"standard_suites": "LIBERO's four standard suites", "libero_90_18": "18 LIBERO-90 tasks"}

rows = list(csv.DictReader(open(DATA / "episodes.csv")))
S, ST = defaultdict(dict), defaultdict(dict)       # [set][model] -> (tasks, trials) arrays
for s in SETS:
    for m in MODELS:
        r = [x for x in rows if x["task_set"] == s and x["model"] == m]
        keys = list(dict.fromkeys((x["suite"], x["task_id"]) for x in r))
        n = len(r) // len(keys)
        S[s][m] = np.array([int(x["success"]) for x in r], float).reshape(len(keys), n)
        ST[s][m] = np.array([int(x["steps"]) for x in r], float).reshape(len(keys), n)
        order = [(x["suite"], x["task_id"], x["initial_state"]) for x in r]
        if m == MODELS[0]:
            ref = order
        assert order == ref, f"{s} {m}: episodes not in the same order"


def boot(d: np.ndarray, B: int = 10000, seed: int = 0) -> np.ndarray:
    T, N = d.shape
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        ts = rng.integers(0, T, T)
        tr = rng.integers(0, N, (T, N))
        out[b] = d[ts[:, None], tr].mean()
    return 100 * out


def summ(d: np.ndarray) -> dict:
    lo, hi = np.percentile(boot(d), [2.5, 97.5])
    return {"points": round(float(100 * d.mean()), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)]}


summary = {}
for s in SETS:
    x = S[s]
    loop, prune = (x["looped_seed0"] + x["looped_seed1"]) / 2, (x["pruned_seed0"] + x["pruned_seed1"]) / 2
    per_task = {m: 100 * x[m].mean(1) for m in MODELS}
    big = [i for i in range(len(per_task["original"]))
           if all(per_task[f"pruned_seed{k}"][i] <= per_task[f"looped_seed{k}"][i] - 15 for k in (0, 1))]
    rev = [i for i in range(len(per_task["original"]))
           if all(per_task[f"looped_seed{k}"][i] <= per_task[f"pruned_seed{k}"][i] - 15 for k in (0, 1))]
    task_names = list({(r["suite"], r["task_id"]): f'{r["suite"]} #{r["task_id"]}: {r["task"]}'
                       for r in rows if r["task_set"] == s and r["model"] == "original"}.values())
    summary[s] = {
        "tasks": int(x["original"].shape[0]), "trials_per_task": int(x["original"].shape[1]),
        "success_pct": {m: round(float(100 * x[m].mean()), 2) for m in MODELS},
        "looped_minus_pruned": summ(loop - prune),
        "looped_minus_pruned_per_seed": {k: summ(x[f"looped_seed{k}"] - x[f"pruned_seed{k}"]) for k in (0, 1)},
        "vs_original": {"looped": summ(loop - x["original"]), "pruned": summ(prune - x["original"])},
        "pruned_15_points_below_looped_at_both_seeds": [task_names[i] for i in big],
        "looped_15_points_below_pruned_at_both_seeds": [task_names[i] for i in rev],
        "median_steps_of_successes": {m: float(np.median(ST[s][m][x[m] == 1])) for m in MODELS},
    }
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

LOOP, PRUNE = V.PURPLE, V.AMBER


def fig_difference() -> V.Chart:
    """Looped minus pruned, seed-averaged, per task set."""
    x = V.lin(-4, 14, V.X0, V.X1)
    top, row = 52, 52
    bottom = top + row
    c = V.Chart(bottom + 96)
    V.grid_x(c, x, range(-4, 15, 2), top - 26, bottom + 26, fmt=lambda t: V.num(t, "+d") if t else "0")
    V.reference(c, x(0), top - 26, bottom + 26, "No difference")
    V.interval_rows(c, [(SETS[s], summary[s]["looped_minus_pruned"]["points"], *summary[s]["looped_minus_pruned"]["ci95"],
                         LOOP) for s in SETS], x, top, row=row)
    V.axis_title(c, bottom + 80, "Looped minus pruned, success in points (right favours looping)")
    return c


def fig_vs_original() -> V.Chart:
    """Each student's change in success against the original expert, per task set."""
    x = V.lin(-22, 4, V.X0, V.X1)
    row, head = 52, 64
    c = V.Chart(0)
    c.legend([("Looped", LOOP), ("Pruned", PRUNE)])
    y = 60
    for n, s in enumerate(SETS):
        c.text(V.LEFT, y + 14, SETS[s], size=V.LABEL + 2, fill=V.INK, weight=700, middle=True)
        c.text(V.LEFT, y + 38, f"Original expert {summary[s]['success_pct']['original']:.2f}%, "
               f"{summary[s]['tasks'] * summary[s]['trials_per_task']:,} episodes per model", size=V.NOTE, middle=True)
        g0 = y + head
        top = g0 + 30
        bottom = top + row
        g1 = bottom + 26
        last = n == len(SETS) - 1
        for t in range(-22, 5, 2):
            c.line(x(t), g0, x(t), g1)
            if last:
                c.text(x(t), g1 + 22, V.num(t, "+d") if t else "0", anchor="middle", middle=True)
        V.reference(c, x(0), g0, g1, "Original" if n == 0 else "")
        v = summary[s]["vs_original"]
        V.interval_rows(c, [("Looped", v["looped"]["points"], *v["looped"]["ci95"], LOOP),
                            ("Pruned", v["pruned"]["points"], *v["pruned"]["ci95"], PRUNE)], x, top, row=row,
                           value_side="left")
        y = g1 + 30
    V.axis_title(c, g1 + 56, "Change in success vs the original expert, points (left is worse)")
    c.h = g1 + 80
    return c


fig_difference().save(OUT / "pi05-loop-vs-prune.svg")
fig_vs_original().save(OUT / "pi05-loop-prune-vs-original.svg")
print(json.dumps({s: {k: summary[s][k] for k in ("success_pct", "looped_minus_pruned", "vs_original")} for s in SETS},
                 indent=1))
