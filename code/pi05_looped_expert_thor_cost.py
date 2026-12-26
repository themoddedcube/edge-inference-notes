"""Analysis and figures for "Shrinking π0.5's action expert, part 3" (time, energy and memory on the Thor).

Reads data/pi05-looped-expert-thor-cost/:
  runs.csv         one row per timed run (30 runs): experiment session, order, model, mode (eager or compiled),
                   whether the expert's norm projections were folded into tables, chunk median and p99, eager expert
                   time, board power and energy per chunk, parameter bytes. BF16, batch 1, MAXN, GPU clock 1,575 MHz,
                   300 timed calls per run on 64 saved LIBERO observations.
  calls.csv        every timed call's chunk latency (and, eager, the expert's share), 9,000 rows.
  storage.csv      parameter bytes per model, whole model and expert.
  equivalence.csv  how far compiled or folded actions move from eager ones, relative to the model's own noise.
Writes data/pi05-looped-expert-thor-cost/summary.json and two figures in docs/assets/figures/.

Every ratio compares two runs from the same session and order (model / original expert, chunk median). Intervals:
95% percentile bootstrap of the median ratio, resampling the calls within each run (4,000 resamples, seed 0). They
cover call-to-call noise only, not run-to-run spread, which was about 1-3% (see the post). Run from the repository
root:
    python code/pi05_looped_expert_thor_cost.py
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-looped-expert-thor-cost"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svg_charts as V  # noqa: E402

runs = {r["run"]: r for r in csv.DictReader(open(DATA / "runs.csv"))}
calls = defaultdict(list)
for r in csv.DictReader(open(DATA / "calls.csv")):
    calls[r["run"]].append(float(r["chunk_ms"]))
calls = {k: np.array(v) for k, v in calls.items()}
assert all(len(calls[k]) == int(runs[k]["timed_calls"]) for k in runs)
assert {r["gpu_clock_mhz"] for r in runs.values()} == {"1575"}


def run_id(exp, order, model, mode, folded=False):
    return f"{exp}/order{order}/{'folded' if folded else 'unfolded'}/{model}-{mode}"


def ratio(a: str, b: str, B: int = 4000, seed: int = 0) -> dict:
    """Median of run a over median of run b, with a bootstrap interval over calls."""
    x, y = calls[a], calls[b]
    rng = np.random.default_rng(seed)
    bs = np.median(x[rng.integers(0, len(x), (B, len(x)))], 1) / np.median(y[rng.integers(0, len(y), (B, len(y)))], 1)
    return {"ratio": round(float(np.median(x) / np.median(y)), 3),
            "ci95": [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])],
            "ms": [round(float(np.median(x)), 1), round(float(np.median(y)), 1)],
            "board_energy_ratio": round(float(runs[a]["board_j_per_chunk"]) / float(runs[b]["board_j_per_chunk"]), 3)}


# (key, label, session, model, folded) per mode; the reference is the unfolded original of the same session and order
COMPARE = {
    "eager": [("tied_norms", "E15", "tied_norms", False), ("per_pass_norms", "E17", "per_pass_norms", False),
              ("per_pass_norms_folded", "E17", "per_pass_norms", True), ("original_folded", "E17", "original", True),
              ("pruned", "E15", "pruned", False)],
    "compiled": [("tied_norms", "E15", "tied_norms", False), ("per_pass_norms", "E15-followup", "per_pass_norms", False),
                 ("per_pass_norms_folded", "E17", "per_pass_norms", True), ("original_folded", "E17", "original", True),
                 ("pruned", "E15", "pruned", False)],
}
times = {}
for mode, rows in COMPARE.items():
    times[mode] = {}
    for key, exp, model, folded in rows:
        per = [ratio(run_id(exp, o, model, mode, folded), run_id(exp, o, "original", mode)) for o in (1, 2)]
        times[mode][key] = {"session": exp, "order1": per[0], "order2": per[1],
                            "mean_ratio": round((per[0]["ratio"] + per[1]["ratio"]) / 2, 3)}

# Same model, folded vs folded original (does looping add anything once both are folded?)
folded_vs_folded = {m: [ratio(run_id("E17", o, "per_pass_norms", m, True), run_id("E17", o, "original", m, True))
                        for o in (1, 2)] for m in ("eager", "compiled")}

# Eager split: expert (10 denoising steps) and the rest, medians per run
expert = {k: {"chunk_ms": float(r["chunk_median_ms"]), "expert_ms": float(r["expert_median_ms"])}
          for k, r in runs.items() if r["expert_median_ms"]}

storage = {(r["model"], r["norms_folded"]): r for r in csv.DictReader(open(DATA / "storage.csv"))}
GB = 1e9


def expert_gb(model, folded="0"):
    r = storage[(model, folded)]
    return (int(r["expert_param_bytes"]) - int(r["expert_lm_head_bytes"])) / GB


LINEAR_GB = {"original": 311.4e6 * 2 / GB, "per_pass_norms": 51.9e6 * 2 / GB, "tied_norms": 51.9e6 * 2 / GB,
             "pruned": 51.9e6 * 2 / GB}  # BF16 attention and MLP weights (Part 1's counts)
summary = {
    "time_ratio_vs_original": times,
    "per_pass_folded_vs_original_folded": folded_vs_folded,
    "eager_expert_ms": expert,
    "storage_gb": {f"{m}{' folded' if f == '1' else ''}": {
        "whole_model": round(int(r["model_param_bytes"]) / GB, 3), "expert_without_lm_head": round(expert_gb(m, f), 3),
        "source": r["source"]} for (m, f), r in storage.items()},
    "equivalence": list(csv.DictReader(open(DATA / "equivalence.csv"))),
}
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

LABEL = {"tied_norms": "Looped, tied norms", "per_pass_norms": "Looped, per-pass norms",
         "per_pass_norms_folded": "Per-pass norms, folded", "original_folded": "Original, folded",
         "pruned": "Pruned"}
COLOR = {"tied_norms": V.PURPLE, "per_pass_norms": V.PURPLE, "per_pass_norms_folded": V.TEAL,
         "original_folded": V.TEAL, "pruned": V.SLATE}


def fig_time() -> V.Chart:
    """Chunk time relative to the original expert, eager and compiled."""
    lo, hi = 0.5, 1.15
    x = V.lin(lo, hi, V.X0, V.X1)
    row, gap = 46, 40
    c = V.Chart(10)
    c.legend([("Looped", V.PURPLE), ("Norms folded into tables", V.TEAL), ("Pruned", V.SLATE)], y=24)
    y, tops = 96, []
    for mode in ("eager", "compiled"):
        tops.append(y)
        y += row * len(COMPARE[mode]) + gap
    bottom = tops[-1] + 30 + row * (len(COMPARE['compiled']) - 1) + 28
    V.grid_x(c, x, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1], 70, bottom, fmt=lambda t: f"{t:.1f}")
    V.reference(c, x(1.0), 70, bottom, "Original")
    for mode, top in zip(("eager", "compiled"), tops):
        c.text(V.LEFT, top - 4, "Eager (no torch.compile)" if mode == "eager" else "Compiled (torch.compile)",
               size=V.LABEL, fill=V.MUTED, weight=700, middle=True)
        for k, (key, *_rest) in enumerate(COMPARE[mode]):
            yy = top + 30 + k * row
            v = times[mode][key]["mean_ratio"]
            c.text(V.LABEL_R, yy, LABEL[key], size=V.LABEL, fill=V.INK, weight=700, anchor="end", middle=True)
            c.circle(x(v), yy, 7.5, COLOR[key])
            right = v < 0.97 or v > 1.0
            c.text(x(v) + (14 if right else -14), yy, f"{v:.2f}", size=V.VALUE, fill=V.INK, weight=700,
                   anchor="start" if right else "end", middle=True)
    V.axis_title(c, bottom + 56, "Time per action chunk / the original expert's (left is faster)")
    c.h = bottom + 80
    return c


def fig_storage() -> V.Chart:
    """The expert's stored bytes, split into linear weights and adaptive-norm projections."""
    rows = [("Original", "original", "0"), ("Original, folded", "original", "1"),
            ("Looped, per-pass norms", "per_pass_norms", "0"), ("Per-pass norms, folded", "per_pass_norms", "1"),
            ("Looped, tied norms", "tied_norms", "0"), ("Pruned", "pruned", "0")]
    x = V.lin(0, 1.2, V.X0, V.X1)
    top, row, bar = 70, 50, 30
    bottom = top + row * (len(rows) - 1) + bar
    c = V.Chart(bottom + 84)
    c.legend([("Attention and MLP weights (BF16)", V.PURPLE), ("Adaptive-norm projections (FP32)", V.AMBER)], y=24)
    V.grid_x(c, x, [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2], top - 14, bottom + 14, fmt=lambda t: f"{t:.1f}")
    for k, (label, m, f) in enumerate(rows):
        y = top + k * row
        total = expert_gb(m, f)
        lin_gb = LINEAR_GB[m]
        c.text(V.LABEL_R, y + bar / 2, label, size=V.LABEL, fill=V.INK, weight=700, anchor="end", middle=True)
        c.rect(V.X0, y, x(lin_gb) - V.X0, bar, V.PURPLE)
        if total - lin_gb > 0.02:
            c.rect(x(lin_gb) + 2, y, x(total) - x(lin_gb) - 2, bar, V.AMBER)
        c.text(x(total) + 10, y + bar / 2, f"{total:.2f} GB", size=V.VALUE, fill=V.INK, weight=700, middle=True)
    V.axis_title(c, bottom + 62, "Stored expert parameters, GB (without its unused lm_head)")
    return c


fig_time().save(OUT / "pi05-looped-part3-time.svg")
fig_storage().save(OUT / "pi05-looped-part3-storage.svg")
print(json.dumps({m: {k: (v["order1"]["ratio"], v["order2"]["ratio"], v["order1"]["ci95"], v["order2"]["ci95"],
                          v["order1"]["board_energy_ratio"], v["order2"]["board_energy_ratio"])
                      for k, v in t.items()} for m, t in times.items()}, indent=1))
print({m: [(r["ratio"], r["ci95"]) for r in v] for m, v in folded_vs_folded.items()})
print(json.dumps(summary["storage_gb"], indent=1))
