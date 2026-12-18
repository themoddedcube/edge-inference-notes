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

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-weight-quant"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
CONFIGS = ["fp8", "mixed", "nvfp4", "int4"]
LABELS = {"fp8": "FP8 (E4M3, per channel)", "mixed": "Mixed (NVFP4, 10% FP8)",
          "nvfp4": "NVFP4", "int4": "INT4 (g128)"}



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

import svg_charts as V  # noqa: E402

x = V.lin(-3, 4, V.X0, V.X1)
top, row = 52, 52
bottom = top + row * (len(CONFIGS) - 1)
c = V.Chart(bottom + 96)
V.grid_x(c, x, range(-3, 5), top - 26, bottom + 26, fmt=lambda t: V.num(t, "+d") if t else "0")
V.reference(c, x(0), top - 26, bottom + 26, "BF16")
V.interval_rows(c, [(LABELS[k], summary[k]["drop"], *summary[k]["drop_ci95"], V.PURPLE) for k in CONFIGS],
                x, top, row=row)
V.axis_title(c, bottom + 80, "Drop in success vs BF16, points (left is better, right is worse)")
c.save(OUT / "pi05-weight-quant-drop.svg")
print(json.dumps({c_: {k: summary[c_][k] for k in ("drop", "drop_ci95")} for c_ in CONFIGS}, indent=1))
