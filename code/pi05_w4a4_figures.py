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

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-w4a4"
OUT = ROOT / "docs" / "assets" / "figures"
sys.path.insert(0, str(Path(__file__).resolve().parent))
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
STD = ["nvfp4_dynamic", "nvfp4_static", "mxfp4_rotated", "mxfp4"]
HARD = ["nvfp4_static", "mxfp4_rotated"]
LABELS = {"nvfp4_dynamic": "NVFP4, dynamic", "nvfp4_static": "NVFP4, static",
          "mxfp4_rotated": "MXFP4, rotated", "mxfp4": "MXFP4"}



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

import svg_charts as V  # noqa: E402

COLOR = {"nvfp4_dynamic": V.PURPLE, "nvfp4_static": V.PURPLE, "mxfp4_rotated": V.TEAL, "mxfp4": V.TEAL}
x = V.lin(-8, 12, 290, 900)
row = 52
c = V.Chart(560)
c.legend([("NVFP4 family", V.PURPLE), ("MXFP4 family", V.TEAL)])
panels = [("LIBERO's four standard suites", "BF16 97.0%, 400 episodes per format", "standard", STD, 110),
          ("14 harder LIBERO-90 tasks", "BF16 58.9%, 630 episodes per format", "harder", HARD, 372)]
grid_top, grid_bottom = 96, 372 + 12 + row * (len(HARD) - 1) + 26
for t in range(-8, 13, 2):
    c.line(x(t), grid_top, x(t), grid_bottom)
    c.text(x(t), grid_bottom + 26, V.num(t, "+d") if t else "0", anchor="middle")
c.line(x(0), grid_top, x(0), grid_bottom, stroke=V.INK, width=2, dash="6 5")
for title, sub, key, cfgs, top in panels:
    c.rect(20, top - 74, 960, 58, "#ffffff", rx=0)                 # keeps the grid out of the group header
    c.text(20, top - 50, title, size=V.LABEL + 2, fill=V.INK, weight=700)
    c.text(20, top - 28, sub, size=V.NOTE)
    rows = [(LABELS[k], summary[key][k]["drop"], *summary[key][k]["drop_ci95"], COLOR[k]) for k in cfgs]
    V.interval_rows(c, rows, x, top + 12, row=row, x0=290)
c.text(x(0) + 8, grid_top + 14, "BF16", size=V.NOTE, fill=V.INK)
c.text(x(2), grid_bottom + 58, "Drop in success vs BF16, points (left is better, right is worse)", size=V.AXIS,
       anchor="middle")
c.save(OUT / "pi05-w4a4-drop.svg")
print(json.dumps({k: {c_: {f: v for f, v in r.items() if f != "per_suite"} for c_, r in summary[k].items()}
                  for k in summary}, indent=1))
