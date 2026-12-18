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
x = V.lin(-8, 12, V.X0, V.X1)
row, head = 52, 64            # row spacing; header block above each panel's grid
c = V.Chart(0)
c.legend([("NVFP4 family", V.PURPLE), ("MXFP4 family", V.TEAL)])
y = 60
panels = [("LIBERO's four standard suites", "BF16 97.0%, 400 episodes per format", "standard", STD),
          ("14 harder LIBERO-90 tasks", "BF16 58.9%, 630 episodes per format", "harder", HARD)]
for n, (title, sub, key, cfgs) in enumerate(panels):
    c.text(V.LEFT, y + 14, title, size=V.LABEL + 2, fill=V.INK, weight=700, middle=True)
    c.text(V.LEFT, y + 38, sub, size=V.NOTE, middle=True)
    g0 = y + head
    top = g0 + 30
    bottom = top + row * (len(cfgs) - 1)
    g1 = bottom + 26
    last = n == len(panels) - 1
    for t in range(-8, 13, 2):
        c.line(x(t), g0, x(t), g1)
        if last:
            c.text(x(t), g1 + 22, V.num(t, "+d") if t else "0", anchor="middle", middle=True)
    V.reference(c, x(0), g0, g1, "BF16" if n == 0 else "")
    rows = [(LABELS[k], summary[key][k]["drop"], *summary[key][k]["drop_ci95"], COLOR[k]) for k in cfgs]
    V.interval_rows(c, rows, x, top, row=row)
    y = g1 + 30
V.axis_title(c, g1 + 56, "Drop in success vs BF16, points (left is better, right is worse)")
c.h = g1 + 80
c.save(OUT / "pi05-w4a4-drop.svg")
print(json.dumps({k: {c_: {f: v for f, v in r.items() if f != "per_suite"} for c_, r in summary[k].items()}
                  for k in summary}, indent=1))
