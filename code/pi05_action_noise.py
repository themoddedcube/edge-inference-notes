"""Analysis and figure for "4-bit π0.5, part 3: its own noise is bigger than 4-bit's error".

Data: data/pi05-action-noise/actions.npz holds π0.5's action chunks (horizon 10, 7 action dimensions) for 256 recorded
LIBERO-90 observations: BF16 at 16 flow-noise seeds, and NVFP4 static, MXFP4 rotated and FP8 (W4A4 / W8A8, simulated)
at the first 8 of those seeds. Seed k draws the same noise for every format (common random numbers). BF16's seeds 8-15
are an independent second draw. instructions.txt gives each observation's task instruction, in the same order.

Measured on the actions the robot executes before replanning (steps 0-4) and on the arm (dimensions 0-5):
  spread   = mean over k < 8 of the squared distance between BF16 at seed k and BF16 at seed k + 8
  distance = mean over k < 8 of the squared distance between the format and BF16, both at seed k
  ratio    = sum of spread / sum of distance over observations; the square root gives it in RMS distance
  shrink   = per observation, mean over seeds of (format arm norm / BF16 arm norm - 1)
Intervals: bootstrap over instructions (resample whole instruction groups), 10,000 resamples, seed 0, percentile 95%.
Writes data/pi05-action-noise/summary.json and docs/assets/figures/pi05-action-noise.svg. Run from the repository root:
    python code/pi05_action_noise.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pi05-action-noise"
OUT = ROOT / "docs" / "assets" / "figures"
FMTS = ["nvfp4_static", "mxfp4_rotated", "fp8"]
LABELS = {"nvfp4_static": "NVFP4, static", "mxfp4_rotated": "MXFP4, rotated", "fp8": "FP8"}

Z = np.load(DATA / "actions.npz")
instr = (DATA / "instructions.txt").read_text().splitlines()
groups = sorted(set(instr))
gid = np.array([groups.index(s) for s in instr])
members = [np.where(gid == g)[0] for g in range(len(groups))]
arm = lambda a: a[..., :5, :6].reshape(a.shape[:-2] + (30,))
bf = Z["bf16"]; K = bf.shape[0] // 2
bA, bB = arm(bf[:K]), arm(bf[K:])
spread = ((bA - bB) ** 2).sum(-1).mean(0)                       # per observation
grip = lambda a: np.sign(a[..., :5, 6])


def boot(stat, B: int = 10000) -> list[float]:
    rng = np.random.default_rng(0)
    out = np.empty(B)
    for b in range(B):
        i = np.concatenate([members[g] for g in rng.integers(0, len(groups), len(groups))])
        out[b] = stat(i)
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def energy_u(X, Y):                                              # unbiased energy distance between two clouds
    d = lambda P, Q: np.sqrt(((P[:, None] - Q[None]) ** 2).sum(-1))
    off = ~np.eye(len(X), dtype=bool)
    return 2 * d(X, Y).mean() - d(X, X)[off].mean() - d(Y, Y)[off].mean()


n = len(instr)
summary = {"observations": n, "instructions": len(groups), "seeds": K,
           "bf16_vs_bf16": {"energy_u_median": float(np.median([energy_u(bA[:, j], bB[:, j]) for j in range(n)])),
                            "gripper_flip_observations": int((grip(bf[:K]) != grip(bf[K:])).any(-1).any(0).sum())}}
for f in FMTS:
    q = arm(Z[f])
    dist = ((q - bA) ** 2).sum(-1).mean(0)
    shrink = (np.linalg.norm(q, axis=-1) / np.linalg.norm(bA, axis=-1) - 1).mean(0)
    r = float(spread.sum() / dist.sum())
    ci = boot(lambda i: spread[i].sum() / dist[i].sum())
    summary[f] = {
        "noise_over_format_squared": r, "ci95_squared": ci,
        "noise_over_format_rms": r ** 0.5, "ci95_rms": [x ** 0.5 for x in ci],
        "format_over_noise_rms": r ** -0.5, "format_over_noise_rms_ci95": [x ** -0.5 for x in ci[::-1]],
        "median_observation_ratio_squared": float(np.median(spread / dist)),
        "observations_where_format_moves_more_than_noise": int((dist > spread).sum()),
        "shrink_median_pct": float(100 * np.median(shrink)),
        "shrink_ci95_pct": [100 * x for x in boot(lambda i: np.median(shrink[i]))],
        "observations_shrinking": int((shrink < 0).sum()),
        "instructions_shrinking": int(sum(np.median(shrink[m]) < 0 for m in members)),
        "energy_u_median_vs_independent_bf16": float(np.median([energy_u(q[:, j], bB[:, j]) for j in range(n)])),
        "gripper_flip_observations_vs_independent_bf16": int((grip(Z[f]) != grip(bf[K:])).any(-1).any(0).sum()),
    }
(DATA / "summary.json").write_text(json.dumps(summary, indent=1))

INK, MUTED, GRID, LIGHT = "#0f172a", "#64748b", "#e2e8f0", "#94a3b8"
COLOR = {"nvfp4_static": "#6250d6", "mxfp4_rotated": "#0e9aa7", "fp8": "#475569"}
FONT = "Inter, -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif"


def svg_bars() -> str:
    """Hand-built SVG: one rounded bar per format, BF16's own sample-to-sample distance as the dashed line at 1."""
    W, H, x0, x1, xmax = 1000, 290, 230, 900, 1.2
    X = lambda v: x0 + (x1 - x0) * v / xmax
    top, row, bar = 52, 58, 34
    bottom = top + row * len(FMTS) - (row - bar)
    e = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        e.append(f'<line x1="{X(t):.1f}" y1="{top - 10}" x2="{X(t):.1f}" y2="{bottom + 10}" stroke="{GRID}" stroke-width="1"/>')
        e.append(f'<text x="{X(t):.1f}" y="{bottom + 34}" font-size="13" fill="{MUTED}" text-anchor="middle">{t:g}</text>')
    for k, f in enumerate(FMTS):
        v = summary[f]["format_over_noise_rms"]; y = top + k * row
        e.append(f'<text x="{x0 - 14}" y="{y + bar / 2 + 5}" font-size="15" font-weight="700" fill="{INK}" text-anchor="end">{LABELS[f]}</text>')
        e.append(f'<rect x="{x0}" y="{y}" width="{X(v) - x0:.1f}" height="{bar}" rx="3" fill="{COLOR[f]}"/>')
        e.append(f'<text x="{X(v) + 10:.1f}" y="{y + bar / 2 + 6}" font-size="16" font-weight="700" fill="{INK}">{v:.2f}</text>')
    e.append(f'<line x1="{X(1):.1f}" y1="{top - 10}" x2="{X(1):.1f}" y2="{bottom + 10}" stroke="{INK}" stroke-width="2" stroke-dasharray="6 5"/>')
    e.append(f'<text x="{X(1) + 10:.1f}" y="{top + 12}" font-size="13" fill="{INK}">Two BF16 samples</text>')
    e.append(f'<text x="{X(1) + 10:.1f}" y="{top + 30}" font-size="13" fill="{INK}">of the same input</text>')
    e.append(f'<text x="{X(0.5):.1f}" y="{bottom + 66}" font-size="14" fill="{MUTED}" text-anchor="middle">'
             f'Distance from BF16, relative to two BF16 samples (lower is closer)</text>')
    e.append("</svg>")
    return "\n".join(e)


OUT.mkdir(parents=True, exist_ok=True)
(OUT / "pi05-action-noise.svg").write_text(svg_bars())
print(json.dumps(summary, indent=1))
