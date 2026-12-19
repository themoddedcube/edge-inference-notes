"""Shared, hand-built SVG for every figure on the site, so all of them look the same.

Live text in the site's font (Inter), rounded marks, muted axes, a light vertical grid, no titles inside the figure
(the caption carries them), no error whiskers (intervals are drawn as soft rounded bands where they are the point).
"""
from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

INK, MUTED, GRID, TRACK = "#0f172a", "#64748b", "#e2e8f0", "#eef2f7"
PURPLE, TEAL, AMBER, PINK, RED, SLATE, LIGHT = "#6250d6", "#0e9aa7", "#eda100", "#e87ba4", "#e5484d", "#475569", "#94a3b8"
FONT = "Inter, -apple-system, system-ui, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
W = 1000                          # every figure is 1000 units wide
LABEL, VALUE, TICK, AXIS, LEGEND, NOTE = 17, 18, 15, 16, 16, 15   # type sizes (figures display at ~0.7x)
# Shared layout, so edges line up across figures:
LEFT = 3                          # legends and group headers start here, flush with the page text
LABEL_R = 270                     # row labels end here (right-aligned)
X0, X1 = 290, 900                 # plot area of row charts; value labels run to the right of X1
XY0, XY1 = 110, 960               # plot area of x-y charts (tick labels to the left of XY0)


def num(v: float, fmt: str) -> str:
    """Format a signed number with ASCII signs, which every system font has (U+2212 is missing from some)."""
    return format(v, fmt)


class Chart:
    def __init__(self, height: float):
        self.h = height
        self.e: list[str] = []

    def text(self, x, y, s, size=TICK, fill=MUTED, weight=400, anchor="start", italic=False, rotate=0, middle=False):
        """middle=True centres the text vertically on y (for labels beside bars, dots and arrows)."""
        st = ' font-style="italic"' if italic else ""
        rt = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        mb = ' dominant-baseline="central"' if middle else ""
        self.e.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                      f'text-anchor="{anchor}"{st}{rt}{mb}>{escape(s)}</text>')

    def line(self, x0, y0, x1, y1, stroke=GRID, width=1, dash=None, opacity=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' stroke-opacity="{opacity}"' if opacity < 1 else ""
        self.e.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{stroke}" '
                      f'stroke-width="{width}" stroke-linecap="round"{d}{o}/>')

    def rect(self, x, y, w, h, fill, rx=3, opacity=1, stroke=None, stroke_width=1.5):
        o = f' fill-opacity="{opacity}"' if opacity < 1 else ""
        s = f' stroke="{stroke}" stroke-width="{stroke_width}"' if stroke else ""
        self.e.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{rx}" '
                      f'fill="{fill}"{o}{s}/>')

    def circle(self, x, y, r, fill, ring="#ffffff", ring_width=2):
        self.e.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{ring}" '
                      f'stroke-width="{ring_width}"/>')

    def path(self, pts, stroke, width=2.5, dash=None, fill="none", opacity=1):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        if fill != "none":
            d += " Z"
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{opacity}"' if fill != "none" and opacity < 1 else ""
        sw = f'stroke="{stroke}" stroke-width="{width}"' if stroke else 'stroke="none"'
        self.e.append(f'<path d="{d}" fill="{fill}"{o} {sw} stroke-linejoin="round" stroke-linecap="round"{ds}/>')

    def arrow(self, x0, y, x1, color, width=2.5):
        self.line(x0, y, x1 - 8, y, stroke=color, width=width)
        self.e.append(f'<path d="M{x1:.1f},{y:.1f} L{x1 - 12:.1f},{y - 6:.1f} L{x1 - 12:.1f},{y + 6:.1f} Z" '
                      f'fill="{color}"/>')

    def legend(self, items, x=LEFT, y=28, col=None):
        """Rounded squares and labels across the top, from the left margin. col fixes the column width, so
        several legend rows line up."""
        for label, color in items:
            self.rect(x, y - 9, 18, 18, color, rx=4)
            self.text(x + 28, y, label, size=LEGEND, fill=INK, middle=True)
            x += col if col else 26 + 0.6 * LEGEND * len(label) + 34

    def save(self, path: Path):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h:.0f}" width="{W}" '
                f'height="{self.h:.0f}" font-family="{FONT}">\n<rect width="{W}" height="{self.h:.0f}" fill="#ffffff"/>')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(head + "\n" + "\n".join(self.e) + "\n</svg>\n")


class _Scale:
    def __init__(self, f, r1):
        self.f, self.right = f, r1

    def __call__(self, v):
        return self.f(v)


def lin(d0, d1, r0, r1):
    return _Scale(lambda v: r0 + (r1 - r0) * (v - d0) / (d1 - d0), r1)


def log(d0, d1, r0, r1):
    a, b = math.log10(d0), math.log10(d1)
    return lambda v: r0 + (r1 - r0) * (math.log10(v) - a) / (b - a)


def interval_rows(c: Chart, rows, x, top, row=52, band=14, value_side="right"):
    """Estimate-with-interval rows: a soft rounded band for the 95% interval, a dot for the estimate, the value in
    bold beside the band (value_side "left" when the bands end at the reference line). rows = [(label, value, lo, hi,
    color)], row centres at top, top + row, ..."""
    for k, (label, v, lo, hi, color) in enumerate(rows):
        y = top + k * row
        c.text(LABEL_R, y, label, size=LABEL, fill=INK, weight=700, anchor="end", middle=True)
        c.rect(x(lo), y - band / 2, x(hi) - x(lo), band, color, rx=band / 2, opacity=0.28)
        c.circle(x(v), y, 7.5, color)
        if value_side == "left":
            c.text(x(lo) - 12, y, num(v, "+.2f"), size=VALUE, fill=INK, weight=700, anchor="end", middle=True)
        else:
            c.text(x(hi) + 12, y, num(v, "+.2f"), size=VALUE, fill=INK, weight=700, middle=True)
    return top + (len(rows) - 1) * row


def grid_x(c: Chart, x, ticks, top, bottom, fmt=lambda t: str(t)):
    """Vertical grid lines with their tick labels centred underneath."""
    for t in ticks:
        c.line(x(t), top, x(t), bottom)
        c.text(x(t), bottom + 22, fmt(t), anchor="middle", middle=True)


def reference(c: Chart, xv, top, bottom, label):
    """The dashed reference line, labelled once, centred above it."""
    c.line(xv, top, xv, bottom, stroke=INK, width=2, dash="6 5")
    c.text(xv, top - 14, label, size=NOTE, fill=INK, anchor="middle", middle=True)


def axis_title(c: Chart, y, label, x0=X0, x1=X1):
    """Axis title centred under the plot area."""
    c.text((x0 + x1) / 2, y, label, size=AXIS, anchor="middle", middle=True)


def bar_rows(c: Chart, rows, x, top, row=58, bar=34, fmt="{:.2f}", track=False):
    """Horizontal bars from the plot's left edge. rows = [(label, value, color)], bar tops at top, top + row, ...
    Returns the y of the last bar's bottom."""
    for k, (label, v, color) in enumerate(rows):
        y = top + k * row
        c.text(LABEL_R, y + bar / 2, label, size=LABEL, fill=INK, weight=700, anchor="end", middle=True)
        if track:
            c.rect(X0, y, x.right - X0, bar, TRACK)
        c.rect(X0, y, x(v) - X0, bar, color)
        c.text(x(v) + 10, y + bar / 2, fmt.format(v), size=VALUE, fill=INK, weight=700, middle=True)
    return top + (len(rows) - 1) * row + bar
