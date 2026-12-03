"""Figures of index.md (and the shared cycle of overview.md)."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle

from .style import FS_SMALL, FS_TITLE, LW_THIN, Canvas, Theme, figure


def _panel(c: Canvas, x: float, y: float, w: float, h: float, title: str):
    c.rounded(x, y, w, h, fill="fill", radius=0.08)
    c.text(x + w / 2, y + h - 0.2, title, size=FS_TITLE, weight="bold")


@figure("data-driven-process")
def data_driven_process(t: Theme):
    c = Canvas(t, 7.2, 4.6)
    w, h = 2.3, 1.55
    cx, cy = 3.6, 2.3

    # The cycle behind the panels.
    c.ax.add_patch(
        Circle((cx, cy), 1.55, fill=False, edgecolor=t.faint, lw=10, zorder=0)
    )
    for angle in (45, 135, 225, 315):
        a = np.deg2rad(angle)
        x0, y0 = cx + 1.55 * np.cos(a), cy + 1.55 * np.sin(a)
        # Tangent direction for a clockwise cycle.
        dx, dy = np.sin(a), -np.cos(a)
        c.arrow(
            x0 - 0.12 * dx,
            y0 - 0.12 * dy,
            x0 + 0.14 * dx,
            y0 + 0.14 * dy,
            accent=True,
            lw=2.2,
        )

    # North: design of experiments.
    x, y = cx - w / 2, cy + 0.72
    _panel(c, x, y, w, h, "Design of experiments")
    rng = np.random.default_rng(3)
    pts = rng.uniform(0.05, 0.95, size=(14, 2))
    c.domain(x + 0.75, y + 0.13, 0.82, 0.92, label=None, points=pts)

    # East: data generation.
    x, y = cx + 1.05, cy - h / 2
    _panel(c, x, y, w, h, "Data generation")
    c.dot(x + 0.38, y + 0.62, r=0.05)
    c.block(x + 0.6, y + 0.4, 0.75, 0.45, "f(x)", mono=True, io=False)
    c.arrow(x + 0.44, y + 0.62, x + 0.6, y + 0.62)
    c.arrow(x + 1.35, y + 0.62, x + 1.55, y + 0.62)
    xs = np.linspace(0, 1, 40)
    c.ax.plot(
        x + 1.6 + 0.55 * xs,
        y + 0.3 + 0.75 * np.sin(np.pi * xs) * (1 - 0.4 * xs),
        color=t.fg,
        lw=1.3,
    )
    c.line(
        [(x + 1.6, y + 1.1), (x + 1.6, y + 0.3), (x + 2.18, y + 0.3)],
        head=False,
        lw=LW_THIN,
        color=t.muted,
    )

    # South: machine learning.
    x, y = cx - w / 2, cy - 0.72 - h
    _panel(c, x, y, w, h, "Machine learning")
    xs = np.linspace(0, 1, 60)
    ys = 0.5 + 0.35 * np.sin(2.6 * np.pi * xs) * np.exp(-xs)
    x0, y0, sw, sh = x + 0.45, y + 0.15, 1.4, 0.95
    c.ax.fill_between(
        x0 + sw * xs,
        y0 + sh * (ys - 0.12),
        y0 + sh * (ys + 0.12),
        color=t.faint,
        lw=0,
    )
    c.ax.plot(x0 + sw * xs, y0 + sh * ys, color=t.fg, lw=1.3)
    for px in (0.05, 0.22, 0.4, 0.63, 0.81, 0.97):
        py = 0.5 + 0.35 * np.sin(2.6 * np.pi * px) * np.exp(-px)
        c.dot(x0 + sw * px, y0 + sh * py, r=0.035, accent=True)

    # West: optimization.
    x, y = cx - 1.05 - w, cy - h / 2
    _panel(c, x, y, w, h, "Optimization")
    gx, gy = np.meshgrid(np.linspace(-1, 1, 80), np.linspace(-1, 1, 80))
    gz = (gx - 0.35) ** 2 + 1.6 * (gy + 0.25) ** 2
    ox, oy, s = x + 0.65, y + 0.12, 1.0
    c.ax.contour(
        ox + s * (gx + 1) / 2,
        oy + s * (gy + 1) / 2,
        gz,
        levels=7,
        colors=t.muted,
        linewidths=0.6,
    )
    path = np.array(
        [
            [-0.8, 0.7],
            [-0.35, 0.45],
            [-0.05, 0.05],
            [0.2, -0.15],
            [0.35, -0.25],
        ]
    )
    c.ax.plot(
        ox + s * (path[:, 0] + 1) / 2,
        oy + s * (path[:, 1] + 1) / 2,
        color=t.fg,
        lw=1.2,
        marker="o",
        ms=3,
    )
    c.text(
        ox + s * (0.35 + 1) / 2 + 0.1,
        oy + s * (-0.25 + 1) / 2 - 0.12,
        "best",
        size=FS_SMALL - 1,
        accent=True,
        ha="left",
    )
    c.dot(
        ox + s * (0.35 + 1) / 2, oy + s * (-0.25 + 1) / 2, r=0.05, accent=True
    )
    return c.done()
