"""Figures of index.md (and the shared cycle of overview.md)."""

from __future__ import annotations

from functools import cache

import numpy as np
from matplotlib.patches import Circle

from .style import (
    FS_SMALL,
    FS_TITLE,
    LW_THIN,
    Canvas,
    Theme,
    figure,
    finish,
    plot,
)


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


@cache
def _quick_example():
    """Run the Quick Example of index.md, with a seeded TPE sampler."""
    from f3dasm import ExperimentData, create_sampler, datagenerator
    from f3dasm.design import Domain

    from ._runs import inputs_outputs, seeded_tpe

    domain = Domain()
    domain.add_float(name="x0", low=-1.0, high=1.0)
    domain.add_float(name="x1", low=-1.0, high=1.0)
    domain.add_output("y")

    @datagenerator(output_names="y")
    def sphere(x0: float, x1: float) -> float:
        return x0**2 + x1**2

    data = ExperimentData(domain=domain)
    data = create_sampler("random", seed=42).call(data=data, n_samples=20)
    sphere.arm(data=data)
    data = sphere.call(data=data)
    loop = (seeded_tpe("y", seed=0) >> sphere).loop(50)
    loop.arm(data=data)
    data = loop.call(data=data)
    return inputs_outputs(data)


def trajectory_plot(t: Theme, x, y, n_initial: int, bounds, f, ax=None):
    """Contour of ``f`` with the initial design and the optimizer points.

    Shared by the sphere example of index.md and the quickstart.
    """
    if ax is None:
        fig, ax = plot(4.6, 3.8)
    else:
        fig = ax.figure
    (lo0, hi0), (lo1, hi1) = bounds
    g0, g1 = np.meshgrid(
        np.linspace(lo0, hi0, 200), np.linspace(lo1, hi1, 200)
    )
    ax.contourf(g0, g1, f(g0, g1), levels=12, cmap=t.surface())
    ax.contour(g0, g1, f(g0, g1), levels=12, colors=t.faint, linewidths=0.4)
    ax.scatter(
        x[:n_initial, 0],
        x[:n_initial, 1],
        s=22,
        facecolor="none",
        edgecolor=t.fg,
        lw=0.9,
        label=f"initial design ({n_initial})",
        zorder=3,
    )
    it = np.arange(len(x) - n_initial)
    sc = ax.scatter(
        x[n_initial:, 0],
        x[n_initial:, 1],
        c=it,
        cmap=t.sequential(),
        s=18,
        edgecolor="none",
        label=f"optimizer ({len(x) - n_initial})",
        zorder=4,
    )
    best = int(np.argmin(y))
    ax.scatter(
        x[best, 0],
        x[best, 1],
        marker="*",
        s=180,
        facecolor=t.accent,
        edgecolor=t.fg,
        lw=0.8,
        label="best",
        zorder=5,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("optimizer iteration")
    cb.outline.set_visible(False)
    ax.set_xlim(lo0, hi0)
    ax.set_ylim(lo1, hi1)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_0$")
    ax.set_ylabel("$x_1$")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    return fig


@figure("quickstart-sphere-trajectory")
def quickstart_sphere_trajectory(t: Theme):
    x, y = _quick_example()
    fig = trajectory_plot(
        t,
        x,
        y[:, 0],
        n_initial=20,
        bounds=((-1, 1), (-1, 1)),
        f=lambda a, b: a**2 + b**2,
    )
    return finish(fig)
