"""Figures of notebooks/data-driven/carstoppingdistance.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch

from .style import (
    FS,
    FS_SMALL,
    LW,
    LW_THIN,
    Canvas,
    Theme,
    figure,
    finish,
    plot,
    print_layout,
)


def _car(c: Canvas, x: float, y: float, accent: bool = True) -> None:
    """A side view of a car with its front at ``x``, wheels on ``y``."""
    t = c.t
    edge = t.accent if accent else t.line
    face = t.accent_fill if accent else t.fill
    body = FancyBboxPatch(
        (x - 0.95, y + 0.08),
        0.95,
        0.22,
        boxstyle="round,pad=0,rounding_size=0.06",
        facecolor=face,
        edgecolor=edge,
        lw=LW,
        zorder=3,
    )
    cabin = FancyBboxPatch(
        (x - 0.72, y + 0.3),
        0.48,
        0.17,
        boxstyle="round,pad=0,rounding_size=0.06",
        facecolor=face,
        edgecolor=edge,
        lw=LW,
        zorder=2.9,
    )
    c.ax.add_patch(cabin)
    c.ax.add_patch(body)
    for wx in (x - 0.75, x - 0.2):
        c.ax.add_patch(
            Circle(
                (wx, y + 0.08),
                0.08,
                facecolor=t.line,
                edgecolor=t.line,
                zorder=4,
            )
        )


@figure("reaction-braking-stopping")
def reaction_braking_stopping(t: Theme):
    c = Canvas(t, 7.2, 2.6)
    road = 0.75
    x_hazard, x_brake, x_stop = 1.3, 3.0, 6.3

    # Road.
    c.line([(0.2, road), (7.0, road)], head=False, lw=LW, color=t.line)
    _car(c, x_hazard, road)
    # Ghost of the car where it stands still.
    _car(c, x_stop, road, accent=False)

    for x, label in (
        (x_hazard, "hazard\ndetected"),
        (x_brake, "braking\nbegins"),
        (x_stop, "the car\nstands still"),
    ):
        c.line(
            [(x, road - 0.12), (x, 2.2)],
            kind="relation",
            lw=LW_THIN,
            color=t.muted,
        )
        c.dot(x, road, r=0.045, color=t.fg, zorder=5)
        c.text(x, road - 0.38, label, size=FS_SMALL, va="center")

    def span(x0, x1, y, label):
        c.line([(x0, y), (x1, y)], both=True, lw=LW_THIN, color=t.fg)
        c.text((x0 + x1) / 2, y + 0.16, label, size=FS)

    span(x_hazard, x_brake, 1.45, "reaction $d_r = z\\,x$")
    span(x_brake, x_stop, 1.45, "braking $d_b = x^2 / (2 \\mu g)$")
    span(x_hazard, x_stop, 2.0, "stopping distance $y = d_r + d_b$")
    return c.done()


MU_Z, SIGMA_Z = 1.5, 0.5


@figure("reaction-time-pdf")
def reaction_time_pdf(t: Theme):
    from scipy.stats import norm

    fig, ax = plot(5.2, 2.6)
    z = np.linspace(-0.25, 3.25, 300)
    p = norm.pdf(z, MU_Z, SIGMA_Z)
    ax.plot(z, p, color=t.fg, lw=1.6)
    band = (z >= MU_Z - SIGMA_Z) & (z <= MU_Z + SIGMA_Z)
    ax.fill_between(z[band], p[band], color=t.accent_fill, lw=0)
    ax.axvline(MU_Z, color=t.accent, lw=1.5)
    ax.annotate(
        r"$\mu_z = 1.5$ s",
        (MU_Z, norm.pdf(MU_Z, MU_Z, SIGMA_Z)),
        xytext=(-8, -4),
        textcoords="offset points",
        fontsize=FS_SMALL,
        color=t.fg,
        va="top",
        ha="right",
    )
    ax.annotate(
        "",
        (MU_Z - SIGMA_Z, 0.3),
        (MU_Z + SIGMA_Z, 0.3),
        arrowprops=dict(
            arrowstyle="<|-|>", color=t.fg, lw=0.8, mutation_scale=8
        ),
    )
    ax.text(
        MU_Z + SIGMA_Z + 0.05,
        0.3,
        r"$\pm\sigma_z = 0.5$ s",
        fontsize=FS_SMALL,
        va="center",
    )
    ax.set_xlabel("reaction time $z$ (s)")
    ax.set_ylabel("probability density")
    ax.set_ylim(0, None)
    ax.set_xlim(z[0], z[-1])
    return finish(fig)


@cache
def _stopping_data():
    """The 100 velocities of the notebook with one draw of z (seed 0)."""
    rng = np.random.default_rng(0)
    x = np.linspace(3, 83, 100)
    z = rng.normal(MU_Z, SIGMA_Z, size=x.size)
    return x, z * x + 0.1 * x**2


@figure("stopping-distance-scatter")
def stopping_distance_scatter(t: Theme):
    x, y = _stopping_data()
    fig, ax = plot(5.6, 3.2)
    xs = np.linspace(0, 85, 200)
    mean = MU_Z * xs + 0.1 * xs**2
    ax.fill_between(
        xs,
        mean - SIGMA_Z * xs,
        mean + SIGMA_Z * xs,
        color=t.faint,
        alpha=0.6,
        lw=0,
        label=r"mean $\pm\,\sigma_z x$",
    )
    ax.plot(xs, mean, color=t.accent, lw=2, label=r"mean: $1.5\,x + 0.1\,x^2$")
    ax.scatter(x, y, s=10, color=t.fg, label="sampled $y(x)$", zorder=3)
    ax.set_xlabel("velocity $x$ (m/s)")
    ax.set_ylabel("stopping distance $y$ (m)")
    ax.set_xlim(0, 85)
    ax.set_ylim(0, None)
    ax.legend(loc="upper left")
    return finish(fig)


@figure("block-vs-datagenerator")
def block_vs_datagenerator(t: Theme):
    c = Canvas(t, 7.4, 3.2)
    # Left: a Block works on all the data in one call.
    c.text(
        0.2,
        3.0,
        "Block.call(data)",
        mono=True,
        size=FS_SMALL + 0.5,
        ha="left",
        weight="bold",
    )
    c.text(
        0.2,
        2.72,
        "you write the loop over the samples",
        size=FS_SMALL,
        muted=True,
        ha="left",
    )
    w, h = c.table(
        0.3,
        0.85,
        n_rows=5,
        in_cols=("x",),
        out_cols=("distance",),
        col_w=0.62,
        status=False,
        row_h=0.24,
        size=FS_SMALL - 1,
    )
    c.rounded(0.15, 0.6, w + 0.3, h + 0.5, fill=None, accent=True)
    c.text(
        0.3 + w / 2,
        0.72,
        "for _, sample in data: ...",
        mono=True,
        size=FS_SMALL - 1.5,
        accent=True,
    )

    # Right: a DataGenerator executes one sample at a time.
    x0 = 2.9
    c.text(
        x0,
        3.0,
        "DataGenerator.execute(sample)",
        mono=True,
        size=FS_SMALL + 0.5,
        ha="left",
        weight="bold",
    )
    c.text(
        x0,
        2.72,
        "f3dasm runs it once per open sample",
        size=FS_SMALL,
        muted=True,
        ha="left",
    )
    modes = (
        ("sequential", "one after the other"),
        ("parallel", "one process per core"),
        ("cluster", "one job per node"),
    )
    for i, (mode, what) in enumerate(modes):
        y = 2.1 - i * 0.68
        c.text(
            x0, y + 0.18, f'mode="{mode}"', mono=True, size=FS_SMALL, ha="left"
        )
        c.text(x0, y - 0.06, what, size=FS_SMALL - 1, muted=True, ha="left")
        if mode == "sequential":
            # One sample after the other, in time order.
            places = [(4.75 + k * 0.62, y + 0.06) for k in range(4)]
        else:
            # Three at the same time, then the next ones.
            places = [
                (4.75 + (k // 3) * 0.62, y + 0.26 - (k % 3) * 0.2)
                for k in range(4)
            ]
        for k, (bx, by) in enumerate(places):
            c.block(
                bx,
                by - 0.08,
                0.52,
                0.16,
                f"sample {k}",
                mono=True,
                size=FS_SMALL - 2.5,
                accent=(k == 0),
            )
            if mode == "sequential" and k:
                c.arrow(bx - 0.1, by, bx, by, lw=0.8)
        unit = {"parallel": "core", "cluster": "node"}.get(mode)
        if unit:
            for r in range(3):
                c.text(
                    4.68,
                    y + 0.26 - r * 0.2,
                    f"{unit} {r + 1}",
                    size=FS_SMALL - 2.5,
                    muted=True,
                    ha="right",
                )
        c.arrow(4.75, y - 0.3, 7.2, y - 0.3, lw=0.6, color=t.muted)
        c.text(
            7.25,
            y - 0.3,
            "t",
            size=FS_SMALL - 2,
            muted=True,
            ha="left",
            style="italic",
        )
    return c.done()


# The four stages of the car study, as (stage, method).
_CAR_STAGES = (
    ("Design of\nexperiments", "random\nsampler"),
    ("Data\ngeneration", "$y = zx + 0.1x^2$"),
    ("Machine\nlearning", "linear\nregression"),
    ("Optimization", "TPE"),
)


@figure("car-pipeline")
def car_pipeline(t: Theme):
    c = Canvas(t, 7.2, 1.3)
    c.stages(_CAR_STAGES, x0=0.2, icon=(0.5, 0.42), arrow=0.25)
    return c.done()


@print_layout("car-pipeline")
def car_pipeline_print(t: Theme, width: float):
    c = Canvas(t, width, 1.1)
    c.stages(_CAR_STAGES)
    return c.done()
