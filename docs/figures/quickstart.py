"""Figures of notebooks/quickstart.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np

from .index import trajectory_plot
from .style import (
    DOMAIN_POINTS,
    FS_SMALL,
    Canvas,
    Theme,
    best_so_far,
    figure,
    finish,
    plot,
)

N_INITIAL = 10
N_TPE = 30
MINIMUM = (1.5, -2.0)


def _paraboloid(x0, x1):
    return (x0 - 1.5) ** 2 + (x1 + 2.0) ** 2


@cache
def _run():
    """Run the quickstart, with a seeded TPE sampler."""
    from f3dasm import ExperimentData, create_sampler, datagenerator
    from f3dasm.design import Domain

    from ._runs import inputs_outputs, seeded_tpe

    domain = Domain()
    domain.add_float(name="x0", low=-5.0, high=5.0)
    domain.add_float(name="x1", low=-5.0, high=5.0)
    domain.add_output("y")

    data = ExperimentData(domain=domain)
    data = create_sampler("latin", seed=42).call(data, n_samples=N_INITIAL)

    @datagenerator(output_names="y")
    def f(x0: float, x1: float) -> float:
        return _paraboloid(x0, x1)

    f.arm(data)
    data = f.call(data)
    loop = (seeded_tpe("y", seed=0) >> f).loop(N_TPE)
    loop.arm(data)
    data = loop.call(data)
    x, y = inputs_outputs(data)
    return x, y[:, 0]


@figure("quickstart-workflow")
def quickstart_workflow(t: Theme):
    c = Canvas(t, 7.4, 2.5)
    y = 1.45

    def label(x, n, s):
        c.text(x, 2.3, f"{n}", size=FS_SMALL, muted=True)
        c.text(x, 0.42, s, size=FS_SMALL, mono=True)

    c.domain(0.2, y - 0.4, 0.8, 0.8, label=None, points=DOMAIN_POINTS)
    label(0.6, 1, "Domain()")
    c.line([(1.0, y), (1.25, y)], kind="relation")
    c.data_icon(1.25, y - 0.25, 0.55, 0.5)
    label(1.525, 2, "ExperimentData\n(domain)")
    c.arrow(1.8, y, 2.2, y)
    c.block(2.2, y - 0.3, 0.8, 0.6, "latin", mono=True, size=FS_SMALL)
    label(2.6, 3, "sampler\n.call(data)")
    c.arrow(3.0, y, 3.3, y)
    c.block(3.3, y - 0.3, 0.6, 0.6, "f", mono=True)
    label(3.6, 4, "f.call(data)")
    c.arrow(3.9, y, 4.25, y)
    # The optimization loop.
    c.rounded(4.25, y - 0.62, 1.85, 1.07, fill=None, accent=True)
    c.block(4.35, y - 0.22, 0.95, 0.44, "tpe", mono=True, size=FS_SMALL)
    c.arrow(5.3, y, 5.45, y)
    c.block(5.45, y - 0.22, 0.5, 0.44, "f", mono=True, size=FS_SMALL)
    c.line(
        [
            (5.95, y),
            (6.0, y),
            (6.0, y - 0.45),
            (4.825, y - 0.45),
            (4.825, y - 0.22),
        ],
        accent=True,
    )
    c.text(5.45, y - 0.53, "x30", size=FS_SMALL - 1, accent=True)
    label(5.175, 5, "(update_step >> f)\n.loop(30)")
    c.arrow(6.1, y, 6.45, y)
    c.data_icon(6.45, y - 0.3, 0.6, 0.6, rows=4, accent=True)
    label(6.75, 6, "to_pandas()")
    c.text(6.75, y + 0.45, "40 rows", size=FS_SMALL, muted=True)
    return c.done()


@figure("quickstart-initial-design")
def quickstart_initial_design(t: Theme):
    x, y = _run()
    x, y = x[:N_INITIAL], y[:N_INITIAL]
    fig, ax = plot(4.6, 3.8)
    g0, g1 = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-5, 5, 200))
    ax.contour(
        g0,
        g1,
        _paraboloid(g0, g1),
        levels=10,
        colors=t.faint,
        linewidths=0.7,
    )
    # One point per row and column of the 10 Latin hypercube strata.
    for k in range(1, N_INITIAL):
        v = -5 + 10 * k / N_INITIAL
        ax.axvline(v, color=t.faint, lw=0.4, ls=(0, (1, 2)), zorder=0)
        ax.axhline(v, color=t.faint, lw=0.4, ls=(0, (1, 2)), zorder=0)
    sc = ax.scatter(
        x[:, 0],
        x[:, 1],
        c=y,
        cmap=t.sequential().reversed(),
        s=40,
        edgecolor=t.fg,
        lw=0.6,
        zorder=3,
    )
    ax.scatter(
        *MINIMUM,
        marker="+",
        s=120,
        color=t.fg,
        lw=1.5,
        zorder=4,
    )
    ax.annotate(
        "true minimum\n(1.5, -2)",
        MINIMUM,
        xytext=(12, -22),
        textcoords="offset points",
        fontsize=FS_SMALL,
        color=t.fg,
    )
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("$y$")
    cb.outline.set_visible(False)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_aspect("equal")
    ax.set_xlabel("$x_0$")
    ax.set_ylabel("$x_1$")
    return finish(fig)


@figure("quickstart-convergence")
def quickstart_convergence(t: Theme):
    _, y = _run()
    fig, ax = plot(5.8, 3.1)
    n = np.arange(1, len(y) + 1)
    ax.scatter(n, y, s=12, color=t.muted, label="y of each row", zorder=2)
    ax.step(
        n,
        best_so_far(y),
        where="post",
        color=t.accent,
        lw=2,
        label="best so far",
        zorder=3,
    )
    ax.axvline(N_INITIAL + 0.5, color=t.muted, lw=0.8, ls=(0, (1, 2)))
    ax.text(
        N_INITIAL / 2 + 0.5,
        0.03,
        "Latin hypercube",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=FS_SMALL,
        color=t.muted,
    )
    ax.text(
        N_INITIAL + 1.5,
        0.03,
        "TPE",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=FS_SMALL,
        color=t.muted,
    )
    ax.set_yscale("log")
    ax.set_xlabel("row of ExperimentData (evaluation)")
    ax.set_ylabel("$y$")
    ax.legend(loc="upper right")
    return finish(fig)


@figure("quickstart-tpe-trajectory")
def quickstart_tpe_trajectory(t: Theme):
    x, y = _run()
    fig = trajectory_plot(
        t,
        x,
        y,
        n_initial=N_INITIAL,
        bounds=((-5, 5), (-5, 5)),
        f=_paraboloid,
    )
    return finish(fig)
