"""Figures of notebooks/integration/implement_scipy.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np
from matplotlib.patches import Arc

from .style import FS_SMALL, Canvas, Theme, figure, finish, plot, stable


@figure("one-shot-block")
def one_shot_block(t: Theme):
    c = Canvas(t, 7.2, 2.9)
    y = 1.45
    c.data_icon(0.2, y - 0.25, 0.55, 0.5)
    c.text(0.475, y - 0.42, "1 row", size=FS_SMALL - 1, muted=True)
    c.arrow(0.75, y, 1.2, y)
    # The block and its single call().
    c.rounded(1.2, 0.35, 4.3, 2.3, fill=None, accent=True)
    c.text(
        1.35,
        2.45,
        "ScipyOptimizer.call(data): runs once",
        mono=True,
        size=FS_SMALL - 0.5,
        ha="left",
        accent=True,
    )
    c.text(
        1.35,
        2.2,
        "arm(data) took x0 from the last row",
        size=FS_SMALL - 1,
        ha="left",
        muted=True,
    )
    # Inner loop of scipy.
    c.block(
        1.5,
        y - 0.35,
        1.9,
        0.7,
        "scipy.optimize",
        sub="minimize(f, x0)",
        mono=True,
        size=FS_SMALL,
    )
    c.ax.add_patch(
        Arc(
            (2.45, y - 0.35),
            1.3,
            0.75,
            theta1=180,
            theta2=360,
            color=t.line,
            lw=1.0,
            linestyle=(0, (4, 2.5)),
        )
    )
    c.text(2.45, 0.6, "inner loop: maxiter", size=FS_SMALL - 1, muted=True)
    # Callback records (x, f).
    c.arrow(3.4, y + 0.1, 4.05, y + 0.1, kind="control")
    c.text(
        3.72, y + 0.25, "callback", mono=True, size=FS_SMALL - 1.5, muted=True
    )
    c.rect(4.05, y - 0.45, 1.3, 0.9, fill="fill")
    c.text(4.7, y + 0.3, "history", mono=True, size=FS_SMALL - 0.5)
    for i, s in enumerate(("(x1, f1)", "(x2, f2)", "…")):
        c.text(
            4.7,
            y + 0.05 - i * 0.2,
            s,
            mono=True,
            size=FS_SMALL - 1.5,
            muted=True,
        )
    # data + history.
    c.arrow(5.5, y, 5.95, y)
    c.data_icon(5.95, y - 0.4, 0.6, 0.8, rows=6, accent=True)
    c.text(6.25, y - 0.57, "data + history", mono=True, size=FS_SMALL - 1.5)
    return c.done()


@cache
def _history() -> np.ndarray:
    """Run the notebook example: 10-D objective, CG, maxiter 50, seed 42."""
    import scipy.optimize

    from f3dasm import ExperimentData, create_sampler, datagenerator
    from f3dasm.design import Domain

    @datagenerator(output_names="y")
    def f(x: np.ndarray) -> float:
        return float(0.5 * np.sum(x**4 - 16 * x**2 + 5 * x))

    domain = Domain()
    domain.add_array(name="x", shape=(10,), low=-10, high=10)
    domain.add_output("y")
    data = ExperimentData(domain=domain)
    data = create_sampler("random", seed=42).call(data, n_samples=1)
    f.arm(data)
    data = f.call(data)
    df_in, df_out = data.to_pandas()
    x0 = df_in["x"].iloc[-1]
    history = [float(df_out["y"].iloc[-1])]

    # scipy passes the OptimizeResult only to a parameter of this name.
    def callback(intermediate_result):
        history.append(float(intermediate_result.fun))

    scipy.optimize.minimize(
        fun=f.f,
        x0=x0,
        method="CG",
        options={"maxiter": 50},
        callback=callback,
    )
    return stable(history)


@figure("cg-history")
def cg_history(t: Theme):
    y = _history()
    fig, ax = plot(5.6, 3.0)
    it = np.arange(len(y))
    ax.plot(
        it,
        y,
        color=t.accent,
        lw=1.8,
        marker="o",
        ms=4,
        markeredgecolor=t.fg,
        markeredgewidth=0.5,
    )
    ax.annotate(
        "random start (row 0)",
        (0, y[0]),
        xytext=(10, -2),
        textcoords="offset points",
        fontsize=FS_SMALL,
        va="center",
    )
    ax.set_xlabel("CG iteration (row of the returned data)")
    ax.set_ylabel("$y$")
    ax.grid(True, axis="y")
    return finish(fig)
