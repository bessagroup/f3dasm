"""Figures of notebooks/builtins/builtinfunction.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np

from .style import FS_SMALL, Theme, figure, finish, plot


@cache
def _samples() -> np.ndarray:
    """The 20 random samples of the notebook (seed 42) on [-1, 1]^2."""
    from f3dasm import ExperimentData, create_sampler
    from f3dasm.design import Domain

    domain = Domain()
    domain.add_array(name="x", shape=(2,), low=-1.0, high=1.0)
    domain.add_output("y")
    data = create_sampler("random", seed=42).call(
        data=ExperimentData(domain=domain), n_samples=20
    )
    df_in, _ = data.to_pandas()
    return np.stack(df_in["x"].to_numpy())


@figure("ackley-contour-samples")
def ackley_contour_samples(t: Theme):
    from f3dasm.datageneration.functions import ackley

    x = _samples()
    g0, g1 = np.meshgrid(np.linspace(-1, 1, 200), np.linspace(-1, 1, 200))
    z = np.array(
        [
            ackley(np.array([a, b]))
            for a, b in zip(g0.ravel(), g1.ravel(), strict=True)
        ]
    ).reshape(g0.shape)
    fig, ax = plot(4.6, 3.8)
    cf = ax.contourf(g0, g1, z, levels=14, cmap=t.surface())
    ax.contour(g0, g1, z, levels=14, colors=t.faint, linewidths=0.4)
    ax.scatter(
        x[:, 0],
        x[:, 1],
        s=26,
        color=t.accent,
        edgecolor=t.fg,
        lw=0.6,
        zorder=3,
        label="20 random samples",
    )
    ax.scatter(
        0,
        0,
        marker="+",
        s=100,
        color=t.fg,
        lw=1.4,
        zorder=4,
        label="minimum (0, 0)",
    )
    cb = fig.colorbar(cf, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Ackley $f(x)$")
    cb.outline.set_visible(False)
    ax.set_aspect("equal")
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("$x_0$")
    ax.set_ylabel("$x_1$")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        fontsize=FS_SMALL,
    )
    return finish(fig)
