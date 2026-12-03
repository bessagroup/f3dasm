"""Figures of notebooks/integration/implement_optuna.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np

from .style import FS, FS_SMALL, Canvas, Theme, figure, finish, plot


@figure("optuna-adapter-mapping")
def optuna_adapter_mapping(t: Theme):
    c = Canvas(t, 7.2, 3.0)
    c.text(1.55, 2.8, "f3dasm Parameter", size=FS, weight="bold")
    c.text(5.55, 2.8, "optuna Distribution", size=FS, weight="bold")
    pairs = (
        ("ContinuousParameter", "FloatDistribution"),
        ("DiscreteParameter", "IntDistribution"),
        ("CategoricalParameter", "CategoricalDistribution"),
        ("ConstantParameter", "CategoricalDistribution([value])"),
        ("ArrayParameter", "not supported: ValueError"),
    )
    for i, (left, right) in enumerate(pairs):
        y = 2.35 - i * 0.37
        unsupported = left == "ArrayParameter"
        c.rect(0.3, y - 0.14, 2.5, 0.28, fill="fill")
        c.text(1.55, y, left, mono=True, size=FS_SMALL - 0.5)
        c.rect(
            4.2,
            y - 0.14,
            2.7,
            0.28,
            fill=None if unsupported else "fill",
            linestyle=(0, (1, 2)) if unsupported else "-",
        )
        c.text(
            5.55, y, right, mono=True, size=FS_SMALL - 0.5, muted=unsupported
        )
        c.arrow(2.8, y, 4.2, y, kind="relation", lw=1.0)
    c.text(
        3.5,
        2.55,
        "domain_to_optuna_distributions",
        mono=True,
        size=FS_SMALL - 1.5,
        muted=True,
    )
    # Trial to ExperimentSample.
    y = 0.35
    c.rect(4.2, y - 0.14, 2.7, 0.28, fill="fill", accent=True)
    c.text(5.55, y, "optuna.Trial", mono=True, size=FS_SMALL - 0.5)
    c.rect(0.3, y - 0.14, 2.5, 0.28, fill="fill", accent=True)
    c.text(1.55, y, "ExperimentSample", mono=True, size=FS_SMALL - 0.5)
    c.arrow(4.2, y, 2.8, y, accent=True)
    c.text(
        3.5,
        y + 0.2,
        "suggest_experimentsample",
        mono=True,
        size=FS_SMALL - 1.5,
        accent=True,
    )
    return c.done()


@figure("optuna-update-step-sequence")
def optuna_update_step_sequence(t: Theme):
    c = Canvas(t, 7.2, 3.5)
    lanes = (
        (1.0, "OptunaUpdateStep"),
        (3.6, "optuna study"),
        (6.0, "data_generator"),
    )
    for x, name in lanes:
        c.text(x, 3.3, name, mono=True, size=FS_SMALL, weight="bold")
        c.line([(x, 3.15), (x, 0.15)], kind="relation", lw=0.8)

    def msg(y, x0, x1, label, kind="control", accent=False):
        c.arrow(x0, y, x1, y, kind=kind, accent=accent)
        c.text(
            (x0 + x1) / 2,
            y + 0.12,
            label,
            size=FS_SMALL - 1,
            mono=True,
            accent=accent,
        )

    c.rect(0.25, 2.62, 6.7, 0.42, fill=None, linestyle=(0, (4, 2.5)))
    c.text(
        0.32,
        2.94,
        "arm(data)",
        mono=True,
        size=FS_SMALL - 1.5,
        ha="left",
        muted=True,
    )
    msg(2.75, 1.0, 3.6, "add_trial(...) for each evaluated row")
    c.rect(
        0.25, 0.25, 6.7, 2.25, fill=None, accent=True, linestyle=(0, (4, 2.5))
    )
    c.text(
        0.32,
        2.4,
        "each iteration of (update_step >> data_generator).loop(n)",
        mono=True,
        size=FS_SMALL - 1.5,
        ha="left",
        accent=True,
    )
    msg(2.05, 1.0, 3.6, "1. tell: add_trial(previous result)")
    msg(1.55, 3.6, 1.0, "2. ask() -> Trial")
    c.text(1.08, 1.1, "3. add an open row", size=FS_SMALL - 1, ha="left")
    msg(0.8, 1.0, 6.0, "data with one open row", kind="flow")
    c.text(5.92, 0.5, "4. evaluate it", size=FS_SMALL - 1, ha="right")
    return c.done()


@cache
def _history():
    """The notebook run: 1 random start (seed 0) and 10 TPE steps."""
    import optuna

    from f3dasm import ExperimentData, create_sampler, datagenerator
    from f3dasm._src.optimization.optuna_implementations import (
        optuna_optimizer,
    )
    from f3dasm.design import Domain

    from ._runs import inputs_outputs

    @datagenerator(output_names="y")
    def f(x: float) -> float:
        return x**2 + 1

    domain = Domain()
    domain.add_float(name="x", low=-10, high=10)
    domain.add_output("y")
    data = ExperimentData(domain=domain)
    data = create_sampler("random", seed=0).call(data, n_samples=1)
    f.arm(data)
    data = f.call(data)
    step = optuna_optimizer(
        optuna_sampler=optuna.samplers.TPESampler(seed=42), output_name="y"
    )
    loop = (step >> f).loop(10)
    loop.arm(data)
    x, y = inputs_outputs(loop.call(data))
    return x[:, 0], y[:, 0]


@figure("optuna-1d-history")
def optuna_1d_history(t: Theme):
    x, y = _history()
    fig, ax = plot(5.8, 3.2)
    xs = np.linspace(-10, 10, 300)
    ax.plot(xs, xs**2 + 1, color=t.muted, lw=1.2, zorder=1)
    ax.scatter(
        x,
        y,
        c=np.arange(len(x)),
        cmap=t.sequential(),
        s=40,
        edgecolor=t.fg,
        lw=0.6,
        zorder=3,
    )
    # Points that land on the same place share one label, such as "4, 9".
    groups: list[list[int]] = []
    for i, xi in enumerate(x):
        for g in groups:
            if abs(x[g[0]] - xi) < 0.15:
                g.append(i)
                break
        else:
            groups.append([i])
    for g in groups:
        xg = x[g[0]]
        # A label goes to the left when another point is close on its right.
        left = any(0 < x[h[0]] - xg < 1.2 for h in groups)
        ax.annotate(
            ", ".join(map(str, g)),
            (xg, y[g[0]]),
            xytext=(-5 if left else 5, 5),
            textcoords="offset points",
            ha="right" if left else "left",
            fontsize=FS_SMALL - 1,
        )
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y = x^2 + 1$")
    ax.set_xlim(-10.5, 10.5)
    ax.set_ylim(0, None)
    return finish(fig)
