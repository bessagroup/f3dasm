"""Figures of defaults.md.

``sampler-comparison`` is shared with builtinsamplers.ipynb, and
``optimizer-convergence`` with builtinoptimizers.ipynb.
"""

from __future__ import annotations

from functools import cache

import matplotlib.pyplot as plt
import numpy as np

from .style import FS_SMALL, Theme, best_so_far, figure, finish, stable

# The 18 functions of the table in defaults.md, in table order.
GALLERY = (
    ("ackley", "Ackley"),
    ("beale", "Beale"),
    ("booth", "Booth"),
    ("branin", "Branin"),
    ("crossintray", "Cross-in-Tray"),
    ("dixonprice", "Dixon Price"),
    ("easom", "Easom"),
    ("eggholder", "Eggholder"),
    ("griewank", "Griewank"),
    ("levy", "Levy"),
    ("rastrigin", "Rastrigin"),
    ("rosenbrock", "Rosenbrock"),
    ("rotatedhyperellipsoid", "Rot. Hyper-Ellipsoid"),
    ("schwefel", "Schwefel"),
    ("sphere", "Sphere"),
    ("styblinskitang", "Styblinski-Tang"),
    ("threehump", "Three-Hump"),
    ("zakharov", "Zakharov"),
)


# =============================================================================
# sampler-comparison
# =============================================================================


@cache
def _samples() -> dict[str, np.ndarray]:
    from f3dasm import ExperimentData, create_sampler
    from f3dasm.design import make_nd_continuous_domain

    from ._runs import inputs_outputs

    domain = make_nd_continuous_domain(bounds=[[0.0, 1.0], [0.0, 1.0]])
    out = {}
    for name, kwargs in (
        ("random", {"seed": 42}),
        ("latin", {"seed": 42}),
        ("sobol", {"seed": 42}),
        ("grid", {"stepsize_continuous_parameters": 1 / 3}),
    ):
        data = create_sampler(name, **kwargs).call(
            ExperimentData(domain=domain), n_samples=16
        )
        out[name] = inputs_outputs(data)[0]
    return out


@figure("sampler-comparison")
def sampler_comparison(t: Theme):
    samples = _samples()
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.25), sharey=True)
    for ax, name in zip(
        axes, ("random", "latin", "sobol", "grid"), strict=True
    ):
        x = samples[name]
        if name == "latin":
            # One point per row and per column of the 16 strata.
            for k in range(1, 16):
                ax.axvline(k / 16, color=t.faint, lw=0.5, zorder=0)
                ax.axhline(k / 16, color=t.faint, lw=0.5, zorder=0)
        ax.scatter(
            x[:, 0],
            x[:, 1],
            s=16,
            color=t.accent if name == "latin" else t.fg,
            edgecolor=t.fg if name == "latin" else "none",
            lw=0.5,
            zorder=3,
            clip_on=False,
        )
        ax.set_title(f'"{name}"', family="monospace", fontsize=FS_SMALL + 0.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("$x_0$")
    axes[0].set_ylabel("$x_1$")
    return finish(fig)


# =============================================================================
# benchmark-gallery
# =============================================================================


@cache
def _surface(name: str, n: int = 90):
    from f3dasm._src.datageneration.benchmarkfunctions import (
        BENCHMARK_BOUNDS,
        BENCHMARK_FUNCTIONS,
    )

    f = BENCHMARK_FUNCTIONS[name]
    lo, hi = BENCHMARK_BOUNDS[name]
    lo1, hi1 = (0.0, 15.0) if name == "branin" else (lo, hi)
    g0, g1 = np.meshgrid(np.linspace(lo, hi, n), np.linspace(lo1, hi1, n))
    z = np.array(
        [
            f(np.array([a, b]))
            for a, b in zip(g0.ravel(), g1.ravel(), strict=True)
        ],
        dtype=float,
    ).reshape(g0.shape)
    # Rank scale: every function shows its structure, whatever its range
    # of values. Values are rounded first, so that a flat plateau (Easom)
    # gets one rank instead of rounding noise.
    from scipy.stats import rankdata

    scaled = np.round((z - z.min()) / float(z.max() - z.min()), 9)
    ranks = rankdata(scaled, method="average").reshape(z.shape) / z.size
    best = np.unravel_index(np.argmin(z), z.shape)
    return (lo, hi, lo1, hi1), ranks, (g0[best], g1[best])


@figure("benchmark-gallery")
def benchmark_gallery(t: Theme):
    fig, axes = plt.subplots(3, 6, figsize=(7.4, 4.3))
    for ax, (name, title) in zip(axes.ravel(), GALLERY, strict=True):
        extent, ranks, (bx, by) = _surface(name)
        ax.imshow(
            ranks,
            origin="lower",
            extent=extent,
            cmap=t.surface(),
            aspect="auto",
            interpolation="bilinear",
        )
        ax.contour(
            np.linspace(extent[0], extent[1], ranks.shape[1]),
            np.linspace(extent[2], extent[3], ranks.shape[0]),
            ranks,
            levels=7,
            colors=t.muted,
            linewidths=0.35,
        )
        ax.scatter([bx], [by], s=14, color=t.accent, edgecolor=t.fg, lw=0.5)
        ax.set_title(title, fontsize=FS_SMALL - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color(t.faint)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    return fig


# =============================================================================
# optimizer-convergence
# =============================================================================


@cache
def _convergence() -> dict[str, np.ndarray]:
    """Run the four built-in optimizers on the paraboloid of the notebook.

    Every run starts from the same 10-point Latin hypercube design. The
    scipy optimizers start from its last point, as their ``arm`` does.
    """
    from f3dasm import (
        ExperimentData,
        create_optimizer,
        create_sampler,
        datagenerator,
    )
    from f3dasm.design import Domain

    from ._runs import inputs_outputs, seeded_tpe

    domain = Domain()
    domain.add_float(name="x0", low=-5.0, high=5.0)
    domain.add_float(name="x1", low=-5.0, high=5.0)
    domain.add_output("y")

    @datagenerator(output_names="y")
    def f(x0: float, x1: float) -> float:
        return (x0 - 1.5) ** 2 + (x1 + 2.0) ** 2

    data = ExperimentData(domain=domain)
    data = create_sampler("latin", seed=42).call(data, n_samples=10)
    f.arm(data)
    initial = f.call(data)
    x_init, y_init = inputs_outputs(initial)

    runs: dict[str, np.ndarray] = {}
    loop = (seeded_tpe("y", seed=0) >> f).loop(30)
    loop.arm(initial)
    runs["tpe"] = inputs_outputs(loop.call(initial))[1][:, 0]

    array_domain = Domain()
    array_domain.add_array(name="x", shape=(2,), low=-5.0, high=5.0)
    array_domain.add_output("y")

    @datagenerator(output_names="y")
    def f_array(x: np.ndarray) -> float:
        return float(np.sum((x - np.array([1.5, -2.0])) ** 2))

    start = ExperimentData(
        domain=array_domain,
        input_data=[{"x": row} for row in x_init],
        output_data=[{"y": float(v)} for v in y_init[:, 0]],
    )
    for key, name in (
        ("cg", "cg"),
        ("lbfgsb", "lbfgsb"),
        ("neldermead", "nelder_mead"),
    ):
        opt = create_optimizer(
            name,
            data_generator=f_array,
            output_name="y",
            input_name="x",
            maxiter=30,
        )
        opt.arm(start)
        result = opt.call(start)
        _, out = result.to_pandas()
        runs[key] = out["y"].to_numpy(dtype=float)
    return runs


@figure("optimizer-convergence")
def optimizer_convergence(t: Theme):
    runs = _convergence()
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    styles = {
        "tpe": dict(color=t.accent, lw=2.0, ls="-"),
        "cg": dict(color=t.fg, lw=1.4, ls="-"),
        "lbfgsb": dict(color=t.fg, lw=1.4, ls=(0, (5, 2))),
        "neldermead": dict(color=t.muted, lw=1.4, ls=(0, (1, 1.5))),
    }
    labels = {
        "tpe": '"tpe"',
        "cg": '"cg"',
        "lbfgsb": '"lbfgsb"',
        "neldermead": '"neldermead"',
    }
    for key, y in runs.items():
        best = best_so_far(stable(y, floor=1e-7))
        ax.step(
            np.arange(1, len(best) + 1),
            best,
            where="post",
            label=labels[key],
            **styles[key],
        )
    ax.axvline(10.5, color=t.muted, lw=0.8, ls=(0, (1, 2)))
    ax.text(
        10.2,
        0.06,
        "optimizer starts",
        transform=ax.get_xaxis_transform(),
        fontsize=FS_SMALL,
        color=t.muted,
        va="bottom",
        ha="right",
    )
    ax.set_yscale("log")
    # cg and lbfgsb reach about 1e-15 in one or two iterations.
    ax.set_ylim(1e-6, None)
    ax.set_xlabel("rows in ExperimentData (10 initial + optimizer)")
    ax.set_ylabel("best $y$ so far")
    ax.legend(loc="upper right", ncol=2, prop={"family": "monospace"})
    ax.grid(True, axis="y", which="major")
    return finish(fig)
