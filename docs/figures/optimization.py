"""Figures of notebooks/optimization/optimization.ipynb.

``optimizer-shapes`` is shared with builtinoptimizers.ipynb.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from matplotlib.patches import Arc

from .style import (
    FS_SMALL,
    Canvas,
    Theme,
    best_so_far,
    figure,
    finish,
    plot,
    print_layout,
    stable,
)


def _rows(c: Canvas, x, y, statuses, w=1.25, rh=0.2):
    """A narrow ExperimentData table that shows only the status column."""
    c.rect(x, y + rh * len(statuses), w, rh, fill="faint")
    c.text(
        x + w / 2,
        y + rh * (len(statuses) + 0.5),
        "job_status",
        mono=True,
        size=FS_SMALL - 1.5,
    )
    for i, status in enumerate(statuses):
        ry = y + rh * (len(statuses) - 1 - i)
        accent = status != "finished"
        c.rect(x, ry, w, rh, fill="fill", accent=accent)
        c.text(x + w / 2, ry + rh / 2, status, mono=True, size=FS_SMALL - 1.5)


@figure("ask-tell-cycle")
def ask_tell_cycle(t: Theme):
    c = Canvas(t, 7.2, 2.3)
    y = 0.9
    # Before: k finished rows.
    _rows(c, 0.2, y, ["finished"] * 3)
    c.text(0.825, y - 0.2, "data", mono=True, size=FS_SMALL)
    c.arrow(1.45, y + 0.3, 1.85, y + 0.3)
    c.block(
        1.85, y + 0.02, 1.25, 0.56, "update_step", mono=True, size=FS_SMALL
    )
    c.text(
        2.475,
        y - 0.2,
        "asks for one\ncandidate",
        size=FS_SMALL - 1,
        muted=True,
        va="top",
    )
    c.arrow(3.1, y + 0.3, 3.45, y + 0.3)
    _rows(c, 3.45, y - 0.1, ["finished"] * 3 + ["open"])
    c.arrow(4.7, y + 0.3, 5.05, y + 0.3)
    c.block(
        5.05, y + 0.02, 1.35, 0.56, "data_generator", mono=True, size=FS_SMALL
    )
    c.text(
        5.725,
        y - 0.2,
        "evaluates the\nopen row",
        size=FS_SMALL - 1,
        muted=True,
        va="top",
    )
    c.arrow(6.4, y + 0.3, 6.75, y + 0.3)
    c.text(6.95, y + 0.3, "+1\nrow", size=FS_SMALL, ha="center")
    # The loop.
    c.line(
        [(6.6, y + 0.3), (6.6, 1.95), (2.475, 1.95), (2.475, y + 0.58)],
        accent=True,
    )
    c.text(
        4.55,
        2.07,
        ".loop(n): repeat n times",
        mono=True,
        size=FS_SMALL,
        accent=True,
    )
    c.text(4.075, y - 0.3, "one new open row", size=FS_SMALL - 1, accent=True)
    return c.done()


@figure("optimizer-shapes")
def optimizer_shapes(t: Theme):
    c = Canvas(t, 7.4, 3.0)
    # Left: ask/tell inside a LoopBlock.
    c.text(
        0.2,
        2.75,
        "ask/tell: tpesampler",
        size=FS_SMALL + 1,
        weight="bold",
        ha="left",
    )
    y = 1.75
    c.data_icon(0.2, y - 0.18, 0.4, 0.36, rows=2)
    c.arrow(0.6, y, 0.8, y)
    c.rounded(0.8, y - 0.6, 2.5, 1.0, fill=None, accent=True)
    c.block(
        0.9,
        y - 0.22,
        0.95,
        0.44,
        "update_step",
        mono=True,
        size=FS_SMALL - 1.5,
    )
    c.arrow(1.85, y, 2.0, y)
    c.block(
        2.0,
        y - 0.22,
        1.15,
        0.44,
        "data_generator",
        mono=True,
        size=FS_SMALL - 1.5,
    )
    c.line(
        [
            (3.15, y),
            (3.2, y),
            (3.2, y - 0.45),
            (1.375, y - 0.45),
            (1.375, y - 0.22),
        ],
        accent=True,
    )
    c.text(
        2.3, y - 0.53, ".loop(n)", mono=True, size=FS_SMALL - 1, accent=True
    )
    c.arrow(3.3, y, 3.45, y)
    c.data_icon(3.45, y - 0.18, 0.4, 0.36, rows=2)
    c.text(
        2.05,
        0.75,
        "f3dasm runs the loop:\none row per iteration",
        size=FS_SMALL,
        muted=True,
    )

    # Right: one-shot block with its own inner loop.
    x = 4.15
    c.text(
        x,
        2.75,
        "one-shot: cg, lbfgsb, nelder_mead",
        size=FS_SMALL + 1,
        weight="bold",
        ha="left",
    )
    c.data_icon(x, y - 0.18, 0.4, 0.36, rows=2)
    c.arrow(x + 0.4, y, x + 0.6, y)
    c.block(x + 0.6, y - 0.55, 1.95, 1.1, "", accent=True)
    c.text(
        x + 1.575,
        y + 0.33,
        "scipy.optimize.minimize",
        mono=True,
        size=FS_SMALL - 1.5,
    )
    c.ax.add_patch(
        Arc(
            (x + 1.575, y - 0.1),
            0.85,
            0.55,
            theta1=200,
            theta2=160,
            color=t.line,
            lw=1.0,
            linestyle=(0, (4, 2.5)),
        )
    )
    c.text(x + 1.575, y - 0.1, "maxiter", mono=True, size=FS_SMALL - 1.5)
    c.arrow(x + 2.55, y, x + 2.7, y)
    c.data_icon(x + 2.7, y - 0.18, 0.4, 0.36, rows=2)
    c.text(
        x + 1.575,
        0.75,
        "scipy runs the loop in one call():\nthe history is added to the data",
        size=FS_SMALL,
        muted=True,
    )

    # Do not wrap the one-shot block in a LoopBlock.
    c.text(
        x + 1.45,
        0.22,
        "Do not wrap it in .loop(n): that runs scipy's whole loop n times.",
        size=FS_SMALL - 1,
        accent=True,
    )
    return c.done()


# =============================================================================
# tpe-vs-lbfgsb
# =============================================================================


@cache
def _runs() -> dict[str, np.ndarray]:
    """The three runs of the optimization tutorial (TPE seeded)."""
    from f3dasm import Block, ExperimentData, create_sampler, datagenerator
    from f3dasm._src.experimentsample import ExperimentSample
    from f3dasm.design import Domain
    from f3dasm.optimization import lbfgsb

    from ._runs import inputs_outputs, seeded_tpe

    domain = Domain()
    domain.add_float(name="x0", low=-5.0, high=5.0)
    domain.add_float(name="x1", low=-5.0, high=5.0)
    domain.add_output("y")

    @datagenerator(output_names="y")
    def f(x0: float, x1: float) -> float:
        return (x0 - 1.5) ** 2 + (x1 + 2.0) ** 2

    runs = {}
    data = ExperimentData(domain=domain)
    data = create_sampler("latin", seed=42).call(data, n_samples=10)
    f.arm(data)
    data = f.call(data)
    loop = (seeded_tpe("y", seed=0) >> f).loop(50)
    loop.arm(data)
    runs["TPE"] = inputs_outputs(loop.call(data))[1][:, 0]

    scipy_domain = Domain()
    scipy_domain.add_array(name="x", shape=(2,), low=-5.0, high=5.0)
    scipy_domain.add_output("y")

    @datagenerator(output_names="y")
    def f_array(x: np.ndarray) -> float:
        return float(np.sum((x - np.array([1.5, -2.0])) ** 2))

    scipy_data = ExperimentData(domain=scipy_domain)
    scipy_data = create_sampler("random", seed=0).call(scipy_data, n_samples=1)
    f_array.arm(scipy_data)
    scipy_data = f_array.call(scipy_data)
    opt = lbfgsb(
        data_generator=f_array, output_name="y", input_name="x", maxiter=50
    )
    opt.arm(scipy_data)
    _, out = opt.call(scipy_data).to_pandas()
    runs["L-BFGS-B"] = out["y"].to_numpy(dtype=float)

    class RandomSearchUpdateStep(Block):
        def __init__(self, seed=None):
            self._rng = np.random.default_rng(seed)

        def call(self, data, **kwargs):
            values = {
                name: float(self._rng.uniform(p.lower_bound, p.upper_bound))
                for name, p in data.domain.input_space.items()
            }
            new = ExperimentData.from_data(
                data={0: ExperimentSample(_input_data=values)},
                domain=data.domain,
                project_dir=data._project_dir,
            )
            return data + new

    rs = ExperimentData(domain=domain)
    rs = create_sampler("latin", seed=42).call(rs, n_samples=5)
    f.arm(rs)
    rs = f.call(rs)
    loop = (RandomSearchUpdateStep(seed=0) >> f).loop(20)
    loop.arm(rs)
    runs["RandomSearchUpdateStep"] = inputs_outputs(loop.call(rs))[1][:, 0]
    return runs


@figure("tpe-vs-lbfgsb")
def tpe_vs_lbfgsb(t: Theme):
    runs = _runs()
    fig, ax = plot(6.0, 3.3)
    styles = {
        "TPE": dict(color=t.accent, lw=2.0),
        "L-BFGS-B": dict(color=t.fg, lw=1.5, ls=(0, (5, 2))),
        "RandomSearchUpdateStep": dict(color=t.muted, lw=1.5),
    }
    notes = {
        "TPE": "10 initial + 50 TPE",
        "L-BFGS-B": "1 initial + scipy history",
        "RandomSearchUpdateStep": "5 initial + 20 random",
    }
    for key, y in runs.items():
        best = best_so_far(stable(y, floor=1e-7))
        ax.step(
            np.arange(1, len(best) + 1),
            best,
            where="post",
            label=f"{key} ({notes[key]})",
            **styles[key],
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-6, None)
    ax.set_xlabel("row of ExperimentData")
    ax.set_ylabel("best $y$ so far")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.02))
    ax.grid(True, axis="y")
    return finish(fig)


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


@print_layout("ask-tell-cycle")
def ask_tell_cycle_print(t: Theme, width: float):
    c = Canvas(t, width, 1.83)
    y = 0.95  # middle of the row
    tw, rh, a = 0.88, 0.19, 0.17  # table width, row height, arrow length
    uw, dw = 0.95, 1.16  # update_step and data_generator widths

    # Before: k finished rows.
    x = 0.02
    _rows(c, x, y - 2 * rh, ["finished"] * 3, w=tw, rh=rh)
    c.text(x + tw / 2, y - 2 * rh - 0.15, "data", mono=True, size=FS_SMALL)
    x += tw
    c.arrow(x, y, x + a, y)
    x += a
    ux = x + uw / 2
    c.block(x, y - 0.22, uw, 0.44, "update_step", mono=True, size=FS_SMALL)
    c.text(
        ux,
        y - 0.36,
        "asks for one\ncandidate",
        size=FS_SMALL,
        muted=True,
        va="top",
    )
    x += uw
    c.arrow(x, y, x + a, y)
    x += a
    _rows(c, x, y - 3 * rh, ["finished"] * 3 + ["open"], w=tw, rh=rh)
    c.text(
        x + tw / 2,
        y - 3 * rh - 0.15,
        "one new open row",
        size=FS_SMALL,
        accent=True,
    )
    x += tw
    c.arrow(x, y, x + a, y)
    x += a
    c.block(x, y - 0.22, dw, 0.44, "data_generator", mono=True, size=FS_SMALL)
    c.text(
        x + dw / 2,
        y - 0.36,
        "evaluates the\nopen row",
        size=FS_SMALL,
        muted=True,
        va="top",
    )
    x += dw
    end = width - 0.3
    c.arrow(x, y, end, y)
    c.text(end + 0.15, y, "+1\nrow", size=FS_SMALL)
    # The loop runs just above the tables, with its label right above it.
    lx = (x + end) / 2
    ly = y + 2 * rh + 0.15
    c.line([(lx, y), (lx, ly), (ux, ly), (ux, y + 0.22)], accent=True)
    c.text(
        (lx + ux) / 2,
        ly + 0.14,
        ".loop(n): repeat n times",
        mono=True,
        size=FS_SMALL,
        accent=True,
    )
    return c.done()
