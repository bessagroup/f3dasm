"""Figures of notebooks/data-driven/gridsampler.ipynb."""

from __future__ import annotations

from functools import cache

import numpy as np

from .style import FS_SMALL, Canvas, Theme, figure, finish, plot

COLORS = ("red", "blue", "green", "yellow", "purple")


@figure("cartesian-product")
def cartesian_product(t: Theme):
    c = Canvas(t, 7.2, 2.7)
    lists = (
        ("param_1", "[-1.0, -0.9, …, 1.0]", "21 values"),
        ("param_2", "[1, 2, 3, 4, 5]", "5 values"),
        ("param_3", '["red", "blue", …]', "5 values"),
    )
    for i, (name, values, count) in enumerate(lists):
        y = 2.25 - i * 0.6
        c.text(
            0.2,
            y + 0.12,
            name,
            mono=True,
            size=FS_SMALL,
            ha="left",
            weight="bold",
        )
        c.rect(0.2, y - 0.3, 2.2, 0.27, fill="fill")
        c.text(0.3, y - 0.165, values, mono=True, size=FS_SMALL - 1, ha="left")
        c.text(2.5, y - 0.165, count, size=FS_SMALL - 1, ha="left", muted=True)
        c.line([(3.15, y - 0.165), (3.5, 1.35)], kind="flow", head=False)
    c.block(
        3.5,
        1.05,
        1.25,
        0.6,
        "product(...)",
        mono=True,
        size=FS_SMALL,
        accent=True,
    )
    c.text(
        4.125, 0.85, "itertools", mono=True, size=FS_SMALL - 1.5, muted=True
    )
    c.arrow(4.75, 1.35, 5.0, 1.35)
    rows = [
        ["-1.0", "1", "red"],
        ["-1.0", "1", "blue"],
        ["-1.0", "1", "green"],
        ["…", "…", "…"],
        ["1.0", "5", "purple"],
    ]
    c.table(
        5.0,
        0.55,
        n_rows=5,
        in_cols=("param_1", "param_2", "param_3"),
        out_cols=(),
        status=False,
        col_w=0.62,
        row_h=0.24,
        size=FS_SMALL - 1.5,
        cells=rows,
        index=False,
    )
    c.text(5.93, 0.35, "21 x 5 x 5 = 525 rows", size=FS_SMALL - 1, muted=True)
    return c.done()


@cache
def _grid():
    """Grid of the notebook: param_1 step 0.1, both bounds included."""
    p1 = np.linspace(-1.0, 1.0, 21)
    p2 = np.arange(1, 6)
    return p1, p2


@figure("grid-points")
def grid_points(t: Theme):
    p1, p2 = _grid()
    fig, ax = plot(6.2, 3.0)
    greys = t.greys(4)
    styles = [
        dict(marker="o", color=t.accent),
        dict(marker="s", color=greys[0]),
        dict(marker="^", color=greys[1]),
        dict(marker="D", color=greys[2]),
        dict(marker="v", color=greys[0]),
    ]
    offsets = np.linspace(-0.28, 0.28, len(COLORS))
    g1, g2 = np.meshgrid(p1, p2)
    for color, off, style in zip(COLORS, offsets, styles, strict=True):
        ax.scatter(
            g1.ravel(),
            g2.ravel() + off,
            s=9,
            lw=0,
            label=f'"{color}"',
            **style,
        )
    ax.set_xlabel("param_1 (float, step 0.1)")
    ax.set_ylabel("param_2 (int)")
    ax.set_yticks(p2)
    ax.set_xticks(np.linspace(-1, 1, 5))
    ax.legend(
        title="param_3",
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        prop={"family": "monospace", "size": FS_SMALL - 0.5},
        title_fontsize=FS_SMALL,
    )
    return finish(fig)
