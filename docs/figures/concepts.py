"""Figures of concepts.md."""

from __future__ import annotations

from .style import (
    DOMAIN_POINTS,
    FS,
    FS_SMALL,
    Canvas,
    Theme,
    figure,
    print_layout,
)


@figure("core-abstractions")
def core_abstractions(t: Theme):
    c = Canvas(t, 7.4, 2.2)
    y = 0.95

    # Domain.
    c.domain(0.3, y, 0.95, 0.95, label=None, points=DOMAIN_POINTS)
    # ExperimentData.
    w, h = c.table(
        1.85,
        y + 0.05,
        n_rows=3,
        col_w=0.3,
        status_w=0.8,
        row_h=0.21,
        size=FS_SMALL - 1.5,
        in_cols=("x0", "x1"),
        out_cols=("y",),
    )
    c.line([(1.25, y + 0.475), (1.85, y + 0.475)], kind="relation")
    # Block.
    bx = 1.85 + w + 0.55
    c.arrow(1.85 + w, y + 0.6, bx, y + 0.6)
    c.block(bx, y + 0.2, 1.05, 0.55, "Block")
    c.line([(bx, y + 0.35), (1.85 + w, y + 0.35)])
    # Pipeline.
    px = bx + 1.05 + 0.4
    for i in range(3):
        c.step(
            px, y + 0.82 - i * 0.37, 1.1, 0.28, f"Block {i + 1}", mono=False
        )
        if i:
            c.line(
                [
                    (px + 0.55, y + 0.82 - (i - 1) * 0.37),
                    (px + 0.55, y + 0.82 - i * 0.37 + 0.28),
                ],
                kind="flow",
            )
    c.line([(bx + 1.05, y + 0.475), (px, y + 0.475)], kind="relation")

    labels = (
        (0.775, "Domain", "defines the\nparameters"),
        (1.85 + w / 2, "ExperimentData", "stores the\nexperiments"),
        (bx + 0.525, "Block", "processes\nthe data"),
        (px + 0.55, "Pipeline", "chains blocks\ninto a workflow"),
    )
    for x, name, what in labels:
        c.text(x, 0.62, name, size=FS, weight="bold")
        c.text(x, 0.3, what, size=FS_SMALL, muted=True)
    return c.done()


@figure("experimentdata-table")
def experimentdata_table(t: Theme):
    c = Canvas(t, 6.6, 2.6)
    x0, y0 = 0.9, 0.35
    w, h = c.table(
        x0,
        y0,
        n_rows=5,
        in_cols=("x0", "x1"),
        out_cols=("y",),
        col_w=0.75,
        status_w=1.2,
        row_h=0.27,
        size=FS_SMALL,
        cells=[
            ["0.12", "0.80", "0.47", "finished"],
            ["0.55", "0.31", "0.39", "finished"],
            ["0.91", "0.64", "", "in progress"],
            ["0.37", "0.05", "", "open"],
            ["0.73", "0.98", "", "error"],
        ],
        highlight_rows=[1],
    )
    # Column groups above the table.
    idx = 0.24
    c.bracket(
        x0 + idx,
        x0 + idx + 1.5,
        y0 + h + 0.1,
        "input_data",
        down=False,
        mono=True,
    )
    c.bracket(
        x0 + idx + 1.5,
        x0 + idx + 2.25,
        y0 + h + 0.1,
        "output_data",
        down=False,
        mono=True,
    )
    # The highlighted row is one ExperimentSample.
    ry = y0 + h - 0.27 * 2.5
    c.line([(x0 + w + 0.1, ry), (x0 + w + 0.4, ry)], kind="relation")
    c.text(
        x0 + w + 0.48,
        ry,
        "one row =\nExperimentSample",
        size=FS_SMALL,
        ha="left",
        accent=True,
    )
    c.text(
        x0 - 0.12,
        y0 + h - 0.27 * 3.5,
        "id",
        size=FS_SMALL,
        muted=True,
        ha="right",
    )
    c.line(
        [(x0 - 0.08, y0 + h - 0.27 * 3.5), (x0 + 0.04, y0 + h - 0.27 * 3.5)],
        kind="relation",
    )
    return c.done()


def _mini_data(c: Canvas, x: float, y: float) -> None:
    c.data_icon(x, y - 0.15, 0.36, 0.3, rows=2)


@figure("block-composition")
def block_composition(t: Theme):
    c = Canvas(t, 7.6, 3.9)

    def caption(x, y, s):
        c.text(x, y, s, size=FS_SMALL, mono=True, muted=True)

    # 1. One block.
    y = 3.15
    _mini_data(c, 0.2, y)
    c.arrow(0.56, y, 0.85, y)
    c.block(0.85, y - 0.25, 1.0, 0.5, "a", mono=True, accent=True)
    c.arrow(1.85, y, 2.14, y)
    _mini_data(c, 2.14, y)
    caption(1.35, y - 0.55, "a.call(data)")

    # 2. A ChainedBlock.
    x = 3.6
    _mini_data(c, x, y)
    c.arrow(x + 0.36, y, x + 0.6, y)
    c.rounded(x + 0.6, y - 0.36, 2.3, 0.72, fill=None, accent=True)
    c.block(x + 0.75, y - 0.22, 0.8, 0.44, "a", mono=True)
    c.arrow(x + 1.55, y, x + 1.95, y)
    c.block(x + 1.95, y - 0.22, 0.8, 0.44, "b", mono=True)
    c.arrow(x + 2.9, y, x + 3.2, y)
    _mini_data(c, x + 3.2, y)
    caption(x + 1.75, y - 0.55, "(a >> b).call(data)")

    # 3. A LoopBlock.
    y = 1.6
    _mini_data(c, 0.2, y)
    c.arrow(0.56, y, 0.85, y)
    c.rounded(0.85, y - 0.6, 1.0, 0.95, fill=None, accent=True)
    c.block(0.95, y - 0.22, 0.8, 0.44, "a", mono=True)
    c.line(
        [
            (1.75, y),
            (1.8, y),
            (1.8, y - 0.45),
            (1.35, y - 0.45),
            (1.35, y - 0.22),
        ],
        accent=True,
    )
    c.arrow(1.85, y, 2.14, y)
    _mini_data(c, 2.14, y)
    caption(1.35, y - 0.85, "a.loop(n).call(data)")

    # 4. The optimization loop: update step and data generator.
    x = 3.6
    _mini_data(c, x, y)
    c.arrow(x + 0.36, y, x + 0.6, y)
    c.rounded(x + 0.6, y - 0.6, 2.75, 0.95, fill=None, accent=True)
    c.block(
        x + 0.7,
        y - 0.22,
        1.0,
        0.44,
        "update_step",
        mono=True,
        size=FS_SMALL - 0.5,
    )
    c.arrow(x + 1.7, y, x + 1.9, y)
    c.block(
        x + 1.9,
        y - 0.22,
        1.35,
        0.44,
        "data_generator",
        mono=True,
        size=FS_SMALL - 0.5,
    )
    c.line(
        [
            (x + 3.25, y),
            (x + 3.3, y),
            (x + 3.3, y - 0.45),
            (x + 1.2, y - 0.45),
            (x + 1.2, y - 0.22),
        ],
        accent=True,
    )
    c.arrow(x + 3.35, y, x + 3.45, y)
    _mini_data(c, x + 3.45, y)
    caption(x + 1.98, y - 0.85, "(update_step >> data_generator)")
    caption(x + 1.98, y - 1.08, ".loop(n).call(data)")

    for x, y, s in (
        (0.2, 3.7, "one Block"),
        (3.6, 3.7, "ChainedBlock"),
        (0.2, 2.15, "LoopBlock"),
        (3.6, 2.15, "optimization loop"),
    ):
        c.text(x, y, s, size=FS, weight="bold", ha="left")
    return c.done()


@figure("pipeline-step-loop")
def pipeline_step_loop(t: Theme):
    c = Canvas(t, 7.2, 2.4)
    y = 1.3
    c.step(0.3, y, 1.4, 0.5, "Step", sub="sampler")
    c.line([(1.7, y + 0.25), (2.2, y + 0.25)])
    # The Loop.
    c.rect(
        2.2,
        y - 0.35,
        3.4,
        1.15,
        fill=None,
        accent=True,
        linestyle=(0, (4, 2.5)),
    )
    c.text(2.3, y + 0.67, "Loop  x10", size=FS_SMALL, accent=True, ha="left")
    c.step(2.4, y, 1.4, 0.5, "Step", sub="evaluator")
    c.line([(3.8, y + 0.25), (4.0, y + 0.25)])
    c.step(4.0, y, 1.4, 0.5, "Step", sub="optimizer")
    c.line(
        [(4.7, y), (4.7, y - 0.22), (3.1, y - 0.22), (3.1, y)],
        kind="flow",
        accent=True,
    )
    c.line([(5.6, y + 0.25), (6.1, y + 0.25)])
    c.text(6.2, y + 0.25, "done", size=FS_SMALL, ha="left", muted=True)

    # Where it runs.
    c.text(3.6, 0.42, "pipeline.run(mode=...)", mono=True, size=FS_SMALL)
    c.text(2.2, 0.15, '"local": in this process', size=FS_SMALL, muted=True)
    c.text(5.1, 0.15, '"slurm": one job per step', size=FS_SMALL, muted=True)
    return c.done()


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


@print_layout("core-abstractions")
def core_abstractions_print(t: Theme, width: float):
    c = Canvas(t, width, 2.0)
    y = 0.95
    gap = 0.24
    dw, bw, pw = 0.72, 0.72, 0.95
    row_h, col_w, status_w = 0.19, 0.27, 0.82
    tw = 0.24 + 3 * col_w + status_w
    x = (width - (dw + tw + bw + pw + 3 * gap)) / 2
    th = row_h * 4
    mid = y + th / 2

    # Domain.
    c.domain(x, mid - dw / 2, dw, dw, label=None, points=DOMAIN_POINTS)
    dx = x + dw / 2
    # ExperimentData.
    tx = x + dw + gap
    c.table(
        tx,
        y,
        n_rows=3,
        col_w=col_w,
        status_w=status_w,
        row_h=row_h,
        size=FS_SMALL,
        in_cols=("x0", "x1"),
        out_cols=("y",),
    )
    c.line([(x + dw, mid), (tx, mid)], kind="relation")
    # Block.
    bx = tx + tw + gap
    c.arrow(tx + tw, mid + 0.12, bx, mid + 0.12)
    c.block(bx, mid - 0.2, bw, 0.4, "Block")
    c.line([(bx, mid - 0.12), (tx + tw, mid - 0.12)])
    # Pipeline.
    px = bx + bw + gap
    sh, pitch = 0.22, 0.3
    top = mid + pitch - sh / 2
    for i in range(3):
        c.step(px, top - i * pitch, pw, sh, f"Block {i + 1}", mono=False)
        if i:
            c.line(
                [
                    (px + pw / 2, top - (i - 1) * pitch),
                    (px + pw / 2, top - i * pitch + sh),
                ],
                kind="flow",
            )
    c.line([(bx + bw, mid), (px, mid)], kind="relation")

    labels = (
        (dx, "Domain", "defines the\nparameters"),
        (tx + tw / 2, "ExperimentData", "stores the\nexperiments"),
        (bx + bw / 2, "Block", "processes\nthe data"),
        (px + pw / 2, "Pipeline", "chains blocks\ninto a workflow"),
    )
    for lx, name, what in labels:
        c.text(c.fit_x(lx, name, weight="bold"), 0.68, name, weight="bold")
        what_x = c.fit_x(lx, what, size=FS_SMALL)
        c.text(what_x, 0.3, what, size=FS_SMALL, muted=True)
    return c.done()


def _print_data(c: Canvas, x: float, y: float) -> None:
    c.data_icon(x, y - 0.13, 0.3, 0.26, rows=2)


def _print_loop_back(c: Canvas, x0: float, x1: float, x_back: float, y: float):
    """The accent line that feeds the output of a loop back to its input."""
    c.line(
        [
            (x0, y),
            (x1, y),
            (x1, y - 0.36),
            (x_back, y - 0.36),
            (x_back, y - 0.2),
        ],
        accent=True,
    )


@print_layout("block-composition")
def block_composition_print(t: Theme, width: float):
    c = Canvas(t, width, 3.3)
    xr = 1.65  # left edge of the right column
    a = 0.13  # arrow length

    def caption(x, y, s):
        x = c.fit_x(x, s, size=FS_SMALL, mono=True)
        c.text(x, y, s, size=FS_SMALL, mono=True, muted=True)

    def title(x, y, s):
        c.text(x, y, s, weight="bold", ha="left")

    # 1. One block.
    y = 2.65
    title(0.02, 3.13, "one Block")
    _print_data(c, 0.02, y)
    c.arrow(0.32, y, 0.32 + a, y)
    c.block(0.45, y - 0.2, 0.5, 0.4, "a", mono=True, accent=True)
    c.arrow(0.95, y, 0.95 + a, y)
    _print_data(c, 0.95 + a, y)
    caption(0.7, y - 0.48, "a.call(data)")

    # 2. A ChainedBlock.
    title(xr, 3.13, "ChainedBlock")
    _print_data(c, xr, y)
    cx = xr + 0.3 + a
    c.arrow(xr + 0.3, y, cx, y)
    c.rounded(cx, y - 0.3, 1.36, 0.6, fill=None, accent=True)
    c.block(cx + 0.08, y - 0.2, 0.45, 0.4, "a", mono=True)
    c.arrow(cx + 0.53, y, cx + 0.83, y)
    c.block(cx + 0.83, y - 0.2, 0.45, 0.4, "b", mono=True)
    c.arrow(cx + 1.36, y, cx + 1.36 + a, y)
    _print_data(c, cx + 1.36 + a, y)
    caption(cx + 0.68, y - 0.48, "(a >> b).call(data)")

    # 3. A LoopBlock.
    y = 1.05
    title(0.02, 1.68, "LoopBlock")
    _print_data(c, 0.02, y)
    lx = 0.32 + a
    c.arrow(0.32, y, lx, y)
    c.rounded(lx, y - 0.46, 0.7, 0.76, fill=None, accent=True)
    c.block(lx + 0.08, y - 0.2, 0.45, 0.4, "a", mono=True)
    _print_loop_back(c, lx + 0.53, lx + 0.6, lx + 0.3, y)
    c.arrow(lx + 0.7, y, lx + 0.7 + a, y)
    _print_data(c, lx + 0.7 + a, y)
    caption(lx + 0.35, y - 0.68, "a.loop(n).call(data)")

    # 4. The optimization loop: update step and data generator.
    title(xr, 1.68, "optimization loop")
    _print_data(c, xr, y)
    ox = xr + 0.3 + a
    c.arrow(xr + 0.3, y, ox, y)
    c.rounded(ox, y - 0.46, 2.48, 0.76, fill=None, accent=True)
    c.block(
        ox + 0.08, y - 0.2, 0.92, 0.4, "update_step", mono=True, size=FS_SMALL
    )
    c.arrow(ox + 1.0, y, ox + 1.18, y)
    c.block(
        ox + 1.18,
        y - 0.2,
        1.15,
        0.4,
        "data_generator",
        mono=True,
        size=FS_SMALL,
    )
    _print_loop_back(c, ox + 2.33, ox + 2.41, ox + 0.54, y)
    c.arrow(ox + 2.48, y, ox + 2.48 + a, y)
    _print_data(c, ox + 2.48 + a, y)
    caption(ox + 1.24, y - 0.68, "(update_step >> data_generator)")
    caption(ox + 1.24, y - 0.88, ".loop(n).call(data)")
    return c.done()
