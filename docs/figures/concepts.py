"""Figures of concepts.md."""

from __future__ import annotations

from .style import FS, FS_SMALL, Canvas, Theme, figure

_PTS = [(0.15, 0.6), (0.35, 0.2), (0.55, 0.85), (0.75, 0.45), (0.9, 0.1)]


@figure("core-abstractions")
def core_abstractions(t: Theme):
    c = Canvas(t, 7.4, 2.2)
    y = 0.95

    # Domain.
    c.domain(0.3, y, 0.95, 0.95, label=None, points=_PTS)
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
        c.step(px, y + 0.82 - i * 0.37, 1.1, 0.28, f"Step {i + 1}", mono=False)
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
