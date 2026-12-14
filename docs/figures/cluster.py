"""Figures of notebooks/data-driven/cluster.ipynb."""

from __future__ import annotations

from .style import FS_SMALL, Canvas, Theme, figure, print_layout

_LHS = [(0.1, 0.55), (0.3, 0.9), (0.5, 0.15), (0.7, 0.7), (0.9, 0.35)]


@figure("workflow-example-cluster")
def workflow_example_cluster(t: Theme):
    """The study, split into domain, sampling and data generation."""
    c = Canvas(t, 7.0, 2.9)
    # The study.
    c.rounded(2.25, 2.1, 2.5, 0.6, fill="fill", radius=0.08)
    c.text(3.5, 2.4, "Run an optimization study\non a benchmark function")

    # Its three parts.
    y = 0.55
    c.domain(0.6, y, 0.9, 0.9, label=None, points=_LHS)
    c.block(2.75, y + 0.12, 1.5, 0.66, "latin", sub="seed=42", mono=True)
    c.block(
        5.0, y + 0.12, 1.5, 0.66, "Ackley", sub="mode='cluster'", mono=True
    )
    c.arrow(1.5, y + 0.45, 2.75, y + 0.45)
    c.arrow(4.25, y + 0.45, 5.0, y + 0.45)
    for x, top, label in (
        (1.05, y + 0.9, "domain:\n20D continuous"),
        (3.5, y + 0.78, "sampling:\nLatin hypercube"),
        (5.75, y + 0.78, "data generation:\nAckley function"),
    ):
        c.line([(3.5, 2.1), (x, top)], kind="relation")
        c.text(x, y - 0.28, label, size=FS_SMALL, muted=True)
    return c.done()


@figure("workflow-cluster-roles")
def workflow_cluster_roles(t: Theme):
    """Node 1 samples and stores. All nodes read the data and run Ackley."""
    c = Canvas(t, 7.2, 2.8)
    ty = 0.75  # bottom of the stored table

    # Node 1 creates the design of experiments and stores it.
    c.node(0.2, 1.55, "#1", accent=True)
    c.text(0.475, 2.25, "node 1 only", size=FS_SMALL)
    c.line([(0.75, 1.825), (1.05, 1.825)], kind="relation")
    c.domain(1.05, 1.5, 0.65, 0.65, label=None, points=_LHS)
    c.arrow(1.7, 1.825, 2.0, 1.825)
    c.block(2.0, 1.55, 0.95, 0.55, "latin", mono=True)
    c.line([(2.95, 1.825), (3.35, 1.825), (3.35, ty + 0.85)])
    c.text(3.42, 1.95, "data.store()", mono=True, size=FS_SMALL, ha="left")

    # ExperimentData on disk, shared by all nodes.
    w, h = c.table(
        2.9,
        ty,
        n_rows=3,
        in_cols=("x",),
        out_cols=("y",),
        col_w=0.35,
        status_w=0.86,
        row_h=0.19,
        size=FS_SMALL - 1,
        cells=[
            ["", "", "finished"],
            ["", "", "in progress"],
            ["", "", "open"],
        ],
    )
    c.text(
        2.9 + w / 2,
        ty - 0.2,
        "ExperimentData on disk",
        size=FS_SMALL,
        muted=True,
    )

    # Every node takes the next open experiment and writes its result.
    bx = 5.55
    c.block(bx, ty + 0.12, 1.3, 0.6, "Ackley", mono=True, accent=True)
    c.arrow(2.9 + w, ty + 0.55, bx, ty + 0.55)
    c.arrow(bx, ty + 0.27, 2.9 + w, ty + 0.27)
    c.text(
        (2.9 + w + bx) / 2,
        ty + 0.68,
        "next open",
        size=FS_SMALL - 1,
        muted=True,
    )
    c.text(
        (2.9 + w + bx) / 2, ty + 0.12, "result", size=FS_SMALL - 1, muted=True
    )
    for i, label in enumerate(("#1", "#2", "#3")):
        c.node(
            bx - 0.25 + i * 0.62, 1.6, label, accent=(i == 0), w=0.5, h=0.36
        )
    c.text(bx + 0.65, 2.25, "nodes 1, 2 and 3", size=FS_SMALL)
    c.line([(bx + 0.65, 1.6), (bx + 0.65, ty + 0.72)], kind="relation")
    return c.done()


@figure("array-job-timeline")
def array_job_timeline(t: Theme):
    c = Canvas(t, 7.2, 2.6)
    x0, scale = 1.3, 0.55  # inches per second
    rows = 3
    # (task, start, end, label, kind). Task 0 samples and stores first; the
    # other tasks sleep HPC_JOBID seconds, so that the data exists.
    bars = [
        (0, 0.0, 0.8, "sample", "sample"),
        (0, 0.8, 2.8, "exp 0", "eval"),
        (0, 2.8, 4.8, "exp 3", "eval"),
        (0, 4.8, 6.8, "exp 6", "eval"),
        (1, 0.0, 1.0, "sleep(1)", "sleep"),
        (1, 1.0, 3.0, "exp 1", "eval"),
        (1, 3.0, 5.0, "exp 4", "eval"),
        (1, 5.0, 7.0, "exp 7", "eval"),
        (2, 0.0, 2.0, "sleep(2)", "sleep"),
        (2, 2.0, 4.0, "exp 2", "eval"),
        (2, 4.0, 6.0, "exp 5", "eval"),
        (2, 6.0, 8.0, "exp 8", "eval"),
    ]
    top = 2.0
    for task in range(rows):
        y = top - task * 0.45
        c.text(x0 - 0.15, y + 0.12, f"task {task}", size=FS_SMALL, ha="right")
        c.text(
            x0 - 0.15,
            y - 0.06,
            f"HPC_JOBID={task}",
            size=FS_SMALL - 2,
            ha="right",
            muted=True,
            mono=True,
        )
    for task, start, end, label, kind in bars:
        y = top - task * 0.45
        bx, bw = x0 + start * scale, (end - start) * scale - 0.03
        if kind == "sleep":
            c.rect(
                bx,
                y - 0.08,
                bw,
                0.25,
                fill=None,
                lw=0.6,
                linestyle=(0, (1, 2)),
            )
        else:
            c.rect(
                bx, y - 0.08, bw, 0.25, fill="fill", accent=(kind == "sample")
            )
        c.text(
            bx + bw / 2,
            y + 0.045,
            label,
            size=FS_SMALL - 1.5,
            muted=(kind == "sleep"),
            mono=(kind == "eval"),
        )
    # Waiting for the stored data. The line passes behind the sleep boxes,
    # so that it does not run through their labels.
    stored_x = x0 + 0.8 * scale
    ends = [top - 0.08]
    for task in range(1, rows):
        y = top - task * 0.45
        ends += [y + 0.17, y - 0.08]
    ends.append(0.75)
    for y_start, y_end in zip(ends[::2], ends[1::2], strict=True):
        c.line([(stored_x, y_start), (stored_x, y_end)], kind="relation")
    c.text(
        stored_x + 0.05,
        0.62,
        "data stored: other tasks can start",
        size=FS_SMALL - 1,
        ha="left",
        muted=True,
    )
    # Time axis.
    c.arrow(x0, 0.4, x0 + 8.6 * scale, 0.4, lw=0.6, color=t.muted)
    c.text(
        x0 + 8.65 * scale,
        0.4,
        "time",
        size=FS_SMALL - 1,
        muted=True,
        ha="left",
    )
    c.text(
        x0,
        0.2,
        "Each task takes the next open experiment until none is left.",
        size=FS_SMALL - 1,
        ha="left",
    )
    return c.done()


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


@print_layout("array-job-timeline")
def array_job_timeline_print(t: Theme, width: float):
    c = Canvas(t, width, 2.55)
    x0 = 0.98
    ex = 1.2  # seconds per experiment
    end = 2.0 + 3 * ex  # the last task ends here
    scale = (width - x0 - 0.42) / (end + 0.3)  # inches per second
    rows = 3
    # (task, start, end, label, kind). Task 0 samples and stores first; the
    # other tasks sleep HPC_JOBID seconds, so that the data exists.
    bars = [
        (0, 0.0, 0.8, "sample", "sample"),
        (1, 0.0, 1.0, "sleep(1)", "sleep"),
        (2, 0.0, 2.0, "sleep(2)", "sleep"),
    ]
    starts = (0.8, 1.0, 2.0)
    for task in range(rows):
        for k in range(3):
            s0 = starts[task] + k * ex
            bars.append((task, s0, s0 + ex, f"exp {task + 3 * k}", "eval"))
    top, pitch, bh = 2.15, 0.5, 0.28
    for task in range(rows):
        y = top - task * pitch
        c.text(x0 - 0.1, y + 0.08, f"task {task}", size=FS_SMALL, ha="right")
        c.text(
            x0 - 0.1,
            y - 0.1,
            f"HPC_JOBID={task}",
            size=FS_SMALL,
            ha="right",
            muted=True,
            mono=True,
        )
    for task, start, stop, label, kind in bars:
        y = top - task * pitch
        bx, bw = x0 + start * scale, (stop - start) * scale - 0.03
        if kind == "sleep":
            c.rect(
                bx,
                y - bh / 2,
                bw,
                bh,
                fill=None,
                lw=0.6,
                linestyle=(0, (1, 2)),
            )
        else:
            c.rect(
                bx, y - bh / 2, bw, bh, fill="fill", accent=(kind == "sample")
            )
        c.text(
            bx + bw / 2,
            y,
            label,
            size=FS_SMALL,
            muted=(kind == "sleep"),
            mono=(kind == "eval"),
        )
    # Waiting for the stored data. The line passes behind the sleep boxes,
    # so that it does not run through their labels.
    stored_x = x0 + 0.8 * scale
    ends = [top - bh / 2]
    for task in range(1, rows):
        y = top - task * pitch
        ends += [y + bh / 2, y - bh / 2]
    ends.append(0.82)
    for y_start, y_end in zip(ends[::2], ends[1::2], strict=True):
        c.line([(stored_x, y_start), (stored_x, y_end)], kind="relation")
    c.text(
        stored_x + 0.05,
        0.75,
        "data stored: other tasks can start",
        size=FS_SMALL,
        ha="left",
        muted=True,
    )
    # Time axis.
    axis_end = x0 + (end + 0.3) * scale
    c.arrow(x0, 0.5, axis_end, 0.5, lw=0.6, color=t.muted)
    c.text(axis_end + 0.05, 0.5, "time", size=FS_SMALL, muted=True, ha="left")
    c.text(
        x0,
        0.2,
        "Each task takes the next open experiment until none is left.",
        size=FS_SMALL,
        ha="left",
    )
    return c.done()
