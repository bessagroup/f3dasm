"""Figures of notebooks/data-driven/cluster.ipynb."""

from __future__ import annotations

from .style import FS_SMALL, Canvas, Theme, figure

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
