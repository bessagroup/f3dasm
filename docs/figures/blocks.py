"""Figures of notebooks/data-driven/blocks.ipynb."""

from __future__ import annotations

from .style import FS_SMALL, Canvas, Theme, figure


def _data(c: Canvas, x: float, y: float, label: str = "ExperimentData"):
    """A small ExperimentData table with its name under it."""
    c.data_icon(x, y, 0.55, 0.45)
    c.text(x + 0.275, y - 0.17, label, size=FS_SMALL, mono=True)


@figure("block")
def block(t: Theme):
    c = Canvas(t, 6.0, 1.5)
    _data(c, 0.3, 0.6)
    c.arrow(0.95, 0.825, 2.2, 0.825)
    c.block(2.2, 0.5, 1.6, 0.65, "Block", sub="call(data)", accent=True)
    c.arrow(3.8, 0.825, 5.05, 0.825)
    _data(c, 5.15, 0.6)
    return c.done()


@figure("blocks")
def blocks(t: Theme):
    c = Canvas(t, 7.4, 1.9)
    _data(c, 0.4, 0.75)
    c.arrow(1.05, 0.975, 1.65, 0.975)
    # The ChainedBlock around the two blocks.
    c.rounded(1.65, 0.35, 3.7, 1.25, fill=None, accent=True, radius=0.14)
    c.text(1.8, 1.42, "ChainedBlock", size=FS_SMALL, accent=True, ha="left")
    c.block(1.95, 0.65, 1.25, 0.65, "block_a", mono=True)
    c.arrow(3.2, 0.975, 3.8, 0.975)
    c.text(3.5, 1.14, ">>", mono=True, size=FS_SMALL)
    c.block(3.8, 0.65, 1.25, 0.65, "block_b", mono=True)
    c.arrow(5.35, 0.975, 6.35, 0.975)
    _data(c, 6.45, 0.75)
    return c.done()


@figure("blocks_loop")
def blocks_loop(t: Theme):
    c = Canvas(t, 7.4, 2.3)
    y = 1.2
    _data(c, 0.4, y - 0.225)
    c.arrow(1.05, y, 1.65, y)
    c.rounded(1.65, 0.3, 3.7, 1.75, fill=None, accent=True, radius=0.14)
    c.text(1.8, 1.87, "LoopBlock", size=FS_SMALL, accent=True, ha="left")
    c.block(1.95, y - 0.325, 1.25, 0.65, "block_a", mono=True)
    c.arrow(3.2, y, 3.8, y)
    c.block(3.8, y - 0.325, 1.25, 0.65, "block_b", mono=True)
    # Feed the output back into the first block.
    c.line(
        [(5.05, y), (5.2, y), (5.2, 0.55), (2.575, 0.55), (2.575, y - 0.325)],
        accent=True,
    )
    c.text(3.9, 0.42, ".loop(n)", mono=True, size=FS_SMALL, accent=True)
    c.arrow(5.35, y, 6.35, y)
    _data(c, 6.45, y - 0.225)
    return c.done()
