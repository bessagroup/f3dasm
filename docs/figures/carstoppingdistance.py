"""Figures of notebooks/data-driven/carstoppingdistance.ipynb."""

from __future__ import annotations

from matplotlib.patches import Circle, FancyBboxPatch

from .style import FS, FS_SMALL, LW, LW_THIN, Canvas, Theme, figure


def _car(c: Canvas, x: float, y: float, accent: bool = True) -> None:
    """A side view of a car with its front at ``x``, wheels on ``y``."""
    t = c.t
    edge = t.accent if accent else t.line
    face = t.accent_fill if accent else t.fill
    body = FancyBboxPatch(
        (x - 0.95, y + 0.08),
        0.95,
        0.22,
        boxstyle="round,pad=0,rounding_size=0.06",
        facecolor=face,
        edgecolor=edge,
        lw=LW,
        zorder=3,
    )
    cabin = FancyBboxPatch(
        (x - 0.72, y + 0.3),
        0.48,
        0.17,
        boxstyle="round,pad=0,rounding_size=0.06",
        facecolor=face,
        edgecolor=edge,
        lw=LW,
        zorder=2.9,
    )
    c.ax.add_patch(cabin)
    c.ax.add_patch(body)
    for wx in (x - 0.75, x - 0.2):
        c.ax.add_patch(
            Circle(
                (wx, y + 0.08),
                0.08,
                facecolor=t.line,
                edgecolor=t.line,
                zorder=4,
            )
        )


@figure("reaction-braking-stopping")
def reaction_braking_stopping(t: Theme):
    c = Canvas(t, 7.2, 2.6)
    road = 0.75
    x_hazard, x_brake, x_stop = 1.3, 3.0, 6.3

    # Road.
    c.line([(0.2, road), (7.0, road)], head=False, lw=LW, color=t.line)
    _car(c, x_hazard, road)
    # Ghost of the car where it stands still.
    _car(c, x_stop, road, accent=False)

    for x, label in (
        (x_hazard, "hazard\ndetected"),
        (x_brake, "braking\nbegins"),
        (x_stop, "the car\nstands still"),
    ):
        c.line(
            [(x, road - 0.12), (x, 2.2)],
            kind="relation",
            lw=LW_THIN,
            color=t.muted,
        )
        c.dot(x, road, r=0.045, color=t.fg, zorder=5)
        c.text(x, road - 0.38, label, size=FS_SMALL, va="center")

    def span(x0, x1, y, label):
        c.line([(x0, y), (x1, y)], both=True, lw=LW_THIN, color=t.fg)
        c.text((x0 + x1) / 2, y + 0.16, label, size=FS)

    span(x_hazard, x_brake, 1.45, "reaction $d_r = z\\,x$")
    span(x_brake, x_stop, 1.45, "braking $d_b = x^2 / (2 \\mu g)$")
    span(x_hazard, x_stop, 2.0, "stopping distance $y = d_r + d_b$")
    return c.done()
