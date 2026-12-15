"""Shared style and drawing toolkit for the documentation figures.

Every figure of the documentation site is made by a function in one of the
page modules of this package. The function takes a :class:`Theme` and returns
a matplotlib ``Figure``. The :func:`figure` decorator registers it, and
``python -m docs.figures`` writes a light and a dark SVG of every registered
figure to ``docs/figures/svg/``.

The rules for the shapes, colors and line styles are in
``docs/agents/figures.md``. Read them before you add a figure.
"""

from __future__ import annotations

import colorsys
import contextlib
import io
import weakref
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.collections import Collection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    Rectangle,
)
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402

SVG_DIR = Path(__file__).parent / "svg"

# =============================================================================
# Themes
# =============================================================================


@dataclass(frozen=True)
class Theme:
    """The colors of one site theme.

    The figures are greyscale with amber as the only accent color. A print
    PDF can use another accent color (see :func:`with_accent`).
    """

    name: str
    fg: str  # text and main lines
    line: str  # box outlines and arrows
    muted: str  # secondary text, grid labels
    faint: str  # light fills, grid lines
    fill: str  # box fill
    accent: str  # amber: the one thing a figure points at
    accent_fill: str  # amber background
    accent_text: str  # amber that reads as text on the page background

    def greys(self, n: int) -> list[str]:
        """Return ``n`` grey levels from strong to weak."""
        cmap = LinearSegmentedColormap.from_list("g", [self.fg, self.faint])
        if n == 1:
            return [self.fg]
        return [matplotlib.colors.to_hex(cmap(i / n)) for i in range(n)]

    def sequential(self) -> LinearSegmentedColormap:
        """Colormap from a faint grey (early) to amber (late)."""
        return LinearSegmentedColormap.from_list(
            f"seq-{self.name}", [self.muted, self.accent]
        )

    def surface(self) -> LinearSegmentedColormap:
        """Greyscale colormap for contour plots: low values are light."""
        return LinearSegmentedColormap.from_list(
            f"surf-{self.name}", [self.fill, self.muted]
        )

    def rc(self) -> dict:
        """Matplotlib rcParams for plots in this theme."""
        return {
            "text.color": self.fg,
            "axes.labelcolor": self.fg,
            "axes.edgecolor": self.muted,
            "axes.facecolor": "none",
            "figure.facecolor": "none",
            "axes.titlecolor": self.fg,
            "xtick.color": self.muted,
            "ytick.color": self.muted,
            "xtick.labelcolor": self.fg,
            "ytick.labelcolor": self.fg,
            "grid.color": self.faint,
            "legend.edgecolor": self.faint,
            "legend.labelcolor": self.fg,
        }


LIGHT = Theme(
    name="light",
    fg="#212121",
    line="#424242",
    muted="#8a8a8a",
    faint="#d9d9d9",
    fill="#f3f3f3",
    accent="#ffb300",
    accent_fill="#ffefc2",
    accent_text="#b26a00",
)

DARK = Theme(
    name="dark",
    fg="#e3e3e3",
    line="#c4c4c4",
    muted="#8f8f8f",
    faint="#4a4c52",
    fill="#2e3036",
    accent="#ffc107",
    accent_fill="#4d3d10",
    accent_text="#ffca28",
)

THEMES = (LIGHT, DARK)

# How the light theme derives its accent fill and accent text from an accent
# color (see :func:`with_accent`). The fill is this much of the accent on
# white, as for amber. The text is the accent made darker until it has this
# contrast with white (WCAG AA for normal text).
ACCENT_FILL_SHARE = 0.22
ACCENT_TEXT_CONTRAST = 4.5


def with_accent(theme: Theme, accent: str) -> Theme:
    """Return ``theme`` with ``accent`` as its accent color.

    The accent fill is a light tint of ``accent`` (:data:`ACCENT_FILL_SHARE`
    of the accent on white). The accent text keeps the hue and the
    saturation of ``accent`` and gets darker until its contrast with white
    is at least :data:`ACCENT_TEXT_CONTRAST`. Use it for the light theme
    only: the dark theme needs a dark fill and light text.
    """
    rgb = np.array(matplotlib.colors.to_rgb(accent))
    fill = ACCENT_FILL_SHARE * rgb + (1 - ACCENT_FILL_SHARE) * 1.0
    h, light, sat = colorsys.rgb_to_hls(*rgb)
    text = rgb
    while _contrast_with_white(text) < ACCENT_TEXT_CONTRAST:
        light -= 0.005
        text = np.array(colorsys.hls_to_rgb(h, light, sat))
    return replace(
        theme,
        accent=matplotlib.colors.to_hex(rgb),
        accent_fill=matplotlib.colors.to_hex(fill),
        accent_text=matplotlib.colors.to_hex(text),
    )


def _contrast_with_white(rgb: np.ndarray) -> float:
    """Return the WCAG contrast ratio of ``rgb`` with white."""
    linear = np.where(
        rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4
    )
    luminance = float(np.dot([0.2126, 0.7152, 0.0722], linear))
    return 1.05 / (luminance + 0.05)


# =============================================================================
# Base rcParams: fonts, line widths, determinism
# =============================================================================

FONT = "DejaVu Sans"
MONO = "DejaVu Sans Mono"

LW = 1.2  # outlines and arrows
LW_THIN = 0.8  # grid lines, table rules
FS = 10  # body text in diagrams
FS_SMALL = 8.5  # annotations
FS_TITLE = 11  # box titles

BASE_RC = {
    # Text as paths: the SVG looks the same without the font installed.
    "svg.fonttype": "path",
    # Fixed salt: clip-path and other ids are the same on every run.
    "svg.hashsalt": "f3dasm-docs",
    "font.family": "sans-serif",
    "font.sans-serif": [FONT],
    "font.monospace": [MONO],
    "mathtext.fontset": "dejavusans",
    "font.size": FS,
    "axes.linewidth": LW_THIN,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS_SMALL,
    "ytick.labelsize": FS_SMALL,
    "legend.fontsize": FS_SMALL,
    "legend.frameon": False,
    "savefig.transparent": True,
    "path.simplify": False,
}


def font_rc(font: str = FONT, mono: str = MONO) -> dict:
    """Return the rcParams that set the text font and the code font.

    Math text (``$x_0$``) uses ``font`` too. The DejaVu fonts stay in the
    list as a fallback for the characters that ``font`` does not have.
    """
    rc = {
        "font.sans-serif": list(dict.fromkeys([font, FONT])),
        "font.monospace": list(dict.fromkeys([mono, MONO])),
    }
    if font == FONT:
        rc["mathtext.fontset"] = "dejavusans"
    else:
        rc.update(
            {
                "mathtext.fontset": "custom",
                "mathtext.rm": font,
                "mathtext.sf": font,
                "mathtext.it": f"{font}:italic",
                "mathtext.bf": f"{font}:bold",
            }
        )
    return rc


@dataclass(frozen=True)
class PrintOptions:
    """How :func:`render_pdf` adapts a figure for print.

    ``width`` is the largest width of the PDF in inches. A plot that is
    wider gets a new layout at this width, with the same font sizes. A
    diagram that is wider is scaled down as a whole, text and lines
    included. ``None`` keeps the width of the documentation figure.
    ``font_scale`` multiplies every font size after that. ``accent``
    replaces the amber accent (see :func:`with_accent`).

    ``font_size`` turns on the print mode. In the print mode, the text sizes
    are fixed in points and are not scaled: text that is ``FS`` or larger in
    the documentation figure gets ``font_size``, and smaller text gets
    ``small_font_size``. A diagram is drawn by its print layout (see
    :func:`print_layout`) at ``width``, not scaled. A plot gets a new layout
    at ``width``. ``font_scale`` does not apply in the print mode.

    ``margin`` trims the empty space above and below a diagram in the print
    mode: the PDF keeps ``margin`` inches between the drawing and its top
    and bottom edges. The width does not change. ``None`` keeps the height
    of the print layout.
    """

    font: str = FONT
    mono: str = MONO
    width: float | None = None
    font_scale: float = 1.0
    accent: str | None = None
    font_size: float | None = None
    small_font_size: float | None = None
    margin: float | None = None

    @property
    def text_sizes(self) -> tuple[float, float] | None:
        """``(primary, secondary)`` in the print mode, else ``None``."""
        if self.font_size is None:
            return None
        small = self.small_font_size
        return self.font_size, self.font_size if small is None else small


# =============================================================================
# Registry
# =============================================================================

FigureFunction = Callable[[Theme], Figure]

_REGISTRY: dict[str, FigureFunction] = {}


def figure(fig_id: str) -> Callable[[FigureFunction], FigureFunction]:
    """Register a function that draws the figure ``fig_id``."""

    def decorator(func: FigureFunction) -> FigureFunction:
        if fig_id in _REGISTRY:
            raise ValueError(f"Figure id {fig_id!r} is registered twice")
        _REGISTRY[fig_id] = func
        return func

    return decorator


def registry() -> dict[str, FigureFunction]:
    """Return the registered figures, by id."""
    return dict(_REGISTRY)


PrintFunction = Callable[[Theme, float], Figure]

_PRINT_REGISTRY: dict[str, PrintFunction] = {}


def print_layout(fig_id: str) -> Callable[[PrintFunction], PrintFunction]:
    """Register the print layout of the diagram ``fig_id``.

    The decorated function takes a :class:`Theme` and the width in inches,
    and returns a diagram of that width. It draws for the print mode (see
    :class:`PrintOptions`): its text has the fixed sizes of
    :func:`text_size`, so that the layout must leave room for 10 pt text in
    a narrow figure. The documentation figure does not use it.
    """

    def decorator(func: PrintFunction) -> PrintFunction:
        if fig_id in _PRINT_REGISTRY:
            raise ValueError(f"Print layout {fig_id!r} is registered twice")
        _PRINT_REGISTRY[fig_id] = func
        return func

    return decorator


def print_registry() -> dict[str, PrintFunction]:
    """Return the registered print layouts, by figure id."""
    return dict(_PRINT_REGISTRY)


# The (primary, secondary) text sizes of the print mode, or None.
_TEXT_SIZES: tuple[float, float] | None = None


@contextlib.contextmanager
def _fixed_text_sizes(sizes: tuple[float, float] | None):
    global _TEXT_SIZES
    old, _TEXT_SIZES = _TEXT_SIZES, sizes
    try:
        yield
    finally:
        _TEXT_SIZES = old


def text_size(size: float) -> float:
    """Return the size at which text of ``size`` points is drawn.

    Outside the print mode this is ``size``. In the print mode, ``FS`` and
    larger give the primary size and smaller sizes the secondary size.
    """
    if _TEXT_SIZES is None:
        return size
    primary, secondary = _TEXT_SIZES
    return primary if size >= FS else secondary


def render(func: FigureFunction, theme: Theme) -> bytes:
    """Draw one figure in one theme and return the SVG bytes."""
    with plt.rc_context({**BASE_RC, **theme.rc()}):
        fig = func(theme)
        buffer = io.BytesIO()
        fig.savefig(
            buffer,
            format="svg",
            transparent=True,
            # No date and no version string: a rerun gives the same bytes.
            metadata={"Date": None, "Creator": None},
        )
        plt.close(fig)
    return buffer.getvalue()


class NoPrintLayout(Exception):
    """A diagram has no print layout, so the print mode cannot draw it."""


def render_pdf(
    func: FigureFunction,
    options: PrintOptions = PrintOptions(),
    print_func: PrintFunction | None = None,
) -> tuple[bytes, float, list[str]]:
    """Draw one figure for print and return the PDF bytes.

    The PDF uses the light theme. The fonts are embedded as TrueType, so
    that the text stays text. Also returns the smallest font size in the
    PDF, in points: the size of that text when the PDF prints at 100 %.

    In the print mode (``options.font_size``), ``print_func`` draws a
    diagram; a diagram without one raises :class:`NoPrintLayout`. The third
    value lists the text that leaves the figure or overlaps other text. It
    is empty outside the print mode.
    """
    sizes = options.text_sizes
    if sizes is not None:
        return _render_print(func, options, print_func, sizes)
    theme = LIGHT
    if options.accent is not None:
        theme = with_accent(LIGHT, options.accent)
    rc = {
        **BASE_RC,
        **theme.rc(),
        **font_rc(options.font, options.mono),
        "pdf.fonttype": 42,
    }
    with plt.rc_context(rc):
        fig = func(theme)
        pads = _LAYOUTS.get(fig)
        w, h = fig.get_size_inches()
        scale = 1.0
        if options.width is not None and w > options.width:
            scale = options.width / w
        if pads is None:
            # A diagram is drawn in inches: scale the whole drawing.
            _scale_artists(fig, scale)
        fig.set_size_inches(w * scale, h * scale)
        texts = [t for t in fig.findobj(Text) if t.get_text().strip()]
        for t in texts:
            t.set_fontsize(t.get_fontsize() * options.font_scale)
        if pads is not None:
            # A plot gets a new layout for the new size and fonts.
            fig.tight_layout(**pads)
        smallest = min((t.get_fontsize() for t in texts), default=0.0)
        buffer = io.BytesIO()
        fig.savefig(
            buffer,
            format="pdf",
            transparent=True,
            metadata={"CreationDate": None, "Creator": None, "Producer": None},
        )
        plt.close(fig)
    return buffer.getvalue(), smallest, []


def _render_print(
    func: FigureFunction,
    options: PrintOptions,
    print_func: PrintFunction | None,
    sizes: tuple[float, float],
) -> tuple[bytes, float, list[str]]:
    """Draw one figure in the print mode. See :func:`render_pdf`."""
    if options.width is None:
        raise ValueError("the print mode needs a width")
    theme = LIGHT
    if options.accent is not None:
        theme = with_accent(LIGHT, options.accent)
    rc = {
        **BASE_RC,
        **theme.rc(),
        **font_rc(options.font, options.mono),
        "pdf.fonttype": 42,
    }
    with plt.rc_context(rc), _fixed_text_sizes(sizes):
        if print_func is not None:
            fig = print_func(theme, options.width)
            pads = None
        else:
            fig = func(theme)
            pads = _LAYOUTS.get(fig)
            if pads is None:
                plt.close(fig)
                raise NoPrintLayout
        texts = [t for t in fig.findobj(Text) if t.get_text().strip()]
        for t in texts:
            t.set_fontsize(text_size(t.get_fontsize()))
        if pads is not None:
            # A plot gets a new layout at the width, with the fixed sizes.
            w, h = fig.get_size_inches()
            if w > options.width:
                fig.set_size_inches(options.width, h * options.width / w)
            fig.tight_layout(**pads)
        if pads is None and options.margin is not None:
            _trim_height(fig, options.margin)
        problems = _text_problems(fig, texts)
        smallest = min((t.get_fontsize() for t in texts), default=0.0)
        buffer = io.BytesIO()
        fig.savefig(
            buffer,
            format="pdf",
            transparent=True,
            metadata={"CreationDate": None, "Creator": None, "Producer": None},
        )
        plt.close(fig)
    return buffer.getvalue(), smallest, problems


# The resolution at which _trim_height looks for the drawing.
_TRIM_DPI = 600


def _trim_height(fig: Figure, margin: float) -> None:
    """Keep ``margin`` inches above and below the drawing of a diagram.

    The drawing is every pixel that is not transparent at
    :data:`_TRIM_DPI`. The figure gets a new height, and its axes a new
    y range, so that the scale of the drawing does not change. A figure
    that is not one axes over the whole figure, as a :class:`Canvas` is,
    keeps its height.
    """
    if len(fig.axes) != 1:
        return
    ax = fig.axes[0]
    if tuple(ax.get_position(original=True).bounds) != (0, 0, 1, 1):
        return
    dpi = fig.dpi
    fig.set_dpi(_TRIM_DPI)
    fig.canvas.draw()
    alpha = np.asarray(fig.canvas.buffer_rgba())[..., 3]
    fig.set_dpi(dpi)
    rows = np.nonzero(alpha.max(axis=1))[0]
    if not len(rows):
        return
    w, h = fig.get_size_inches()
    top = h - rows[0] / _TRIM_DPI  # inches from the bottom edge
    bottom = h - (rows[-1] + 1) / _TRIM_DPI
    y0, y1 = ax.get_ylim()
    per_inch = (y1 - y0) / h
    lo = y0 + (bottom - margin) * per_inch
    hi = y0 + (top + margin) * per_inch
    ax.set_ylim(lo, hi)
    fig.set_size_inches(w, (hi - lo) / per_inch)


def _text_problems(fig: Figure, texts: list[Text]) -> list[str]:
    """List the text that leaves ``fig`` or overlaps other text."""
    renderer = fig.canvas.get_renderer()
    page = fig.bbox
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    problems = []
    for t, box in boxes:
        inside = (
            box.x0 >= page.x0 - 0.5
            and box.y0 >= page.y0 - 0.5
            and box.x1 <= page.x1 + 0.5
            and box.y1 <= page.y1 + 0.5
        )
        if not inside:
            problems.append(f"text leaves the figure: {t.get_text()!r}")
    for i, (a, box_a) in enumerate(boxes):
        for b, box_b in boxes[i + 1 :]:
            # Shrink by one pixel: text that only touches does not count.
            if box_a.padded(-1).overlaps(box_b.padded(-1)):
                problems.append(
                    f"text overlaps: {a.get_text()!r} and {b.get_text()!r}"
                )
    return problems


def _scale_artists(fig: Figure, scale: float) -> None:
    """Scale the text, line widths and marker sizes of ``fig``."""
    if scale == 1.0:
        return
    for artist in fig.findobj():
        if isinstance(artist, Text):
            artist.set_fontsize(artist.get_fontsize() * scale)
        elif isinstance(artist, Line2D):
            artist.set_linewidth(artist.get_linewidth() * scale)
            artist.set_markersize(artist.get_markersize() * scale)
        elif isinstance(artist, FancyArrowPatch):
            artist.set_linewidth(artist.get_linewidth() * scale)
            artist.set_mutation_scale(artist.get_mutation_scale() * scale)
        elif isinstance(artist, Patch):
            artist.set_linewidth(artist.get_linewidth() * scale)
        elif isinstance(artist, Collection):
            artist.set_linewidths(np.asarray(artist.get_linewidths()) * scale)
            sizes = getattr(artist, "get_sizes", lambda: None)()
            if sizes is not None and len(sizes):
                artist.set_sizes(np.asarray(sizes) * scale**2)


def svg_path(fig_id: str, theme: Theme) -> Path:
    """Return the path of the committed SVG of ``fig_id`` in ``theme``."""
    return SVG_DIR / f"{fig_id}-{theme.name}.svg"


# =============================================================================
# Plots
# =============================================================================


def plot(width: float = 6.0, height: float = 3.6, **kwargs):
    """Return ``(fig, ax)`` for a data plot of the given size in inches."""
    fig, ax = plt.subplots(figsize=(width, height), **kwargs)
    return fig, ax


def finish(fig: Figure, **pads: float) -> Figure:
    """Apply the standard layout to a plot.

    ``pads`` are the keyword arguments of ``Figure.tight_layout``. The
    default is ``pad=0.4``. The figure remembers them, so that a print copy
    at a narrower width (see :func:`render_pdf`) gets the same kind of
    layout.
    """
    pads = pads or {"pad": 0.4}
    fig.tight_layout(**pads)
    _LAYOUTS[fig] = pads
    return fig


# The tight-layout pads of each plot, by figure. A diagram has no entry.
_LAYOUTS: weakref.WeakKeyDictionary[Figure, dict] = weakref.WeakKeyDictionary()


def stable(
    values: Iterable[float], digits: int = 4, floor: float | None = None
) -> np.ndarray:
    """Round the results of a run so that the SVG is the same on every CPU.

    scipy optimizers with a numerical gradient give results that differ in
    the last bits between CPUs, because OpenBLAS picks its kernels by CPU.
    These bits can change the coordinates in the SVG and fail the check.
    Round to ``digits`` significant digits, and on a log scale raise the
    values that are below the visible range to ``floor``.
    """
    out = np.array([float(f"{float(v):.{digits}g}") for v in values])
    if floor is not None:
        out = np.maximum(out, floor)
    return out


def best_so_far(values: Iterable[float]) -> list[float]:
    """Return the running minimum of ``values``."""
    out: list[float] = []
    current = float("inf")
    for v in values:
        current = min(current, float(v))
        out.append(current)
    return out


# =============================================================================
# Diagrams
# =============================================================================

# Line kinds. One line style has one meaning on every page:
#   flow      solid line, filled head: ExperimentData moves along it.
#   control   dashed line, filled head: a call, a job submission or a
#             one-time step. No data moves along it. The head is solid
#             (see Canvas._solid_head).
#   relation  dotted line, no head: "defines", "contains", "maps to".
LINE_KINDS = {
    "flow": {"linestyle": "-", "head": True},
    "control": {"linestyle": (0, (4, 2.5)), "head": True},
    "relation": {"linestyle": (0, (1, 2)), "head": False},
}


# The sample positions in the Domain icon, in [0, 1]^2 (see Canvas.domain).
DOMAIN_POINTS = (
    (0.15, 0.6),
    (0.35, 0.2),
    (0.55, 0.85),
    (0.75, 0.45),
    (0.9, 0.1),
)


class Canvas:
    """A diagram canvas. Coordinates are in inches from the bottom left."""

    def __init__(self, theme: Theme, width: float, height: float) -> None:
        self.t = theme
        self.width = width
        self.height = height
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    # -- colors ---------------------------------------------------------------

    def _edge(self, accent: bool) -> str:
        return self.t.accent if accent else self.t.line

    def _face(self, fill: str | None, accent: bool) -> str:
        if accent:
            return self.t.accent_fill
        if fill is None:
            return "none"
        return {"fill": self.t.fill, "faint": self.t.faint}.get(fill, fill)

    # -- text -----------------------------------------------------------------

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float = FS,
        color: str | None = None,
        mono: bool = False,
        ha: str = "center",
        va: str = "center",
        weight: str = "normal",
        style: str = "normal",
        muted: bool = False,
        accent: bool = False,
        rotation: float = 0,
        linespacing: float = 1.3,
    ) -> None:
        """Write text. ``mono`` is for code, ``muted`` for side notes."""
        if color is None:
            color = self.t.fg
            if muted:
                color = self.t.muted
            if accent:
                color = self.t.accent_text
        self.ax.text(
            x,
            y,
            s,
            fontsize=text_size(size),
            color=color,
            family="monospace" if mono else "sans-serif",
            ha=ha,
            va=va,
            weight=weight,
            style=style,
            rotation=rotation,
            linespacing=linespacing,
        )

    def measure(
        self,
        s: str,
        size: float = FS,
        mono: bool = False,
        weight: str = "normal",
    ) -> tuple[float, float]:
        """Return the ``(width, height)`` of text ``s`` in inches."""
        t = self.ax.text(
            0,
            0,
            s,
            fontsize=text_size(size),
            family="monospace" if mono else "sans-serif",
            weight=weight,
            linespacing=1.3,
        )
        box = t.get_window_extent(self.fig.canvas.get_renderer())
        t.remove()
        return box.width / self.fig.dpi, box.height / self.fig.dpi

    def fit_x(
        self,
        x: float,
        s: str,
        size: float = FS,
        mono: bool = False,
        weight: str = "normal",
        margin: float = 0.02,
    ) -> float:
        """Return ``x`` moved so that text ``s`` centered on it stays inside."""
        half = self.measure(s, size, mono, weight)[0] / 2
        return min(max(x, half + margin), self.width - half - margin)

    # -- basic shapes ---------------------------------------------------------

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = "fill",
        accent: bool = False,
        linestyle="-",
        lw: float = LW,
        edge: str | None = None,
        zorder: float = 1,
    ) -> None:
        """Draw a square-cornered box."""
        self.ax.add_patch(
            Rectangle(
                (x, y),
                w,
                h,
                facecolor=self._face(fill, accent),
                edgecolor=edge or self._edge(accent),
                lw=lw,
                linestyle=linestyle,
                zorder=zorder,
            )
        )

    def rounded(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = "fill",
        accent: bool = False,
        linestyle="-",
        radius: float = 0.1,
        lw: float = LW,
        zorder: float = 1,
    ) -> None:
        """Draw a box with rounded corners."""
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=self._face(fill, accent),
                edgecolor=self._edge(accent),
                lw=lw,
                linestyle=linestyle,
                zorder=zorder,
            )
        )

    def dot(
        self,
        x: float,
        y: float,
        r: float = 0.04,
        accent: bool = False,
        filled: bool = True,
        color: str | None = None,
        zorder: float = 3,
    ) -> None:
        """Draw a small circle."""
        c = color or (self.t.accent if accent else self.t.fg)
        self.ax.add_patch(
            Circle(
                (x, y),
                r,
                facecolor=c if filled else "none",
                edgecolor=c,
                lw=LW_THIN,
                zorder=zorder,
            )
        )

    # -- lines ----------------------------------------------------------------

    def line(
        self,
        points: Sequence[tuple[float, float]],
        kind: str = "flow",
        accent: bool = False,
        head: bool | None = None,
        both: bool = False,
        lw: float = LW,
        color: str | None = None,
        zorder: float = 2,
    ) -> None:
        """Draw a polyline of the given kind, with a head at the end.

        ``kind`` is ``flow``, ``control`` or ``relation``. See
        :data:`LINE_KINDS`.
        """
        spec = LINE_KINDS[kind]
        if head is None:
            head = spec["head"]
        style = "-|>" if head else "-"
        if both and head:
            style = "<|-|>"
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
        c = color or (self.t.accent if accent else self.t.line)
        self.ax.add_patch(
            FancyArrowPatch(
                path=MplPath(points, codes),
                arrowstyle=style,
                mutation_scale=9,
                color=c,
                lw=lw,
                linestyle=spec["linestyle"],
                joinstyle="miter",
                capstyle="butt",
                zorder=zorder,
            )
        )
        if head and spec["linestyle"] != "-":
            ends = [(points[-2], points[-1])]
            if both:
                ends.append((points[1], points[0]))
            for before, tip in ends:
                self._solid_head(before, tip, c, lw, zorder)

    def _solid_head(
        self,
        before: tuple[float, float],
        tip: tuple[float, float],
        color: str,
        lw: float,
        zorder: float,
    ) -> None:
        """Draw a solid head at ``tip``, pointing away from ``before``.

        Matplotlib draws the head of a dashed line with the dash pattern of
        the line, so the head gets notches. This head, drawn on top, covers
        it. Its stem is too short to see.
        """
        d = np.subtract(tip, before)
        d = d / np.hypot(*d)
        stem = 0.005  # inches
        start = (tip[0] - d[0] * stem, tip[1] - d[1] * stem)
        self.ax.add_patch(
            FancyArrowPatch(
                path=MplPath([start, tip], [MplPath.MOVETO, MplPath.LINETO]),
                arrowstyle="-|>",
                mutation_scale=9,
                color=color,
                lw=lw,
                linestyle="-",
                joinstyle="miter",
                capstyle="butt",
                zorder=zorder,
            )
        )

    def arrow(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        kind: str = "flow",
        **kwargs,
    ) -> None:
        """Draw a straight line from ``(x0, y0)`` to ``(x1, y1)``."""
        self.line([(x0, y0), (x1, y1)], kind=kind, **kwargs)

    def curve(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        rad: float = 0.3,
        kind: str = "flow",
        accent: bool = False,
        lw: float = LW,
    ) -> None:
        """Draw a curved arrow (an arc) between two points."""
        spec = LINE_KINDS[kind]
        color = self.t.accent if accent else self.t.line
        self.ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>" if spec["head"] else "-",
                mutation_scale=9,
                color=color,
                lw=lw,
                linestyle=spec["linestyle"],
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )
        if spec["head"] and spec["linestyle"] != "-":
            # The arc is a quadratic Bezier curve: its end tangent points
            # from the control point to the end (see matplotlib Arc3).
            ctrl = (
                (x0 + x1) / 2 + rad * (y1 - y0),
                (y0 + y1) / 2 - rad * (x1 - x0),
            )
            self._solid_head(ctrl, (x1, y1), color, lw, 2)

    def bracket(
        self,
        x0: float,
        x1: float,
        y: float,
        label: str | None = None,
        down: bool = True,
        size: float = FS_SMALL,
        tick: float = 0.08,
        mono: bool = False,
    ) -> None:
        """Draw a horizontal bracket from ``x0`` to ``x1`` with a label."""
        s = -1 if down else 1
        self.line(
            [(x0, y - s * tick), (x0, y), (x1, y), (x1, y - s * tick)],
            kind="flow",
            head=False,
            lw=LW_THIN,
            color=self.t.muted,
        )
        if label:
            self.text(
                (x0 + x1) / 2,
                y + s * 0.13,
                label,
                size=size,
                muted=True,
                mono=mono,
            )

    # -- core objects ---------------------------------------------------------
    # Each core object has one shape on every page.

    def block(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str = "Block",
        sub: str | None = None,
        accent: bool = False,
        io: bool = False,
        io_len: float = 0.35,
        mono: bool = False,
        size: float = FS,
        fill: str | None = "fill",
    ) -> None:
        """Block: a rounded box. ``io`` adds the input and output arrows."""
        self.rounded(x, y, w, h, accent=accent, fill=fill)
        if sub:
            self.text(x + w / 2, y + h / 2 + 0.09, label, mono=mono, size=size)
            self.text(
                x + w / 2,
                y + h / 2 - 0.13,
                sub,
                size=FS_SMALL,
                muted=True,
                mono=True,
            )
        else:
            self.text(x + w / 2, y + h / 2, label, mono=mono, size=size)
        if io:
            self.arrow(x - io_len, y + h / 2, x, y + h / 2)
            self.arrow(x + w, y + h / 2, x + w + io_len, y + h / 2)

    def step(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        sub: str | None = None,
        accent: bool = False,
        mono: bool = True,
        size: float = FS_SMALL,
    ) -> None:
        """Pipeline step: a square-cornered box with a thick left edge."""
        self.rect(x, y, w, h, accent=accent)
        self.ax.add_patch(
            Rectangle(
                (x, y),
                0.06,
                h,
                facecolor=self._edge(accent),
                edgecolor="none",
                zorder=1.5,
            )
        )
        cx = x + w / 2 + 0.03
        if sub:
            self.text(cx, y + h / 2 + 0.09, label, mono=mono, size=size)
            self.text(cx, y + h / 2 - 0.12, sub, size=FS_SMALL - 1, muted=True)
        else:
            self.text(cx, y + h / 2, label, mono=mono, size=size)

    def domain(
        self,
        x: float,
        y: float,
        w: float = 0.9,
        h: float = 0.9,
        label: str | None = "Domain",
        accent: bool = False,
        points: Sequence[tuple[float, float]] = (),
    ) -> None:
        """Domain: a square box with two axes inside.

        ``points`` are optional sample positions in [0, 1]^2. In a small
        icon the dots get smaller, so that they do not touch.
        """
        self.rect(x, y, w, h, accent=accent)
        m = 0.14 * min(w, h)
        ax0, ay0 = x + m, y + m
        ax1, ay1 = x + w - m * 0.7, y + h - m * 0.7
        self.line(
            [(ax0, ay1), (ax0, ay0), (ax1, ay0)],
            head=False,
            lw=LW_THIN,
            color=self.t.muted,
        )
        r = min(0.025, 0.045 * min(w, h))
        for px, py in points:
            self.dot(
                ax0 + px * (ax1 - ax0) * 0.92 + 1.2 * r,
                ay0 + py * (ay1 - ay0) * 0.92 + 1.2 * r,
                r=r,
                accent=accent,
            )
        if label:
            self.text(x + w / 2, y - 0.16, label, size=FS_SMALL)

    def table(
        self,
        x: float,
        y: float,
        n_rows: int = 4,
        in_cols: Sequence[str] = ("x0", "x1"),
        out_cols: Sequence[str] = ("y",),
        status: bool = True,
        col_w: float | Sequence[float] = 0.42,
        status_w: float = 0.86,
        row_h: float = 0.2,
        cells: Sequence[Sequence[str]] | None = None,
        highlight_rows: Iterable[int] = (),
        highlight_cols: Iterable[str] = (),
        label: str | None = None,
        index: bool = True,
        size: float = FS_SMALL,
    ) -> tuple[float, float]:
        """ExperimentData: a table with input, output and status columns.

        ``(x, y)`` is the bottom left corner. Returns ``(width, height)``.
        ``col_w`` is the width of each input and output column, or a list
        with one width per column.
        A ``cells`` row lists the text of each column, status included.
        The text of a row shares one baseline (see :meth:`_cell`), so that a
        name with a descender, such as ``y``, sits as high as ``x0``.
        """
        cols = list(in_cols) + list(out_cols)
        if isinstance(col_w, (int, float)):
            widths = [float(col_w)] * len(cols)
        else:
            widths = [float(w) for w in col_w]
            if len(widths) != len(cols):
                raise ValueError("col_w needs one width per column")
        if status:
            cols.append("job_status")
            widths.append(status_w)
        idx_w = 0.24 if index else 0.0
        total_w = idx_w + sum(widths)
        total_h = row_h * (n_rows + 1)
        hl_rows = set(highlight_rows)
        hl_cols = set(highlight_cols)

        # Body background and highlighted rows.
        self.rect(x, y, total_w, total_h, fill="fill", lw=LW)
        for r in hl_rows:
            ry = y + total_h - row_h * (r + 2)
            self.rect(x, ry, total_w, row_h, accent=True, lw=0, edge="none")
        cx = x + idx_w
        for name, w in zip(cols, widths, strict=True):
            if name in hl_cols:
                self.rect(
                    cx, y, w, total_h - row_h, accent=True, lw=0, edge="none"
                )
            cx += w
        # Header band.
        self.rect(x, y + total_h - row_h, total_w, row_h, fill="faint", lw=LW)
        # Outline on top.
        self.rect(x, y, total_w, total_h, fill=None, lw=LW)
        # Rules between the input, output and status groups.
        n_in = len(in_cols)
        n_out = len(out_cols)
        seps = [idx_w, idx_w + sum(widths[:n_in])]
        if status:
            seps.append(idx_w + sum(widths[: n_in + n_out]))
        for s in seps:
            if 0 < s < total_w:
                self.line(
                    [(x + s, y), (x + s, y + total_h)],
                    head=False,
                    lw=LW_THIN,
                    color=self.t.line,
                )
        # Header text.
        cx = x + idx_w
        hy = y + total_h - row_h / 2
        for name, w in zip(cols, widths, strict=True):
            self._cell(cx + w / 2, hy, name, size)
            cx += w
        # Rows.
        for r in range(n_rows):
            ry = y + total_h - row_h * (r + 1.5)
            if index:
                self._cell(x + idx_w / 2, ry, str(r), size, muted=True)
            if r < n_rows - 1:
                self.line(
                    [
                        (x, ry - row_h / 2),
                        (x + total_w, ry - row_h / 2),
                    ],
                    head=False,
                    lw=0.4,
                    color=self.t.faint,
                )
            if cells is not None and r < len(cells):
                cx = x + idx_w
                for value, w in zip(cells[r], widths, strict=False):
                    self._cell(cx + w / 2, ry, value, size)
                    cx += w
        if label:
            self.text(x + total_w / 2, y - 0.16, label, size=FS_SMALL)
        return total_w, total_h

    def _cell(
        self, x: float, cy: float, s: str, size: float, muted: bool = False
    ) -> None:
        """Write the code text ``s`` of a table cell centered on ``cy``.

        The height of the digits is centered on ``cy``, so that the text sits
        in the middle of its row. A descender hangs below.
        """
        cap = 0.73 * text_size(size) / 72  # digit height of the mono font
        self.text(
            x,
            cy - cap / 2,
            s,
            size=size,
            mono=True,
            muted=muted,
            va="baseline",
        )

    def data_icon(
        self,
        x: float,
        y: float,
        w: float = 0.5,
        h: float = 0.42,
        accent: bool = False,
        label: str | None = None,
        rows: int = 3,
    ) -> None:
        """Small ExperimentData table icon, used on arrows and in loops."""
        self.rect(x, y, w, h, accent=accent, lw=LW_THIN)
        rh = h / (rows + 1)
        self.rect(x, y + h - rh, w, rh, fill="faint", lw=LW_THIN, accent=False)
        for i in range(1, rows):
            self.line(
                [(x, y + i * rh), (x + w, y + i * rh)],
                head=False,
                lw=0.4,
                color=self.t.muted,
            )
        self.line(
            [(x + w * 0.62, y), (x + w * 0.62, y + h)],
            head=False,
            lw=0.4,
            color=self.t.muted,
        )
        if label:
            self.text(x + w / 2, y - 0.14, label, size=FS_SMALL - 0.5)

    def folder(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        accent: bool = False,
        mono: bool = True,
        fill: str | None = "fill",
        linestyle="-",
    ) -> None:
        """A folder: a box with a tab on the top left."""
        tab_w, tab_h = min(0.5, w * 0.3), 0.08
        self.rect(x, y + h, tab_w, tab_h, accent=accent, fill=fill, lw=LW_THIN)
        self.rect(x, y, w, h, accent=accent, fill=fill, linestyle=linestyle)
        self.text(
            x + 0.1, y + h - 0.15, label, mono=mono, size=FS_SMALL, ha="left"
        )

    def file(
        self,
        x: float,
        y: float,
        label: str,
        w: float = 1.15,
        h: float = 0.24,
        accent: bool = False,
        muted: bool = False,
    ) -> None:
        """A file: a small box with a folded corner and a mono label."""
        c = 0.07
        edge = self._edge(accent)
        pts = [
            (x, y),
            (x + w, y),
            (x + w, y + h - c),
            (x + w - c, y + h),
            (x, y + h),
            (x, y),
        ]
        self.ax.fill(
            [p[0] for p in pts],
            [p[1] for p in pts],
            facecolor=self._face("fill", accent),
            edgecolor=edge,
            lw=LW_THIN,
            zorder=1,
        )
        self.text(
            x + 0.08,
            y + h / 2,
            label,
            mono=True,
            size=FS_SMALL - 0.5,
            ha="left",
            muted=muted,
        )

    def node(
        self,
        x: float,
        y: float,
        label: str | None = None,
        accent: bool = False,
        w: float = 0.55,
        h: float = 0.4,
    ) -> None:
        """A compute node: a screen on a stand."""
        self.rect(x, y + 0.08, w, h, accent=accent, lw=LW)
        self.line(
            [(x + w / 2, y + 0.08), (x + w / 2, y)],
            head=False,
            lw=LW,
            color=self._edge(accent),
        )
        self.line(
            [(x + w * 0.3, y), (x + w * 0.7, y)],
            head=False,
            lw=LW,
            color=self._edge(accent),
        )
        if label:
            self.text(x + w / 2, y + 0.08 + h / 2, label, size=FS_SMALL)

    def loop_back(
        self,
        x_from: float,
        x_to: float,
        y: float,
        y_low: float,
        label: str | None = None,
        accent: bool = False,
        kind: str = "flow",
        mono: bool = True,
    ) -> None:
        """Draw a loop that leaves at ``x_from`` and returns at ``x_to``.

        The line goes down from ``y`` to ``y_low``, back, and up to ``y``.
        """
        self.line(
            [(x_from, y), (x_from, y_low), (x_to, y_low), (x_to, y)],
            kind=kind,
            accent=accent,
        )
        if label:
            self.text(
                (x_from + x_to) / 2,
                y_low - 0.15,
                label,
                mono=mono,
                size=FS_SMALL,
                accent=accent,
            )

    def stages(
        self,
        stages: Sequence[tuple[str, str]],
        x0: float = 0.02,
        x1: float | None = None,
        arrow: float = 0.13,
        icon: tuple[float, float] = (0.3, 0.26),
        pad: float = 0.08,
    ) -> None:
        """Draw a study as one row of blocks, one per stage.

        Each stage is ``(name, method)``: the name of the stage on top and
        the method of the study below it, as notes. Use ``\\n`` to break a
        long name or method. An ExperimentData icon starts and ends the row,
        and flow arrows join everything. The row spans ``x0`` to ``x1``
        (default: the right edge less ``x0``), in the middle of the canvas.
        The blocks get the height that their text needs.
        """
        if x1 is None:
            x1 = self.width - x0
        name_pitch = self._pitch(FS)
        note_pitch = self._pitch(FS_SMALL)
        n_name = max(name.count("\n") + 1 for name, _ in stages)
        n_note = max(method.count("\n") + 1 for _, method in stages)
        h = 2 * pad + (n_name + n_note + 0.2) * max(name_pitch, note_pitch)
        y = self.height / 2
        iw, ih = icon
        n = len(stages)
        bw = (x1 - x0 - 2 * iw - (n + 1) * arrow) / n
        self.data_icon(x0, y - ih / 2, iw, ih, rows=2)
        x = x0 + iw
        top = y + h / 2 - pad
        for name, method in stages:
            self.arrow(x, y, x + arrow, y)
            x += arrow
            self.step(x, y - h / 2, bw, h, "", mono=False)
            cx = x + bw / 2 + 0.03
            self._lines(cx, top, name, FS, name_pitch)
            note_top = top - (n_name + 0.2) * name_pitch
            self._lines(cx, note_top, method, FS_SMALL, note_pitch, muted=True)
            x += bw
        self.arrow(x, y, x + arrow, y)
        self.data_icon(x + arrow, y - ih / 2, iw, ih, rows=2)

    @staticmethod
    def _pitch(size: float) -> float:
        """Return the distance between two lines of text, in inches."""
        return 1.25 * text_size(size) / 72

    def _lines(
        self,
        x: float,
        top: float,
        s: str,
        size: float,
        pitch: float,
        muted: bool = False,
    ) -> None:
        """Write the lines of ``s`` centered on ``x``, from ``top`` down.

        Each line is a text of its own on a fixed baseline, ``pitch``
        apart: matplotlib spaces the lines of one text by their letters, so
        two blocks of text would not line up.
        """
        for i, line in enumerate(s.split("\n")):
            self.text(
                x,
                top - (0.8 + i) * pitch,
                line,
                size=size,
                muted=muted,
                va="baseline",
                linespacing=1.0,
            )

    def done(self) -> Figure:
        """Return the finished figure."""
        return self.fig
