"""Figures of notebooks/design/domain_creation.ipynb."""

from __future__ import annotations

from matplotlib.patches import FancyBboxPatch

from .style import (
    DOMAIN_POINTS,
    FS,
    FS_SMALL,
    LW_THIN,
    Canvas,
    Theme,
    figure,
    print_layout,
)


def _dict(c: Canvas, x, y, w, title, rows, accent=False):
    """A dictionary: a title and key -> value rows. Returns the height."""
    rh = 0.27
    h = rh * (len(rows) + 1) + 0.1
    c.rect(x, y - h, w, h, fill="fill", accent=accent)
    c.text(
        x + 0.12,
        y - 0.19,
        title,
        mono=True,
        size=FS_SMALL,
        ha="left",
        weight="bold",
    )
    for i, (key, value) in enumerate(rows):
        ry = y - rh * (i + 1.5) - 0.05
        c.text(x + 0.2, ry, f'"{key}"', mono=True, size=FS_SMALL, ha="left")
        c.text(x + 0.72, ry, ":", mono=True, size=FS_SMALL, muted=True)
        c.text(
            x + 0.85,
            ry,
            value,
            mono=True,
            size=FS_SMALL,
            ha="left",
            muted=True,
        )
    return h


@figure("domain-structure")
def domain_structure(t: Theme):
    c = Canvas(t, 7.0, 2.95)
    # The Domain: a box with axes in its corner.
    c.rect(0.2, 0.15, 6.6, 2.6, fill=None)
    c.domain(0.32, 2.2, 0.42, 0.42, label=None, points=DOMAIN_POINTS)
    c.text(0.85, 2.41, "Domain", size=FS, weight="bold", ha="left")
    _dict(
        c,
        0.45,
        2.05,
        3.25,
        "input_space",
        [
            ("x1", "ContinuousParameter(0.0, 100.0)"),
            ("x3", "DiscreteParameter(2, 4)"),
            ("x5", "CategoricalParameter([...])"),
            ("x7", "ConstantParameter(0.9)"),
        ],
        accent=True,
    )
    _dict(
        c,
        3.95,
        2.05,
        2.65,
        "output_space",
        [("y", "OutputParameter()")],
    )
    c.text(5.27, 1.25, "add_output(...)", mono=True, size=FS_SMALL, muted=True)
    c.text(
        2.07,
        0.36,
        "add_float(...), add_int(...), ...",
        mono=True,
        size=FS_SMALL,
        muted=True,
    )
    return c.done()


@figure("parameter-types")
def parameter_types(t: Theme):
    c = Canvas(t, 7.4, 1.9)
    y = 1.05
    xs = (0.2, 1.7, 3.2, 4.7, 6.0)
    names = (
        ("float", "add_float"),
        ("int", "add_int"),
        ("category", "add_category"),
        ("constant", "add_constant"),
        ("array", "add_array"),
    )
    for x, (title, method) in zip(xs, names, strict=True):
        c.text(x + 0.6, 1.7, title, size=FS, weight="bold")
        c.text(x + 0.6, 0.25, method, size=FS_SMALL, mono=True, muted=True)

    def axis(x0, x1):
        c.line([(x0, y), (x1, y)], head=False, lw=LW_THIN, color=t.muted)

    # Float: a closed interval.
    x = xs[0]
    axis(x, x + 1.2)
    c.line([(x + 0.2, y), (x + 1.0, y)], head=False, lw=4, color=t.accent)
    for v, s in ((x + 0.2, "low"), (x + 1.0, "high")):
        c.dot(v, y, r=0.05)
        c.text(v, y - 0.25, s, size=FS_SMALL - 0.5, muted=True)
    # Int: ticks.
    x = xs[1]
    axis(x, x + 1.2)
    for i in range(5):
        c.dot(x + 0.2 + 0.2 * i, y, r=0.05, accent=True)
    c.text(x + 0.2, y - 0.25, "low", size=FS_SMALL - 0.5, muted=True)
    c.text(x + 1.0, y - 0.25, "high", size=FS_SMALL - 0.5, muted=True)
    # Category: chips.
    x = xs[2]
    for i, label in enumerate(("a", "b", "c", "d")):
        cx = x + 0.08 + (i % 2) * 0.58
        cy = y + 0.12 - (i // 2) * 0.32
        c.ax.add_patch(
            FancyBboxPatch(
                (cx, cy - 0.1),
                0.48,
                0.22,
                boxstyle="round,pad=0,rounding_size=0.1",
                facecolor=t.accent_fill if i == 1 else t.fill,
                edgecolor=t.accent if i == 1 else t.line,
                lw=LW_THIN,
            )
        )
        c.text(
            cx + 0.24, cy + 0.01, f'"{label}"', mono=True, size=FS_SMALL - 0.5
        )
    # Constant: one point.
    x = xs[3]
    axis(x + 0.1, x + 1.1)
    c.dot(x + 0.6, y, r=0.07, accent=True)
    c.text(x + 0.6, y - 0.25, "value", size=FS_SMALL - 0.5, muted=True)
    # Array: a vector of intervals.
    x = xs[4]
    for i in range(3):
        cy = y + 0.25 - i * 0.25
        c.rect(x + 0.15, cy - 0.09, 0.9, 0.18, fill="fill", lw=LW_THIN)
        c.line(
            [(x + 0.3, cy), (x + 0.9, cy)], head=False, lw=3, color=t.accent
        )
    c.text(x + 0.6, y - 0.47, "shape (3,)", size=FS_SMALL - 0.5, muted=True)
    return c.done()


@figure("to-disk-storage")
def to_disk_storage(t: Theme):
    c = Canvas(t, 7.2, 2.3)
    # ExperimentData with a reference in one cell.
    w, h = c.table(
        0.25,
        0.85,
        n_rows=3,
        in_cols=("x1",),
        out_cols=("array_output",),
        col_w=0.95,
        status=False,
        row_h=0.25,
        size=FS_SMALL - 0.5,
        cells=[["12.5", "…/0.npy"], ["70.1", "…/1.npy"], ["3.3", "…/2.npy"]],
        highlight_rows=[1],
    )
    c.text(
        0.25 + w / 2,
        0.5,
        "ExperimentData:\nthe cell holds a path",
        size=FS_SMALL,
        muted=True,
    )

    # The file on disk.
    fx, fy = 4.6, 0.85 + 0.25 * 1.5 - 0.12
    c.folder(fx, fy - 0.35, 2.3, 1.0, "project_dir/", fill="fill")
    c.file(fx + 0.25, fy, "array_output/1.npy", w=1.8, accent=True)

    # Both lines are level: the file sits at the height of row 1.
    ry = 0.85 + h - 0.25 * 2.5
    gx = (0.25 + w + fx + 0.25) / 2
    c.line([(0.25 + w, ry + 0.06), (fx + 0.25, ry + 0.06)], kind="control")
    c.text(
        gx,
        ry + 0.12,
        "store_function(object, path)\nwrites the file",
        size=FS_SMALL,
        va="bottom",
    )
    c.line(
        [(fx + 0.25, ry - 0.06), (0.25 + w, ry - 0.06)],
        kind="control",
        accent=True,
    )
    c.text(
        gx,
        ry - 0.12,
        "load_function(path) reads it\nwhen you ask for the value",
        size=FS_SMALL,
        accent=True,
        va="top",
    )
    return c.done()


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


def _print_dict(c: Canvas, x, y, w, title, rows, accent=False):
    """A dictionary for print: a title and key -> value rows."""
    rh = 0.24
    h = rh * (len(rows) + 1) + 0.08
    c.rect(x, y - h, w, h, fill="fill", accent=accent)
    c.text(
        x + 0.1,
        y - 0.17,
        title,
        mono=True,
        size=FS_SMALL,
        ha="left",
        weight="bold",
    )
    for i, (key, value) in enumerate(rows):
        ry = y - rh * (i + 1.5) - 0.04
        c.text(x + 0.16, ry, f'"{key}"', mono=True, size=FS_SMALL, ha="left")
        c.text(x + 0.62, ry, ":", mono=True, size=FS_SMALL, muted=True)
        c.text(
            x + 0.74,
            ry,
            value,
            mono=True,
            size=FS_SMALL,
            ha="left",
            muted=True,
        )
    return h


@print_layout("domain-structure")
def domain_structure_print(t: Theme, width: float):
    c = Canvas(t, width, 2.75)
    c.rect(0.02, 0.02, width - 0.04, 2.71, fill=None)
    c.domain(0.14, 2.27, 0.36, 0.36, label=None, points=DOMAIN_POINTS)
    c.text(0.62, 2.45, "Domain", weight="bold", ha="left")
    dw = 3.25
    top = 2.12
    h = _print_dict(
        c,
        0.22,
        top,
        dw,
        "input_space",
        [
            ("x1", "ContinuousParameter(0.0, 100.0)"),
            ("x3", "DiscreteParameter(2, 4)"),
            ("x5", "CategoricalParameter([...])"),
            ("x7", "ConstantParameter(0.9)"),
        ],
        accent=True,
    )
    note_x = 0.22 + dw + 0.15
    c.text(
        note_x,
        top - h / 2,
        "add_float(...),\nadd_int(...),\n...",
        mono=True,
        size=FS_SMALL,
        muted=True,
        ha="left",
    )
    top -= h + 0.15
    h = _print_dict(
        c, 0.22, top, 2.2, "output_space", [("y", "OutputParameter()")]
    )
    c.text(
        note_x,
        top - h / 2,
        "add_output(...)",
        mono=True,
        size=FS_SMALL,
        muted=True,
        ha="left",
    )
    return c.done()


@print_layout("to-disk-storage")
def to_disk_storage_print(t: Theme, width: float):
    c = Canvas(t, width, 1.47)
    # ExperimentData with a reference in one cell. The x1 column is narrow,
    # so that the labels of the two lines fit in the gap.
    tx, ty, rh = 0.02, 0.53, 0.22
    w, h = c.table(
        tx,
        ty,
        n_rows=3,
        in_cols=("x1",),
        out_cols=("array_output",),
        col_w=(0.4, 1.02),
        status=False,
        row_h=rh,
        size=FS_SMALL,
        cells=[["12.5", "…/0.npy"], ["70.1", "…/1.npy"], ["3.3", "…/2.npy"]],
        highlight_rows=[1],
    )
    c.text(
        tx + w / 2,
        ty - 0.33,
        "ExperimentData:\nthe cell holds a path",
        size=FS_SMALL,
        muted=True,
    )

    # The file on disk, at the height of row 1.
    ry = ty + h - rh * 2.5
    fw, pad, file_h = 1.72, 0.06, 0.24
    fx, fy = width - 0.02 - fw, ry - file_h / 2
    c.folder(fx, fy - 0.3, fw, 0.85, "project_dir/", fill="fill")
    c.file(fx + pad, fy, "array_output/1.npy", w=fw - 2 * pad, accent=True)

    # Both lines are level. Each label is next to its line, in the gap.
    x0, x1 = tx + w, fx + pad
    gx = (x0 + fx) / 2
    c.line([(x0, ry + 0.06), (x1, ry + 0.06)], kind="control")
    c.text(
        gx,
        ry + 0.12,
        "store_function(object, path)\nwrites the file",
        size=FS_SMALL,
        va="bottom",
    )
    c.line([(x1, ry - 0.06), (x0, ry - 0.06)], kind="control", accent=True)
    c.text(
        gx,
        ry - 0.12,
        "load_function(path) reads it\nwhen you ask for the value",
        size=FS_SMALL,
        accent=True,
        va="top",
    )
    return c.done()
