"""Figures of notebooks/experimentdata/experimentdata.ipynb."""

from __future__ import annotations

from matplotlib.patches import FancyBboxPatch

from .style import (
    DOMAIN_POINTS,
    FS,
    FS_SMALL,
    LW,
    Canvas,
    Theme,
    figure,
    print_layout,
)


@figure("experimentdata-anatomy")
def experimentdata_anatomy(t: Theme):
    c = Canvas(t, 7.2, 2.9)
    c.rect(0.2, 0.2, 6.8, 2.5, fill=None)
    c.data_icon(0.32, 2.3, 0.36, 0.28, rows=2)
    c.text(0.8, 2.44, "ExperimentData", size=FS, weight="bold", ha="left")

    # domain
    c.domain(0.55, 0.85, 0.95, 0.95, label=None, points=DOMAIN_POINTS)
    c.text(1.02, 0.55, "domain", mono=True, size=FS_SMALL)

    # data: dict of ExperimentSample objects.
    c.text(2.0, 2.1, "data", mono=True, size=FS_SMALL, ha="left")
    for i, (status, accent) in enumerate(
        (("finished", False), ("open", True), ("finished", False))
    ):
        x = 2.0 + i * 1.33
        y = 0.6
        c.rect(x, y, 1.22, 1.3, fill="fill", accent=accent)
        c.text(
            x + 0.1,
            y + 1.15,
            f"{i}:",
            mono=True,
            size=FS_SMALL,
            ha="left",
            muted=True,
        )
        c.text(x + 0.61, y + 0.95, "ExperimentSample", size=FS_SMALL - 1.5)
        c.text(
            x + 0.12,
            y + 0.65,
            "input_data",
            mono=True,
            size=FS_SMALL - 1,
            ha="left",
        )
        c.text(
            x + 0.12,
            y + 0.42,
            "output_data",
            mono=True,
            size=FS_SMALL - 1,
            ha="left",
        )
        c.text(
            x + 0.12,
            y + 0.17,
            f"job_status:\n{status}",
            mono=True,
            size=FS_SMALL - 1.5,
            ha="left",
            va="center",
        )
    c.text(5.98, 1.25, "…", size=FS)

    # project_dir
    c.folder(6.15, 1.0, 0.72, 0.5, "", fill="fill")
    c.text(6.51, 0.55, "project_dir", mono=True, size=FS_SMALL)
    return c.done()


def _state(c: Canvas, x, y, label, accent=False, w=1.25, h=0.46):
    c.ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={h / 2}",
            facecolor=c.t.accent_fill if accent else c.t.fill,
            edgecolor=c.t.accent if accent else c.t.line,
            lw=LW,
            zorder=2,
        )
    )
    c.text(x, y, label, mono=True, size=FS_SMALL)


@figure("job-status-lifecycle")
def job_status_lifecycle(t: Theme):
    c = Canvas(t, 7.2, 2.6)
    y = 1.55
    xo, xp, xf, xe = 1.2, 3.6, 5.7, 5.7
    _state(c, xo, y, "open", accent=True)
    _state(c, xp, y, "in progress")
    _state(c, xf, y + 0.5, "finished")
    _state(c, xe, y - 0.5, "error")

    c.arrow(xo + 0.62, y, xp - 0.62, y, kind="control")
    c.text(
        (xo + xp) / 2,
        y + 0.17,
        "evaluation starts",
        size=FS_SMALL - 1,
        muted=True,
    )
    c.line([(xp + 0.62, y + 0.08), (xf - 0.62, y + 0.5)], kind="control")
    c.line([(xp + 0.62, y - 0.08), (xf - 0.62, y - 0.5)], kind="control")
    c.text(4.6, y + 0.55, "output stored", size=FS_SMALL - 1, muted=True)
    c.text(4.6, y - 0.55, "exception", size=FS_SMALL - 1, muted=True)

    # How rows start.
    c.arrow(0.1, y, xo - 0.62, y, kind="control")
    c.text(
        0.05,
        y + 0.4,
        "row without\noutput_data",
        size=FS_SMALL - 1,
        ha="left",
        muted=True,
    )
    c.line([(xf, 2.55), (xf, y + 0.73)], kind="control")
    c.text(
        xf - 0.08,
        2.42,
        "row created with output_data",
        size=FS_SMALL - 1,
        ha="right",
        muted=True,
    )

    # mark() sets any status.
    c.rect(2.85, 0.12, 1.5, 0.38, fill=None, linestyle=(0, (4, 2.5)))
    c.text(3.6, 0.31, "mark(indices, status)", mono=True, size=FS_SMALL - 1)
    for x0, tx, ty in (
        (2.85, xo, y - 0.23),
        (3.6, xp, y - 0.23),
        (4.35, xe - 0.62, y - 0.5),
    ):
        c.line([(x0, 0.5), (tx, ty)], kind="control", accent=True)
    c.text(
        4.45,
        0.31,
        "mark() overrides\nthe status",
        size=FS_SMALL - 1,
        ha="left",
        accent=True,
    )
    return c.done()


@figure("store-and-export")
def store_and_export(t: Theme):
    c = Canvas(t, 7.4, 3.0)
    # The ExperimentData in memory.
    w, h = c.table(
        2.75,
        1.2,
        n_rows=3,
        col_w=0.3,
        status_w=0.8,
        row_h=0.2,
        size=FS_SMALL - 1.5,
    )
    c.text(2.75 + w / 2, 1.0, "ExperimentData", size=FS_SMALL)

    # The stored project on the left.
    c.folder(0.15, 0.55, 1.9, 2.0, "my_project/", fill=None)
    c.folder(0.3, 0.7, 1.6, 1.5, "experiment_data/", fill="fill")
    for i, name in enumerate(
        ("domain.json", "input.csv", "output.csv", "jobs.csv")
    ):
        c.file(0.42, 1.68 - i * 0.29, name, w=1.36, h=0.22)
    c.arrow(2.75, 1.65, 1.95, 1.65, kind="control", accent=True)
    c.text(2.35, 1.82, "store()", mono=True, size=FS_SMALL, accent=True)
    c.arrow(1.95, 1.4, 2.75, 1.4, kind="control")
    c.text(2.35, 1.23, "from_file()", mono=True, size=FS_SMALL)

    # Exports on the right.
    ex = 5.15
    rows = (
        ("to_numpy()", "two numpy arrays: input, output"),
        ("to_pandas()", "two DataFrames: input, output"),
        ("to_xarray()", "one xarray Dataset"),
    )
    for i, (method, result) in enumerate(rows):
        ry = 2.25 - i * 0.6
        c.line([(2.75 + w, 1.5), (ex, ry)], kind="flow")
        c.text(
            ex + 0.08, ry + 0.1, method, mono=True, size=FS_SMALL, ha="left"
        )
        c.text(
            ex + 0.08,
            ry - 0.12,
            result,
            size=FS_SMALL - 1,
            ha="left",
            muted=True,
        )
    return c.done()


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


@print_layout("experimentdata-anatomy")
def experimentdata_anatomy_print(t: Theme, width: float):
    c = Canvas(t, width, 2.75)
    c.rect(0.02, 0.02, width - 0.04, 2.7, fill=None)
    c.data_icon(0.14, 2.32, 0.32, 0.25, rows=2)
    c.text(0.56, 2.445, "ExperimentData", weight="bold", ha="left")

    # domain and project_dir share the left column.
    c.domain(0.2, 1.3, 0.6, 0.6, label=None, points=DOMAIN_POINTS)
    c.text(0.5, 1.12, "domain", mono=True, size=FS_SMALL)
    c.folder(0.17, 0.48, 0.66, 0.38, "", fill="fill")
    c.text(0.5, 0.3, "project_dir", mono=True, size=FS_SMALL)

    # data: dict of ExperimentSample objects.
    cw, gap = 1.16, 0.06
    x0 = width - 0.12 - 0.22 - 3 * cw - 2 * gap
    c.text(x0, 2.1, "data", mono=True, size=FS_SMALL, ha="left")
    for i, (status, accent) in enumerate(
        (("finished", False), ("open", True), ("finished", False))
    ):
        x = x0 + i * (cw + gap)
        y = 0.3
        c.rect(x, y, cw, 1.6, fill="fill", accent=accent)
        c.text(
            x + 0.08,
            y + 1.42,
            f"{i}:",
            mono=True,
            size=FS_SMALL,
            ha="left",
            muted=True,
        )
        c.text(x + cw / 2, y + 1.18, "ExperimentSample", size=FS_SMALL)
        for k, name in enumerate(("input_data", "output_data")):
            c.text(
                x + 0.08,
                y + 0.88 - k * 0.24,
                name,
                mono=True,
                size=FS_SMALL,
                ha="left",
            )
        c.text(
            x + 0.08,
            y + 0.26,
            f"job_status:\n{status}",
            mono=True,
            size=FS_SMALL,
            ha="left",
        )
    c.text(width - 0.23, 1.1, "…")
    return c.done()


def _print_state(c: Canvas, x, y, label, accent=False, w=1.0, h=0.36):
    _state(c, x, y, label, accent=accent, w=w, h=h)


@print_layout("job-status-lifecycle")
def job_status_lifecycle_print(t: Theme, width: float):
    c = Canvas(t, width, 2.9)
    y = 1.6
    xo, xp = 1.2, 2.72
    xf = xe = width - 0.55
    ow, sw = 0.8, 1.0
    _print_state(c, xo, y, "open", accent=True, w=ow)
    _print_state(c, xp, y, "in progress", w=sw)
    _print_state(c, xf, y + 0.6, "finished", w=sw)
    _print_state(c, xe, y - 0.6, "error", w=sw)

    c.arrow(xo + ow / 2, y, xp - sw / 2, y, kind="control")
    c.text(
        (xo + xp) / 2,
        y + 0.33,
        "evaluation\nstarts",
        size=FS_SMALL,
        muted=True,
    )
    c.line([(xp + sw / 2, y + 0.07), (xf - sw / 2, y + 0.6)], kind="control")
    c.line([(xp + sw / 2, y - 0.07), (xf - sw / 2, y - 0.6)], kind="control")
    gx = (xp + sw / 2 + xf - sw / 2) / 2
    c.text(gx - 0.12, y + 0.62, "output\nstored", size=FS_SMALL, muted=True)
    c.text(gx - 0.12, y - 0.56, "exception", size=FS_SMALL, muted=True)

    # How rows start.
    c.arrow(0.02, y, xo - ow / 2, y, kind="control")
    c.text(
        0.02,
        y + 0.33,
        "row without\noutput_data",
        size=FS_SMALL,
        ha="left",
        muted=True,
    )
    c.line([(xf, 2.85), (xf, y + 0.6 + 0.18)], kind="control")
    c.text(
        xf - 0.08,
        2.7,
        "row created with output_data",
        size=FS_SMALL,
        ha="right",
        muted=True,
    )

    # mark() sets any status.
    mw = 1.78
    mx = xp - mw / 2
    c.rect(mx, 0.1, mw, 0.34, fill=None, linestyle=(0, (4, 2.5)))
    c.text(xp, 0.27, "mark(indices, status)", mono=True, size=FS_SMALL)
    for x0, tx, ty in (
        (mx + 0.1, xo, y - 0.18),
        (xp, xp, y - 0.18),
        (mx + mw - 0.1, xe - sw / 2 + 0.05, y - 0.6 - 0.1),
    ):
        c.line([(x0, 0.44), (tx, ty)], kind="control", accent=True)
    # The note sits right of the box, at its height.
    c.text(
        mx + mw + 0.1,
        0.27,
        "mark() overrides\nthe status",
        size=FS_SMALL,
        ha="left",
        accent=True,
    )
    return c.done()


@print_layout("store-and-export")
def store_and_export_print(t: Theme, width: float):
    c = Canvas(t, width, 2.95)
    # The stored project on the left.
    c.folder(0.02, 1.15, 1.6, 1.6, "my_project/", fill=None)
    c.folder(0.12, 1.25, 1.4, 1.2, "experiment_data/", fill="fill")
    for i, name in enumerate(
        ("domain.json", "input.csv", "output.csv", "jobs.csv")
    ):
        c.file(0.2, 1.95 - i * 0.22, name, w=1.24, h=0.19)

    # The ExperimentData in memory.
    tx, ty = 2.62, 1.6
    w, h = c.table(
        tx,
        ty,
        n_rows=3,
        col_w=0.27,
        status_w=0.82,
        row_h=0.19,
        size=FS_SMALL,
    )
    c.text(tx + w / 2, ty - 0.15, "ExperimentData", size=FS_SMALL)
    c.arrow(tx, ty + 0.5, 1.62, ty + 0.5, kind="control", accent=True)
    c.text(2.12, ty + 0.64, "store()", mono=True, size=FS_SMALL, accent=True)
    c.arrow(1.62, ty + 0.26, tx, ty + 0.26, kind="control")
    c.text(2.12, ty + 0.12, "from_file()", mono=True, size=FS_SMALL)

    # Exports below.
    rows = (
        ("to_numpy()", "two numpy arrays:\ninput, output"),
        ("to_pandas()", "two DataFrames:\ninput, output"),
        ("to_xarray()", "one xarray\nDataset"),
    )
    start = (tx + w / 2, ty - 0.3)
    for i, (method, result) in enumerate(rows):
        ex = width * (2 * i + 1) / 6
        c.line([start, (ex, 0.72)], kind="flow")
        c.text(ex, 0.6, method, mono=True, size=FS_SMALL)
        c.text(ex, 0.25, result, size=FS_SMALL, muted=True)
    return c.done()
