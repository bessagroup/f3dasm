"""Figures of notebooks/pipeline/pipeline.ipynb."""

from __future__ import annotations

from .style import FS, FS_SMALL, LW_THIN, Canvas, Theme, figure, print_layout


@figure("pipeline-directory")
def pipeline_directory(t: Theme):
    c = Canvas(t, 7.2, 3.3)
    c.folder(0.2, 0.2, 6.8, 2.8, "rootdir/", fill=None)
    c.text(
        6.9,
        2.85,
        "defaults to the current directory",
        size=FS_SMALL - 1,
        muted=True,
        ha="right",
    )
    c.folder(0.4, 0.35, 6.4, 2.3, "<project_job>/  = job_dir", fill="fill")
    c.text(
        6.7, 2.5, "one pipeline run", size=FS_SMALL - 1, muted=True, ha="right"
    )

    # The project_dir of a step: the ExperimentData files.
    c.folder(0.6, 0.5, 2.8, 1.75, "<project_dir>/", accent=True)
    c.text(
        3.3,
        2.1,
        "per Step, default '.'",
        size=FS_SMALL - 1.5,
        accent=True,
        ha="right",
    )
    for i, name in enumerate(("domain.json", "input.csv", "output.csv")):
        c.file(0.8, 1.6 - i * 0.35, name, w=1.5)

    # SLURM-only files, set apart.
    c.rect(3.75, 0.5, 2.85, 1.85, fill=None, linestyle=(0, (4, 2.5)))
    c.text(
        4.0, 2.17, "SLURM mode only", size=FS_SMALL, ha="left", weight="bold"
    )
    for i, (name, what) in enumerate(
        (
            (".pipeline.pkl", "the pipeline"),
            (".sys_path.json", "import paths"),
            ("logs/", "SLURM logs"),
            ("slurm_scripts/", "sbatch scripts"),
        )
    ):
        y = 1.75 - i * 0.33
        c.file(3.95, y, name, w=1.35, muted=True)
        c.text(5.4, y + 0.12, what, size=FS_SMALL - 1, muted=True, ha="left")
    return c.done()


@figure("pipeline-steps-loop")
def pipeline_steps_loop(t: Theme):
    c = Canvas(t, 7.0, 2.4)
    y = 1.2
    c.step(0.3, y, 1.5, 0.55, '"create"', sub="create_experiment")
    c.arrow(1.8, y + 0.275, 2.5, y + 0.275)
    c.rect(
        2.5,
        y - 0.45,
        2.3,
        1.35,
        fill=None,
        accent=True,
        linestyle=(0, (4, 2.5)),
    )
    c.text(
        2.6,
        y + 0.75,
        "Loop(n_iterations=3)",
        mono=True,
        size=FS_SMALL - 0.5,
        accent=True,
        ha="left",
    )
    c.step(2.9, y, 1.5, 0.55, '"scale"', sub="ScaleOutput(2.0)")
    c.line(
        [
            (4.4, y + 0.275),
            (4.55, y + 0.275),
            (4.55, y - 0.25),
            (3.65, y - 0.25),
            (3.65, y),
        ],
        accent=True,
    )
    c.text(4.1, y - 0.37, "x3", size=FS_SMALL - 1, accent=True)
    c.arrow(4.8, y + 0.275, 5.4, y + 0.275)
    c.data_icon(5.4, y + 0.05, 0.5, 0.45)
    c.text(5.65, y - 0.15, "sum x 8", size=FS_SMALL - 1, muted=True)

    # Resume point.
    c.line([(3.65, 0.2), (3.65, y - 0.45)], kind="control")
    c.text(
        3.75,
        0.3,
        'pipeline.from_step("scale"): resume here, skip "create"',
        size=FS_SMALL - 0.5,
        ha="left",
    )
    return c.done()


@figure("slurm-orchestrator")
def slurm_orchestrator(t: Theme):
    c = Canvas(t, 7.4, 2.9)
    top, bottom = 2.2, 0.75
    c.text(0.15, top + 0.2, "orchestrator\njob", size=FS_SMALL, ha="left")
    c.text(0.15, bottom + 0.25, "step\narray jobs", size=FS_SMALL, ha="left")
    xs = (1.2, 3.25, 5.3)
    steps = (("create", 1), ("evaluate", 5), ("optimize", 1))
    for i, (x, (name, n_tasks)) in enumerate(zip(xs, steps, strict=True)):
        # One orchestrator run.
        c.rounded(x, top, 0.75, 0.4, accent=True, radius=0.06)
        c.text(x + 0.375, top + 0.2, f"run {i + 1}", size=FS_SMALL - 1)
        # It submits the array job of one step.
        c.line([(x + 0.375, top), (x + 0.375, bottom + 0.6)], kind="control")
        c.text(
            x + 0.45,
            top - 0.32,
            "sbatch",
            mono=True,
            size=FS_SMALL - 1.5,
            ha="left",
            muted=True,
        )
        # The array job: n tasks.
        w = 1.35
        c.rect(x, bottom, w, 0.6, fill="fill")
        c.text(x + w / 2, bottom + 0.45, f'step "{name}"', size=FS_SMALL - 1)
        tw = (w - 0.2) / max(n_tasks, 1)
        for k in range(n_tasks):
            c.rect(
                x + 0.1 + k * tw + 0.02,
                bottom + 0.08,
                tw - 0.04,
                0.2,
                fill="faint",
                lw=LW_THIN,
            )
        if i + 1 < len(xs):
            nx = xs[i + 1]
            # The next orchestrator run waits for this step: afterok.
            c.line(
                [
                    (x + w, bottom + 0.3),
                    (nx - 0.25, bottom + 0.3),
                    (nx - 0.25, top + 0.2),
                    (nx, top + 0.2),
                ],
                kind="control",
                accent=True,
            )
            c.text(
                nx - 0.2,
                bottom + 0.98,
                "afterok",
                mono=True,
                size=FS_SMALL - 1.5,
                accent=True,
                ha="left",
            )
    c.text(
        3.7,
        0.22,
        "Each orchestrator run submits one step and "
        "resubmits itself to start after that step ends.",
        size=FS_SMALL - 1,
        muted=True,
    )
    return c.done()


def _timeline(c: Canvas, x0, y0, scale, tasks, label, polls=()):
    """Draw task bars. ``tasks`` holds (slot, start, end, kind)."""
    c.text(
        x0 - 0.1,
        y0 + 1.1,
        label,
        size=FS_SMALL,
        weight="bold",
        ha="left",
        mono=True,
    )
    for slot, start, end, kind in tasks:
        y = y0 + 0.6 - slot * 0.2
        accent = kind == "slow"
        c.rect(
            x0 + start * scale,
            y,
            (end - start) * scale - 0.03,
            0.15,
            fill="faint" if kind == "wave2" else "fill",
            accent=accent,
            lw=LW_THIN,
        )
        if accent:
            c.text(
                x0 + start * scale + 0.08,
                y + 0.075,
                "slow task",
                size=FS_SMALL - 1.5,
                ha="left",
            )
    for p in polls:
        c.line(
            [(x0 + p * scale, y0 - 0.25), (x0 + p * scale, y0 - 0.12)],
            head=False,
            lw=LW_THIN,
            color=c.t.muted,
        )
    if polls:
        c.text(
            x0 - 0.1,
            y0 - 0.19,
            "polls",
            size=FS_SMALL - 1.5,
            muted=True,
            ha="right",
        )
    c.line(
        [(x0, y0 - 0.12), (x0 + 5.9, y0 - 0.12)],
        head=False,
        lw=LW_THIN,
        color=c.t.muted,
    )
    c.text(
        x0 + 5.95,
        y0 - 0.12,
        "time",
        size=FS_SMALL - 1.5,
        muted=True,
        ha="left",
    )


@figure("waves-vs-refill")
def waves_vs_refill(t: Theme):
    c = Canvas(t, 7.2, 3.5)
    scale = 0.29  # inches per time unit
    x0 = 0.75
    # Waves: 4 tasks per wave; task 1 of wave 1 is slow: it runs until its
    # time limit.
    waves = [
        (0, 0, 3, "w"),
        (1, 0, 13, "slow"),
        (2, 0, 2.5, "w"),
        (3, 0, 3.5, "w"),
        (0, 13, 16, "wave2"),
        (1, 13, 15.5, "wave2"),
        (2, 13, 16.5, "wave2"),
        (3, 13, 15, "wave2"),
    ]
    _timeline(c, x0, 2.05, scale, waves, 'submission="waves"')
    c.text(
        x0 + 8.0 * scale,
        2.05 + 0.3,
        "3 slots idle until the slow task ends",
        size=FS_SMALL - 1,
        muted=True,
    )
    c.text(
        x0 + 14.75 * scale,
        2.05 + 0.88,
        "wave 2",
        size=FS_SMALL - 1,
        muted=True,
    )
    c.text(
        x0 + 1.75 * scale, 2.05 + 0.88, "wave 1", size=FS_SMALL - 1, muted=True
    )
    # Refill: polls keep 4 tasks live; the slow task holds one slot.
    refill = [
        (0, 0, 3, "w"),
        (1, 0, 13, "slow"),
        (2, 0, 2.5, "w"),
        (3, 0, 3.5, "w"),
        (2, 4, 6.5, "w"),
        (0, 4, 7, "w"),
        (3, 4, 6, "w"),
        (3, 8, 10.5, "w"),
    ]
    _timeline(
        c,
        x0,
        0.55,
        scale,
        refill,
        'submission="refill"',
        polls=(0, 4, 8, 12, 16, 20),
    )
    c.text(
        x0 + 13.4 * scale,
        0.55 + 0.3,
        "all other experiments already done",
        size=FS_SMALL - 1,
        muted=True,
        ha="left",
    )
    return c.done()


# =============================================================================
# Print layouts: fixed text sizes at the print width (see style.print_layout)
# =============================================================================


@print_layout("slurm-orchestrator")
def slurm_orchestrator_print(t: Theme, width: float):
    c = Canvas(t, width, 2.75)
    top, bottom = 2.2, 0.8
    c.text(0.02, top + 0.2, "orchestrator\njob", size=FS_SMALL, ha="left")
    c.text(0.02, bottom + 0.3, "step\narray jobs", size=FS_SMALL, ha="left")
    w, rw = 1.1, 0.7  # step box and run box widths
    x0 = 0.92
    gap = (width - 0.02 - x0 - 3 * w) / 2
    xs = [x0 + i * (w + gap) for i in range(3)]
    steps = (("create", 1), ("evaluate", 5), ("optimize", 1))
    for i, (x, (name, n_tasks)) in enumerate(zip(xs, steps, strict=True)):
        # One orchestrator run.
        c.rounded(x, top, rw, 0.4, accent=True, radius=0.06)
        c.text(x + rw / 2, top + 0.2, f"run {i + 1}", size=FS_SMALL)
        # It submits the array job of one step.
        c.line(
            [(x + rw / 2, top), (x + rw / 2, bottom + 0.62)], kind="control"
        )
        c.text(
            x + rw / 2 + 0.07,
            top - 0.3,
            "sbatch",
            mono=True,
            size=FS_SMALL,
            ha="left",
            muted=True,
        )
        # The array job: n tasks.
        c.rect(x, bottom, w, 0.62, fill="fill")
        c.text(x + w / 2, bottom + 0.46, f'step "{name}"', size=FS_SMALL)
        tw = (w - 0.16) / max(n_tasks, 1)
        for k in range(n_tasks):
            c.rect(
                x + 0.08 + k * tw + 0.02,
                bottom + 0.08,
                tw - 0.04,
                0.2,
                fill="faint",
                lw=LW_THIN,
            )
        if i + 1 < len(xs):
            nx = xs[i + 1]
            vx = nx - gap / 2
            # The next orchestrator run waits for this step: afterok.
            c.line(
                [
                    (x + w, bottom + 0.31),
                    (vx, bottom + 0.31),
                    (vx, top + 0.2),
                    (nx, top + 0.2),
                ],
                kind="control",
                accent=True,
            )
            c.text(
                vx - 0.06,
                bottom + 0.82,
                "afterok",
                mono=True,
                size=FS_SMALL,
                accent=True,
                ha="right",
            )
    c.text(
        (x0 + width) / 2,
        0.28,
        "Each orchestrator run submits one step and resubmits\n"
        "itself to start after that step ends.",
        size=FS_SMALL,
        muted=True,
    )
    return c.done()


# The task bars of waves-vs-refill, as (slot, start, end, kind).
# Waves: 4 tasks per wave; task 1 of wave 1 is slow: it runs until its
# time limit.
_WAVES = [
    (0, 0, 3, "w"),
    (1, 0, 13, "slow"),
    (2, 0, 2.5, "w"),
    (3, 0, 3.5, "w"),
    (0, 13, 16, "wave2"),
    (1, 13, 15.5, "wave2"),
    (2, 13, 16.5, "wave2"),
    (3, 13, 15, "wave2"),
]
# Refill: polls keep 4 tasks live; the slow task holds one slot.
_REFILL = [
    (0, 0, 3, "w"),
    (1, 0, 13, "slow"),
    (2, 0, 2.5, "w"),
    (3, 0, 3.5, "w"),
    (2, 4, 6.5, "w"),
    (0, 4, 7, "w"),
    (3, 4, 6, "w"),
    (3, 8, 10.5, "w"),
]


def _timeline_print(c, x0, axis, scale, tasks, label, note, polls=()):
    """Draw one timeline of waves-vs-refill for print, above ``axis``."""
    t_end = 17.0
    pitch, bh = 0.22, 0.18
    for slot, start, end, kind in tasks:
        y = axis + 0.12 + (3 - slot) * pitch
        accent = kind == "slow"
        x, w = x0 + start * scale, (end - start) * scale - 0.03
        c.rect(
            x,
            y,
            w,
            bh,
            fill="faint" if kind == "wave2" else "fill",
            accent=accent,
            lw=LW_THIN,
        )
        if accent:
            c.text(x + 0.08, y + bh / 2, "slow task", size=FS_SMALL, ha="left")
        if slot == 0 and start in (0, 13) and kind != "slow":
            if label.endswith('"waves"'):
                name = "wave 1" if start == 0 else "wave 2"
                c.text(x + w / 2, y + bh / 2, name, size=FS_SMALL)
    top = axis + 0.12 + 3 * pitch + bh
    c.text(x0, top + 0.17, label, size=FS, mono=True, ha="left")
    # Time axis, with the polls of the orchestrator as ticks.
    axis_end = x0 + t_end * scale
    c.arrow(x0, axis, axis_end, axis, lw=0.6, color=c.t.muted)
    c.text(axis_end + 0.05, axis, "time", size=FS_SMALL, muted=True, ha="left")
    for p in polls:
        px = x0 + p * scale
        c.line(
            [(px, axis - 0.07), (px, axis + 0.07)],
            head=False,
            lw=LW_THIN,
            color=c.t.muted,
        )
    if polls:
        c.text(x0 - 0.08, axis, "polls", size=FS_SMALL, muted=True, ha="right")
    c.text(x0, axis - 0.22, note, size=FS_SMALL, muted=True, ha="left")


@print_layout("waves-vs-refill")
def waves_vs_refill_print(t: Theme, width: float):
    c = Canvas(t, width, 3.3)
    x0 = 0.5
    scale = (width - x0 - 0.42) / 17.0  # inches per time unit
    _timeline_print(
        c,
        x0,
        2.0,
        scale,
        _WAVES,
        'submission="waves"',
        "Three slots stay idle until the slow task ends.",
    )
    _timeline_print(
        c,
        x0,
        0.38,
        scale,
        _REFILL,
        'submission="refill"',
        "Each poll fills the free slots, so the other experiments finish.",
        polls=(0, 4, 8, 12, 16),
    )
    return c.done()
