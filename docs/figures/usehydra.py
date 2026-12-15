"""Figures of notebooks/hydra/usehydra.ipynb."""

from __future__ import annotations

from .style import DOMAIN_POINTS, FS_SMALL, Canvas, Theme, figure


@figure("yaml-to-objects")
def yaml_to_objects(t: Theme):
    c = Canvas(t, 7.2, 3.1)
    # The config file.
    c.file(0.2, 2.65, "config.yaml", w=1.4, h=0.26)
    c.rect(0.2, 0.25, 2.9, 2.35, fill="fill")
    lines = (
        ("domain:", 0, True),
        ("input:", 1, False),
        ("param_1: {type: float, ...}", 2, False),
        ("param_2: {type: int, ...}", 2, False),
        ("param_3: {type: category, ...}", 2, False),
        ("output:", 1, False),
        ("y: {to_disk: false}", 2, False),
        ("", 0, False),
        ("experimentdata:", 0, True),
        ("from_file: ./example_project_dir", 1, False),
    )
    for i, (text, indent, key) in enumerate(lines):
        c.text(
            0.3 + indent * 0.2,
            2.45 - i * 0.21,
            text,
            mono=True,
            size=FS_SMALL - 1.5,
            ha="left",
            weight="bold" if key else "normal",
        )
    # domain section -> Domain.from_yaml
    c.line([(3.1, 1.95), (4.0, 1.95)], kind="relation")
    c.text(
        4.1,
        2.38,
        "Domain.from_yaml(config.domain)",
        mono=True,
        size=FS_SMALL - 1,
        ha="left",
    )
    c.domain(4.1, 1.45, 0.75, 0.75, label=None, points=DOMAIN_POINTS)
    c.text(
        5.0,
        1.82,
        "input_space and\noutput_space",
        size=FS_SMALL - 1,
        muted=True,
        ha="left",
    )
    # experimentdata section -> ExperimentData.from_yaml
    c.line([(3.1, 0.6), (4.0, 0.6)], kind="relation")
    c.text(
        4.1,
        1.07,
        "ExperimentData.from_yaml(config.experimentdata)",
        mono=True,
        size=FS_SMALL - 1,
        ha="left",
    )
    c.data_icon(4.1, 0.38, 0.6, 0.48)
    c.text(
        4.85,
        0.62,
        "loaded from ./example_project_dir",
        size=FS_SMALL - 1,
        muted=True,
        ha="left",
    )
    return c.done()
