"""Write every documentation figure as a light and a dark SVG.

Usage, from the repository root::

    python -m docs.figures                # write all SVGs
    python -m docs.figures --check        # fail if a committed SVG is stale
    python -m docs.figures --only block   # write only the given figure ids
    python -m docs.figures --png DIR      # also write PNG previews to DIR
    python -m docs.figures --pdf DIR      # write print PDFs to DIR instead

The print options (``--width``, ``--font``, ``--mono-font``,
``--font-file``, ``--font-scale``, ``--accent``, ``--font-size``,
``--small-font-size`` and ``--margin``) apply only to the PDFs.
``--font-size`` turns on the print mode: fixed text sizes and a print
layout at ``--width``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import load_all
from .style import (
    FONT,
    MONO,
    SVG_DIR,
    THEMES,
    NoPrintLayout,
    PrintOptions,
    print_registry,
    registry,
    render,
    render_pdf,
    svg_path,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs.figures")
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 if a committed SVG differs or is missing",
    )
    parser.add_argument(
        "--only", nargs="+", metavar="ID", help="figure ids to make"
    )
    parser.add_argument(
        "--png", type=Path, metavar="DIR", help="also write PNG previews"
    )
    pdf = parser.add_argument_group(
        "print", "write light-theme PDFs for print, not the SVGs"
    )
    pdf.add_argument(
        "--pdf", type=Path, metavar="DIR", help="write <id>.pdf files to DIR"
    )
    pdf.add_argument(
        "--width",
        type=float,
        metavar="IN",
        help="largest PDF width in inches; wider figures are fitted to it",
    )
    pdf.add_argument(
        "--font", default=FONT, help=f"text font (default: {FONT})"
    )
    pdf.add_argument(
        "--mono-font", default=MONO, help=f"code font (default: {MONO})"
    )
    pdf.add_argument(
        "--font-file",
        type=Path,
        nargs="+",
        default=[],
        metavar="FILE",
        help="font files to use that are not installed",
    )
    pdf.add_argument(
        "--font-scale",
        type=float,
        default=1.0,
        metavar="K",
        help="multiply every font size by K (default: 1)",
    )
    pdf.add_argument(
        "--accent",
        type=_color,
        metavar="COLOR",
        help="accent color, for example '#00a6d6' (default: amber)",
    )
    pdf.add_argument(
        "--font-size",
        type=float,
        metavar="PT",
        help="print mode: size of the text in points, not scaled",
    )
    pdf.add_argument(
        "--small-font-size",
        type=float,
        metavar="PT",
        help="print mode: size of notes, code and small labels "
        "(default: --font-size)",
    )
    pdf.add_argument(
        "--margin",
        type=float,
        metavar="IN",
        help="print mode: empty space above and below a diagram, in inches "
        "(default: the height of the print layout)",
    )
    args = parser.parse_args(argv)
    if args.pdf and args.check:
        parser.error("--pdf and --check cannot be used together")
    if args.small_font_size is not None and args.font_size is None:
        parser.error("--small-font-size needs --font-size")
    if args.font_size is not None and args.width is None:
        parser.error("--font-size needs --width")
    if args.margin is not None and args.font_size is None:
        parser.error("--margin needs --font-size")
    if args.font_size is not None and args.font_scale != 1.0:
        parser.error("--font-scale cannot be used with --font-size")

    load_all()
    figures = registry()
    if args.only:
        unknown = sorted(set(args.only) - set(figures))
        if unknown:
            parser.error(f"unknown figure ids: {', '.join(unknown)}")
        figures = {k: v for k, v in figures.items() if k in args.only}

    if args.pdf:
        return _write_pdfs(figures, args)

    expected: set[Path] = set()
    stale: list[str] = []
    SVG_DIR.mkdir(exist_ok=True)
    for fig_id, func in sorted(figures.items()):
        for theme in THEMES:
            path = svg_path(fig_id, theme)
            expected.add(path)
            data = render(func, theme)
            if args.check:
                if not path.exists() or path.read_bytes() != data:
                    stale.append(path.name)
                continue
            path.write_bytes(data)
            if args.png:
                _write_png(func, theme, args.png / f"{path.stem}.png")
        print(f"{fig_id}")

    if not args.only:
        extra = sorted(
            p.name for p in SVG_DIR.glob("*.svg") if p not in expected
        )
        if extra:
            stale.extend(f"{name} (no figure makes it)" for name in extra)

    if stale:
        print("\nThese SVGs do not match `python -m docs.figures`:")
        for name in stale:
            print(f"  {name}")
        print("Run `python -m docs.figures` and commit the result.")
        return 1
    return 0


def _write_pdfs(figures: dict, args: argparse.Namespace) -> int:
    from matplotlib import font_manager

    for path in args.font_file:
        font_manager.fontManager.addfont(str(path))
    options = PrintOptions(
        font=args.font,
        mono=args.mono_font,
        width=args.width,
        font_scale=args.font_scale,
        accent=args.accent,
        font_size=args.font_size,
        small_font_size=args.small_font_size,
        margin=args.margin,
    )
    layouts = print_registry()
    args.pdf.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for fig_id, func in sorted(figures.items()):
        try:
            data, smallest, problems = render_pdf(
                func, options, layouts.get(fig_id)
            )
        except NoPrintLayout:
            print(f"{fig_id:32s} skipped: no print layout")
            failed.append(fig_id)
            continue
        (args.pdf / f"{fig_id}.pdf").write_bytes(data)
        print(f"{fig_id:32s} smallest text {smallest:.1f} pt")
        for problem in problems:
            print(f"    {problem}")
        if problems:
            failed.append(fig_id)
    if failed:
        print(f"\nNot written or not clean: {', '.join(failed)}")
        return 1
    return 0


def _color(value: str) -> str:
    """Return ``value`` as a hex color; accept hex digits without ``#``."""
    from matplotlib.colors import is_color_like, to_hex

    if not value.startswith("#") and len(value) == 6:
        value = f"#{value}"
    if not is_color_like(value):
        raise argparse.ArgumentTypeError(f"not a color: {value!r}")
    return to_hex(value)


def _write_png(func, theme, path: Path) -> None:
    import matplotlib.pyplot as plt

    from .style import BASE_RC

    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**BASE_RC, **theme.rc()}):
        fig = func(theme)
        bg = "#ffffff" if theme.name == "light" else "#1e2129"
        fig.savefig(path, format="png", dpi=110, facecolor=bg)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
