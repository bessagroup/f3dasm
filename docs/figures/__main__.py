"""Write every documentation figure as a light and a dark SVG.

Usage, from the repository root::

    python -m docs.figures                # write all SVGs
    python -m docs.figures --check        # fail if a committed SVG is stale
    python -m docs.figures --only block   # write only the given figure ids
    python -m docs.figures --png DIR      # also write PNG previews to DIR
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import load_all
from .style import SVG_DIR, THEMES, registry, render, svg_path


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
    args = parser.parse_args(argv)

    load_all()
    figures = registry()
    if args.only:
        unknown = sorted(set(args.only) - set(figures))
        if unknown:
            parser.error(f"unknown figure ids: {', '.join(unknown)}")
        figures = {k: v for k, v in figures.items() if k in args.only}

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
