"""Run the tutorial notebooks and keep their outputs.

The site does not run the notebooks: it shows the outputs that are saved in
them. This command runs every notebook in ``docs/notebooks`` except the ones
in ``SKIP``, and removes the stderr outputs (warnings), because they hold
local paths and are not part of the tutorial.

Usage, from the repository root::

    python -m docs.figures.notebooks                     # all, in place
    python -m docs.figures.notebooks docs/notebooks/quickstart.ipynb
    python -m docs.figures.notebooks --output-dir DIR    # leave the sources
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

NOTEBOOK_DIR = Path(__file__).parent.parent / "notebooks"

# These notebooks cannot run here: cluster.ipynb needs a SLURM array job and
# usehydra.ipynb a hydra config file.
SKIP = ("cluster.ipynb", "usehydra.ipynb")


def run(path: Path, output: Path, timeout: int = 600) -> None:
    """Execute one notebook and write it, without stderr outputs."""
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = nbformat.read(path, as_version=4)
    ExecutePreprocessor(timeout=timeout, kernel_name="python3").preprocess(
        nb, {"metadata": {"path": str(path.parent)}}
    )
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = [
                o
                for o in cell.outputs
                if not (o.output_type == "stream" and o.name == "stderr")
            ]
    output.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs.figures.notebooks")
    parser.add_argument("notebooks", nargs="*", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)

    paths = args.notebooks or sorted(
        p
        for p in NOTEBOOK_DIR.rglob("*.ipynb")
        if p.name not in SKIP and ".ipynb_checkpoints" not in p.parts
    )
    for path in paths:
        output = (
            path if args.output_dir is None else args.output_dir / path.name
        )
        print(f"run {path}", flush=True)
        run(path, output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
