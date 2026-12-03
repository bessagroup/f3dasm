"""Figures of the f3dasm documentation site.

Run ``python -m docs.figures`` from the repository root to write every figure
as a light and a dark SVG to ``docs/figures/svg/``. The rules for adding a
figure are in ``docs/agents/figures.md``.
"""

import importlib

# One module per documentation page. A module registers its figures with
# ``style.figure`` when it is imported.
PAGE_MODULES: tuple[str, ...] = (
    "index",
    "concepts",
    "defaults",
    "quickstart",
    "domain_creation",
    "experimentdata",
    "optimization",
    "pipeline",
    "builtinfunction",
    "implement_optuna",
    "implement_scipy",
    "usehydra",
    "blocks",
    "carstoppingdistance",
    "cluster",
    "gridsampler",
)


def load_all() -> None:
    """Import every page module, so that all figures are registered."""
    for name in PAGE_MODULES:
        importlib.import_module(f"{__name__}.{name}")
