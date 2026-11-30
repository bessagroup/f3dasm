"""CLI entry point invoked by SLURM jobs to run a single step.

Usage::

    python -m f3dasm._src.pipeline.run_step \\
        --step=run \\
        --job-dir=/scratch/user/1711449600 \\
        --project-dir=. \\
        --iteration=0 \\
        [--job-number=42] \\
        [--wave=0] \\
        [--offset=0]

This module is the *only* Python script that SLURM jobs execute.
The ``SlurmExecutor`` serialises the full :class:`Pipeline` to
``<job_dir>/.pipeline.pkl`` during submission; this entry point
deserialises it, looks up the requested step, and dispatches
execution. ExperimentData for the step lives at
``<job_dir>/<project_dir>``.

Before deserializing, the submitter's ``sys.path`` is restored
from ``<job_dir>/.sys_path.json`` (if present). This allows
``cloudpickle`` to resolve imports from local scripts that were
on the submitter's Python path but are not installed as packages.
"""

#                                                                       Modules
# =============================================================================

from __future__ import annotations

# Standard
import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Third-party
import cloudpickle

# Local
from .executors._runner import ExecutionContext, run_step
from .loop import Loop
from .pipeline import Pipeline, Step

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================
#
# =============================================================================

logger = logging.getLogger("f3dasm")

# Env var carrying the worker log level. SLURM workers run this module
# via ``python -m`` and never pass through ``hydra.main``, so Hydra's
# job logging never initializes here; the level is threaded in from the
# application's config through ``SlurmCluster.env_vars`` (written as an
# ``export`` in the generated sbatch script) and applied to the root
# logger below.
_LOG_LEVEL_ENV = "F3DASM_LOG_LEVEL"

# =============================================================================


def _configure_worker_logging() -> None:
    """Set the worker's root log level from ``F3DASM_LOG_LEVEL``.

    A SLURM worker runs this module via ``python -m`` and never passes
    through ``hydra.main``, so it would otherwise inherit the default
    WARNING root logger with no handlers and drop every INFO line. This
    installs a stderr handler (whose output lands in the worker's SLURM
    ``.out`` file) and sets the root level from ``F3DASM_LOG_LEVEL``
    (e.g. ``INFO``), defaulting to ``WARNING`` when unset or holding an
    unrecognized level name. It configures *a* level on the root logger
    and names no package, so the framework stays self-contained.
    """
    name = os.environ.get(_LOG_LEVEL_ENV, "WARNING").strip().upper()
    level = getattr(logging, name, logging.WARNING)
    if not isinstance(level, int):
        level = logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and execute a single pipeline step.

    Configures worker logging from the ``F3DASM_LOG_LEVEL`` environment
    variable (see :func:`_configure_worker_logging`) before doing any
    work, since this entry point runs outside ``hydra.main`` and would
    otherwise inherit the default WARNING root logger with no handlers.
    """
    _configure_worker_logging()
    parser = argparse.ArgumentParser(description="Run a single pipeline step.")
    parser.add_argument(
        "--step",
        required=True,
        type=str,
        help="Name of the step to run.",
    )
    parser.add_argument(
        "--job-dir",
        required=True,
        type=str,
        help="Absolute path to the job directory (rootdir/project_job).",
    )
    parser.add_argument(
        "--project-dir",
        required=False,
        type=str,
        default=".",
        help="Relative sub-path within job_dir where ExperimentData lives.",
    )
    parser.add_argument(
        "--iteration",
        type=int,
        default=0,
        help="Loop iteration index.",
    )
    parser.add_argument(
        "--job-number",
        type=int,
        default=None,
        help="SLURM array task ID for parallel steps.",
    )
    parser.add_argument(
        "--wave",
        type=int,
        default=0,
        help="Wave index for parallel steps submitted in waves.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=None,
        help="Open-job offset of a refill top-up array.",
    )

    args = parser.parse_args(argv)

    job_dir: Path = Path(args.job_dir)
    run_dir: Path = job_dir / args.project_dir

    # --- Restore the submitter's sys.path for import resolution ---
    # When the pipeline was submitted, sys.path was saved to
    # .sys_path.json. Prepend those paths so that cloudpickle can
    # resolve imports from local scripts (e.g. from my_script
    # import func) during deserialization.
    sys_path_path: Path = job_dir / ".sys_path.json"
    if sys_path_path.exists():
        with open(sys_path_path) as f:
            stored_paths: list[str] = json.load(f)
        for p in reversed(stored_paths):
            if p not in sys.path:
                sys.path.insert(0, p)
        logger.debug("Restored submitter sys.path from %s", sys_path_path)

    # --- Load the serialized pipeline definition ---
    pipeline_path: Path = job_dir / ".pipeline.pkl"
    if not pipeline_path.exists():
        logger.error(f"Pipeline file not found: {pipeline_path}")
        sys.exit(1)

    with open(pipeline_path, "rb") as f:
        pipeline: Pipeline = cloudpickle.load(f)  # noqa: S301

    # --- Find the requested step by name ---
    step: Step | None = _find_step(pipeline, args.step)
    if step is None:
        logger.error(f"Step {args.step!r} not found in pipeline.")
        sys.exit(1)

    # --- Dispatch execution ---
    run_dir.mkdir(parents=True, exist_ok=True)
    _execute_step(
        step=step,
        run_dir=run_dir,
        job_number=args.job_number,
        wave=args.wave,
        offset=args.offset,
    )


def _find_step(pipeline: Pipeline, step_name: str) -> Step | None:
    """Find a step by name in a pipeline.

    Searches both top-level steps and steps inside loops.

    Parameters
    ----------
    pipeline : Pipeline
        The pipeline to search.
    step_name : str
        The name of the step to find.

    Returns
    -------
    Step | None
        The matching step, or ``None`` if not found.
    """
    for element in pipeline.steps:
        if isinstance(element, Step) and element.name == step_name:
            return element
        elif isinstance(element, Loop):
            for s in element.steps:
                if s.name == step_name:
                    return s
    return None


def _execute_step(
    step: Step,
    run_dir: Path,
    job_number: int | None,
    wave: int = 0,
    offset: int | None = None,
) -> None:
    """Execute a single step's block on a cluster node.

    This function is called from within a SLURM job. It builds the cluster
    :class:`ExecutionContext` and delegates to the shared :func:`run_step`
    dispatcher:

    - **Parallel DataGenerator** with a SLURM array task id: runs as a
      ``cluster_array`` task owning the slice
      ``open[wave*W*j:][job_number::W][:j]`` of the open jobs, where
      ``W = max_array_size`` and ``j = max_jobs_per_task`` (``j=None``:
      no wave offset and no cap — the whole strided slice
      ``open[job_number::W]``). For a refill top-up task (``offset``
      set), the slice is the contiguous block
      ``open[offset + job_number*j :][:j]``.
    - **Every other step** (non-parallel DataGenerator, Block, callable):
      runs in ``"cluster"`` mode with file-lock coordination for multi-node
      execution.

    Parameters
    ----------
    step : Step
        The pipeline step to execute.
    run_dir : Path
        Path to the step's ExperimentData directory on disk
        (``job_dir / step.project_dir``).
    job_number : int | None
        SLURM array task ID, or ``None`` for non-array jobs.
    wave : int
        Wave index for parallel steps submitted in waves; ``0``
        otherwise.
    offset : int | None
        Open-job offset for a refill top-up task; ``None`` otherwise.
    """
    if step.parallel and job_number is not None:
        ctx = ExecutionContext(
            mode="cluster_array",
            job_number=job_number,
            max_array_size=step.resources.max_array_size,
            wave=wave,
            max_jobs_per_task=step.resources.max_jobs_per_task,
            offset=offset,
        )
    else:
        ctx = ExecutionContext(mode="cluster")

    run_step(step=step, run_dir=run_dir, ctx=ctx)


if __name__ == "__main__":
    main()
