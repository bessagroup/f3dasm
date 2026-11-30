"""SLURM executor — submits pipeline steps as SLURM jobs."""

#                                                                       Modules
# =============================================================================

from __future__ import annotations

# Standard
import hashlib
import json
import logging
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Third-party
import cloudpickle

# Local
from ..loop import Loop
from ..pipeline import Pipeline, Step
from ..resources import SlurmCluster, SlurmResources
from .base import Executor

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================
#
# =============================================================================


logger = logging.getLogger("f3dasm")

# Default resources for the orchestrator job (lightweight — it
# runs ``sbatch`` calls and one short ``count_open`` invocation
# per parallel step).
_DEFAULT_ORCH_RESOURCES = SlurmResources(
    time="00:10:00", mem="1G", cpus_per_task=1, nodes=1
)

# Public ``python -m`` module invoked by the orchestrator to
# count open experiments at submission time.
_COUNT_OPEN_MODULE = "f3dasm.pipeline.count_open"


@dataclass
class SlurmExecutor(Executor):
    """Execute a pipeline by submitting SLURM jobs.

    A single self-resubmitting **orchestrator** script manages the
    entire pipeline. It uses a ``STEP_COUNT`` (which pipeline
    element to handle) and a ``LOOP_COUNT`` (current loop
    iteration) to progress through the pipeline one step or loop
    iteration at a time.

    Parallel steps are submitted with their array size resolved at
    submission time from the number of open experiments in the
    step's ExperimentData on disk. This means the user does not
    need to declare ``array_jobs`` upfront — the orchestrator
    invokes :mod:`f3dasm.pipeline.count_open` to compute the array
    width just before each ``sbatch``. When the open-job count
    exceeds ``max_array_size * max_jobs_per_task``, the step is
    submitted as multiple sequential waves of array jobs, so the
    step's declared resources always cover at most
    ``max_jobs_per_task`` experiments per array task.

    At submission time the submitter's ``sys.path`` is stored as
    ``.sys_path.json`` alongside ``.pipeline.pkl``. When a SLURM
    job unpickles the pipeline, these paths are restored so that
    imports from local scripts resolve correctly. This requires
    compute nodes to share a filesystem with the submission host.

    SLURM mode assumes a POSIX system (Linux). The compute nodes
    and submission host running ``sbatch`` must be POSIX; all
    generated scripts use POSIX-style (forward-slash) paths.
    ``generate_scripts`` may be invoked from any platform for
    previewing, but ``run`` requires ``sbatch`` on ``PATH`` and
    therefore a POSIX submission host.

    Parameters
    ----------
    cluster : SlurmCluster
        Cluster-specific configuration.
    """

    cluster: SlurmCluster

    def run(
        self,
        pipeline: Pipeline,
        project_job: str | None = None,
        rootdir: Path | None = None,
    ) -> str:
        """Submit the pipeline to SLURM.

        Generates bash scripts for every pipeline element, renders
        a single orchestrator script, and submits it via
        ``sbatch``. The orchestrator handles all step submissions
        and dependency chaining.

        The current ``sys.path`` is normalized (resolved to
        absolute paths, empty strings expanded to ``cwd``) and
        stored as ``.sys_path.json`` in the job directory. SLURM
        jobs restore these paths before deserializing the pipeline
        so that imports from local scripts work on compute nodes.

        Parameters
        ----------
        pipeline : Pipeline
            The pipeline to execute.
        project_job : str, optional
            Job identifier used as the run folder
            (``rootdir / project_job``). If ``None``, a
            timestamp-based ID is generated.
        rootdir : Path, optional
            Root directory under which the job folder is created.
            Defaults to the current working directory.

        Returns
        -------
        str
            The project job ID.
        """
        rootdir = rootdir if rootdir is not None else Path.cwd()
        resolved_job: str = project_job or str(int(time.time()))

        # job_dir holds all pipeline artifacts (.pipeline.pkl,
        # slurm_scripts/, logs/). ExperimentData for each step
        # lives in job_dir / step.project_dir.
        job_dir: Path = rootdir / resolved_job
        job_dir.mkdir(parents=True, exist_ok=True)

        pipeline_path: Path = job_dir / ".pipeline.pkl"
        with open(pipeline_path, "wb") as f:
            cloudpickle.dump(pipeline, f)
        logger.info(f"Pipeline serialized to {pipeline_path}")

        # Store the submitter's sys.path so that SLURM jobs can
        # resolve imports from local scripts (e.g. from my_script
        # import func). Paths are normalized to absolute to avoid
        # ambiguity when the job runs in a different cwd.
        resolved_paths: list[str] = []
        for p in sys.path:
            canonical = (
                str(Path(p).resolve()) if p else str(Path.cwd().resolve())
            )
            if canonical not in resolved_paths:
                resolved_paths.append(canonical)

        sys_path_path: Path = job_dir / ".sys_path.json"
        with open(sys_path_path, "w") as f:
            json.dump(resolved_paths, f)
        logger.info(f"sys.path serialized to {sys_path_path}")

        # Create the log and script directories.
        log_dir: Path = job_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        script_dir: Path = job_dir / "slurm_scripts"
        script_dir.mkdir(parents=True, exist_ok=True)

        # --- Generate step scripts for all pipeline elements ---
        script_paths: dict[str, str] = {}
        for i, element in enumerate(pipeline.steps):
            if isinstance(element, Step):
                label = element.name
                script = render_sbatch_script(
                    step=element,
                    cluster=self.cluster,
                    pipeline_name=pipeline.name,
                    label=label,
                    job_dir=job_dir,
                    iteration=0,
                )
                path = script_dir / f"{label}.sh"
                path.write_text(script)
                script_paths[label] = path.as_posix()

            elif isinstance(element, Loop):
                for step in element.steps:
                    label = f"loop{i}_{step.name}"
                    script = render_sbatch_script(
                        step=step,
                        cluster=self.cluster,
                        pipeline_name=pipeline.name,
                        label=label,
                        job_dir=job_dir,
                        iteration="$F3DASM_ITERATION",
                    )
                    path = script_dir / f"{label}.sh"
                    path.write_text(script)
                    script_paths[label] = path.as_posix()

        # --- Generate and write the orchestrator ---
        orch_res = pipeline.orchestrator_resources or _DEFAULT_ORCH_RESOURCES
        orch_script = render_orchestrator_script(
            pipeline=pipeline,
            cluster=self.cluster,
            orchestrator_resources=orch_res,
            script_paths=script_paths,
            log_dir_path=log_dir.as_posix(),
            job_dir=job_dir,
        )
        orch_path = script_dir / "orchestrator.sh"
        orch_path.write_text(orch_script)

        # --- Submit the orchestrator ---
        cmd: list[str] = ["sbatch", str(orch_path), "0", "0", "0"]
        logger.info(f"Submitting orchestrator: {' '.join(cmd)}")
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=True
        )
        job_id = result.stdout.strip().split()[-1]
        logger.info(f"  -> SLURM orchestrator job {job_id}")

        return resolved_job

    def generate_scripts(
        self,
        pipeline: Pipeline,
        project_job: str = "PLACEHOLDER",
        rootdir: Path | None = None,
    ) -> dict[str, str]:
        """Generate SLURM scripts without submitting.

        Returns all step scripts and the orchestrator script. For
        loop body steps, ``$F3DASM_ITERATION`` is used as the
        iteration placeholder.

        Parameters
        ----------
        pipeline : Pipeline
            The pipeline to generate scripts for.
        project_job : str
            Placeholder project job ID.
        rootdir : Path, optional
            Root directory under which the job folder is created.
            Defaults to the current working directory.

        Returns
        -------
        dict[str, str]
            Mapping of label to rendered script content.
        """
        rootdir = rootdir if rootdir is not None else Path.cwd()
        job_dir: Path = rootdir / project_job
        log_dir_path: str = (job_dir / "logs").as_posix()

        scripts: dict[str, str] = {}
        # Placeholder paths for the orchestrator (since scripts
        # are not written to disk in generate_scripts)
        placeholder_paths: dict[str, str] = {}

        for i, element in enumerate(pipeline.steps):
            if isinstance(element, Step):
                label = element.name
                scripts[label] = render_sbatch_script(
                    step=element,
                    cluster=self.cluster,
                    pipeline_name=pipeline.name,
                    label=label,
                    job_dir=job_dir,
                    iteration=0,
                )
                placeholder_paths[label] = f"SCRIPT_DIR/{label}.sh"

            elif isinstance(element, Loop):
                for step in element.steps:
                    label = f"loop{i}_{step.name}"
                    scripts[label] = render_sbatch_script(
                        step=step,
                        cluster=self.cluster,
                        pipeline_name=pipeline.name,
                        label=label,
                        job_dir=job_dir,
                        iteration="$F3DASM_ITERATION",
                    )
                    placeholder_paths[label] = f"SCRIPT_DIR/{label}.sh"

        orch_res = pipeline.orchestrator_resources or _DEFAULT_ORCH_RESOURCES
        scripts["orchestrator"] = render_orchestrator_script(
            pipeline=pipeline,
            cluster=self.cluster,
            orchestrator_resources=orch_res,
            script_paths=placeholder_paths,
            log_dir_path=log_dir_path,
            job_dir=job_dir,
        )

        return scripts


#                                                              Script rendering
# =============================================================================


def _mem_to_mb(mem: str) -> int:
    """Parse a SLURM memory string (e.g. ``"8G"``, ``"3968M"``) to MB.

    A bare number is interpreted as MB (SLURM's default unit).
    Recognises ``K``/``M``/``G``/``T`` suffixes as binary multiples
    (matching SLURM), and rounds the result up to the next whole MB.

    Parameters
    ----------
    mem : str
        A SLURM memory specification.

    Returns
    -------
    int
        The memory in whole MB.
    """
    s = mem.strip().upper()
    mult = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
    if s and s[-1] in mult:
        value = float(s[:-1]) * mult[s[-1]]
    else:
        value = float(s)
    return math.ceil(value)


def _render_resource_directives(
    res: SlurmResources, cluster: SlurmCluster
) -> list[str]:
    """Render the resource ``#SBATCH`` directives common to both renderers.

    Emits ``--time``, the memory directive, ``--ntasks``,
    ``--cpus-per-task`` and (conditionally) ``--nodes`` -- the block
    shared verbatim by :func:`render_sbatch_script` and
    :func:`render_orchestrator_script`, kept in one place so the two
    headers cannot drift.

    The memory directive is ``--mem-per-cpu`` when a per-CPU value
    applies and the per-node ``--mem`` otherwise; SLURM treats the two
    as mutually exclusive, so exactly one is emitted. A per-CPU value
    applies when either:

    - the resource sets ``res.mem_per_cpu`` explicitly (rendered
      verbatim, always winning -- the caller owns the value and the
      matching ``cpus_per_task``); or
    - ``cluster.mem_per_cpu`` is set to the cluster's per-CPU memory
      cap, for sites whose ``job_submit`` filter rejects ``--mem``
      (e.g. DelftBlue). In this case the per-CPU value is *derived*
      from the resource's declared per-node ``mem``: the value is
      ``ceil(mem / cpus_per_task)``, and ``cpus_per_task`` is bumped
      up to ``ceil(mem / cap)`` whenever the node's core:memory ratio
      cannot supply the declared memory on the requested cores (the
      only way to buy more memory on such a cluster is more cores).
      ``cpus_per_task`` is only ever increased, never reduced.

    ``--ntasks`` is always emitted (sites with a ``job_submit`` filter
    that mandates a task count reject jobs without it; it is harmless
    elsewhere). ``--nodes`` is omitted when a per-CPU value applies
    *and* ``nodes`` is at its default of ``1`` -- per-task allocation
    makes it redundant and it silences the benign "``--nodes`` without
    ``--exclusive``" warning; an explicit ``nodes > 1`` is always
    emitted.

    Parameters
    ----------
    res : SlurmResources
        The resources describing this job.
    cluster : SlurmCluster
        Cluster configuration; its ``mem_per_cpu`` cap decides whether
        (and how) the per-node ``mem`` is rendered as ``--mem-per-cpu``.

    Returns
    -------
    list[str]
        The rendered ``#SBATCH`` directive lines, in header order.
    """
    directives = [f"#SBATCH --time={res.time}"]
    cpus = res.cpus_per_task
    per_cpu_mode = True
    if res.mem_per_cpu is not None:
        # The caller took explicit control of per-CPU memory (and
        # sized cpus_per_task to match); render it verbatim.
        directives.append(f"#SBATCH --mem-per-cpu={res.mem_per_cpu}")
    elif cluster.mem_per_cpu is not None:
        # The cluster mandates per-CPU accounting with a hard per-CPU
        # cap. Derive the directive from the declared per-node `mem`,
        # bumping cpus_per_task when the cap cannot supply it on the
        # requested cores.
        cap_mb = _mem_to_mb(cluster.mem_per_cpu)
        mem_mb = _mem_to_mb(res.mem)
        cpus = max(res.cpus_per_task, math.ceil(mem_mb / cap_mb))
        per_cpu_mb = math.ceil(mem_mb / cpus)
        directives.append(f"#SBATCH --mem-per-cpu={per_cpu_mb}M")
    else:
        directives.append(f"#SBATCH --mem={res.mem}")
        per_cpu_mode = False
    directives.append(f"#SBATCH --ntasks={res.ntasks}")
    directives.append(f"#SBATCH --cpus-per-task={cpus}")
    if not (per_cpu_mode and res.nodes == 1):
        directives.append(f"#SBATCH --nodes={res.nodes}")
    return directives


def render_sbatch_script(
    step: Step,
    cluster: SlurmCluster,
    pipeline_name: str,
    label: str,
    job_dir: Path,
    iteration: int | str,
) -> str:
    """Render a complete sbatch script for a single step.

    This is a pure function: it takes all the information it
    needs as arguments and returns the script as a string.
    The generated script invokes ``f3dasm.pipeline.run_step`` as
    its payload.

    For parallel steps the ``#SBATCH --array=`` directive is
    intentionally omitted from the script; the orchestrator
    supplies ``--array=`` on the ``sbatch`` command line based on
    the count of open experiments on disk at submission time.
    Wave-submitted steps (bounded ``max_jobs_per_task``) also pass
    ``--wave=${F3DASM_WAVE:-0}`` to the payload; the orchestrator
    exports ``F3DASM_WAVE`` before each wave's ``sbatch``. Refill
    steps (``submission="refill"``) pass ``--offset=${F3DASM_OFFSET}``
    instead; the orchestrator exports ``F3DASM_OFFSET`` before each
    top-up ``sbatch``.

    All paths embedded in the rendered script use POSIX-style
    (forward-slash) form; the script is meant to run on a POSIX
    SLURM cluster regardless of the platform that generated it.

    Parameters
    ----------
    step : Step
        The pipeline step to render.
    cluster : SlurmCluster
        Cluster configuration (partition, account, etc.).
    pipeline_name : str
        Name of the pipeline (used in job names).
    label : str
        Unique label for this submission (used in filenames).
    job_dir : Path
        Absolute path to the job directory (``rootdir/project_job``).
        Pipeline artifacts and per-step ExperimentData live here.
    iteration : int | str
        Current loop iteration index. Can be a shell variable
        reference (e.g. ``"$F3DASM_ITERATION"``) for scripts
        used inside an orchestrator loop.

    Returns
    -------
    str
        The rendered sbatch script content.
    """
    res: SlurmResources = step.resources

    # --- SBATCH header ---
    lines: list[str] = [
        "#!/bin/bash",
        f"#SBATCH --job-name={label}_{pipeline_name}",
        *_render_resource_directives(res, cluster),
        f"#SBATCH --partition={cluster.partition}",
        f"#SBATCH --account={cluster.account}",
    ]

    # --- Log output paths ---
    # Use POSIX-style paths since this script runs on a SLURM
    # (Linux) compute node regardless of where it was generated.
    log_path: str = (job_dir / "logs" / label).as_posix()
    if step.parallel:
        lines.append(f"#SBATCH --output={log_path}_%A_%a.out")
    else:
        lines.append(f"#SBATCH --output={log_path}_%j.out")

    # --- Extra user-specified sbatch directives ---
    for key, val in res.extra_sbatch.items():
        lines.append(f"#SBATCH --{key}={val}")

    lines.append("")

    # --- Cluster-specific environment setup ---
    # (module loads, library path fixes, etc.)
    for cmd in cluster.env_setup:
        lines.append(cmd)
    if cluster.env_setup:
        lines.append("")

    # --- Environment variables ---
    for key, val in cluster.env_vars.items():
        lines.append(f'export {key}="{val}"')

    # Pin thread counts to SLURM allocation
    lines.append("export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK")
    lines.append("export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK")
    lines.append("")

    # --- Python command ---
    # Invoke the run_step CLI entry point with all necessary
    # context for this step
    run_step_module: str = "f3dasm.pipeline.run_step"
    cmd_parts: list[str] = [
        f"{cluster.runner} -m {run_step_module}",
        f"  --step={step.name}",
        f"  --job-dir={job_dir.as_posix()}",
        f"  --project-dir={step.project_dir}",
        f"  --iteration={iteration}",
    ]

    if step.parallel:
        cmd_parts.append("  --job-number=$SLURM_ARRAY_TASK_ID")
    if _step_uses_waves(step):
        cmd_parts.append("  --wave=${F3DASM_WAVE:-0}")
    if _step_uses_refill(step):
        cmd_parts.append("  --offset=${F3DASM_OFFSET}")

    lines.append(" \\\n".join(cmd_parts))
    lines.append("")

    return "\n".join(lines)


def render_orchestrator_script(
    pipeline: Pipeline,
    cluster: SlurmCluster,
    orchestrator_resources: SlurmResources,
    script_paths: dict[str, str],
    log_dir_path: str,
    job_dir: Path,
) -> str:
    """Render a self-resubmitting orchestrator for the pipeline.

    The orchestrator manages the entire pipeline using three
    counters passed as positional arguments, plus an optional
    fourth when any step is submitted in waves:

    - ``STEP_COUNT``: index into the pipeline's top-level
      elements (Steps and Loops).
    - ``LOOP_COUNT``: current iteration within a Loop (0 when
      not inside a loop).
    - ``INNER_COUNT``: index of the inner step within the
      current Loop iteration (0 when not inside a loop).
    - ``WAVE_COUNT`` (fourth positional argument; only rendered
      when some step is submitted in waves): index of the current
      wave within a parallel step. Reset to 0 whenever any other
      counter advances.

    Each execution handles exactly one action (one Step
    submission, or one inner step of one Loop iteration), then
    resubmits itself with ``--dependency`` on the last submitted
    job. Submitting each inner Loop step in its own wake (rather
    than all of an iteration's steps at once) ensures a parallel
    inner step sizes its ``--array=`` via
    :mod:`f3dasm.pipeline.count_open` only *after* its upstream
    inner step has finished writing its ExperimentData to disk --
    the same guarantee top-level step transitions already
    provide. The dependency type is determined by the *next*
    step's ``Step.dependency`` field; after the last element the
    orchestrator resubmits itself once more with ``afterok``, so
    a final run starts past ``TOTAL_STEPS`` and prints
    ``"Pipeline complete."`` to its log if (and only if) the
    last step succeeded. External tooling may poll the
    orchestrator logs for that marker as the pipeline's success
    signal.

    For parallel steps, the orchestrator invokes
    :mod:`f3dasm.pipeline.count_open` to size the ``--array=``
    flag based on the number of open experiments on disk. If
    there are none, the step is skipped and the next element is
    resubmitted without a SLURM dependency.

    A parallel step with a bounded ``max_jobs_per_task`` whose
    open-job count exceeds ``max_array_size * max_jobs_per_task``
    is submitted as multiple sequential *waves*: after each wave
    the orchestrator resubmits itself for the next one, gated
    ``afterany`` on the wave's array job (see
    :func:`_render_parallel_submit`). The open-job count is read
    from the central store, which array tasks do not modify, so
    every wave sizes and offsets against the same frozen snapshot.
    The next pipeline element's dependency attaches to the final
    wave only.

    All paths embedded in the rendered orchestrator script use
    POSIX-style (forward-slash) form; the orchestrator is meant
    to run on a POSIX SLURM cluster regardless of the platform
    that generated it.

    Parameters
    ----------
    pipeline : Pipeline
        The full pipeline definition.
    cluster : SlurmCluster
        Cluster configuration.
    orchestrator_resources : SlurmResources
        SLURM resources for the orchestrator job.
    script_paths : dict[str, str]
        Mapping of label to absolute script path on disk.
    log_dir_path : str
        Directory for orchestrator log files.
    job_dir : Path
        Absolute path to the job directory; embedded as the
        ``JOB_DIR`` bash variable so ``count_open`` can locate
        each step's ExperimentData.

    Returns
    -------
    str
        The rendered orchestrator bash script.
    """
    res = orchestrator_resources
    total_steps = len(pipeline.steps)

    # --- SBATCH header ---
    lines: list[str] = [
        "#!/bin/bash",
        f"#SBATCH --job-name=orchestrator_{pipeline.name}",
        *_render_resource_directives(res, cluster),
        f"#SBATCH --partition={cluster.partition}",
        f"#SBATCH --account={cluster.account}",
        f"#SBATCH --output={log_dir_path}/orchestrator_%j.out",
    ]

    for key, val in res.extra_sbatch.items():
        lines.append(f"#SBATCH --{key}={val}")

    lines.append("")

    # The orchestrator runs a short Python invocation
    # (``count_open``) before each parallel sbatch, so it needs
    # the same env setup as the worker scripts.
    for cmd in cluster.env_setup:
        lines.append(cmd)
    if cluster.env_setup:
        lines.append("")

    for key, val in cluster.env_vars.items():
        lines.append(f'export {key}="{val}"')
    if cluster.env_vars:
        lines.append("")

    counter_lines = [
        "STEP_COUNT=$1",
        "LOOP_COUNT=$2",
        "INNER_COUNT=${3:-0}",
    ]
    # The wave counter is only threaded through when some step is
    # actually submitted in waves, so pipelines that opt out
    # (max_jobs_per_task=None everywhere) render byte-identical
    # scripts to the pre-wave orchestrator.
    uses_refill = _pipeline_uses_refill(pipeline)
    if _pipeline_uses_waves(pipeline) or uses_refill:
        counter_lines.append("WAVE_COUNT=${4:-0}")
    # Refill poll state, only rendered when some step uses refill
    # (see _render_refill_submit). Every resubmission that leaves a
    # refill step passes at most four arguments, so these reset.
    if uses_refill:
        counter_lines.extend(
            [
                "REFILL_OFFSET=${5:-0}",
                "REFILL_N=${6:-}",
                "REFILL_DELAY=${7:-0}",
                "REFILL_T0=${8:-}",
            ]
        )

    lines.extend(
        [
            *counter_lines,
            'SELF=$(realpath "$0")',
            f"TOTAL_STEPS={total_steps}",
            f'JOB_DIR="{job_dir.as_posix()}"',
            "",
            'while [ "$STEP_COUNT" -lt "$TOTAL_STEPS" ]; do',
            "",
        ]
    )

    # --- Generate if/elif blocks for each pipeline element ---
    for i, element in enumerate(pipeline.steps):
        # Determine the condition keyword
        cond = "if" if i == 0 else "elif"
        lines.append(f'  {cond} [ "$STEP_COUNT" -eq {i} ]; then')

        if isinstance(element, Step):
            _render_step_block(
                lines=lines,
                step=element,
                step_index=i,
                pipeline=pipeline,
                cluster=cluster,
                script_paths=script_paths,
                total_steps=total_steps,
                refill_tag=_refill_tag(job_dir),
            )

        elif isinstance(element, Loop):
            _render_loop_block(
                lines=lines,
                loop=element,
                step_index=i,
                pipeline=pipeline,
                cluster=cluster,
                script_paths=script_paths,
                total_steps=total_steps,
                refill_tag=_refill_tag(job_dir),
            )

        lines.append("")

    lines.extend(
        [
            "  fi",
            "done",
            "",
            'echo "Pipeline complete."',
            "",
        ]
    )

    return "\n".join(lines)


def _get_next_dependency(
    pipeline: Pipeline,
    current_index: int,
    total_steps: int,
) -> str | None:
    """Get the dependency type for the next element after current_index.

    Returns the ``Step.dependency`` of the next element (or the
    first inner step of a Loop). Returns ``None`` if there is no
    next element.
    """
    next_idx = current_index + 1
    if next_idx >= total_steps:
        return None

    next_element = pipeline.steps[next_idx]
    if isinstance(next_element, Step):
        return next_element.dependency
    elif isinstance(next_element, Loop):
        if next_element.steps:
            return next_element.steps[0].dependency
    return "afterok"


def _step_uses_waves(step: Step) -> bool:
    """Whether a step is submitted in waves (see ``CONTEXT.md``).

    A parallel step with a bounded ``max_jobs_per_task`` executes as
    one or more waves; ``max_jobs_per_task=None`` opts out and keeps
    the single strided array submission.
    """
    return (
        step.parallel
        and step.resources.max_jobs_per_task is not None
        and step.resources.submission == "waves"
    )


def _step_uses_refill(step: Step) -> bool:
    """Whether a step is submitted by refill polls (see ``CONTEXT.md``)."""
    return step.parallel and step.resources.submission == "refill"


def _pipeline_uses_refill(pipeline: Pipeline) -> bool:
    """Whether any step of the pipeline is submitted by refill polls."""
    for element in pipeline.steps:
        if isinstance(element, Step) and _step_uses_refill(element):
            return True
        if isinstance(element, Loop):
            if any(_step_uses_refill(s) for s in element.steps):
                return True
    return False


def _refill_tag(job_dir: Path) -> str:
    """Short run-unique tag for refill job names.

    ``squeue --name`` counts every live task carrying the job name,
    so the name must differ between two runs of the same pipeline.
    The job directory is unique per run and stable across polls.
    """
    return hashlib.sha1(job_dir.as_posix().encode()).hexdigest()[:8]


def _pipeline_uses_waves(pipeline: Pipeline) -> bool:
    """Whether any step of the pipeline is submitted in waves."""
    for element in pipeline.steps:
        if isinstance(element, Step):
            if _step_uses_waves(element):
                return True
        elif isinstance(element, Loop):
            if any(_step_uses_waves(s) for s in element.steps):
                return True
    return False


def _render_parallel_submit(
    lines: list[str],
    *,
    step: Step,
    cluster: SlurmCluster,
    script_path: str,
    label_for_log: str,
    job_id_var: str,
    indent: str,
    extra_sbatch_flags: str = "",
    wave_self_args: str = "",
    next_dependency: str = "afterok",
    refill_name: str = "",
) -> None:
    """Append bash that counts open experiments and sbatches a parallel step.

    On entry: nothing required. On exit: the bash variable named
    by ``job_id_var`` is either the submitted SLURM job id, or the
    empty string if there were no open experiments.

    For a wave-submitted step (bounded ``max_jobs_per_task``, see
    :func:`_step_uses_waves`) the appended bash sizes the array for
    the current ``WAVE_COUNT``'s window of open jobs and — when more
    windows remain — resubmits the orchestrator for the next wave
    (gated ``afterany`` on this one, so an infra-killed task cannot
    orphan the remaining waves) and exits. Control only reaches the
    lines appended *after* this block on the final wave; the next
    step's dependency therefore attaches to the final wave's job id.
    ``wave_self_args`` holds the orchestrator counter arguments that
    re-enter this same step (``WAVE_COUNT + 1`` is appended to them).

    For a refill step (``submission="refill"``) the work is delegated
    to :func:`_render_refill_submit`, which uses ``wave_self_args``,
    ``next_dependency`` and ``refill_name``. Control only reaches the
    lines after the block once the step is done, with
    ``job_id_var`` empty.
    """
    if _step_uses_refill(step):
        _render_refill_submit(
            lines,
            step=step,
            cluster=cluster,
            script_path=script_path,
            label_for_log=label_for_log,
            job_id_var=job_id_var,
            indent=indent,
            extra_sbatch_flags=extra_sbatch_flags,
            self_args=wave_self_args,
            next_dependency=next_dependency,
            refill_name=refill_name,
        )
        return

    res = step.resources
    project_dir = step.project_dir
    runner = cluster.runner
    count_cmd = (
        f"{runner} -m {_COUNT_OPEN_MODULE} "
        f'--job-dir="$JOB_DIR" --project-dir="{project_dir}"'
    )

    if not _step_uses_waves(step):
        sbatch_flags = (
            f"--array=0-${{ARRAY_MAX}}%{res.max_concurrent}"
            f" {extra_sbatch_flags}".rstrip()
        )
        lines.extend(
            [
                f"{indent}N_OPEN=$({count_cmd})",
                f'{indent}if [ "$N_OPEN" -gt 0 ]; then',
                f"{indent}  ARRAY_MAX=$(("
                f" (N_OPEN < {res.max_array_size} ? N_OPEN :"
                f" {res.max_array_size}) - 1 ))",
                f'{indent}  RESULT=$(sbatch {sbatch_flags} "{script_path}")',
                f"{indent}  {job_id_var}="
                f"$(echo $RESULT | awk '{{print $NF}}')",
                f'{indent}  echo "Submitted {label_for_log}:'
                f' job ${job_id_var} (array 0-$ARRAY_MAX)"',
                f"{indent}else",
                f'{indent}  echo "Skipping {label_for_log}:'
                f' no open experiments"',
                f'{indent}  {job_id_var}=""',
                f"{indent}fi",
            ]
        )
        return

    # Wave submission: the wave index reaches the worker via the
    # exported F3DASM_WAVE (--export=ALL), mirroring F3DASM_ITERATION.
    j = res.max_jobs_per_task
    window = res.max_array_size * j
    flags = extra_sbatch_flags
    if "--export=ALL" not in flags:
        flags = f"--export=ALL {flags}".rstrip()
    sbatch_flags = f"--array=0-${{ARRAY_MAX}}%{res.max_concurrent} {flags}"

    lines.extend(
        [
            f"{indent}N_OPEN=$({count_cmd})",
            f'{indent}if [ "$N_OPEN" -gt 0 ]; then',
            f"{indent}  REM=$(( N_OPEN - WAVE_COUNT * {window} ))",
            f"{indent}  N_TASKS=$(( (REM + {j} - 1) / {j} ))",
            f"{indent}  ARRAY_MAX=$(("
            f" (N_TASKS < {res.max_array_size} ? N_TASKS :"
            f" {res.max_array_size}) - 1 ))",
            f"{indent}  export F3DASM_WAVE=$WAVE_COUNT",
            f'{indent}  RESULT=$(sbatch {sbatch_flags} "{script_path}")',
            f"{indent}  {job_id_var}=$(echo $RESULT | awk '{{print $NF}}')",
            f'{indent}  echo "Submitted {label_for_log}:'
            f' job ${job_id_var} wave $WAVE_COUNT (array 0-$ARRAY_MAX)"',
            f"{indent}  if [ $(( (WAVE_COUNT + 1) * {window} ))"
            f' -lt "$N_OPEN" ]; then',
            f"{indent}    sbatch --dependency=afterany:${job_id_var}"
            f' "$SELF" {wave_self_args} $((WAVE_COUNT + 1))',
            f"{indent}    exit 0",
            f"{indent}  fi",
            f"{indent}else",
            f'{indent}  echo "Skipping {label_for_log}: no open experiments"',
            f'{indent}  {job_id_var}=""',
            f"{indent}fi",
        ]
    )


# Refill tuning constants (ADR 0004). The backoff ceiling bounds the
# number of idle polls while a straggler runs; the minimum top-up keeps
# a step from fragmenting into many tiny arrays.
_REFILL_BACKOFF_FACTOR = 8
_REFILL_MIN_TOPUP_FRACTION = 0.05

# ``sacct`` states that fail an ``afterok`` gate on a refill step.
_REFILL_FAILED_STATES = "FAILED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|CANCELLED"


def _render_refill_submit(
    lines: list[str],
    *,
    step: Step,
    cluster: SlurmCluster,
    script_path: str,
    label_for_log: str,
    job_id_var: str,
    indent: str,
    extra_sbatch_flags: str,
    self_args: str,
    next_dependency: str,
    refill_name: str,
) -> None:
    """Append the bash for one refill poll of a parallel step.

    Each orchestrator wake that reaches a refill step is one *poll*
    (see ``CONTEXT.md`` and ``docs/adr/0004-refill-submission.md``):

    1. On the first poll, freeze the open-job count ``REFILL_N`` with
       ``count_open`` and record the start time ``REFILL_T0``.
    2. Count the step's live tasks with ``squeue -r --name``. A
       failed ``squeue`` call schedules another poll with unchanged
       state; it never counts as zero live tasks.
    3. Top up to ``min(max_array_size - 1, max_concurrent)`` live
       tasks with one array that owns the next contiguous window of
       the frozen snapshot, starting at ``REFILL_OFFSET`` (exported
       as ``F3DASM_OFFSET``). Top-ups smaller than 5% of the target
       wait, unless they cover every remaining task.
    4. While windows remain or tasks are live, resubmit the
       orchestrator with ``--begin=now+REFILL_DELAY`` and exit. The
       delay resets to ``refill_interval`` after a top-up and doubles
       up to ``8 * refill_interval`` while idle.
    5. Otherwise the step is done. If ``next_dependency`` is
       ``"afterok"``, ``sacct`` must list no failed task carrying
       ``refill_name``; a failed task stops the pipeline (exit 1).
       Control then falls through with ``job_id_var`` empty, so the
       next element starts without a SLURM dependency.

    Parameters
    ----------
    lines : list[str]
        The orchestrator lines to append to.
    step : Step
        The refill step.
    cluster : SlurmCluster
        Cluster configuration (supplies the ``count_open`` runner).
    script_path : str
        Path of the step's worker script.
    label_for_log : str
        Label used in the orchestrator log lines.
    job_id_var : str
        Bash variable left empty when the step is done.
    indent : str
        Indentation of the appended lines.
    extra_sbatch_flags : str
        Extra flags for the top-up ``sbatch`` call.
    self_args : str
        Orchestrator counter arguments that re-enter this step.
    next_dependency : str
        ``Step.dependency`` of the element that follows the step.
    refill_name : str
        Run-unique SLURM job name shared by all top-ups of the step.
    """
    res = step.resources
    j = res.max_jobs_per_task
    target = min(res.max_array_size - 1, res.max_concurrent)
    min_topup = max(1, math.ceil(_REFILL_MIN_TOPUP_FRACTION * target))
    interval = res.refill_interval
    delay_cap = _REFILL_BACKOFF_FACTOR * interval
    count_cmd = (
        f"{cluster.runner} -m {_COUNT_OPEN_MODULE} "
        f'--job-dir="$JOB_DIR" --project-dir="{step.project_dir}"'
    )
    flags = extra_sbatch_flags
    if "--export=ALL" not in flags:
        flags = f"--export=ALL {flags}".rstrip()
    i = indent
    repoll = (
        f'sbatch --begin=now+$REFILL_DELAY "$SELF" {self_args} 0'
        " $REFILL_OFFSET $REFILL_N $REFILL_DELAY $REFILL_T0"
    )

    lines.extend(
        [
            f'{i}REFILL_NAME="{refill_name}"',
            f'{i}if [ -z "$REFILL_N" ]; then',
            f"{i}  REFILL_N=$({count_cmd})",
            f"{i}  REFILL_T0=$(date +%Y-%m-%dT%H:%M:%S)",
            f"{i}fi",
            f'{i}[ "$REFILL_DELAY" -gt 0 ] || REFILL_DELAY={interval}',
            f'{i}{job_id_var}=""',
            f'{i}if [ "$REFILL_N" -gt 0 ]; then',
            f'{i}  if ! LIVE_IDS=$(squeue -h -r -u "$USER"'
            ' --name="$REFILL_NAME" -o %i); then',
            f'{i}    echo "Refill {label_for_log}: squeue failed,'
            ' polling again in ${REFILL_DELAY}s"',
            f"{i}    {repoll}",
            f"{i}    exit 0",
            f"{i}  fi",
            f"{i}  LIVE=$(printf '%s\\n' \"$LIVE_IDS\" | grep -c .)",
            f"{i}  REM=$(( (REFILL_N - REFILL_OFFSET + {j} - 1) / {j} ))",
            f"{i}  GAP=$(( {target} - LIVE ))",
            f"{i}  N_TASKS=$(( GAP < REM ? GAP : REM ))",
            f"{i}  MIN_TOPUP=$(( REM < {min_topup} ? REM : {min_topup} ))",
            f"{i}  TOPPED_UP=0",
            f'{i}  if [ "$N_TASKS" -gt 0 ] &&'
            ' [ "$N_TASKS" -ge "$MIN_TOPUP" ]; then',
            f"{i}    export F3DASM_OFFSET=$REFILL_OFFSET",
            f'{i}    if sbatch {flags} --job-name="$REFILL_NAME"'
            f" --array=0-$((N_TASKS - 1))%{res.max_concurrent}"
            f' "{script_path}"; then',
            f'{i}      echo "Refill {label_for_log}: topped up $N_TASKS'
            ' tasks at offset $REFILL_OFFSET (live was $LIVE)"',
            f"{i}      REFILL_OFFSET=$(( REFILL_OFFSET + N_TASKS * {j} ))",
            f"{i}      LIVE=$(( LIVE + N_TASKS ))",
            f"{i}      TOPPED_UP=1",
            f"{i}    else",
            f'{i}      echo "Refill {label_for_log}: top-up sbatch failed"',
            f"{i}    fi",
            f"{i}  fi",
            f'{i}  if [ "$TOPPED_UP" -eq 1 ]; then',
            f"{i}    REFILL_DELAY={interval}",
            f"{i}  else",
            f"{i}    REFILL_DELAY=$(( REFILL_DELAY * 2 > {delay_cap} ?"
            f" {delay_cap} : REFILL_DELAY * 2 ))",
            f"{i}  fi",
            f'{i}  if [ "$REFILL_OFFSET" -lt "$REFILL_N" ] ||'
            ' [ "$LIVE" -gt 0 ]; then',
            f"{i}    {repoll}",
            f"{i}    exit 0",
            f"{i}  fi",
        ]
    )
    if next_dependency == "afterok":
        lines.extend(
            [
                f'{i}  if ! STATES=$(sacct -n -X -P -u "$USER"'
                ' --name="$REFILL_NAME" -S "$REFILL_T0" -o State); then',
                f'{i}    echo "Refill {label_for_log}: sacct failed,'
                ' polling again in ${REFILL_DELAY}s"',
                f"{i}    {repoll}",
                f"{i}    exit 0",
                f"{i}  fi",
                f"{i}  if printf '%s\\n' \"$STATES\" |"
                f" grep -qE '^({_REFILL_FAILED_STATES})'; then",
                f'{i}    echo "Refill {label_for_log}: a task failed and'
                ' the next step depends afterok; stopping the pipeline"',
                f"{i}    exit 1",
                f"{i}  fi",
            ]
        )
    lines.extend(
        [
            f'{i}  echo "Refill {label_for_log}: done"',
            f"{i}else",
            f'{i}  echo "Skipping {label_for_log}: no open experiments"',
            f"{i}fi",
        ]
    )


def _render_step_block(
    lines: list[str],
    step: Step,
    step_index: int,
    pipeline: Pipeline,
    cluster: SlurmCluster,
    script_paths: dict[str, str],
    total_steps: int,
    refill_tag: str = "",
) -> None:
    """Append bash lines for a Step element in the orchestrator."""
    label = step.name
    script_path = script_paths[label]
    next_dep = _get_next_dependency(pipeline, step_index, total_steps)

    lines.append(f"    # Step: {step.name}")

    if step.parallel:
        _render_parallel_submit(
            lines=lines,
            step=step,
            cluster=cluster,
            script_path=script_path,
            label_for_log=step.name,
            job_id_var="JOB_ID",
            indent="    ",
            wave_self_args="$STEP_COUNT $LOOP_COUNT 0",
            next_dependency=next_dep or "afterok",
            refill_name=f"f3r_{refill_tag}_{label}_l$LOOP_COUNT",
        )
    else:
        lines.extend(
            [
                f'    RESULT=$(sbatch "{script_path}")',
                "    JOB_ID=$(echo $RESULT | awk '{print $NF}')",
                f'    echo "Submitted {step.name}: job $JOB_ID"',
            ]
        )

    next_step = step_index + 1

    # After the last element there is no next step, but the
    # orchestrator still resubmits itself once more (afterok):
    # that final run starts with STEP_COUNT == TOTAL_STEPS, skips
    # the while loop, and prints the completion marker — so the
    # marker appears in the orchestrator log only if the last
    # step succeeded.
    dep = next_dep if next_dep is not None else "afterok"

    lines.append(f"    STEP_COUNT={next_step}")
    # If the step was skipped (no open experiments), JOB_ID
    # is empty — resubmit without a SLURM dependency.
    lines.extend(
        [
            '    if [ -n "$JOB_ID" ]; then',
            f"      sbatch --dependency={dep}:$JOB_ID"
            ' "$SELF" $STEP_COUNT $LOOP_COUNT',
            "    else",
            '      sbatch "$SELF" $STEP_COUNT $LOOP_COUNT',
            "    fi",
            "    exit 0",
        ]
    )


def _render_loop_block(
    lines: list[str],
    loop: Loop,
    step_index: int,
    pipeline: Pipeline,
    cluster: SlurmCluster,
    script_paths: dict[str, str],
    total_steps: int,
    refill_tag: str = "",
) -> None:
    """Append bash lines for a Loop element in the orchestrator.

    Each inner step is submitted in its *own* orchestrator wake,
    tracked by ``INNER_COUNT`` and chained by a SLURM dependency on
    the previous inner step. This guarantees a parallel inner step's
    :mod:`f3dasm.pipeline.count_open` runs only after its predecessor
    has finished writing its ExperimentData to disk -- the invariant
    top-level step transitions already rely on. Submitting all of an
    iteration's inner steps in a single wake (the previous behaviour)
    would size a parallel step's ``--array=`` from the *previous*
    iteration's residual job statuses, before the current iteration's
    upstream step had run.
    """
    n_iters = loop.n_iterations
    next_step_index = step_index + 1

    lines.extend(
        [
            f"    # Loop: {n_iters} iterations",
            f'    if [ "$LOOP_COUNT" -lt {n_iters} ]; then',
            "      export F3DASM_ITERATION=$LOOP_COUNT",
        ]
    )

    if not loop.steps:
        # Degenerate loop with no inner steps: advance the iteration
        # counter without submitting anything (a no-op per iteration,
        # preserving the prior behaviour for empty loops).
        lines.extend(
            [
                "      LOOP_COUNT=$((LOOP_COUNT + 1))",
                '      sbatch "$SELF" $STEP_COUNT $LOOP_COUNT 0',
                "      exit 0",
                "    else",
                "      LOOP_COUNT=0",
                "      INNER_COUNT=0",
                f"      STEP_COUNT={next_step_index}",
                "      continue",
                "    fi",
            ]
        )
        return

    n_inner = len(loop.steps)
    for j, inner_step in enumerate(loop.steps):
        inner_label = f"loop{step_index}_{inner_step.name}"
        inner_path = script_paths[inner_label]
        log_label = f"{inner_step.name} (iter $LOOP_COUNT)"
        cond = "if" if j == 0 else "elif"
        if j < n_inner - 1:
            next_dep = loop.steps[j + 1].dependency
            self_args = f"$STEP_COUNT $LOOP_COUNT {j + 1}"
        else:
            next_dep = loop.steps[0].dependency
            self_args = "$STEP_COUNT $((LOOP_COUNT + 1)) 0"

        lines.append(f'      {cond} [ "$INNER_COUNT" -eq {j} ]; then')
        lines.append(f"        # Inner step: {inner_step.name}")

        # --- Submit this inner step -> JOB_ID (empty if skipped). The
        # cross-step ordering is enforced by the dependency on the SELF
        # resubmission that gated *this* wake, so the step itself only
        # needs --export=ALL (no carry-in --dependency flag).
        if inner_step.parallel:
            _render_parallel_submit(
                lines=lines,
                step=inner_step,
                cluster=cluster,
                script_path=inner_path,
                label_for_log=f"  {log_label}",
                job_id_var="JOB_ID",
                indent="        ",
                extra_sbatch_flags="--export=ALL",
                wave_self_args=f"$STEP_COUNT $LOOP_COUNT {j}",
                next_dependency=next_dep,
                refill_name=f"f3r_{refill_tag}_{inner_label}_l$LOOP_COUNT",
            )
        else:
            lines.extend(
                [
                    f'        RESULT=$(sbatch --export=ALL "{inner_path}")',
                    "        JOB_ID=$(echo $RESULT | awk '{print $NF}')",
                    f'        echo "  Submitted {log_label}: job $JOB_ID"',
                ]
            )

        # --- Resubmit SELF for the next inner step, or (after the last
        # inner step) for the next iteration. The target step's
        # ``dependency`` field decides how it depends on this one.
        # A skipped parallel step leaves JOB_ID empty -> resubmit
        # without a SLURM dependency.
        lines.extend(
            [
                '        if [ -n "$JOB_ID" ]; then',
                f"          sbatch --dependency={next_dep}:$JOB_ID"
                f' "$SELF" {self_args}',
                "        else",
                f'          sbatch "$SELF" {self_args}',
                "        fi",
                "        exit 0",
            ]
        )

    lines.extend(
        [
            "      fi",
            "    else",
            "      # Loop done — advance to next element",
            "      LOOP_COUNT=0",
            "      INNER_COUNT=0",
            f"      STEP_COUNT={next_step_index}",
            "      continue",
            "    fi",
        ]
    )
