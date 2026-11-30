# Refill submission for parallel steps

## Status

accepted

## Context

Wave mode (ADR 0002) starts wave `b+1` with `afterany` on the whole array of wave `b`. SLURM gives capacity back per array, so one hung or slow task stalls every later wave until its time limit ends. On Brown's Oscar (issue #364), one task of a 1,100-task wave hung at 0 of 2,000 iterations. It held back 2,637 open jobs for one hour while the cluster had free slots. With the 24 h time limit that l2co_experiments uses, the delay can reach one day per wave.

Waves exist because of the per-user submit cap (`MaxSubmitJobsPerUser`). Jobs that wait on a dependency also count toward that cap, so a fix cannot queue all work up front.

## Decision

Add a second, coexisting submission mode per step: `SlurmResources.submission = "refill"`. The default stays `"waves"`, and pipelines that do not use refill render byte-identical scripts.

A refill step runs as a chain of short orchestrator **polls** (see `CONTEXT.md`). Each poll is one wake of the orchestrator:

1. On the first poll, it freezes the open-job count with `count_open` and records a start time.
2. It counts the step's live tasks with `squeue -h -r -u $USER --name=<name>`. All top-ups of a step share one job name, built from a hash of the job directory, the step label and the loop iteration, so the name is unique per run.
3. It tops the queue up to `min(max_array_size - 1, max_concurrent)` live tasks with one array. The array owns the next contiguous window of the frozen snapshot, passed to workers as `F3DASM_OFFSET`. Task `k` evaluates `open_jobs[offset + k*j : offset + (k+1)*j]`. Top-ups smaller than 5% of the target wait, unless they cover every remaining task.
4. While windows remain or tasks are live, it resubmits itself with `sbatch --begin=now+DELAY`. The delay is `refill_interval` (default 120 s) after a top-up, and it doubles up to `8 * refill_interval` while idle.
5. When no windows and no tasks remain, the step is done. If the next step has `dependency="afterok"`, the poll first lists the step's tasks with `sacct`. If any task ended as `FAILED`, `TIMEOUT`, `OUT_OF_MEMORY`, `NODE_FAIL` or `CANCELLED`, the orchestrator exits with status 1 and the pipeline stops. Otherwise the next element starts without a SLURM dependency.

A failed `squeue` or `sacct` call schedules another poll with unchanged state. It never counts as zero live tasks, so a scheduler error cannot cause an extra submit or an early next step.

Workers stay `cluster_array` tasks that read the frozen snapshot. The assignment stays race-free and needs no lock, and the central store does not change during the step, as in ADR 0002. A stuck task now holds one slot. A task that SLURM kills frees its slot, and the next poll refills it. Its job stays `in_progress`, because retry is out of scope, as in ADR 0002.

`submission="refill"` requires `parallel=True` and a bounded `max_jobs_per_task`. `Step` and `SlurmResources` raise `ValueError` otherwise.

## Considered options

- **K chains of smaller arrays.** Split the step into chunks and run K chains, each gated `afterany` on its previous chunk. Rejected: a stuck task still idles its whole chunk, and K simultaneous stalls stop the step again. The fix only moves the problem.
- **Self-replacing pull workers.** Each worker claims jobs from a lock-guarded counter and submits its own replacement after `max_jobs_per_task` jobs. Rejected: a worker that SLURM kills (timeout, OOM, node failure) never replaces itself or reports its exit, so capacity leaks and the join can wait forever.
- **Workers that loop until the queue is empty.** Rejected: it breaks the ADR 0002 contract that `SlurmResources` describes the cost of exactly `max_jobs_per_task` experiments.
- **Treat every refill step as `afterany`.** Rejected: `afterok` is the default `Step.dependency`, so this would silently change the meaning of most pipelines. Rejecting `afterok` after a refill step was also rejected, because refill would then fail with the default configuration.

## Consequences

- A refill step costs one short orchestrator job per poll and one `squeue` call per poll. Each poll writes its own `orchestrator_<id>.out` log.
- Capacity returns with a delay of up to one poll interval.
- The orchestrator takes four more positional arguments when some step uses refill (`REFILL_OFFSET`, `REFILL_N`, `REFILL_DELAY`, `REFILL_T0`). `WAVE_COUNT` is then always rendered as the fourth argument.
- The `afterok` gate checks every top-up array. Wave mode checks only the final wave.
