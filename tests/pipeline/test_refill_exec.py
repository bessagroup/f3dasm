"""Execute a refill orchestrator against a simulated SLURM scheduler.

The refill mode (``SlurmResources.submission="refill"``, ADR 0004) is
a poll loop: each orchestrator wake counts the step's live tasks with
``squeue``, tops the queue up, and resubmits itself with ``--begin``.
These tests run the rendered orchestrator under ``bash`` with Python
stubs for ``sbatch``, ``squeue`` and ``sacct`` on ``PATH``. The stubs
share a JSON state file that acts as the scheduler: every top-up array
creates tasks, and the harness advances simulated time by one tick
before each wake. A task finishes after a fixed number of ticks, so a
"straggler" is a task with a long duration.

The trace pins down the properties the ADR promises: the live count
never exceeds the target, the windows cover the frozen snapshot
exactly once, a straggler does not hold back other windows, a failing
``squeue`` never causes a submit, and an ``afterok`` successor stops
the pipeline when a task failed.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from f3dasm._src.pipeline.executors.slurm import render_orchestrator_script
from f3dasm._src.pipeline.loop import Loop
from f3dasm._src.pipeline.pipeline import Pipeline, Step
from f3dasm._src.pipeline.resources import SlurmCluster, SlurmResources

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        sys.platform == "win32" or shutil.which("bash") is None,
        reason="orchestrator scripts are POSIX-only and require bash",
    ),
]

MAX_WAKES = 300

# One stub program serves as sbatch, squeue and sacct; it dispatches
# on the name it was invoked under.
_STUB = r"""
import json, os, sys
from pathlib import Path

state_path = Path(os.environ["SIM_STATE"])
state = json.loads(state_path.read_text())
prog = sys.argv[1]
args = sys.argv[2:]

def opt(prefix):
    for a in args:
        if a.startswith(prefix):
            return a[len(prefix):]
    return None

if prog == "sbatch":
    state["next_id"] += 1
    job_id = state["next_id"]
    state["calls"].append({
        "id": job_id,
        "args": args,
        "offset": os.environ.get("F3DASM_OFFSET"),
        "wake": state["wake"],
    })
    name = opt("--job-name=")
    array = opt("--array=")
    if name is not None and array is not None:
        n = int(array.split("%")[0].split("-")[1]) + 1
        offset = int(os.environ["F3DASM_OFFSET"])
        j = state["j"]
        for k in range(n):
            first = offset + k * j
            stuck = first in state["stuck"]
            state["tasks"].append({
                "id": f"{job_id}_{k}",
                "name": name,
                "first": first,
                "jobs": list(range(first, first + j)),
                "remaining": state["stuck_ticks"] if stuck else 1,
                "final": "TIMEOUT" if stuck else "COMPLETED",
                "wake": state["wake"],
            })
    state_path.write_text(json.dumps(state))
    print(f"Submitted batch job {job_id}")
elif prog == "squeue":
    if state["wake"] in state["squeue_fail_wakes"]:
        sys.exit(1)
    name = opt("--name=")
    for t in state["tasks"]:
        if t["name"] == name and t["remaining"] > 0:
            print(t["id"])
elif prog == "sacct":
    name = opt("--name=")
    for t in state["tasks"]:
        if t["name"] == name and t["remaining"] == 0:
            print(t["final"])
"""


class SimulatedScheduler:
    """Drives a refill orchestrator through simulated SLURM time."""

    def __init__(
        self,
        tmp_path: Path,
        n_open: int,
        j: int = 1,
        stuck: tuple[int, ...] = (),
        stuck_ticks: int = 30,
        squeue_fail_wakes: tuple[int, ...] = (),
    ):
        self.tmp_path = tmp_path
        self.shim_dir = tmp_path / "shim"
        self.shim_dir.mkdir()
        self.state_path = tmp_path / "state.json"
        self.state_path.write_text(
            json.dumps(
                {
                    "next_id": 100,
                    "wake": 0,
                    "j": j,
                    "stuck": list(stuck),
                    "stuck_ticks": stuck_ticks,
                    "squeue_fail_wakes": list(squeue_fail_wakes),
                    "calls": [],
                    "tasks": [],
                }
            )
        )
        stub = self.shim_dir / "_stub.py"
        stub.write_text(_STUB)
        for prog in ("sbatch", "squeue", "sacct"):
            wrapper = self.shim_dir / prog
            wrapper.write_text(
                f'#!/bin/bash\nexec "{sys.executable}" -I '
                f'"{stub}" {prog} "$@"\n'
            )
            wrapper.chmod(0o755)
        fakepython = self.shim_dir / "fakepython"
        fakepython.write_text(f"#!/bin/bash\necho {n_open}\n")
        fakepython.chmod(0o755)
        self.cluster = SlurmCluster(
            partition="compute", account="proj", runner="fakepython"
        )
        self.orch_path = tmp_path / "orchestrator.sh"
        self.live_after_wake: list[int] = []
        self.returncode = 0
        self.stdout = ""

    @property
    def state(self) -> dict:
        return json.loads(self.state_path.read_text())

    def render(self, pipeline: Pipeline, script_paths: dict) -> None:
        self.orch_path.write_text(
            render_orchestrator_script(
                pipeline=pipeline,
                cluster=self.cluster,
                orchestrator_resources=SlurmResources(),
                script_paths=script_paths,
                log_dir_path=(self.tmp_path / "logs").as_posix(),
                job_dir=self.tmp_path,
            )
        )

    def _tick(self, wake: int) -> None:
        state = self.state
        state["wake"] = wake
        for t in state["tasks"]:
            if t["remaining"] > 0 and t["wake"] < wake:
                t["remaining"] -= 1
        self.state_path.write_text(json.dumps(state))

    def _self_args(self, call: dict) -> list[str] | None:
        target = str(self.orch_path.resolve())
        if target in call["args"]:
            return call["args"][call["args"].index(target) + 1 :]
        return None

    def drive(self) -> None:
        """Run wake after wake until no resubmission is left."""
        env = {
            **os.environ,
            "PATH": f"{self.shim_dir}:{os.environ['PATH']}",
            "SIM_STATE": str(self.state_path),
            "USER": "tester",
        }
        args = ["0", "0", "0"]
        for wake in range(1, MAX_WAKES):
            self._tick(wake)
            n_before = len(self.state["calls"])
            result = subprocess.run(
                ["bash", str(self.orch_path), *args],
                env=env,
                capture_output=True,
                text=True,
            )
            self.stdout += result.stdout
            state = self.state
            self.live_after_wake.append(
                sum(1 for t in state["tasks"] if t["remaining"] > 0)
            )
            if result.returncode != 0:
                self.returncode = result.returncode
                return
            resubs = [
                a
                for c in state["calls"][n_before:]
                if (a := self._self_args(c)) is not None
            ]
            if not resubs:
                return
            assert len(resubs) == 1, resubs
            args = resubs[0]
        pytest.fail(f"pipeline did not finish within {MAX_WAKES} wakes")

    def topups(self) -> list[dict]:
        return [
            c
            for c in self.state["calls"]
            if any(a.startswith("--job-name=f3r_") for a in c["args"])
        ]

    def covered_jobs(self) -> list[int]:
        return sorted(job for t in self.state["tasks"] for job in t["jobs"])


def _refill_step(max_array_size=5, j=1, name="run", **step_kwargs):
    return Step(
        block=lambda: None,
        name=name,
        parallel=True,
        resources=SlurmResources(
            max_array_size=max_array_size,
            max_concurrent=16,
            max_jobs_per_task=j,
            submission="refill",
            refill_interval=60,
        ),
        **step_kwargs,
    )


def _two_step(**post_kwargs) -> Pipeline:
    return Pipeline(
        name="pipe",
        steps=[
            _refill_step(),
            Step(block=lambda: None, name="post", **post_kwargs),
        ],
    )


_PATHS = {"run": "SCRIPT_DIR/run.sh", "post": "SCRIPT_DIR/post.sh"}


class TestRefillPollLoop:
    def test_covers_snapshot_once_and_respects_target(self, tmp_path):
        """N=20, W=5 -> target 4 live tasks, every job exactly once."""
        sim = SimulatedScheduler(tmp_path, n_open=20)
        sim.render(_two_step(), _PATHS)
        sim.drive()

        assert sim.returncode == 0
        assert "Pipeline complete." in sim.stdout
        assert sim.covered_jobs() == list(range(20))
        assert max(sim.live_after_wake) <= 4
        # Every repoll is delayed with --begin, never --dependency.
        polls = [
            c
            for c in sim.state["calls"]
            if sim._self_args(c) is not None and len(sim._self_args(c)) > 4
        ]
        assert polls
        assert all(
            any(a.startswith("--begin=now+") for a in c["args"]) for c in polls
        )
        # Workers get the window offset through the environment.
        offsets = [int(c["offset"]) for c in sim.topups()]
        assert offsets == sorted(set(offsets))
        assert offsets[0] == 0

    def test_bounded_j_uses_contiguous_blocks(self, tmp_path):
        """N=7, j=3 -> 3 tasks of 3, 3 and 1 jobs, no overlap."""
        sim = SimulatedScheduler(tmp_path, n_open=7, j=3)
        pipeline = Pipeline(name="pipe", steps=[_refill_step(j=3)])
        sim.render(pipeline, {"run": "SCRIPT_DIR/run.sh"})
        sim.drive()

        assert sim.returncode == 0
        firsts = sorted(t["first"] for t in sim.state["tasks"])
        assert firsts == [0, 3, 6]
        # The stub assigns j jobs per task; the worker truncates the
        # last block at N (open_jobs[6:9] has one job).
        assert sorted(set(sim.covered_jobs()) & set(range(7))) == list(
            range(7)
        )

    def test_straggler_does_not_block_other_windows(self, tmp_path):
        """A task that runs 30 ticks holds one slot, not the step."""
        sim = SimulatedScheduler(
            tmp_path, n_open=20, stuck=(1,), stuck_ticks=30
        )
        sim.render(_two_step(dependency="afterany"), _PATHS)
        sim.drive()

        assert sim.returncode == 0
        assert "Pipeline complete." in sim.stdout
        assert sim.covered_jobs() == list(range(20))
        last_topup_wake = max(c["wake"] for c in sim.topups())
        # All windows go out long before the straggler ends (tick 31).
        assert last_topup_wake < 15
        # The next step only starts once the straggler is gone.
        post = [
            c for c in sim.state["calls"] if "SCRIPT_DIR/post.sh" in c["args"]
        ]
        assert post and post[0]["wake"] > 30

    def test_squeue_failure_never_submits(self, tmp_path):
        """A failed squeue repolls with unchanged state."""
        sim = SimulatedScheduler(tmp_path, n_open=20, squeue_fail_wakes=(2, 3))
        sim.render(_two_step(), _PATHS)
        sim.drive()

        assert sim.returncode == 0
        assert not [c for c in sim.topups() if c["wake"] in (2, 3)]
        assert sim.covered_jobs() == list(range(20))
        assert "squeue failed" in sim.stdout

    def test_afterok_successor_stops_on_failed_task(self, tmp_path):
        """A TIMEOUT task fails the afterok gate: exit 1, no next step."""
        sim = SimulatedScheduler(tmp_path, n_open=8, stuck=(2,), stuck_ticks=5)
        sim.render(_two_step(), _PATHS)  # post depends afterok
        sim.drive()

        assert sim.returncode == 1
        assert "stopping the pipeline" in sim.stdout
        assert not [
            c for c in sim.state["calls"] if "SCRIPT_DIR/post.sh" in c["args"]
        ]

    def test_no_open_jobs_skips_step(self, tmp_path):
        sim = SimulatedScheduler(tmp_path, n_open=0)
        sim.render(_two_step(), _PATHS)
        sim.drive()

        assert sim.returncode == 0
        assert sim.topups() == []
        assert "Pipeline complete." in sim.stdout

    def test_refill_inside_loop_resets_per_iteration(self, tmp_path):
        """Each loop iteration refills its own frozen snapshot."""
        sim = SimulatedScheduler(tmp_path, n_open=6)
        inner = _refill_step(dependency="afterany")
        pipeline = Pipeline(
            name="pipe", steps=[Loop(n_iterations=2, steps=[inner])]
        )
        sim.render(pipeline, {"loop0_run": "SCRIPT_DIR/loop0_run.sh"})
        sim.drive()

        assert sim.returncode == 0
        names = {t["name"] for t in sim.state["tasks"]}
        assert len(names) == 2  # one job name per iteration
        for name in names:
            jobs = sorted(
                job
                for t in sim.state["tasks"]
                if t["name"] == name
                for job in t["jobs"]
            )
            assert jobs == list(range(6))
