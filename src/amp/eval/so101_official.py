"""amp eval so101: the SO-101 arm's tasks on local GPUs, in MuJoCo or in RoboLab's Isaac Sim.

    amp eval so101 --harness amp1_basic --model opus-5.5 --episodes 5 \\
        --gpus auto --output runs/<name>
    amp eval so101 --corpus so101-isaac --harness amp1_basic --model opus-5.5 --episodes 1 \\
        --gpus auto --output runs/<name>            # BananaInBowl in Isaac Sim

One gateway is shared; each GPU hosts a few slots, each a robot server and one SO-101 simulator
process (python -m amp.robots.so101) rendering with EGL. Rerunning with the same --output skips
the units already final (docs/so101.md).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from amp.contracts.eval import Arm, EvalProtocol

from . import capgym_official, egl, gpus
from .capgym_official import Launcher, egl_map, slots_per_gpu
from .capgym_slot import CapgymSlot
from .robolab_official import make_profile, stop_on_signals
from .study import Study, StudyError

BENCHMARK = "so101"
PROG = "amp eval so101"
GPU_MODE = "egl"
# The Isaac Sim corpus renders with Kit on CUDA, one slot per GPU, as CaP-Gym's BEHAVIOR does.
GPU_MODES = {"so101": "egl", "so101_isaac": "cuda"}


def gpu_mode_of(task_set: str | None) -> str:
    return GPU_MODES.get(task_set or "so101", GPU_MODE)


def log(msg: str) -> None:
    capgym_official.log(msg, PROG)


class So101Slot(CapgymSlot):
    """A slot for the SO-101's task set: MuJoCo, rendering with EGL on the slot's GPU."""

    client_label = "the SO-101 simulator"

    def gpu_mode(self, task_set: str | None = None) -> str:
        return gpu_mode_of(task_set or self.task_set)


@dataclass
class So101Launcher(Launcher):
    """capgym's launcher with the SO-101's slots and its own task set at the gateway."""

    slot_factory: object = So101Slot
    prog = PROG

    def gateway_argv(self, config: Path) -> tuple[str, ...]:
        """The gateway's command: several slots may run episodes of one SO-101 task at once."""
        from amp import benchmarks

        argv = (self.python, "-m", "amp.gateway", "--config", str(config), "--poll-s", "1.0",
                "--concurrent-task-sets", ",".join(benchmarks.get(BENCHMARK).task_sets),
                "--slot-task-sets", str(self.slot_task_sets_path))
        floors = benchmarks.gateway_load_timeouts()
        if floors:
            argv += ("--load-timeouts", ",".join(f"{k}={v:g}" for k, v in sorted(floors.items())))
        return argv


def make_backend(a: argparse.Namespace, task_set: str = "so101"):
    if gpu_mode_of(task_set) == "cuda":
        from amp.robots.so101.isaac.backend import IsaacSo101Backend

        return IsaacSo101Backend(python=a.robolab_python, menagerie_root=a.menagerie_root)
    from amp.robots.so101.backend import So101Backend

    return So101Backend(python=a.so101_python, menagerie_root=a.menagerie_root, seed=a.seed)


def parser() -> argparse.ArgumentParser:
    from amp import benchmarks

    ap = argparse.ArgumentParser(prog=PROG, description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harness", required=True,
                    help="comma-separated harness ids, one harness configuration each: amp1_basic, "
                         "amp1_assistive")
    ap.add_argument("--prompt", default="amp1",
                    help="the system prompt id (default amp1, the AMP1 system prompt)")
    ap.add_argument("--model", required=True, help="a model key (docs/models.md)")
    ap.add_argument("--reasoning", default=None, help="reasoning effort (default: the model's)")
    ap.add_argument("--corpus", default=None,
                    help=f"default: {benchmarks.get(BENCHMARK).default_corpus}; "
                    + benchmarks.listing(BENCHMARK))
    ap.add_argument("--task", action="append", default=[],
                    help="run only these tasks of the corpus (repeat or comma-separate)")
    ap.add_argument("--episodes", type=int, default=None,
                    help="the first N seeded episodes of each task (default 5, up to 50)")
    ap.add_argument("--seed", type=int, default=0, help="the scene seed episodes are drawn from")
    ap.add_argument("--gpus", default="auto",
                    help="auto (every NVIDIA GPU that is not busy), or GPU indices or UUIDs")
    ap.add_argument("--slots-per-gpu", default="auto",
                    help=f"auto ({capgym_official.EGL_AUTO_SLOTS}) or N simulators per GPU")
    ap.add_argument("--output", required=True, type=Path, help="the run folder; reuse to resume")
    ap.add_argument("--job-id", default=None, help="default: the --output folder's name")
    ap.add_argument("--sandbox", default="auto", choices=("auto", "bwrap"))
    ap.add_argument("--idle-timeout-s", type=float, default=1800.0)
    ap.add_argument("--episode-timeout-s", type=float, default=3600.0)
    ap.add_argument("--load-timeout-s", type=float, default=300.0)
    ap.add_argument("--so101-python", default=None,
                    help="a python with MuJoCo for the simulator (default $AMP_SO101_PYTHON)")
    ap.add_argument("--menagerie-root", default=None,
                    help="the MuJoCo Menagerie checkout (default $AMP_MENAGERIE_ROOT, else "
                         "external/mujoco_menagerie)")
    ap.add_argument("--robolab-python", default=None,
                    help="RoboLab's Python, for the so101-isaac corpus (default $AMP_ROBOLAB_PYTHON)")
    ap.add_argument("--max-retries", type=int, default=None,
                    help="re-runs of a unit that ended infra_error (default 2)")
    return ap


def build_study(a: argparse.Namespace, tasks: Sequence[str]) -> Study:
    from amp import benchmarks

    agent = make_profile(a.model, a.reasoning, a.prompt)
    arms = tuple(Arm(h.strip(), agent) for h in a.harness.split(",") if h.strip())
    proto = EvalProtocol(sandbox=a.sandbox, idle_timeout_s=a.idle_timeout_s,
                         episode_timeout_s=a.episode_timeout_s, load_timeout_s=a.load_timeout_s)
    _, corpus = benchmarks.resolve(BENCHMARK, a.corpus)
    job = a.job_id or Path(a.output).resolve().name
    return Study(arms=arms, corpus=corpus, tasks=tuple(tasks) or None, episodes=a.episodes,
                 protocol=proto, job_id=job, code_ref="local", benchmark=BENCHMARK)


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.episodes is not None and a.episodes < 1:
        ap.error("--episodes must be >= 1")
    tasks = [t.strip() for arg in a.task for t in arg.split(",") if t.strip()]
    try:
        study = build_study(a, tasks)
        units = study.units
    except (KeyError, ValueError, StudyError) as e:
        ap.error(str(e).strip("'\""))
    mode = gpu_mode_of(study.task_set)
    backend = make_backend(a, study.task_set)
    problems = backend.problems()
    if problems:
        ap.error("; ".join(problems))
    try:
        chosen, refused = gpus.select(a.gpus, gpus.query(), warn=log)
        for g, why in refused:
            log(f"refused {g.describe()}: {why}")
        per_gpu = slots_per_gpu(a.slots_per_gpu, mode, warn=log)
    except gpus.GpuError as e:
        ap.error(str(e))
    devices: dict[str, int] = {}
    if mode == "egl":
        try:
            devices, how = egl_map(chosen, backend.python_for(study.task_set))
        except egl.EglError as e:
            ap.error(str(e))
        log(f"EGL devices ({how}): " + ", ".join(f"GPU {g.index} -> {devices[g.uuid]}"
                                                 for g in chosen))
    n_units = len(units) * len(study.arms)
    log(f"{len(study.arms)} harness configurations x {len(units)} units ({study.corpus}) on "
        f"{len(chosen)} GPUs x {per_gpu} slots: {n_units} units")
    launcher = So101Launcher(study=study, backend=backend, output=a.output, gpu_list=chosen,
                             slots_per_gpu=per_gpu, egl_map=devices, retries=a.max_retries)
    stop_on_signals()
    try:
        return launcher.run()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
