"""So101Backend: the SO-101 MuJoCo scene as a slot's long-lived link client, rendering with EGL.

Standard library and AMP's contracts only: the launcher imports this to learn the command line,
and MuJoCo is needed only by the interpreter that command runs.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from amp.benchmarks.so101 import TASK_SET
from amp.contracts.robot import EpisodeRef, SlotSpec
from amp.robots.base import ISAAC_ABSENT, SRC_DIR, pythonpath
from amp.robots.capgym import sandbox
from amp.robots.capgym.client import DEFAULT_POLICY_LABEL
from amp.robots.robolab.records import ingest_results, result_artifacts

PYTHON_ENV = "AMP_SO101_PYTHON"
ROOT_ENV = "AMP_MENAGERIE_ROOT"
MODEL_FILE = ("robotstudio_so101", "so101.xml")
# The MuJoCo Menagerie commit the model is pinned at (the Makefile's MENAGERIE_COMMIT).
MENAGERIE_COMMIT = "eea4c7431b63da8278b0ff31638e0b0e941cec0e"
# What the simulator's interpreter must import (docs/so101.md, section 1).
VENV_MODULES = ("mujoco", "numpy", "scipy", "PIL", "cv2", "yaml")
SETUP = "docs/so101.md"
NEEDS = ("mujoco", "numpy", "scipy", "PIL", "cv2", "yaml")


def absolute(path: str | os.PathLike) -> Path:
    """path made absolute against the cwd, symlinks kept: a venv's python must stay its own."""
    return Path(os.path.abspath(os.path.expanduser(path)))


def default_root(environ: Mapping[str, str] | None = None) -> Path:
    """$AMP_MENAGERIE_ROOT, else this repository's external/mujoco_menagerie."""
    env = os.environ if environ is None else environ
    given = (env.get(ROOT_ENV) or "").strip()
    return absolute(given) if given else SRC_DIR.parent / "external" / "mujoco_menagerie"


def interpreter(given: str | None, environ: Mapping[str, str] | None = None) -> str:
    """given, else $AMP_SO101_PYTHON, a path made absolute (a bare name stays for PATH);
    ValueError naming the setup when neither is set."""
    env = os.environ if environ is None else environ
    out = (given or env.get(PYTHON_ENV) or "").strip()
    if not out:
        raise ValueError(f"${PYTHON_ENV} is not set: point it at a python that has MuJoCo "
                         f"({SETUP})")
    return str(absolute(out)) if os.sep in out else out


@dataclass(frozen=True)
class So101Backend:
    """python -m amp.robots.so101 in benchmark mode, writing a RoboLab-shaped results folder."""

    task_sets: ClassVar[tuple[str, ...]] = (TASK_SET,)
    python: str | None = None
    menagerie_root: str | None = None
    policy_label: str = DEFAULT_POLICY_LABEL
    seed: int = 0
    name: str = field(default="so101", init=False)

    @property
    def root(self) -> Path:
        return absolute(self.menagerie_root) if self.menagerie_root else default_root()

    def python_for(self, task_set: str) -> str:
        """The simulator's interpreter; ValueError when it is not configured."""
        if task_set not in self.task_sets:
            raise ValueError(f"task set {task_set!r} is not one of {self.task_sets}")
        return interpreter(self.python)

    def problems(self) -> list[str]:
        """What stops the SO-101 client from starting here: no model checkout or no interpreter."""
        out = []
        if not self.root.joinpath(*MODEL_FILE).is_file():
            out.append(f"no SO-101 model under {self.root} (make menagerie, or set ${ROOT_ENV} or "
                       "--menagerie-root)")
        try:
            py = self.python_for(TASK_SET)
        except ValueError as e:
            return [*out, str(e)]
        if not (os.path.isfile(py) or shutil.which(py)):
            out.append(f"the simulator's interpreter {py} was not found")
        return out

    def command(self, slot: SlotSpec, server_url: str) -> list[str]:
        if not slot.results_dir:
            raise ValueError(f"slot {slot.slot_id}: the so101 backend needs a results_dir")
        task_set = slot.task_set or TASK_SET
        if task_set not in self.task_sets:
            raise ValueError(f"slot {slot.slot_id}: task set {task_set!r} is not one of "
                             f"{self.task_sets}")
        return [self.python_for(task_set), "-m", "amp.robots.so101", "--server", server_url,
                "--benchmark", "--output-dir", slot.results_dir, "--episodes-per-task", "1",
                "--policy-label", self.policy_label, "--max-steps", "0", "--seed", str(self.seed)]

    def cwd(self, slot: SlotSpec) -> str | None:
        return None

    def warmup(self) -> list[str] | None:
        return None

    def wipe_on_exit(self, slot: SlotSpec) -> tuple[str, ...]:
        """The sandbox's FRESH dirs, emptied when this slot's process is gone."""
        if not slot.results_dir:
            return ()
        return sandbox.fresh_paths(Path(os.path.abspath(slot.results_dir)).parent)

    def env_unset(self, slot: SlotSpec) -> tuple[str, ...]:
        """MuJoCo needs none of Isaac Sim's environment."""
        return ISAAC_ABSENT

    def env(self, slot: SlotSpec) -> dict[str, str]:
        """The slot's env plus AMP's src, its sandbox, the model checkout and EGL on its GPU."""
        if not slot.results_dir:
            raise ValueError(f"slot {slot.slot_id}: the so101 backend needs a results_dir")
        out = {**slot.env, "PYTHONPATH": pythonpath(inherited=slot.env.get("PYTHONPATH", "")),
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        out.update(sandbox.sandbox_env(Path(os.path.abspath(slot.results_dir)).parent))
        out.update({ROOT_ENV: str(self.root), "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl",
                    "CUDA_VISIBLE_DEVICES": "",
                    "MUJOCO_EGL_DEVICE_ID": sandbox.egl_device(
                        slot.gpu, os.environ.get(sandbox.EGL_MAP_ENV))})
        return out

    def ingest(self, episode: EpisodeRef, tracer) -> None:
        ingest_results(f"robot/{self.name}", episode, tracer)

    def artifacts(self, episode: EpisodeRef) -> list[Path]:
        return result_artifacts(episode)
