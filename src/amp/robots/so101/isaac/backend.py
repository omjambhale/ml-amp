"""IsaacSo101Backend: the SO-101 in RoboLab's BananaInBowl (Isaac Sim) as a slot's link client.

Standard library and AMP's contracts only: the launcher imports this to learn the command line;
Isaac Sim lives in RoboLab's Python, which the command runs (python -m amp.robots.so101.isaac).
Like So101Backend (the MuJoCo one) but on CUDA: one slot per GPU, as CaP-Gym's Isaac family runs.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from amp.benchmarks.so101 import ISAAC_TASK_SET
from amp.contracts.robot import EpisodeRef, SlotSpec
from amp.robots.base import pythonpath
from amp.robots.capgym import sandbox
from amp.robots.capgym.client import DEFAULT_POLICY_LABEL
from amp.robots.robolab.records import ingest_results, result_artifacts
from amp.robots.so101.backend import absolute, default_root

PYTHON_ENV = "AMP_ROBOLAB_PYTHON"              # the same variable `amp eval robolab` reads
EULA_ENV = "OMNI_KIT_ACCEPT_EULA"
USD_PATH = Path.home() / "so101" / "isaac" / "so101.usd"   # = amp.robots.so101.isaac.asset
SETUP = "docs/so101.md, section 6"


def eula_accepted(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return (env.get(EULA_ENV) or "").strip().upper() in ("YES", "Y", "1", "TRUE")


@dataclass(frozen=True)
class IsaacSo101Backend:
    """python -m amp.robots.so101.isaac in benchmark mode, writing a RoboLab-shaped results folder."""

    task_sets: ClassVar[tuple[str, ...]] = (ISAAC_TASK_SET,)
    python: str | None = None
    menagerie_root: str | None = None
    usd_path: str | None = None
    policy_label: str = DEFAULT_POLICY_LABEL
    name: str = field(default="so101_isaac", init=False)

    @property
    def usd(self) -> Path:
        return absolute(self.usd_path) if self.usd_path else USD_PATH

    def python_for(self, task_set: str) -> str:
        if task_set not in self.task_sets:
            raise ValueError(f"task set {task_set!r} is not one of {self.task_sets}")
        out = (self.python or os.environ.get(PYTHON_ENV) or "").strip()
        if not out:
            raise ValueError(f"${PYTHON_ENV} is not set: point it at RoboLab's Python "
                             f"(docs/quickstart.md, section 3)")
        return str(absolute(out)) if os.sep in out else out

    def problems(self) -> list[str]:
        """What stops the client from starting here; the launcher refuses to start on any."""
        out = []
        try:
            py = self.python_for(ISAAC_TASK_SET)
            if not (os.path.isfile(py) or shutil.which(py)):
                out.append(f"RoboLab's interpreter {py} was not found")
        except ValueError as e:
            out.append(str(e))
        if not self.usd.is_file():
            out.append(f"no SO-101 USD at {self.usd}: run python -m amp.robots.so101.isaac.asset "
                       f"in RoboLab's Python ({SETUP})")
        root = absolute(self.menagerie_root) if self.menagerie_root else default_root()
        if not root.joinpath("robotstudio_so101", "so101.xml").is_file():
            out.append(f"no SO-101 model under {root} (make menagerie)")
        if not eula_accepted():
            out.append(f"Isaac Sim needs NVIDIA's EULA accepted: export {EULA_ENV}=YES "
                       "(docs/quickstart.md, section 3)")
        return out

    def command(self, slot: SlotSpec, server_url: str) -> list[str]:
        if not slot.results_dir:
            raise ValueError(f"slot {slot.slot_id}: the so101_isaac backend needs a results_dir")
        task_set = slot.task_set or ISAAC_TASK_SET
        if task_set not in self.task_sets:
            raise ValueError(f"slot {slot.slot_id}: task set {task_set!r} is not one of "
                             f"{self.task_sets}")
        return [self.python_for(task_set), "-m", "amp.robots.so101.isaac", "--server", server_url,
                "--benchmark", "--output-dir", slot.results_dir,
                "--policy-label", self.policy_label]

    def cwd(self, slot: SlotSpec) -> str | None:
        return None

    def warmup(self) -> list[str] | None:
        return None

    def wipe_on_exit(self, slot: SlotSpec) -> tuple[str, ...]:
        if not slot.results_dir:
            return ()
        return sandbox.fresh_paths(Path(os.path.abspath(slot.results_dir)).parent)

    def env_unset(self, slot: SlotSpec) -> tuple[str, ...]:
        return ()

    def env(self, slot: SlotSpec) -> dict[str, str]:
        """The slot's env (CUDA on its one GPU) plus AMP's src, its sandbox and the model root.

        HOME stays the user's: Kit keeps its shader and asset caches under it, and a fresh sandbox
        HOME would recompile them at every start (minutes). TMPDIR and the rest are the slot's."""
        if not slot.results_dir:
            raise ValueError(f"slot {slot.slot_id}: the so101_isaac backend needs a results_dir")
        out = {**slot.env, "PYTHONPATH": pythonpath(inherited=slot.env.get("PYTHONPATH", "")),
               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        box = sandbox.sandbox_env(Path(os.path.abspath(slot.results_dir)).parent)
        for k in ("HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
            box.pop(k, None)
        out.update(box)
        out["AMP_MENAGERIE_ROOT"] = str(absolute(self.menagerie_root) if self.menagerie_root
                                        else default_root())
        if eula_accepted():
            out[EULA_ENV] = "YES"
        return out

    def ingest(self, episode: EpisodeRef, tracer) -> None:
        ingest_results(f"robot/{self.name}", episode, tracer)

    def artifacts(self, episode: EpisodeRef) -> list[Path]:
        return result_artifacts(episode)
