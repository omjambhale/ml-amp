"""amp eval so101 --corpus so101-isaac: the corpus, the slot's GPU mode and the Isaac backend."""

import os
import sys
from pathlib import Path

import pytest

from amp import benchmarks
from amp.benchmarks import so101 as B
from amp.contracts.robot import SlotSpec
from amp.eval import so101_official as L
from amp.robots.so101.isaac.backend import EULA_ENV, IsaacSo101Backend


def test_isaac_corpus_is_registered_beside_the_mujoco_one():
    bench, corpus = benchmarks.resolve("so101", B.ISAAC_CORPUS)
    assert (bench.name, corpus) == ("so101", "so101-isaac")
    assert benchmarks.for_task_set(B.ISAAC_TASK_SET).name == "so101"
    units = benchmarks.expand(B.ISAAC_CORPUS, 1)
    assert [(u.task, u.episode, u.task_set) for u in units] == [
        (B.BANANA_IN_BOWL, 0, B.ISAAC_TASK_SET)]
    with pytest.raises(benchmarks.CorpusError):
        benchmarks.expand(B.ISAAC_CORPUS, 2)          # one fixed layout
    assert benchmarks.expand(B.CORPUS, 2)[0].task_set == B.TASK_SET, "MuJoCo's corpus unchanged"
    assert benchmarks.load_timeout_s(B.ISAAC_TASK_SET, 300.0) == 900.0


def test_gpu_mode_and_backend_follow_the_task_set():
    assert L.gpu_mode_of(B.TASK_SET) == "egl" and L.gpu_mode_of(B.ISAAC_TASK_SET) == "cuda"
    a = L.parser().parse_args(["--harness", "amp1_basic", "--model", "opus-5.5", "--output",
                               "x", "--robolab-python", sys.executable])
    assert isinstance(L.make_backend(a, B.ISAAC_TASK_SET), IsaacSo101Backend)
    assert type(L.make_backend(a, B.TASK_SET)).__name__ == "So101Backend"


def test_backend_command_env_and_problems(tmp_path, monkeypatch):
    monkeypatch.delenv(EULA_ENV, raising=False)
    b = IsaacSo101Backend(python=sys.executable, usd_path=str(tmp_path / "none.usd"))
    probs = " ".join(b.problems())
    assert "EULA" in probs and "USD" in probs, "refuses without the EULA and the converted USD"
    slot = SlotSpec(slot_id="g0.0", gpu=0, index=0, server_port=9000, cameras="droid",
                    info_mode="standard", results_dir=str(tmp_path / "results"),
                    env={"CUDA_VISIBLE_DEVICES": "0"}, task_set=B.ISAAC_TASK_SET)
    cmd = b.command(slot, "http://127.0.0.1:9000")
    assert cmd[:3] == [sys.executable, "-m", "amp.robots.so101.isaac"] and "--benchmark" in cmd
    env = b.env(slot)
    assert env["CUDA_VISIBLE_DEVICES"] == "0", "Isaac renders on the slot's GPU"
    assert "HOME" not in env, "Kit's caches stay in the user's home"
    assert EULA_ENV not in env, "never accepted on the user's behalf"
    monkeypatch.setenv(EULA_ENV, "YES")
    assert b.env(slot)[EULA_ENV] == "YES"
    with pytest.raises(ValueError):
        b.command(SlotSpec(slot_id="x", gpu=0, index=0, server_port=1, cameras="droid",
                           info_mode="standard", results_dir=str(tmp_path), env={},
                           task_set=B.TASK_SET), "http://x")


def test_launcher_side_needs_no_isaac_or_mujoco():
    code = ("import sys; import amp.eval.so101_official, amp.robots.so101.isaac.backend; "
            "sys.exit(any(m in sys.modules for m in ('mujoco', 'isaaclab', 'omni')))")
    src = Path(__file__).resolve().parents[2] / "src"
    import subprocess
    assert subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": str(src)},
                          check=False).returncode == 0
