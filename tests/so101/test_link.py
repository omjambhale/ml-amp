"""Build step 7: the SO-101 simulator against AMP's real robot server, driven as an agent would.

No gateway, no kernel sandbox and no model: the robot server and the SO-101 link client run as
two local processes, and this test plays the agent through AMP's own harness SDK. It finds the
cube in the cameras' point cloud, grasps it and lifts it, and checks the saved result.
"""

import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from amp import benchmarks  # noqa: E402
from amp.benchmarks import so101 as B  # noqa: E402
from amp.eval.robolab_slot import get_state, server_config  # noqa: E402
from amp.robots.base import SRC_DIR  # noqa: E402
from amp.robots.so101 import scene as S  # noqa: E402
from amp.robots.so101.adapter import So101Adapter  # noqa: E402
from amp.robots.so101.backend import So101Backend  # noqa: E402

sys.path.insert(0, str(SRC_DIR / "amp" / "harnesses" / "_sdk_amp1_basic"))
from robolab_harness.client import Episode  # noqa: E402

HARNESS = "amp1_basic"
UP_S = 90.0


def top_down_quat(yaw: float) -> list[float]:
    """wxyz of a gripper pointing straight down, its closing axis turned by yaw about vertical."""
    return [0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0]


def square_yaw(xy: np.ndarray) -> float:
    """The turn (0 .. 90 deg) at which a square's points fit the smallest upright box: one of its
    sides then lies along x."""
    best = (math.inf, 0.0)
    for a in np.linspace(0.0, math.pi / 2, 91)[:-1]:
        c, s = math.cos(a), math.sin(a)
        u, v = xy @ np.array([c, s]), xy @ np.array([-s, c])
        best = min(best, (float(np.ptp(u) * np.ptp(v)), float(a)))
    return best[1]


def test_square_yaw():
    side = np.linspace(-0.015, 0.015, 12)
    grid = np.array([(x, y) for x in side for y in side])
    for yaw in (0.0, 0.3, 1.0):
        c, s = math.cos(yaw), math.sin(yaw)
        got = square_yaw(grid @ np.array([[c, s], [-s, c]]))
        assert min(abs(got - yaw), abs(got - yaw + math.pi / 2)) < math.radians(1.5)


def test_top_down_quat_is_the_pose_the_other_tests_use():
    for yaw in (0.0, 0.4, -1.1):
        w, x, y, z = top_down_quat(yaw)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        c, s = math.cos(yaw), math.sin(yaw)
        want = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        assert np.allclose(R, want)


def test_benchmark_is_registered():
    bench, corpus = benchmarks.resolve("so101", None)
    assert (bench.name, corpus) == ("so101", B.CORPUS)
    assert benchmarks.for_task_set(B.TASK_SET).name == "so101"
    units = benchmarks.expand(B.CORPUS, 3)
    assert [(u.task, u.episode, u.task_set) for u in units] == [
        (t, k, B.TASK_SET) for t in (B.LIFT_CUBE, B.CUBE_IN_BOWL) for k in range(3)]
    assert benchmarks.corpus_meta(B.CORPUS, 3)["units"] == 6
    only = benchmarks.expand(B.CORPUS, 3, (B.LIFT_CUBE,))
    assert [(u.task, u.episode) for u in only] == [(B.LIFT_CUBE, k) for k in range(3)]
    meta = benchmarks.corpus_meta(B.CORPUS, 3, (B.LIFT_CUBE,))
    assert meta["units"] == 3 and meta["success"] == B.SUCCESS[B.LIFT_CUBE]
    with pytest.raises(benchmarks.CorpusError):
        benchmarks.expand(B.CORPUS, B.EPISODES + 1)
    with pytest.raises(benchmarks.CorpusError):
        benchmarks.expand(B.CORPUS, 1, ("no_such_task",))


def test_cli_lists_so101():
    from amp.cli import _tree

    assert _tree()["eval"].sub["so101"].target == "amp.eval.so101_official:main"


def test_launcher_side_needs_no_mujoco():
    """The launcher's Python has no MuJoCo: what it imports of the SO-101 must not need it."""
    code = ("import sys; import amp.benchmarks, amp.eval.so101_official, "
            "amp.robots.so101.backend; sys.exit('mujoco' in sys.modules)")
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 0


def test_backend_command_and_env(tmp_path, monkeypatch):
    from amp.contracts.robot import SlotSpec

    monkeypatch.delenv("AMP_SO101_PYTHON", raising=False)
    assert any("AMP_SO101_PYTHON" in p for p in So101Backend().problems())
    b = So101Backend(python=sys.executable)
    assert b.problems() == []
    slot = SlotSpec(slot_id="g0.0", gpu=0, index=0, server_port=9000, cameras="droid",
                    info_mode="standard", results_dir=str(tmp_path / "results"), env={},
                    task_set=B.TASK_SET)
    cmd = b.command(slot, "http://127.0.0.1:9000")
    assert cmd[:3] == [sys.executable, "-m", "amp.robots.so101"] and "--benchmark" in cmd
    env = b.env(slot)
    assert env["MUJOCO_GL"] == "egl" and env["CUDA_VISIBLE_DEVICES"] == ""
    assert Path(env["AMP_MENAGERIE_ROOT"]).joinpath("robotstudio_so101", "so101.xml").is_file()
    assert str(SRC_DIR) in env["PYTHONPATH"].split(os.pathsep)
    with pytest.raises(ValueError):
        b.command(SlotSpec(slot_id="x", gpu=0, index=0, server_port=1, cameras="droid",
                           info_mode="standard", results_dir=str(tmp_path), env={},
                           task_set="capgym_libero"), "http://x")


def _post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
        return json.loads(r.read())


def _wait(what: str, ready, procs, logs: Path, timeout_s: float = UP_S):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        out = ready()
        if out:
            return out
        for name, p in procs.items():
            if p.poll() is not None:
                pytest.fail(f"{name} exited {p.returncode} while waiting for {what}:\n"
                            + (logs / f"{name}.log").read_text()[-2000:])
        time.sleep(0.3)
    pytest.fail(f"timed out waiting for {what}")


@pytest.fixture()
def stack(tmp_path):
    """A robot server and the SO-101 link client, as a slot would start them, minus the GPU."""
    try:
        probe = So101Adapter(render=True)
        probe.load(B.LIFT_CUBE)
        probe.reset(0)
        probe.observe()
        probe.close()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"this machine cannot render offscreen: {e!r}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    results = tmp_path / "results"
    cfg = tmp_path / "server.json"
    cfg.write_text(json.dumps(server_config(HARNESS, port=port, state_dir=str(tmp_path / "state"),
                                            results_dir=str(results))))
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR), "PYTHONUNBUFFERED": "1"}
    procs = {}

    def start(name, *argv):
        log = open(tmp_path / f"{name}.log", "w")  # noqa: SIM115
        procs[name] = subprocess.Popen([sys.executable, "-W", "ignore", *argv], stdout=log,
                                       stderr=subprocess.STDOUT, env=env)

    try:
        start("server", "-m", "amp.robot_server", "--config", str(cfg))
        _wait("the robot server", lambda: get_state(url), procs, tmp_path)
        start("client", "-m", "amp.robots.so101", "--server", url, "--benchmark",
              "--output-dir", str(results))
        _wait("the SO-101 catalog",
              lambda: isinstance((get_state(url) or {}).get("benchmark"), dict), procs, tmp_path)
        yield url, results, procs, tmp_path
    finally:
        for p in procs.values():
            p.terminate()
        for p in procs.values():
            try:
                p.wait(15)
            except subprocess.TimeoutExpired:
                p.kill()


def test_agent_sdk_picks_the_cube_through_the_robot_server(stack):
    url, results, procs, logs = stack
    assert _post(url, "/api/tasks/select", {"task": B.LIFT_CUBE, "episode": 0})["ok"]
    state = _wait("the episode", lambda: (get_state(url) or {}).get("mode") == "awaiting_plan"
                  and get_state(url), procs, logs)
    assert "5 cm" in state["instruction"] and "one second" in state["instruction"], \
        "the agent is told how far to lift and for how long"
    assert state["max_steps"] == round(B.EPISODE_LENGTH_S / B.CONTROL_DT) == 2400
    ep = Episode(worker_url=url)
    obs = ep.observe()
    assert obs["embodiment"] == B.EMBODIMENT or B.EMBODIMENT in json.dumps(obs["embodiment"])
    assert len(obs["robot"]["q"]) == 5 and set(obs["cameras"]) == {"front", "wrist_cam"}
    assert obs["robot"]["gripper_gap_m"] == pytest.approx(0.040, abs=1e-3), "open at reset"

    cloud = ep.cloud()
    xyz, rgb = np.asarray(cloud.xyz), np.asarray(cloud.rgb).astype(float)
    red = (rgb[:, 0] > 140) & (rgb[:, 1] < 90) & (rgb[:, 2] < 90)
    assert red.sum() > 100, "the cube shows up red in the point cloud"
    P = xyz[red]
    cx, cy = 0.5 * (P[:, 0].min() + P[:, 0].max()), 0.5 * (P[:, 1].min() + P[:, 1].max())
    zc = P[:, 2].max() - S.CUBE_HALF_M
    assert zc == pytest.approx(-0.08 + S.CUBE_HALF_M, abs=0.004), "depth puts the cube on the table"

    yaw = square_yaw(P[P[:, 2] > P[:, 2].max() - 0.004, :2])
    moved = None
    for y in (yaw, yaw + math.pi / 2, 0.0, math.pi / 2):
        if ep.ik([cx, cy, zc + 0.06, *top_down_quat(y)])["reachable"] and \
                ep.ik([cx, cy, zc, *top_down_quat(y)])["reachable"]:
            moved = y
            break
    assert moved is not None, "the server's IK reaches a straight-down grasp"
    ep.move_to([cx, cy, zc + 0.06, *top_down_quat(moved)], 6.0)
    ep.move_to([cx, cy, zc, *top_down_quat(moved)], 3.0)
    ep.gripper(True, 1.5)
    held = ep.observe()["robot"]["gripper_gap_m"]
    assert 0.020 < held < 0.035, f"the jaw stopped on the 30 mm cube (gap {held * 1e3:.1f} mm)"
    try:
        ep.move_to([cx, cy, zc + 0.08, *top_down_quat(moved)], 4.0)
        ep.hold(2.0)  # success needs the cube kept up for one second
    except Exception as e:  # noqa: BLE001
        assert "over" in str(e), e  # the episode ends, on success, during the lift or the hold

    done = _wait("the result", lambda: (get_state(url) or {}).get("result"), procs, logs)
    assert done["success"] is True and done["score"] == 1.0
    rows = _wait("the saved record",
                 lambda: [json.loads(x) for f in results.rglob("episode_results.jsonl")
                          for x in f.read_text().splitlines()], procs, logs)
    assert rows[-1]["task_name"] == B.LIFT_CUBE and rows[-1]["success"] is True
    assert rows[-1]["capx"]["embodiment"] == B.EMBODIMENT
    videos = list(results.rglob(f"{B.LIFT_CUBE}/video_0.mp4"))
    assert len(videos) == 1, videos
    import cv2

    cap = cv2.VideoCapture(str(videos[0]))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert frames == rows[-1]["episode_step"] + 1  # the reset scene, then one per control step
    print(f"\nlifted through the robot server in {rows[-1]['episode_step']} control steps")


def test_agent_sdk_puts_the_cube_in_the_bowl_through_the_robot_server(stack):
    """cube_in_bowl as an agent meets it: both objects found by colour in the point cloud."""
    url, results, procs, logs = stack
    assert _post(url, "/api/tasks/select", {"task": B.CUBE_IN_BOWL, "episode": 0})["ok"]
    state = _wait("the episode", lambda: (get_state(url) or {}).get("mode") == "awaiting_plan"
                  and get_state(url), procs, logs)
    assert state["instruction"] == B.TASKS[B.CUBE_IN_BOWL]["instruction"], \
        "the agent reads the instruction as written: nothing in it is redacted"
    ep = Episode(worker_url=url)
    cloud = ep.cloud()
    xyz, rgb = np.asarray(cloud.xyz), np.asarray(cloud.rgb).astype(float)
    red = (rgb[:, 0] > 140) & (rgb[:, 1] < 90) & (rgb[:, 2] < 90)
    blue = (rgb[:, 2] > 120) & (rgb[:, 0] < 90) & (rgb[:, 2] > rgb[:, 1] + 40)
    assert red.sum() > 100 and blue.sum() > 300, "the cube shows up red and the bowl blue"
    P, Q = xyz[red], xyz[blue]
    cx, cy = 0.5 * (P[:, 0].min() + P[:, 0].max()), 0.5 * (P[:, 1].min() + P[:, 1].max())
    zc = P[:, 2].max() - S.CUBE_HALF_M
    bx, by = 0.5 * (Q[:, 0].min() + Q[:, 0].max()), 0.5 * (Q[:, 1].min() + Q[:, 1].max())
    rim = float(np.percentile(Q[:, 2], 99))
    assert rim == pytest.approx(-0.08 + S.BOWL_HEIGHT_M, abs=0.006), "depth gives the rim height"
    assert np.ptp(Q[:, 0]) == pytest.approx(2 * S.BOWL_RIM_R, abs=0.015), "and the bowl's width"

    def reach(x, y, z, yaws):
        for a in yaws:
            if ep.ik([x, y, z, *top_down_quat(a)])["reachable"]:
                return a
        raise AssertionError(f"the server's IK reaches no straight-down pose at {x, y, z}")

    yaw = square_yaw(P[P[:, 2] > P[:, 2].max() - 0.004, :2])
    up = zc + 0.07  # the held cube's underside is then above the rim
    grasp = next(a for a in (yaw, yaw + math.pi / 2, 0.0, math.pi / 2)
                 if ep.ik([cx, cy, up, *top_down_quat(a)])["reachable"]
                 and ep.ik([cx, cy, zc, *top_down_quat(a)])["reachable"])
    ep.move_to([cx, cy, up, *top_down_quat(grasp)], 6.0)
    ep.move_to([cx, cy, zc, *top_down_quat(grasp)], 3.0)
    ep.gripper(True, 1.5)
    assert 0.020 < ep.observe()["robot"]["gripper_gap_m"] < 0.035, "the jaw stopped on the cube"
    ep.move_to([cx, cy, up, *top_down_quat(grasp)], 4.0)
    spins = [k * math.pi / 6 for k in range(12)]
    over = reach(bx, by, up, spins)
    ep.move_to([bx, by, up, *top_down_quat(over)], 6.0)
    ep.move_to([bx, by, rim + 0.015, *top_down_quat(over)], 3.0)
    ep.gripper(False, 1.5)
    try:
        ep.move_to([bx, by, rim + 0.08, *top_down_quat(over)], 4.0)
        ep.hold(2.0)  # success needs the cube left alone in the bowl for one second
    except Exception as e:  # noqa: BLE001
        assert "over" in str(e), e  # the episode ends, on success, during the retreat or the hold

    done = _wait("the result", lambda: (get_state(url) or {}).get("result"), procs, logs)
    assert done["success"] is True and done["score"] == 1.0
    rows = _wait("the saved record",
                 lambda: [json.loads(x) for f in results.rglob("episode_results.jsonl")
                          for x in f.read_text().splitlines()], procs, logs)
    assert rows[-1]["task_name"] == B.CUBE_IN_BOWL and rows[-1]["success"] is True
    assert len(list(results.rglob(f"{B.CUBE_IN_BOWL}/video_0.mp4"))) == 1
    print(f"\nin the bowl through the robot server in {rows[-1]['episode_step']} control steps")


def test_doctor_checks_the_so101(tmp_path):
    """amp doctor --so101: the model, the simulator's venv and ffmpeg, each with its fix."""
    import re
    import shutil

    from amp import doctor
    from amp.robots.so101 import model as M
    from amp.robots.so101.backend import MENAGERIE_COMMIT

    pin = re.search(r"^MENAGERIE_COMMIT := (\w+)$", (SRC_DIR.parent / "Makefile").read_text(), re.M)
    assert pin and pin.group(1) == MENAGERIE_COMMIT, "one pin, in the Makefile and the backend"

    missing = doctor.check_so101(tmp_path, None, which=lambda _: None)
    assert [(c.name, c.status) for c in missing] == [
        ("so101 model", "fail"), ("so101 venv", "fail"), ("ffmpeg", "warn")]
    assert all(c.fix for c in missing)

    root = M.default_root()
    if not root.joinpath("robotstudio_so101", "so101.xml").is_file():
        pytest.skip(f"no SO-101 model under {root}")
    found = {c.name: c for c in doctor.check_so101(root, sys.executable)}
    assert found["so101 model"].status in ("ok", "warn")
    assert found["so101 venv"].status == "ok" and "mujoco" in found["so101 venv"].detail
    assert found["ffmpeg"].status == ("ok" if shutil.which("ffmpeg") else "warn")
    bad = {c.name: c for c in doctor.check_so101(root, str(tmp_path / "no-python"))}
    assert bad["so101 venv"].status == "fail"
