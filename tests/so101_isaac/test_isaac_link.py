"""I3: the SO-101 in RoboLab's BananaInBowl (Isaac Sim) against AMP's real robot server.

No gateway, no kernel sandbox and no model, like tests/so101/test_link.py: the robot server runs in
this Python, the SO-101 Isaac client in RoboLab's, and this test plays the agent through AMP1's
harness SDK. It finds the banana and the bowl by colour in the camera point cloud, grasps the
banana where it is narrow enough for the declared 40 mm stroke, and puts it in the bowl.

Needs: AMP_ROBOLAB_PYTHON (RoboLab's venv, with mujoco), OMNI_KIT_ACCEPT_EULA=YES, the converted
USD (python -m amp.robots.so101.isaac.asset) and a GPU. Skipped otherwise.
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

from amp.eval.robolab_slot import get_state, server_config
from amp.robots.base import SRC_DIR

sys.path.insert(0, str(SRC_DIR / "amp" / "harnesses" / "_sdk_amp1_basic"))
from robolab_harness.client import Episode  # noqa: E402

from amp.robots.so101.isaac.scripted import FIT_M, STROKE_M, banana_grasp, solve  # noqa: E402

HARNESS = "amp1_basic"
TASK = "banana_in_bowl"
UP_S = 900.0          # Kit's first start compiles shaders


def test_banana_grasp_squares_up_to_a_curved_banana():
    """On an arc, the jaw closes across the banana where it grasps, not across its overall axis."""
    rng = np.random.default_rng(1)
    R, th = 0.15, rng.uniform(-0.6, 0.6, 6000)               # a 180 mm arc of radius 150 mm
    half = 0.019 * np.sqrt(np.clip(1 - (th / 0.6) ** 2, 0, 1))
    r = R + rng.uniform(-1, 1, th.size) * half
    P = np.c_[r * np.cos(th), r * np.sin(th), np.zeros_like(th)]
    x, y, yaw, w = banana_grasp(P)
    radial = math.atan2(y, x)                                 # across the arc = along the radius
    off = abs((yaw - radial + math.pi / 2) % math.pi - math.pi / 2)
    assert off < math.radians(8), f"closing axis {math.degrees(off):.0f} deg off square"


def test_banana_grasp_finds_a_narrow_section():
    rng = np.random.default_rng(0)
    s = rng.uniform(-0.09, 0.09, 4000)
    half = 0.019 * np.sqrt(np.clip(1 - (s / 0.095) ** 2, 0, 1))   # 38 mm in the middle
    t = rng.uniform(-1, 1, s.size) * half
    P = np.c_[0.2 + s, 0.1 + t, np.zeros_like(s)]
    x, y, yaw, w = banana_grasp(P)
    assert w <= FIT_M and abs(x - 0.2) > 0.02, "off the middle, where it is too wide"
    assert abs(math.cos(yaw)) < 0.1, "the jaw closes across the banana (along y)"


def _post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
        return json.loads(r.read())


def _wait(what, ready, procs, logs: Path, timeout_s: float = UP_S):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        out = ready()
        if out:
            return out
        for name, p in procs.items():
            if p.poll() is not None:
                pytest.fail(f"{name} exited {p.returncode} while waiting for {what}:\n"
                            + (logs / f"{name}.log").read_text()[-3000:])
        time.sleep(0.5)
    pytest.fail(f"timed out waiting for {what}")


@pytest.fixture()
def stack(tmp_path):
    py = os.environ.get("AMP_ROBOLAB_PYTHON")
    if not py or not Path(py).is_file():
        pytest.skip("set AMP_ROBOLAB_PYTHON to RoboLab's Python")
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() not in ("YES", "Y", "1", "TRUE"):
        pytest.skip("Isaac Sim needs OMNI_KIT_ACCEPT_EULA=YES (NVIDIA's EULA)")
    if not (Path.home() / "so101" / "isaac" / "so101.usd").is_file():
        pytest.skip("no converted USD: run python -m amp.robots.so101.isaac.asset")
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

    def start(name, python, *argv):
        log = open(tmp_path / f"{name}.log", "w")  # noqa: SIM115
        procs[name] = subprocess.Popen([python, *argv], stdout=log, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)

    try:
        start("server", sys.executable, "-W", "ignore", "-m", "amp.robot_server",
              "--config", str(cfg))
        _wait("the robot server", lambda: get_state(url), procs, tmp_path, 90)
        start("client", py, "-m", "amp.robots.so101.isaac", "--server", url, "--benchmark",
              "--output-dir", str(results))
        _wait("the SO-101 Isaac catalog",
              lambda: isinstance((get_state(url) or {}).get("benchmark"), dict), procs, tmp_path)
        yield url, results, procs, tmp_path
    finally:
        for p in procs.values():
            if p.poll() is None:
                os.killpg(p.pid, 15)
        for p in procs.values():
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)


def test_agent_sdk_puts_the_banana_in_the_bowl(stack):
    url, results, procs, logs = stack
    assert _post(url, "/api/tasks/select", {"task": TASK, "episode": 0})["ok"]
    state = _wait("the episode", lambda: (get_state(url) or {}).get("mode") == "awaiting_plan"
                  and get_state(url), procs, logs)
    assert "banana" in state["instruction"]
    ep = Episode(worker_url=url)
    obs = ep.observe()
    assert len(obs["robot"]["q"]) == 5 and set(obs["cameras"]) == {"front", "wrist_cam"}
    assert obs["robot"]["gripper_gap_m"] == pytest.approx(STROKE_M, abs=3e-3), "open at reset"

    def snap(tag):   # front and wrist images into the test's folder, to see what went wrong
        from PIL import Image
        for cam in ("front", "wrist_cam"):
            Image.fromarray(np.asarray(ep.rgb(cam), dtype=np.uint8)).save(logs / f"{tag}_{cam}.png")

    p = solve(ep, snap=snap)
    assert 0.015 < p["held_gap_m"] < 0.037, "the jaw stopped on the banana"

    done = _wait("the result", lambda: (get_state(url) or {}).get("result"), procs, logs, 120)
    rows = _wait("the saved record",
                 lambda: [json.loads(r) for f in results.rglob("episode_results.jsonl")
                          for r in f.read_text().splitlines()], procs, logs, 120)
    assert rows[-1]["task_name"] == TASK
    assert len(list(results.rglob(f"{TASK}/video_0.mp4"))) == 1
    assert done["success"] is True and done["score"] == 1.0, done
