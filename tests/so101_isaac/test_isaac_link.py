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

HARNESS = "amp1_basic"
TASK = "banana_in_bowl"
UP_S = 900.0          # Kit's first start compiles shaders
STROKE_M = 0.040      # amp.robots.so101.gripper.STROKE_M, without importing mujoco here
FIT_M = 0.034         # the widest banana section the planner is offered (36 mm less a margin)
TABLE_Z = -0.08       # the tabletop in the robot's frame: the base stands on an 80 mm riser


def top_down_quat(yaw: float) -> list[float]:
    """wxyz of a gripper pointing straight down; its closing axis (EE x) points along yaw."""
    return [0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0]


SHOULDER_M = 0.045    # the banana's middle ~90 mm is 36-38 mm wide (docs/so101.md, section 6): too tight


def banana_grasp(P: np.ndarray, fit_m: float = FIT_M,
                 min_off_m: float = SHOULDER_M) -> tuple[float, float, float, float]:
    """(x, y, yaw, width) of the narrow-enough section nearest the banana's middle, but at least
    min_off_m from it: one camera sees only part of each section, so the seen width runs low, and
    the measured mesh (docs/so101.md, section 6) is 33-35 mm only on the shoulders.

    The banana's long axis is its points' main direction in xy; sections are 1 cm slices across
    it, and the closing axis lies across the banana."""
    xy = P[:, :2]
    c = xy.mean(0)
    u = np.linalg.svd(xy - c, full_matrices=False)[2][0]
    n = np.array([-u[1], u[0]])
    s, t = (xy - c) @ u, (xy - c) @ n
    best = None
    for a in np.arange(s.min() + 0.01, s.max() - 0.01, 0.005):
        m = np.abs(s - a) < 0.005
        if m.sum() < 20:
            continue
        w = float(np.ptp(t[m]))
        mid = float(0.5 * (t[m].min() + t[m].max()))
        if abs(a) >= min_off_m and w <= fit_m and (best is None or abs(a) < abs(best[0])):
            best = (a, mid, w)
    if best is None:
        raise AssertionError("no banana section narrow enough for the 40 mm stroke")
    a, mid, w = best
    p0 = c + a * u + mid * n
    # The banana is curved: across its shoulder its own direction is ~30-40 deg off the whole
    # banana's axis, and a jaw closing that far off square meets a ~41 mm diagonal. Square up to
    # the points within 25 mm of the section instead.
    local = xy[np.linalg.norm(xy - p0, axis=1) < 0.025]
    if len(local) >= 20:
        ul = np.linalg.svd(local - local.mean(0), full_matrices=False)[2][0]
        n = np.array([-ul[1], ul[0]])
        t = (local - p0) @ n
        sec = local[np.abs((local - p0) @ ul) < 0.005]
        if len(sec) >= 5:
            ts = (sec - p0) @ n
            w = float(np.ptp(ts))
            p0 = p0 + 0.5 * (ts.min() + ts.max()) * n
    return float(p0[0]), float(p0[1]), math.atan2(n[1], n[0]), w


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

    cloud = ep.cloud()
    xyz, rgb = np.asarray(cloud.xyz), np.asarray(cloud.rgb).astype(float)
    # MEASURED in this scene's cloud: banana ~(209, 187, 33), bowl ~(105, 25, 25), oak table
    # ~(205, 169, 115). Only points standing on the table, not the room behind it.
    on_table = (xyz[:, 2] > TABLE_Z + 0.004) & (xyz[:, 2] < TABLE_Z + 0.12)
    yellow = on_table & (rgb[:, 0] > 150) & (rgb[:, 1] > 130) & (rgb[:, 2] < 80)
    red = on_table & (rgb[:, 0] > 70) & (rgb[:, 0] > 2.5 * rgb[:, 1]) & (rgb[:, 0] > 2.5 * rgb[:, 2])
    np.save(logs / "cloud_xyz.npy", xyz)
    np.save(logs / "cloud_rgb.npy", rgb)
    assert yellow.sum() > 100, f"the banana shows up yellow ({yellow.sum()} points)"
    assert red.sum() > 200, f"the bowl shows up red ({red.sum()} points)"
    B, Q = xyz[yellow], xyz[red]
    x, y, yaw, width = banana_grasp(B)
    top = float(np.percentile(B[:, 2], 98))
    zc = max(TABLE_Z + 0.012, top - 0.018)               # the TCP at the banana's mid-height
    bx, by = float(np.median(Q[:, 0])), float(np.median(Q[:, 1]))
    rim = float(np.percentile(Q[:, 2], 99))
    print(f"\nbanana grasp at ({x:.3f}, {y:.3f}) width {width * 1e3:.1f} mm, top {top:.3f}; "
          f"bowl at ({bx:.3f}, {by:.3f}) rim {rim:.3f}")

    def reach(px, py, pz, yaws):
        for a in yaws:
            if ep.ik([px, py, pz, *top_down_quat(a)])["reachable"]:
                return a
        raise AssertionError(f"the server's IK reaches no straight-down pose at {px, py, pz}")

    def snap(tag):   # front and wrist images into the test's folder, to see what went wrong
        from PIL import Image
        for cam in ("front", "wrist_cam"):
            Image.fromarray(np.asarray(ep.rgb(cam), dtype=np.uint8)).save(logs / f"{tag}_{cam}.png")

    up = max(zc + 0.08, rim + 0.06)
    grasp = next(a for a in (yaw, yaw + math.pi)
                 if ep.ik([x, y, up, *top_down_quat(a)])["reachable"]
                 and ep.ik([x, y, zc, *top_down_quat(a)])["reachable"])
    ep.move_to([x, y, up, *top_down_quat(grasp)], 6.0)
    snap("1_above")
    ep.move_to([x, y, zc, *top_down_quat(grasp)], 3.0)
    snap("2_down")
    print(f"TCP asked ({x:.3f}, {y:.3f}, {zc:.3f}) yaw {math.degrees(grasp):.0f} deg; fk {ep.fk()}")
    ep.gripper(True, 1.5)
    snap("3_closed")
    held = ep.observe()["robot"]["gripper_gap_m"]
    assert 0.015 < held < 0.037, f"the jaw stopped on the banana (gap {held * 1e3:.1f} mm)"
    ep.move_to([x, y, up, *top_down_quat(grasp)], 4.0)
    over = reach(bx, by, up, [grasp + k * math.pi / 6 for k in range(12)])
    ep.move_to([bx, by, up, *top_down_quat(over)], 6.0)
    ep.move_to([bx, by, rim + 0.03, *top_down_quat(over)], 3.0)
    ep.gripper(False, 1.5)
    try:
        ep.move_to([bx, by, rim + 0.10, *top_down_quat(over)], 4.0)
        ep.hold(2.0)
    except Exception as e:  # noqa: BLE001
        assert "over" in str(e), e   # the episode ends, on success, during the retreat or the hold

    done = _wait("the result", lambda: (get_state(url) or {}).get("result"), procs, logs, 120)
    rows = _wait("the saved record",
                 lambda: [json.loads(r) for f in results.rglob("episode_results.jsonl")
                          for r in f.read_text().splitlines()], procs, logs, 120)
    assert rows[-1]["task_name"] == TASK
    assert len(list(results.rglob(f"{TASK}/video_0.mp4"))) == 1
    assert done["success"] is True and done["score"] == 1.0, done
