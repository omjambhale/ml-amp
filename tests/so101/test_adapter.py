"""Build step 6: the SO-101 scene steps, renders, and speaks AMP's SimAdapter protocol."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from amp.geometry.embodiment import Embodiment  # noqa: E402
from amp.link.robot import robot_payload  # noqa: E402
from amp.planning.candidates import solve_best  # noqa: E402
from amp.robots.capgym.client import pack_frame, rig  # noqa: E402
from amp.benchmarks import so101 as B  # noqa: E402
from amp.robots.so101 import embodiment as E  # noqa: E402
from amp.robots.so101 import gripper as G  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402
from amp.robots.so101 import scene as S  # noqa: E402
from amp.robots.so101 import smoke  # noqa: E402
from amp.robots.so101.adapter import EPISODES, LIFT_CUBE, So101Adapter, make_adapter  # noqa: E402

HOME = np.array([*E.Q_HOME, 0.0])


def _adapter(render=False) -> So101Adapter:
    try:
        a = So101Adapter(render=render)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    a.load(LIFT_CUBE)
    a.reset(0)
    return a


@pytest.fixture()
def sim():
    a = _adapter()
    yield a
    a.close()


@pytest.fixture(scope="module")
def rendered():
    a = _adapter(render=True)
    try:
        frame = a.observe()
    except Exception as e:  # noqa: BLE001
        a.close()
        pytest.skip(f"this machine cannot render offscreen: {e!r}")
    yield a, frame
    a.close()


def test_declares_the_same_robot_as_the_bare_model(sim):
    """Adding a table and a cube must not change the robot's fingerprint."""
    assert sim.spec.arms[0].kinematics.description_sha256 == M.robot_description()[2]
    desc, meshes = sim.robot_description()
    assert M.description_sha256(desc, meshes) == sim.spec.arms[0].kinematics.description_sha256


def test_catalog(sim):
    task, bowl = sim.tasks()
    assert bowl["name"] == B.CUBE_IN_BOWL and bowl["instruction"] != task["instruction"]
    assert task["name"] == LIFT_CUBE and task["instruction"] and task["episode_length_s"] > 0
    assert sim.success_checks() in ("step", "end")
    assert sim.control_dt() == E.CONTROL_DT
    assert sim.horizon() == round(task["episode_length_s"] / E.CONTROL_DT)
    assert isinstance(make_adapter(task_set=E.TASK_SET, cameras="", seed=None), So101Adapter)
    with pytest.raises(ValueError):
        make_adapter(task_set="capgym_libero", cameras="", seed=None)


def test_reset_is_repeatable_and_episodes_differ(sim):
    def cube():
        return sim.d.xpos[sim._cube].copy()

    first = cube()
    sim.reset(0)
    assert np.allclose(cube(), first)
    sim.reset(1)
    assert np.linalg.norm(cube() - first) > 1e-3
    assert abs(cube()[2] - (E.TABLE_Z_M + S.CUBE_HALF_M)) < 2e-3, "the cube rests on the table"
    for bad in (-1, EPISODES, 1.0, True):
        with pytest.raises(ValueError):
            sim.reset(bad)


def test_reset_before_load_and_unknown_task():
    a = So101Adapter(render=False)
    with pytest.raises(RuntimeError):
        a.reset(0)
    with pytest.raises(ValueError):
        a.load("no_such_task")


def test_holds_home_for_200_steps(sim):
    for _ in range(200):
        sim.apply(HOME)
    q = np.array(sim.d.qpos[sim._qadr])
    assert np.abs(q - np.array(E.Q_HOME)).max() < 2e-3, "gravity sag at home is under 2 mrad"
    assert abs(sim.cube_height()) < 1e-3 and sim.success() == (False, 0.0)
    assert sim.steps == 200 and sim.horizon() == round(B.EPISODE_LENGTH_S / E.CONTROL_DT) - 200


def test_rejects_bad_actions(sim):
    for bad in ([0.0] * 5, [0.0] * 7, [float("nan")] * 6):
        with pytest.raises(ValueError):
            sim.apply(bad)


def test_targets_are_clipped_to_the_joint_limits(sim):
    for _ in range(40):
        sim.apply([5.0, *E.Q_HOME[1:], 0.0])
    assert sim.d.qpos[sim._qadr[0]] <= E.Q_MAX[0] + 1e-3


def test_gripper_command_follows_amps_convention(sim):
    for _ in range(30):
        sim.apply([*E.Q_HOME, 1.0])
    closed = float(G.reading_of_angle(sim.d.qpos[sim._jaw]))
    assert closed == pytest.approx(G.CLOSED_EMPTY, abs=0.01)
    for _ in range(30):
        sim.apply([*E.Q_HOME, 0.0])
    assert sim.d.qpos[sim._jaw] == pytest.approx(G.ANGLE_OPEN, abs=5e-3)
    for _ in range(30):
        sim.apply([*E.Q_HOME, 0.5])
    assert float(G.gap_of_angle(sim.d.qpos[sim._jaw])) == pytest.approx(0.5 * G.STROKE_M, abs=1e-3)


def test_one_step_covers_a_small_target_change(sim):
    """What DriveSpec.tau_s declares: near-complete tracking within one control step."""
    lo = 1.0 - math.exp(-E.CONTROL_DT / E.TAU_BAND_S[1])
    for k in range(5):
        sim.reset(0)
        q0 = float(sim.d.qpos[sim._qadr[k]])
        act = HOME.copy()
        act[k] += 0.05
        sim.apply(act)
        frac = (float(sim.d.qpos[sim._qadr[k]]) - q0) / 0.05
        assert lo <= frac <= 1.06, f"{E.JOINTS[k]} covered {frac:.3f} of the step"


def test_frame_matches_the_state(sim):
    f = sim.observe()
    assert f.q.shape == (5,) and np.allclose(f.q, sim.d.qpos[sim._qadr])
    assert set(f.grippers) == set(f.ee) == {E.HAND}
    assert 0.0 <= f.grippers[E.HAND] <= 0.02, "open at reset"
    pos, quat = f.ee[E.HAND]
    assert np.linalg.norm(quat) == pytest.approx(1.0) and quat[0] >= 0
    desc, meshes = sim.robot_description()
    rt = Embodiment(sim.spec, desc, robot_payload(desc, meshes)[1])
    assert np.allclose(pos, rt.ee_pose(f.q)[:3, 3], atol=1e-6), "ee is AMP's FK of the same q"


def test_frame_packs_for_the_link(sim):
    """amp.robots.capgym.client's checks: declared cameras, q length, grippers, depth shapes."""
    f = sim.observe()
    header, blobs, _ = pack_frame(f, episode=0, step=0, control_dt=sim.control_dt(),
                                  max_steps=sim.horizon(), instruction="x", task=LIFT_CUBE,
                                  cameras=rig("", sim.spec), dof=sim.spec.dof, spec=sim.spec)
    assert sorted(header["cameras"]) == sorted(c.name for c in sim.spec.cameras)
    assert len(header["proprio"]["q"]) == 5 and blobs


def test_cameras_render_and_see_the_scene(rendered):
    _, frame = rendered
    for c in rendered[0].spec.cameras:
        img = frame.cameras[c.name]
        assert img.rgb.shape == (c.height, c.width, 3) and img.rgb.dtype == np.uint8
        assert img.depth.shape == (c.height, c.width) and np.all(np.isfinite(img.depth))
        assert img.rgb.std() > 10, "not a blank image"
    front = frame.cameras[E.SCENE_CAMERA].rgb.astype(int)
    red = (front[..., 0] > 150) & (front[..., 1] < 90) & (front[..., 2] < 90)
    assert red.sum() > 50, "the red cube is visible to the scene camera"


@pytest.mark.parametrize("camera", [E.SCENE_CAMERA, E.WRIST_CAMERA])
def test_camera_geometry_agrees_with_its_depth(rendered, camera):
    """K and T_root_cam are right if the cube's known position lands on a red pixel whose depth
    is the cube's distance: the pinhole model, the OpenCV frame and metric depth, all at once."""
    sim, frame = rendered
    img = frame.cameras[camera]
    top = sim.d.xpos[sim._cube] + np.array([0.0, 0.0, S.CUBE_HALF_M])
    p = np.linalg.inv(img.T_root_cam) @ np.append(top, 1.0)
    assert p[2] > 0, "in front of the camera (OpenCV: z forward)"
    u, v, _ = img.K @ p[:3] / p[2]
    h, w = img.depth.shape
    assert 0 <= u < w and 0 <= v < h
    r, g, b = (int(x) for x in img.rgb[int(v), int(u)])
    assert r > 120 and g < 110 and b < 110, f"pixel ({u:.0f}, {v:.0f}) is {(r, g, b)}, not red"
    assert img.depth[int(v), int(u)] == pytest.approx(p[2], abs=0.01)


def test_episode_is_two_minutes(sim):
    assert B.EPISODE_LENGTH_S == 120.0
    assert sim.tasks()[0]["episode_length_s"] == 120.0 and sim.horizon() == 2400


def _throw_cube(sim, speed: float) -> None:
    """Give the resting cube an upward speed (m/s), as a hard knock would."""
    sim.d.qvel[int(sim.m.joint(S.CUBE).dofadr[0]) + 2] = speed


def test_a_thrown_cube_does_not_count(sim):
    """Thrown 20 cm up, the cube is above the 5 cm line for about 0.35 s: not a success."""
    _throw_cube(sim, 2.0)
    peak, longest, ever = 0.0, 0.0, False
    for _ in range(60):
        sim.apply(HOME)
        peak, longest = max(peak, sim.cube_height()), max(longest, sim.raised_s())
        ever = ever or sim.success()[0]
    assert peak > 0.15, "the cube really went well above the line"
    assert 0.1 < longest < B.LIFT_HOLD_S, f"above the line for {longest:.2f} s"
    assert not ever and sim.success() == (False, 0.0)
    assert abs(sim.cube_height()) < 0.01, "it fell back to the table"
    assert sim.raised_s() == 0.0, "and the count reset"


def test_success_needs_one_unbroken_second(sim):
    """The count restarts whenever the cube drops below the line."""
    adr = int(sim.m.joint(S.CUBE).qposadr[0])

    def hold_cube_at(height, steps):
        out = []
        for _ in range(steps):
            sim.d.qpos[adr + 2] = sim._cube_z0 + height
            sim.d.qvel[int(sim.m.joint(S.CUBE).dofadr[0]):][:6] = 0.0
            mujoco.mj_forward(sim.m, sim.d)
            sim._raised_steps = sim._raised_steps + 1 if sim.cube_height() >= B.LIFT_M else 0
            out.append(sim.success()[0])
        return out

    assert sim.hold_steps == round(B.LIFT_HOLD_S / E.CONTROL_DT) == 20
    assert not any(hold_cube_at(0.06, 19)), "19 steps (0.95 s) is not enough"
    assert not any(hold_cube_at(0.04, 1)), "a dip below the line"
    assert sim.raised_s() == 0.0
    assert not any(hold_cube_at(0.06, 19)), "the count started again from zero"
    assert hold_cube_at(0.06, 1) == [True], "the 20th unbroken step counts"
    assert not any(hold_cube_at(0.049, 3)), "just under 5 cm never counts"


def test_smoke_script(tmp_path):
    out = smoke.run(tmp_path, render=False)
    assert out["home_error_rad"] < 2e-3 and out["cube_moved_m"] < 1e-3
    assert out["packed_cameras"] == sorted([E.SCENE_CAMERA, E.WRIST_CAMERA])


def _top_down(x, y, z, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = (x, y, z)
    return T


@pytest.mark.parametrize("episode", [0, 1, 2, 3])
def test_scripted_pick_lifts_the_cube(sim, episode):
    """No agent: AMP's IK plans a straight-down grasp and the adapter executes it. This is the
    proof that the frames, gripper numbers, riser and physics fit together."""
    desc, meshes = sim.robot_description()
    tool = Embodiment(sim.spec, desc, robot_payload(desc, meshes)[1]).tool(E.HAND)
    sim.reset(episode)
    cube = sim.d.xpos[sim._cube].copy()
    R = sim.d.xmat[sim._cube].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    plan = None
    for y in (yaw, yaw + math.pi / 2, yaw - math.pi / 2, yaw + math.pi):
        above = solve_best(_top_down(cube[0], cube[1], cube[2] + 0.06, y), np.array(E.Q_HOME), tool)
        at = solve_best(_top_down(cube[0], cube[1], cube[2], y), above.q, tool)
        if above.converged and at.converged:
            plan = (above.q, at.q)
            break
    assert plan is not None, "the planner's IK found no straight-down grasp"

    def move(q_to, grip, speed):
        q = np.array(sim.d.qpos[sim._qadr])
        n = max(2, int(np.abs(q_to - q).max() / (speed * E.CONTROL_DT)) + 1)
        for i in range(1, n + 1):
            sim.apply([*(q + (q_to - q) * i / n), grip])
        for _ in range(5):
            sim.apply([*q_to, grip])

    move(plan[0], 0.0, 0.5)
    move(plan[1], 0.0, 0.3)
    for i in range(1, 21):
        sim.apply([*plan[1], i / 20])
    for _ in range(10):
        sim.apply([*plan[1], 1.0])
    held = float(G.reading_of_angle(sim.d.qpos[sim._jaw]))
    assert held < G.HELD_BELOW, "the jaw stopped on the cube, short of its empty-closed reading"
    move(plan[0], 1.0, 0.3)
    assert sim.cube_height() >= B.LIFT_M
    for _ in range(sim.hold_steps):
        sim.apply([*plan[0], 1.0])
    ok, score = sim.success()
    print(f"\nepisode {episode}: lifted {sim.cube_height() * 1e3:.0f} mm, reading {held:.3f}")
    assert ok and score == 1.0
