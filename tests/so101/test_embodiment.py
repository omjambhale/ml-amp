"""Build step 5: the SO-101 spec validates and AMP builds its runtime robot from it."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from amp.contracts.embodiment import EmbodimentSpec  # noqa: E402
from amp.geometry.embodiment import Embodiment  # noqa: E402
from amp.link.robot import robot_payload  # noqa: E402
from amp.planning.candidates import solve_best  # noqa: E402
from amp.planning.jaw import gripper_model  # noqa: E402
from amp.robots.so101 import embodiment as E  # noqa: E402
from amp.robots.so101 import gripper as G  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402

DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])


@pytest.fixture(scope="module")
def robot():
    try:
        desc, meshes, sha = M.robot_description()
    except FileNotFoundError as e:
        pytest.skip(str(e))
    return desc, meshes, sha


@pytest.fixture(scope="module")
def spec(robot):
    return E.so101(robot[2])


@pytest.fixture(scope="module")
def runtime(robot, spec):
    desc, meshes, _ = robot
    _, blobs = robot_payload(desc, meshes)
    return Embodiment(spec, desc, blobs)


def _yaw(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose(x, y, z, yaw=0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _yaw(yaw) @ DOWN, (x, y, z)
    return T


def test_shape(spec):
    assert spec.arm_dof == 5 and spec.dof == 5
    assert spec.action_dim == 6
    assert [(s.kind, s.dim) for s in spec.action] == [("joint_pos_abs", 5), ("gripper01", 1)]
    assert [c.role for c in spec.cameras] == ["scene", "wrist"]


def test_survives_the_wire(spec):
    """The hello sends to_dict(); the robot server rebuilds the spec from it."""
    again = EmbodimentSpec.from_dict(spec.to_dict())
    assert again == spec and again.sha256() == spec.sha256()


def test_limits_are_the_models(spec):
    m = M.load()
    arm = spec.arms[0]
    for name, lo, hi in zip(arm.joints, arm.q_min, arm.q_max):
        assert (lo, hi) == pytest.approx(tuple(m.joint(name).range), abs=1e-6)
    assert all(lo + 0.05 < q < hi - 0.05 for q, lo, hi in zip(arm.q_home, arm.q_min, arm.q_max))


def test_sha_is_computed_not_fixed(robot):
    assert E.so101().arms[0].kinematics.description_sha256 == robot[2]


def test_runtime_builds(runtime):
    assert runtime.dof == 5 and runtime.action_dim == 6
    assert runtime.description_sha256 == runtime.spec.arms[0].kinematics.description_sha256
    assert runtime.gripper("hand").gap(0.0) == pytest.approx(G.STROKE_M)
    assert runtime.gripper("hand").gap(1.0) == pytest.approx(0.0)


def test_cameras_mount_on_described_links(robot, spec):
    links = {lk.name for lk in robot[0].links}
    for c in spec.cameras:
        assert c.mount == "root" or c.mount in links


def test_home_points_straight_down(runtime):
    T = runtime.tcp_pose(np.array(E.Q_HOME))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(-T[2, 2])))))
    print(f"\nhome TCP at {np.round(T[:3, 3], 4)}, {tilt:.2f} deg off straight down")
    assert tilt < 1.5
    assert T[:3, 3] == pytest.approx([0.20, 0.0, 0.04], abs=0.01)


def test_collision_spheres_cover_the_arm(runtime):
    sp = runtime.spheres()
    assert len(sp.radius) > 20
    assert {"upper_arm", "lower_arm", "gripper"} <= set(sp.link_names)


def test_grasp_planner_gets_a_gripper_model(runtime):
    gm = gripper_model(runtime)
    assert gm.stroke == pytest.approx(G.STROKE_M) and gm.max_width == pytest.approx(G.MAX_WIDTH_M)
    body = gm.profile.body
    fingers = [(lo, hi) for n, lo, hi in zip(body.parts, body.lo, body.hi) if n == "finger"]
    assert len(fingers) == 2
    inner = sorted(min(abs(lo[0]), abs(hi[0])) for lo, hi in fingers)
    assert inner == pytest.approx([G.STROKE_M / 2] * 2), "finger boxes start at the real pads"


@pytest.mark.parametrize("yaw_deg", [0, 30, 60, 90, 135, 180, -45, -90])
def test_planner_ik_reaches_top_down_at_any_yaw(runtime, yaw_deg):
    """The 5-joint verdict: straight-down poses pass the planner's own 1 mm / 0.5 deg gate.

    The wrist rolls through 320 degrees, not 360, so a few yaws are reached only as their
    half-turn twin, which is the same grasp for a two-finger gripper and which the planner
    already tries (planning/grasp.py, the 180-degree flip)."""
    tool = runtime.tool("hand")
    yaw = math.radians(yaw_deg)
    tries = [solve_best(_pose(0.22, 0.03, E.TABLE_Z_M + 0.03, y), np.array(E.Q_HOME), tool)
             for y in (yaw, yaw + math.pi)]
    assert any(ik.converged for ik in tries), tries[0].note("top-down pose")


def test_planner_ik_reaches_top_down_across_the_table(runtime):
    tool = runtime.tool("hand")
    ok, bad = 0, []
    for x in np.linspace(0.14, 0.30, 5):
        for y in np.linspace(-0.15, 0.15, 5):
            for z in (E.TABLE_Z_M + 0.02, E.TABLE_Z_M + 0.10):
                ik = solve_best(_pose(x, y, z, 0.4), np.array(E.Q_HOME), tool)
                ok += ik.converged
                if not ik.converged:
                    bad.append((round(float(x), 2), round(float(y), 2), round(z, 2)))
    print(f"\ntop-down poses reached: {ok} of 50; missed: {bad}")
    assert ok >= 45


def test_planner_ik_rejects_a_sideways_tilt(runtime):
    """The limit: a gripper tilted out of the arm's vertical plane is refused, not fudged."""
    tool = runtime.tool("hand")
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    tilt_about_x = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    T = _pose(0.22, 0.0, E.TABLE_Z_M + 0.05)
    T[:3, :3] = tilt_about_x @ T[:3, :3]
    ik = solve_best(T, np.array(E.Q_HOME), tool)
    print(f"\nsideways tilt: {ik.note('pose')}")
    assert not ik.converged
