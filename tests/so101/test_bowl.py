"""The second SO-101 task, cube_in_bowl: its scene, its seeded layouts and its success rule."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from amp.benchmarks import so101 as B  # noqa: E402
from amp.robot_server.table_redact import redact_text  # noqa: E402
from amp.robots.so101 import demo  # noqa: E402
from amp.robots.so101 import embodiment as E  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402
from amp.robots.so101 import scene as S  # noqa: E402
from amp.robots.so101 import adapter as A  # noqa: E402

HOME_OPEN = np.array([*E.Q_HOME, 0.0])


@pytest.fixture()
def sim():
    try:
        a = A.So101Adapter(render=False)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    a.load(B.CUBE_IN_BOWL)
    a.reset(0)
    yield a
    a.close()


def _xy(sim, body):
    return sim.d.xpos[body][:2].copy()


def _put_cube(sim, xyz) -> None:
    """Teleport the cube, at rest."""
    i = sim._cube_qadr
    sim.d.qpos[i:i + 7] = [*xyz, 1.0, 0.0, 0.0, 0.0]
    v = int(sim.m.joint(S.CUBE).dofadr[0])
    sim.d.qvel[v:v + 6] = 0.0
    mujoco.mj_forward(sim.m, sim.d)


def _steps_to_success(sim, action, limit: int):
    for n in range(1, limit + 1):
        sim.apply(action)
        if sim.success()[0]:
            return n
    return None


def test_instruction_is_plain_and_survives_redaction():
    text = B.TASKS[B.CUBE_IN_BOWL]["instruction"]
    assert redact_text(text) == text, "the robot server's redaction must not change it"
    for word in ("red cube", "blue bowl", "open the gripper", "one second"):
        assert word in text
    assert redact_text(B.TASKS[B.LIFT_CUBE]["instruction"]) == B.TASKS[B.LIFT_CUBE]["instruction"]


def test_lift_cube_keeps_its_own_scene_and_draws():
    a = A.So101Adapter(render=False)
    try:
        a.load(B.LIFT_CUBE)
        assert mujoco.mj_name2id(a.m, mujoco.mjtObj.mjOBJ_BODY, S.BOWL) == -1, "no bowl there"
        for episode in (0, 7):
            a.reset(episode)
            rng = np.random.default_rng([0, episode])
            rng.uniform(-np.pi / 4, np.pi / 4)  # the yaw, drawn first
            want = [rng.uniform(*A.CUBE_X), rng.uniform(*A.CUBE_Y)]
            assert np.allclose(_xy(a, a._cube), want, atol=1e-3), "the same layouts as before"
    finally:
        a.close()


def test_the_robot_is_the_same_in_both_scenes(sim):
    assert sim._bowl_scene and sim._bowl >= 0
    desc, meshes = M.export(sim.m)
    assert M.description_sha256(desc, meshes) == \
        sim.spec.arms[0].kinematics.description_sha256, "one robot description for both tasks"


def test_layouts_repeat_differ_and_are_in_reach(sim):
    seen = []
    for episode in range(20):
        sim.reset(episode)
        cube, bowl = _xy(sim, sim._cube), _xy(sim, sim._bowl)
        sim.reset(episode)
        assert np.allclose(_xy(sim, sim._cube), cube) and np.allclose(_xy(sim, sim._bowl), bowl)
        for p in (cube, bowl):
            assert A.BOWL_REACH_M[0] - 2e-3 <= np.linalg.norm(p) <= A.BOWL_REACH_M[1] + 2e-3
            assert 0.11 < np.linalg.norm(p) < 0.33, "inside the straight-down reach"
            assert abs(p[1]) <= A.BOWL_SIDE_M + 2e-3 and p[0] > 0.12
        assert np.linalg.norm(cube - bowl) >= A.BOWL_GAP_M - 2e-3, "the cube starts outside"
        assert abs(sim.d.xpos[sim._cube][2] - (E.TABLE_Z_M + S.CUBE_HALF_M)) < 2e-3
        assert abs(sim.d.xpos[sim._bowl][2] - E.TABLE_Z_M) < 2e-3, "the bowl stands on the table"
        assert sim.bowl_checks() == {"inside": False, "upright": True, "open": True,
                                     "clear": True}
        seen.append((*cube, *bowl))
    assert len({tuple(np.round(s, 4)) for s in seen}) == 20, "every episode is a new layout"
    other = A.So101Adapter(seed=1, render=False)
    try:
        other.load(B.CUBE_IN_BOWL)
        other.reset(0)
        assert np.linalg.norm(_xy(other, other._cube) - np.array(seen[0][:2])) > 1e-3
    finally:
        other.close()


def test_a_cube_resting_in_the_bowl_counts_after_one_second(sim):
    bowl = sim.d.xpos[sim._bowl]
    _put_cube(sim, bowl + [0.0, 0.0, 0.03])
    n = _steps_to_success(sim, HOME_OPEN, 3 * sim.hold_steps)
    assert n is not None, sim.bowl_checks()
    assert sim.hold_steps == round(B.BOWL_HOLD_S / E.CONTROL_DT) == 20
    assert n >= sim.hold_steps, "never sooner than one unbroken second"
    assert sim.raised_s() >= B.BOWL_HOLD_S
    centre = sim.d.xpos[sim._cube] - sim.d.xpos[sim._bowl]
    assert math.hypot(centre[0], centre[1]) < S.BOWL_BASE_R and centre[2] < S.BOWL_HEIGHT_M


def test_a_closed_gripper_does_not_count(sim):
    _put_cube(sim, sim.d.xpos[sim._bowl] + [0.0, 0.0, 0.03])
    closed = np.array([*E.Q_HOME, 1.0])
    assert _steps_to_success(sim, closed, 3 * sim.hold_steps) is None
    checks = sim.bowl_checks()
    assert checks["inside"] and not checks["open"]
    assert _steps_to_success(sim, HOME_OPEN, 4 * sim.hold_steps) is not None, "opening fixes it"


def test_a_cube_beside_the_bowl_does_not_count(sim):
    bowl = sim.d.xpos[sim._bowl].copy()
    out = bowl[:2] / np.linalg.norm(bowl[:2])  # straight away from the robot
    side = np.array([-out[1], out[0]])
    spot = bowl[:2] + (S.BOWL_RIM_R + 0.03) * side
    _put_cube(sim, [*spot, E.TABLE_Z_M + S.CUBE_HALF_M])
    assert _steps_to_success(sim, HOME_OPEN, 3 * sim.hold_steps) is None
    assert not sim.bowl_checks()["inside"]


def test_a_cube_passing_through_does_not_count(sim):
    """Dropped from high above, the cube is in the bowl at once, but success waits the second."""
    _put_cube(sim, sim.d.xpos[sim._bowl] + [0.0, 0.0, 0.03])
    for _ in range(sim.hold_steps - 2):
        sim.apply(HOME_OPEN)
    assert not sim.success()[0]
    _put_cube(sim, sim.d.xpos[sim._bowl] + [0.0, 0.0, 0.20])  # taken out again
    sim.apply(HOME_OPEN)
    assert sim.raised_s() == 0.0 and not sim.success()[0], "the count starts over"


def test_a_tipped_bowl_does_not_count(sim):
    i = sim._bowl_qadr
    sim.d.qpos[i + 2] += 0.10
    sim.d.qpos[i + 3:i + 7] = [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0]
    mujoco.mj_forward(sim.m, sim.d)
    assert not sim.bowl_checks()["upright"]


def test_held_over_the_bowl_is_not_done_until_released_and_clear(sim):
    """The scripted solution, stopped before letting go: holding the cube there never counts."""
    s = demo.Script(sim)
    d = sim.d
    cube, bowl = d.xpos[sim._cube].copy(), d.xpos[sim._bowl].copy()
    R = d.xmat[sim._cube].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    yaws = (yaw, yaw + math.pi / 2, yaw - math.pi / 2, yaw + math.pi)
    q_above, yaw = s.ik((cube[0], cube[1], cube[2] + demo.ABOVE_M), yaws, E.Q_HOME)
    q_at, _ = s.ik(cube, (yaw,), q_above)
    s.move(q_above)
    s.move(q_at, 0.3)
    s.jaw(1.0)
    s.move(q_above, 0.3)
    spins = [k * math.pi / 6 for k in range(12)]
    q_over, spin = s.ik((bowl[0], bowl[1], cube[2] + demo.ABOVE_M), spins, q_above)
    q_low, _ = s.ik((bowl[0], bowl[1], bowl[2] + 0.025), (spin,), q_over)
    s.move(q_over)
    s.move(q_low, 0.3)
    s.wait(2.0)
    checks = sim.bowl_checks()
    # The jaw stopped on the cube reads about 0.32, which passes as "open"; touching is what
    # tells a held cube from a released one.
    assert checks["inside"] and not checks["clear"], checks
    assert not sim.success()[0], "the cube is in the bowl but still held"
    s.jaw(0.0)
    s.wait(1.5)
    assert not sim.success()[0] and sim.bowl_checks()["open"], "let go, but the gripper is near"
    q_away, _ = s.ik((bowl[0], bowl[1], bowl[2] + demo.RETREAT_M), (spin,), q_low)
    s.move(q_away, 0.3)
    s.wait(1.5)
    assert sim.success()[0], sim.bowl_checks()


@pytest.mark.parametrize("episode", [0, 1, 2, 3])
def test_scripted_pick_and_place(sim, episode):
    """No agent: AMP's IK plans straight-down poses and the adapter plays them."""
    sim.reset(episode)
    assert demo.solve(sim), sim.bowl_checks()
    ok, score = sim.success()
    assert ok and score == 1.0
    assert sim.steps * E.CONTROL_DT < 30.0, "well inside the two-minute episode"
    print(f"\nepisode {episode}: in the bowl after {sim.steps * E.CONTROL_DT:.1f} s")


def test_one_adapter_serves_both_tasks_in_turn(sim):
    sim.load(B.LIFT_CUBE)
    with pytest.raises(RuntimeError):
        sim.apply(HOME_OPEN)  # a new task needs a reset first
    sim.reset(0)
    assert sim._bowl == -1 and demo.solve(sim)
    sim.load(B.CUBE_IN_BOWL)
    sim.reset(1)
    assert demo.solve(sim)


def test_the_demo_script_reports(tmp_path):
    out = demo.run(B.CUBE_IN_BOWL, 0, None)
    assert out["success"] and out["video"] is None and out["task"] == B.CUBE_IN_BOWL
