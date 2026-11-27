"""Build step 4: the TCP frame in frames.py must have the axes AMP's planner assumes."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from amp.contracts.embodiment import ArmSpec, EndEffectorSpec, GripperSpec, Kinematics  # noqa: E402
from amp.geometry.embodiment import ChainArm  # noqa: E402
from amp.planning.jaw import canonical_rotation  # noqa: E402
from amp.robots.so101 import frames as F  # noqa: E402
from amp.robots.so101 import gripper as G  # noqa: E402
from amp.robots.so101 import measure_gripper as MG  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402

T_FLANGE_TCP = np.array(F.T_FLANGE_EE).reshape(4, 4) @ np.array(F.T_EE_TCP).reshape(4, 4)


@pytest.fixture(scope="module")
def mj():
    try:
        return M.load()
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _in_tcp(mj, d, world_point):
    """A world point in the TCP frame, at the model's current state."""
    b = mj.body(F.EE_LINK).id
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
    return (np.linalg.inv(T @ T_FLANGE_TCP) @ np.append(world_point, 1.0))[:3]


def _axis_in_tcp(mj, d, joint: str):
    j = mj.joint(joint).id
    b = mj.body(F.EE_LINK).id
    world = d.xaxis[j]
    return T_FLANGE_TCP[:3, :3].T @ (d.xmat[b].reshape(3, 3).T @ world)


def test_is_a_rotation_at_the_menagerie_site(mj):
    R = T_FLANGE_TCP[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    assert np.allclose(T_FLANGE_TCP[:3, 3], M.flange_tcp(mj)[:3, 3], atol=1e-6)
    assert mj.body(int(mj.site_bodyid[mj.site(M.TCP_SITE).id])).name == F.EE_LINK == M.FLANGE


def test_z_is_the_wrist_roll_axis_and_points_out_of_the_gripper(mj):
    d = mujoco.MjData(mj)
    MG._set(mj, d, 0.3)
    roll = _axis_in_tcp(mj, d, "wrist_roll")
    assert abs(roll[2]) == pytest.approx(1.0, abs=1e-6), "TCP z is parallel to the roll axis"
    wrist = _in_tcp(mj, d, d.xpos[mj.body(F.EE_LINK).id])
    assert wrist[2] < -0.09, "the wrist is behind the TCP, so z points out of the gripper"
    off = math.hypot(wrist[0], wrist[1])
    assert off == pytest.approx(F.ROLL_AXIS_OFFSET_M, abs=5e-4)


def test_x_is_the_closing_direction(mj):
    d = mujoco.MjData(mj)
    MG._set(mj, d, 0.3)
    hinge = _axis_in_tcp(mj, d, G.FINGER_JOINT)
    assert abs(hinge[1]) == pytest.approx(1.0, abs=1e-6), "the jaw hinge is TCP y: it closes in x"
    fixed, moving = MG._gid(mj, MG.FIXED_TIP), MG._gid(mj, MG.MOVING_TIP)
    for angle in np.linspace(G.ANGLE_CLOSED, G.JAW_ANGLE_MAX, 9):
        MG._set(mj, d, float(angle))
        pf, pm = _in_tcp(mj, d, d.geom_xpos[fixed]), _in_tcp(mj, d, d.geom_xpos[moving])
        assert pf[0] == pytest.approx(F.FIXED_PAD_X_M, abs=5e-4), "the fixed pad never moves"
        assert pm[0] > pf[0], "the moving pad is on the +x side of the fixed one"
        assert abs(pf[1]) < 1e-3 and abs(pm[1]) < 1e-3, "both pads lie in the x-z plane"
        assert abs(pf[2]) < 5e-3, "the TCP is at fingertip depth"


def test_pads_mirror_each_other_at_the_declared_opening(mj):
    """At AMP's "open" the moving pad is as far from the TCP as the fixed one, on the other side."""
    d = mujoco.MjData(mj)
    fixed, moving = MG._gid(mj, MG.FIXED_TIP), MG._gid(mj, MG.MOVING_TIP)
    MG._set(mj, d, G.ANGLE_OPEN)
    mid = 0.5 * (_in_tcp(mj, d, d.geom_xpos[fixed]) + _in_tcp(mj, d, d.geom_xpos[moving]))
    assert abs(mid[0]) < 2e-3
    assert G.STROKE_M == pytest.approx(2 * abs(F.FIXED_PAD_X_M), abs=1e-3)
    assert G.MAX_WIDTH_M < G.STROKE_M


def test_amp_accepts_the_end_effector():
    g = GripperSpec(kind="parallel_jaw", model="linear", stroke_m=G.STROKE_M,
                    max_width_m=G.MAX_WIDTH_M, closed_empty=G.CLOSED_EMPTY,
                    held_below=G.HELD_BELOW, finger_joints=(G.FINGER_JOINT,),
                    finger_open=G.FINGER_OPEN, finger_closed=G.FINGER_CLOSED)
    ee = EndEffectorSpec(name="hand", arm="arm", ee_link=F.EE_LINK, T_flange_ee=F.T_FLANGE_EE,
                         T_ee_tcp=F.T_EE_TCP, gripper=g, closing_axis=F.CLOSING_AXIS,
                         approach_axis=F.APPROACH_AXIS)
    assert canonical_rotation(ee, "so101") is None, "already the planner's frame: no turn needed"


def test_last_joint_spins_the_tcp_about_its_approach(mj):
    """What planning/candidates.py wrist_options assumes of the last arm joint."""
    desc, meshes = M.export(mj)
    lo = tuple(float(mj.joint(j).range[0]) for j in M.ARM_JOINTS)
    hi = tuple(float(mj.joint(j).range[1]) for j in M.ARM_JOINTS)
    spec = ArmSpec(name="arm", joints=M.ARM_JOINTS, q_min=lo, q_max=hi, qd_max=(1.0,) * 5,
                   q_home=(0.0,) * 5, base_link=M.ROOT, flange_link=M.FLANGE,
                   kinematics=Kinematics("chain", M.description_sha256(desc, meshes)))
    arm = ChainArm(spec, desc)
    q = np.array([0.2, -0.4, 0.6, 0.3, 0.0])
    turn = 0.5
    q2 = q.copy()
    q2[-1] += turn
    Ta, Tb = arm.fk_flange(q) @ T_FLANGE_TCP, arm.fk_flange(q2) @ T_FLANGE_TCP
    R_rel = Ta[:3, :3].T @ Tb[:3, :3]
    assert abs(R_rel[2, 2]) == pytest.approx(1.0, abs=1e-9), "the turn is about TCP z only"
    assert abs(math.atan2(R_rel[1, 0], R_rel[0, 0])) == pytest.approx(turn, abs=1e-9)
    assert np.allclose(Ta[:3, 2], Tb[:3, 2]), "the approach direction does not change"
    moved = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
    assert moved == pytest.approx(2 * F.ROLL_AXIS_OFFSET_M * math.sin(turn / 2), abs=5e-4)
