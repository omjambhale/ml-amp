"""Build step 2: AMP's arm maths on the exported SO-101 must agree with MuJoCo's own.

Run (no install into the repo needed):
    uv run --no-project --python 3.11 --with mujoco --with numpy --with scipy --with pytest \
        env PYTHONPATH=src pytest tests/so101 -q
"""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from amp.contracts.embodiment import ArmSpec, Kinematics  # noqa: E402
from amp.geometry.embodiment import ChainArm, path_joints  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402

POS_TOL_M = 1e-3
ROT_TOL_RAD = math.radians(0.1)
SAMPLES = 20


@pytest.fixture(scope="module")
def mj():
    try:
        return M.load()
    except FileNotFoundError as e:
        pytest.skip(str(e))


@pytest.fixture(scope="module")
def exported(mj):
    desc, meshes = M.export(mj)
    return desc, meshes, M.description_sha256(desc, meshes)


@pytest.fixture(scope="module")
def arm(mj, exported):
    desc, _, sha = exported
    lo = tuple(float(mj.joint(j).range[0]) for j in M.ARM_JOINTS)
    hi = tuple(float(mj.joint(j).range[1]) for j in M.ARM_JOINTS)
    spec = ArmSpec(name="arm", joints=M.ARM_JOINTS, q_min=lo, q_max=hi, qd_max=(1.0,) * 5,
                   q_home=(0.0,) * 5, base_link=M.ROOT, flange_link=M.FLANGE,
                   kinematics=Kinematics("chain", sha))
    return ChainArm(spec, desc)


def test_tree_shape(exported):
    desc, meshes, sha = exported
    movable = [j.name for j in desc.joints if j.type != "fixed"]
    assert movable == [*M.ARM_JOINTS, M.GRIPPER_JOINT]
    path = [j.name for j in path_joints(desc, M.ROOT, M.FLANGE) if j.type != "fixed"]
    assert path == list(M.ARM_JOINTS), "the gripper joint must sit outside the arm's chain"
    assert all(j.type == "revolute" for j in desc.joints if j.type != "fixed")
    assert len(sha) == 64
    for lk in desc.links:
        for name in lk.meshes:
            v, f = meshes[name]
            assert v.ndim == 2 and v.shape[1] == 3 and f.shape[1] == 3 and len(f) > 0


def test_every_link_has_a_visual_mesh(exported):
    desc, _, _ = exported
    assert [lk.name for lk in desc.links if not lk.meshes] == []


def test_export_is_deterministic(mj, exported):
    desc, meshes = M.export(mj)
    assert M.description_sha256(desc, meshes) == exported[2]


def test_limits_match_mujoco(mj, exported):
    by_name = {j.name: j for j in exported[0].joints}
    for name in (*M.ARM_JOINTS, M.GRIPPER_JOINT):
        assert by_name[name].limits == pytest.approx(tuple(mj.joint(name).range))


def _rot_angle(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return math.acos(max(-1.0, min(1.0, c)))


def test_fk_matches_mujoco(mj, arm):
    """The TCP site pose from AMP's ChainArm equals MuJoCo's, at random joint angles."""
    data = mujoco.MjData(mj)
    T_ft = M.flange_tcp(mj)
    site = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_SITE, M.TCP_SITE)
    root = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, M.ROOT)
    qadr = [int(mj.joint(j).qposadr[0]) for j in M.ARM_JOINTS]
    rng = np.random.default_rng(101)
    worst_p = worst_r = 0.0
    for _ in range(SAMPLES):
        q = rng.uniform(arm.q_min, arm.q_max)
        data.qpos[:] = 0.0
        data.qpos[qadr] = q
        data.qpos[int(mj.joint(M.GRIPPER_JOINT).qposadr[0])] = rng.uniform(
            *mj.joint(M.GRIPPER_JOINT).range)
        mujoco.mj_forward(mj, data)
        T_wr = np.eye(4)
        T_wr[:3, :3], T_wr[:3, 3] = data.xmat[root].reshape(3, 3), data.xpos[root]
        T_ws = np.eye(4)
        T_ws[:3, :3], T_ws[:3, 3] = data.site_xmat[site].reshape(3, 3), data.site_xpos[site]
        want = np.linalg.inv(T_wr) @ T_ws
        got = arm.fk_flange(q) @ T_ft
        worst_p = max(worst_p, float(np.linalg.norm(got[:3, 3] - want[:3, 3])))
        worst_r = max(worst_r, _rot_angle(got[:3, :3], want[:3, :3]))
    print(f"\nworst FK error over {SAMPLES} samples: {worst_p * 1e3:.6f} mm, "
          f"{math.degrees(worst_r):.6f} deg")
    assert worst_p <= POS_TOL_M
    assert worst_r <= ROT_TOL_RAD


def test_jacobian_is_6_by_5(arm, mj):
    J = arm.jacobian(np.zeros(5), M.flange_tcp(mj))
    assert J.shape == (6, 5)
    assert np.linalg.matrix_rank(J) == 5
