"""The Isaac adapter's pose maths, without Kit: Isaac's wxyz quaternions -> 4x4 poses and back."""

import math

import numpy as np
import pytest

pytest.importorskip("mujoco")   # the adapter module reuses the MuJoCo adapter's helpers

from amp.robots.so101.adapter import _quat_wxyz  # noqa: E402
from amp.robots.so101.isaac.adapter import TASKS, _T  # noqa: E402


@pytest.mark.parametrize("axis,angle", [((0, 0, 1), 0.7), ((1, 0, 0), -1.2), ((1, 1, 0), 2.5)])
def test_pose_round_trip(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    q = np.r_[math.cos(angle / 2), math.sin(angle / 2) * a]
    T = _T((0.1, -0.2, 0.3), q)
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
    assert np.allclose(T[:3, 3], (0.1, -0.2, 0.3))
    back = _quat_wxyz(T[:3, :3])
    assert np.allclose(back, q) or np.allclose(back, -q)


def test_task_is_robolab_instruction():
    t = TASKS["banana_in_bowl"]
    assert t["instruction"] == "Pick up the banana and place it in the bowl"
    assert t["episode_length_s"] >= 60
