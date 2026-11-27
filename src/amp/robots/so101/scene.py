"""The SO-101's table scene, built in memory on top of the pinned Menagerie robot file.

Nothing is written into external/mujoco_menagerie: the robot file is loaded as it is and the
table, the riser under the base, a cube and a fixed camera are added through MuJoCo's MjSpec.
The robot's `base` body stays at the world origin, so the world frame is the robot-root frame.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from amp.robots.so101 import embodiment as E
from amp.robots.so101 import model as M

CUBE = "cube"
CUBE_HALF_M = 0.015
CUBE_MASS_KG = 0.03
TABLE_HALF = (0.45, 0.45, 0.02)
TABLE_CENTRE_X = 0.20
RISER_HALF = (0.07, 0.06)
RISER_CENTRE_X = 0.01
# CHOSEN: in front of the robot and to its right, looking back at the middle of the table.
FRONT_CAMERA_POS = (0.62, -0.38, 0.30)
FRONT_CAMERA_LOOKAT = (0.18, 0.0, E.TABLE_Z_M + 0.03)
FRONT_CAMERA_FOVY = 55.0


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The wxyz quaternion of a MuJoCo camera (it looks along -z, y up) at pos facing target."""
    z = np.asarray(pos, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=np.float64), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.stack([x, y, z], axis=1).reshape(-1))
    return quat


def build(root: Path | None = None):
    """The compiled MjModel of the table scene."""
    spec = mujoco.MjSpec.from_file(str(M.model_path(M.ROBOT_XML, root)))
    spec.modelname = "so101_table"
    spec.visual.global_.offwidth = E.CAMERA_WIDTH
    spec.visual.global_.offheight = E.CAMERA_HEIGHT
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    world.add_light(pos=[0.2, 0.0, 1.5], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
    world.add_light(pos=[0.9, -0.6, 1.0], dir=[-0.6, 0.4, -0.7], diffuse=[0.4, 0.4, 0.4])
    world.add_geom(name="table", type=box, size=list(TABLE_HALF),
                   pos=[TABLE_CENTRE_X, 0.0, E.TABLE_Z_M - TABLE_HALF[2]],
                   rgba=[0.76, 0.70, 0.60, 1.0], friction=[1.0, 0.005, 0.0001])
    world.add_geom(name="riser", type=box,
                   size=[RISER_HALF[0], RISER_HALF[1], -0.5 * E.TABLE_Z_M],
                   pos=[RISER_CENTRE_X, 0.0, 0.5 * E.TABLE_Z_M], rgba=[0.25, 0.25, 0.28, 1.0])
    cube = world.add_body(name=CUBE, pos=[0.22, 0.0, E.TABLE_Z_M + CUBE_HALF_M])
    cube.add_freejoint(name=CUBE)
    cube.add_geom(name=CUBE, type=box, size=[CUBE_HALF_M] * 3, mass=CUBE_MASS_KG,
                  rgba=[0.85, 0.15, 0.15, 1.0], friction=[1.0, 0.03, 0.003], condim=4,
                  solref=[0.01, 1.0])
    world.add_camera(name=E.SCENE_CAMERA, pos=list(FRONT_CAMERA_POS),
                     quat=look_at_quat(FRONT_CAMERA_POS, FRONT_CAMERA_LOOKAT),
                     fovy=FRONT_CAMERA_FOVY)
    return spec.compile()


def intrinsics(m, camera: str, width: int, height: int) -> np.ndarray:
    """The pinhole K of a MuJoCo camera: f = 0.5 H / tan(fovy / 2), centre at the image centre."""
    fovy = float(m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)])
    f = 0.5 * height / math.tan(math.radians(fovy) / 2.0)
    return np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]])
