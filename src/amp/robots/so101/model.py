"""The SO-101 read from MuJoCo Menagerie's MJCF: its MjModel, and the /sim/robot description.

The description is the kinematic tree AMP's planner uses (links, joints, visual meshes). It is read
from the simulator's own model, so the planner and the simulator can never disagree about the arm.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import mujoco
import numpy as np

from amp.contracts.embodiment import JointSpec, LinkSpec, RobotDescription
from amp.link.robot import description_sha256
from amp.robots.base import SRC_DIR

ROOT_ENV = "AMP_MENAGERIE_ROOT"
MODEL_DIR = "robotstudio_so101"
ROBOT_XML = "so101.xml"
SCENE_XML = "scene.xml"
SETUP = "make menagerie"

ROOT = "base"
FLANGE = "gripper"
TCP_SITE = "gripperframe"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
VISUAL_GROUP = 2

Mesh = tuple[np.ndarray, np.ndarray]

# int() on both sides: MuJoCo 3.x enums compare equal to the model's integer codes, 4.x ones do not.
_JOINT_TYPES = {int(mujoco.mjtJoint.mjJNT_HINGE): "revolute",
                int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic"}
_MESH, _BOX = int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_BOX)
_BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]],
                      dtype=np.uint32)


def pose(pos, quat) -> np.ndarray:
    """4x4 of a MuJoCo (pos, wxyz quat)."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, dtype=np.float64))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R.reshape(3, 3), pos
    return T


def _visual_mesh(m, g) -> Mesh:
    """A visual geom (a mesh or a box) as triangles in its body's frame."""
    kind = int(m.geom_type[g])
    if kind == _MESH:
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        v = np.array(m.mesh_vert[va:va + vn], dtype=np.float64)
        f = np.array(m.mesh_face[fa:fa + fn], dtype=np.uint32)
    elif kind == _BOX:
        corners = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        v, f = np.array(corners, dtype=np.float64) * m.geom_size[g], _BOX_FACES
    else:
        raise ValueError(f"visual geom {m.geom(g).name or g} is type {kind}, neither a mesh nor "
                         "a box")
    T = pose(m.geom_pos[g], m.geom_quat[g])
    out = np.einsum("ij,nj->ni", T[:3, :3], v) + T[:3, 3]
    if not np.all(np.isfinite(out)):
        raise ValueError(f"visual geom {m.geom(g).name or g}: non-finite vertices")
    return out.astype(np.float32), f


def default_root(environ: Mapping[str, str] | None = None) -> Path:
    """$AMP_MENAGERIE_ROOT, else this repository's external/mujoco_menagerie."""
    env = os.environ if environ is None else environ
    given = (env.get(ROOT_ENV) or "").strip()
    return Path(given).resolve() if given else SRC_DIR.parent / "external" / "mujoco_menagerie"


def model_path(name: str = ROBOT_XML, root: Path | None = None) -> Path:
    """A file of the pinned SO-101 model; FileNotFoundError naming the setup when it is absent."""
    p = (root or default_root()) / MODEL_DIR / name
    if not p.is_file():
        raise FileNotFoundError(f"no SO-101 model at {p}: run `{SETUP}` (or set ${ROOT_ENV})")
    return p


def load(name: str = ROBOT_XML, root: Path | None = None):
    """The MjModel of the pinned SO-101 file `name`."""
    return mujoco.MjModel.from_xml_path(str(model_path(name, root)))


def robot_bodies(m, root: str = ROOT) -> list[int]:
    """The root body and its subtree, in MuJoCo's body order (parents before children)."""
    r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root)
    if r < 0:
        raise ValueError(f"the model has no {root} body")
    out = [r]
    for b in range(r + 1, m.nbody):
        if int(m.body_parentid[b]) in out:
            out.append(b)
    return out


def export(m, root: str = ROOT, visual_group: int = VISUAL_GROUP
           ) -> tuple[RobotDescription, dict[str, Mesh]]:
    """(description, {mesh: (verts float32 in the link frame, faces uint32)}), read only.

    The same tree capgym.official_model.export builds, for a model whose root body and visual
    geom group differ, and written to run on MuJoCo 3.x and 4.x."""
    bodies = robot_bodies(m, root)
    links, joints, meshes = [], [], {}
    for b in bodies:
        name = m.body(b).name
        names = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == b and int(m.geom_group[g]) == visual_group:
                # An unnamed geom is keyed by its place on its own body, so the key (and the
                # description's sha256) does not change when a scene adds geoms elsewhere.
                key = f"{name}.{m.geom(g).name or len(names)}"
                meshes[key] = _visual_mesh(m, g)
                names.append(key)
        links.append(LinkSpec(name=name, meshes=tuple(names)))
        if b == bodies[0]:
            continue
        parent = m.body(int(m.body_parentid[b])).name
        origin = tuple(pose(m.body_pos[b], m.body_quat[b]).reshape(-1))
        js = [j for j in range(m.njnt) if int(m.jnt_bodyid[j]) == b]
        if not js:
            joints.append(JointSpec(name=f"{name}_fixed", type="fixed", parent=parent, child=name,
                                    origin=origin))
            continue
        j = js[0]
        if len(js) > 1 or int(m.jnt_type[j]) not in _JOINT_TYPES or np.any(m.jnt_pos[j] != 0):
            raise ValueError(f"body {name}: only one hinge or slide joint anchored at the body "
                             "origin maps to a description joint")
        limits = tuple(map(float, m.jnt_range[j])) if m.jnt_limited[j] else (0.0, 0.0)
        joints.append(JointSpec(name=m.joint(j).name, type=_JOINT_TYPES[int(m.jnt_type[j])],
                                parent=parent,
                                child=name, origin=origin,
                                axis=tuple(map(float, m.jnt_axis[j])), limits=limits))
    return RobotDescription(root=root, links=tuple(links), joints=tuple(joints)), meshes


def flange_tcp(m, site: str = TCP_SITE, flange: str = FLANGE) -> np.ndarray:
    """The 4x4 pose of the TCP site in the flange body's frame, as the MJCF places it."""
    s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    if s < 0:
        raise ValueError(f"the model has no {site} site")
    if m.body(int(m.site_bodyid[s])).name != flange:
        raise ValueError(f"site {site} is on {m.body(int(m.site_bodyid[s])).name}, not {flange}")
    return pose(m.site_pos[s], m.site_quat[s])


def robot_description(root: Path | None = None) -> tuple[RobotDescription, dict[str, Mesh], str]:
    """(description, meshes, sha256) of the pinned SO-101."""
    desc, meshes = export(load(root=root))
    return desc, meshes, description_sha256(desc, meshes)
