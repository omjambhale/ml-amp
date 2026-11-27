"""Measure the SO-101 jaw in MuJoCo: the fingertip gap at each jaw angle, and where it rests.

    python -m amp.robots.so101.measure_gripper

The numbers in embodiment.py's gripper block come from this script's output. The jaw is one
rotating finger against a fixed one, so the gap is an arc, not a straight slide.
"""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np

from amp.robots.so101 import model as M

FIXED_PADS = ("fixed_jaw_sph_tip1", "fixed_jaw_sph_tip2", "fixed_jaw_sph_tip3",
              "fixed_jaw_box3", "fixed_jaw_box4", "fixed_jaw_box5")
MOVING_PADS = ("moving_jaw_sph_tip1", "moving_jaw_sph_tip2", "moving_jaw_sph_tip3",
               "moving_jaw_box2", "moving_jaw_box3")
FIXED_TIP, MOVING_TIP = "fixed_jaw_sph_tip1", "moving_jaw_sph_tip1"
SETTLE_S = 2.0
TABLE_POINTS = 21


def _gid(m, name: str) -> int:
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    if g < 0:
        raise ValueError(f"the model has no geom {name}")
    return g


def _set(m, d, angle: float) -> None:
    d.qpos[:] = 0.0
    d.qpos[int(m.joint(M.GRIPPER_JOINT).qposadr[0])] = angle
    mujoco.mj_forward(m, d)


_SPHERE, _CAPSULE, _BOX = (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                           int(mujoco.mjtGeom.mjGEOM_BOX))
SAMPLE_STEP_M = 0.00025


def _surface(m, g: int) -> tuple[np.ndarray, float]:
    """(points in the geom's frame, radius): the geom is every point within radius of them."""
    kind, size = int(m.geom_type[g]), m.geom_size[g]
    if kind == _SPHERE:
        return np.zeros((1, 3)), float(size[0])
    if kind == _CAPSULE:
        z = np.linspace(-size[1], size[1], max(2, int(2 * size[1] / SAMPLE_STEP_M) + 1))
        return np.stack([0 * z, 0 * z, z], axis=1), float(size[0])
    if kind != _BOX:
        raise ValueError(f"pad geom {m.geom(g).name} is type {kind}: sphere, capsule or box")
    axes = [np.linspace(-h, h, max(2, int(2 * h / SAMPLE_STEP_M) + 1)) for h in size]
    faces = []
    for k in range(3):
        u, v = (axes[i] for i in range(3) if i != k)
        U, V = np.meshgrid(u, v, indexing="ij")
        for side in (-size[k], size[k]):
            P = np.empty((U.size, 3))
            P[:, [i for i in range(3) if i != k]] = np.stack([U.ravel(), V.ravel()], axis=1)
            P[:, k] = side
            faces.append(P)
    return np.vstack(faces), 0.0


def _distance_to(m, d, g: int, P: np.ndarray) -> np.ndarray:
    """Exact signed distance (m) from world points P to geom g's surface."""
    R, t = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    L = np.einsum("ni,ij->nj", P - t, R)
    kind, size = int(m.geom_type[g]), m.geom_size[g]
    if kind == _SPHERE:
        return np.linalg.norm(L, axis=1) - size[0]
    if kind == _CAPSULE:
        L = L.copy()
        L[:, 2] -= np.clip(L[:, 2], -size[1], size[1])
        return np.linalg.norm(L, axis=1) - size[0]
    q = np.abs(L) - size
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def geom_gap(m, d, a: int, b: int) -> float:
    """Distance (m) between two pad geoms: a's sampled surface against b's exact shape, and back.

    Used instead of mujoco.mj_geomDistance, whose box-to-box answer in MuJoCo 3.5.0 is 0.0 at some
    angles where the boxes are 2 mm apart. tests/so101 checks this against MuJoCo 4.0.1."""
    out = np.inf
    for x, y in ((a, b), (b, a)):
        P, r = _surface(m, x)
        W = np.einsum("ij,nj->ni", d.geom_xmat[x].reshape(3, 3), P) + d.geom_xpos[x]
        out = min(out, float(_distance_to(m, d, y, W).min()) - r)
    return out


def pad_gap(m, d, angle: float) -> float:
    """Smallest surface-to-surface distance (m) between the two jaws' pad shapes; < 0 overlaps."""
    _set(m, d, angle)
    return min(geom_gap(m, d, _gid(m, a), _gid(m, b)) for a in FIXED_PADS for b in MOVING_PADS)


def tip_gap(m, d, angle: float) -> float:
    """Surface-to-surface distance (m) between the two fingertip spheres."""
    _set(m, d, angle)
    a, b = _gid(m, FIXED_TIP), _gid(m, MOVING_TIP)
    centres = float(np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]))
    return centres - float(m.geom_size[a][0]) - float(m.geom_size[b][0])


def contact_angle(m, d, lo: float, hi: float) -> float:
    """The jaw angle where the pads first touch, by bisection on pad_gap."""
    if pad_gap(m, d, lo) > 0:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pad_gap(m, d, mid) <= 0 else (lo, mid)
    return hi


def settled(m, command: float) -> float:
    """The jaw angle after holding `command` on its motor for SETTLE_S, arm held at zero."""
    d = mujoco.MjData(m)
    act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, M.GRIPPER_JOINT)
    d.ctrl[:] = 0.0
    d.ctrl[act] = command
    for _ in range(int(SETTLE_S / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return float(d.qpos[int(m.joint(M.GRIPPER_JOINT).qposadr[0])])


def measure() -> dict:
    m = M.load()
    d = mujoco.MjData(m)
    lo, hi = (float(x) for x in m.joint(M.GRIPPER_JOINT).range)
    act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, M.GRIPPER_JOINT)
    c_lo, c_hi = (float(x) for x in m.actuator_ctrlrange[act])
    touch = contact_angle(m, d, lo, hi)
    rest_closed, rest_open = settled(m, c_lo), settled(m, c_hi)
    angles = np.linspace(rest_closed, rest_open, TABLE_POINTS)
    gaps = [tip_gap(m, d, float(a)) for a in angles]
    pads = [pad_gap(m, d, float(a)) for a in angles]
    line = np.interp(angles, [angles[0], angles[-1]], [gaps[0], gaps[-1]])
    return {
        "mujoco": mujoco.__version__,
        "joint_range_rad": [lo, hi],
        "ctrl_range_rad": [c_lo, c_hi],
        "pads_touch_at_rad": touch,
        "rest_closed_rad": rest_closed,
        "rest_open_rad": rest_open,
        "tip_gap_closed_m": gaps[0],
        "tip_gap_open_m": gaps[-1],
        "pad_gap_open_m": pads[-1],
        "worst_gap_error_if_linear_in_angle_m": float(np.abs(np.array(gaps) - line).max()),
        "table_angle_rad": [float(a) for a in angles],
        "table_tip_gap_m": gaps,
        "table_pad_gap_m": pads,
    }


def main() -> int:
    out = measure()
    print(json.dumps(out, indent=2))
    print("\nangle(deg)  tip gap(mm)  pad gap(mm)")
    for a, g, p in zip(out["table_angle_rad"], out["table_tip_gap_m"], out["table_pad_gap_m"]):
        print(f"{math.degrees(a):9.2f}  {g * 1e3:10.2f}  {p * 1e3:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
