"""The SO-101 table scene as an AMP SimAdapter (amp.robots.capgym.adapter.SimAdapter).

One process, one MuJoCo scene. Each control step AMP sends 6 numbers (5 joint targets in radians
and a gripper value, 0 open .. 1 closed) and gets back a Frame: joint angles, the gripper reading,
the end-effector pose and both cameras with depth.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np

from amp.benchmarks.so101 import (
    EPISODE_LENGTH_S,
    EPISODES,
    LIFT_CUBE,
    LIFT_HOLD_S,
    LIFT_M,
    TASKS,
)
from amp.contracts.embodiment import EmbodimentSpec, RobotDescription
from amp.robots.capgym.adapter import CameraImage, Frame
from amp.robots.so101 import embodiment as E
from amp.robots.so101 import gripper as G
from amp.robots.so101 import model as M
from amp.robots.so101 import scene as S

SETTLE_S = 0.5
CUBE_X, CUBE_Y = (0.17, 0.27), (-0.08, 0.08)
OPENCV_FROM_MUJOCO = np.diag([1.0, -1.0, -1.0, 1.0])
Mesh = tuple[np.ndarray, np.ndarray]


def _pose(mat, pos) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(mat).reshape(3, 3), pos
    return T


def _quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).reshape(-1))
    return q if q[0] >= 0 else -q


class So101Adapter:
    """A SimAdapter over the SO-101 table scene."""

    features: tuple[str, ...] = ()

    def __init__(self, *, task_set: str = E.TASK_SET, seed: int | None = None,
                 render: bool = True):
        if task_set != E.TASK_SET:
            raise ValueError(f"the SO-101 adapter serves {E.TASK_SET}, not {task_set!r}")
        self.task_set, self.seed, self._render = task_set, 0 if seed is None else int(seed), render
        self.m = S.build()
        self.d = mujoco.MjData(self.m)
        self.substeps = int(round(E.CONTROL_DT / self.m.opt.timestep))
        if abs(self.substeps * self.m.opt.timestep - E.CONTROL_DT) > 1e-9:
            raise ValueError(f"control_dt {E.CONTROL_DT} is not a whole number of "
                             f"{self.m.opt.timestep} s physics steps")
        desc, meshes = M.export(self.m)
        self._robot: tuple[RobotDescription, dict[str, Mesh]] = (desc, meshes)
        self.spec = E.so101(M.description_sha256(desc, meshes))
        arm = self.spec.arms[0]
        self._q_min, self._q_max = np.array(arm.q_min), np.array(arm.q_max)
        self._qadr = np.array([int(self.m.joint(j).qposadr[0]) for j in arm.joints])
        self._jaw = int(self.m.joint(G.FINGER_JOINT).qposadr[0])
        self._act = np.array([mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
                              for j in (*arm.joints, G.FINGER_JOINT)])
        if np.any(self._act < 0):
            raise ValueError("the model lacks a position motor for a declared joint")
        self._root = self.m.body(M.ROOT).id
        self._ee = self.m.body(self.spec.end_effectors[0].ee_link).id
        self._cube = self.m.body(S.CUBE).id
        self._cube_qadr = int(self.m.joint(S.CUBE).qposadr[0])
        self._renderer = None
        self.task: str | None = None
        self.episode: int | None = None
        self.steps = 0
        self._target = np.zeros(6)
        self._cube_z0 = 0.0
        self.hold_steps = max(1, int(round(LIFT_HOLD_S / E.CONTROL_DT)))
        self._raised_steps = 0

    def embodiment(self) -> EmbodimentSpec:
        return self.spec

    def robot_description(self) -> tuple[RobotDescription, dict[str, Mesh]]:
        return self._robot

    def success_checks(self) -> str:
        return "step"

    def tasks(self) -> list[dict]:
        return [dict(t) for t in TASKS.values()]

    def load(self, task: str) -> None:
        if task not in TASKS:
            raise ValueError(f"no so101 task {task!r}; known: {', '.join(TASKS)}")
        self.task = task

    def reset(self, episode: int) -> None:
        if self.task is None:
            raise RuntimeError("reset before load")
        if isinstance(episode, bool) or not isinstance(episode, int) or \
                not 0 <= episode < EPISODES:
            raise ValueError(f"{self.task}: episode {episode!r} is out of range, the task has "
                             f"{EPISODES} episodes")
        rng = np.random.default_rng([self.seed, episode])
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self._qadr] = E.Q_HOME
        d.qpos[self._jaw] = G.ANGLE_OPEN
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        d.qpos[self._cube_qadr:self._cube_qadr + 7] = [
            rng.uniform(*CUBE_X), rng.uniform(*CUBE_Y), E.TABLE_Z_M + S.CUBE_HALF_M,
            np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self._target = np.array([*E.Q_HOME, G.ANGLE_OPEN])
        d.ctrl[self._act] = self._target
        for _ in range(int(round(SETTLE_S / m.opt.timestep))):
            mujoco.mj_step(m, d)
        self._cube_z0 = float(d.xpos[self._cube][2])
        self.episode, self.steps, self._raised_steps = episode, 0, 0

    def horizon(self) -> int | None:
        return max(0, int(round(EPISODE_LENGTH_S / E.CONTROL_DT)) - self.steps)

    def control_dt(self) -> float:
        return E.CONTROL_DT

    def _root_inv(self) -> np.ndarray:
        return np.linalg.inv(_pose(self.d.xmat[self._root], self.d.xpos[self._root]))

    def _camera(self, name: str, inv_root: np.ndarray) -> CameraImage:
        cam = self.spec and next(c for c in self.spec.cameras if c.name == name)
        cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        T = inv_root @ _pose(self.d.cam_xmat[cid], self.d.cam_xpos[cid]) @ OPENCV_FROM_MUJOCO
        K = S.intrinsics(self.m, name, cam.width, cam.height)
        if not self._render:
            rgb = np.zeros((cam.height, cam.width, 3), dtype=np.uint8)
            return CameraImage(rgb=rgb, depth=np.zeros((cam.height, cam.width), np.float32),
                               K=K, T_root_cam=T)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=cam.height, width=cam.width)
        r = self._renderer
        r.disable_depth_rendering()
        r.update_scene(self.d, camera=name)
        rgb = np.ascontiguousarray(r.render(), dtype=np.uint8)
        r.enable_depth_rendering()
        r.update_scene(self.d, camera=name)
        depth = np.ascontiguousarray(r.render(), dtype=np.float32)
        r.disable_depth_rendering()
        return CameraImage(rgb=rgb, depth=depth, K=K, T_root_cam=T)

    def observe(self) -> Frame:
        d = self.d
        mujoco.mj_forward(self.m, d)
        inv = self._root_inv()
        T = inv @ _pose(d.xmat[self._ee], d.xpos[self._ee])
        hand = self.spec.end_effectors[0].name
        return Frame(
            q=np.array(d.qpos[self._qadr], dtype=np.float64),
            grippers={hand: float(G.reading_of_angle(float(d.qpos[self._jaw])))},
            ee={hand: (T[:3, 3].copy(), _quat_wxyz(T[:3, :3]))},
            cameras={c.name: self._camera(c.name, inv) for c in self.spec.cameras})

    def apply(self, action: Sequence[float]) -> None:
        """Track one action for one control_dt.

        The target is ramped across the physics steps rather than jumped: the Menagerie motors
        overshoot a sudden target by 24-44 %, and follow a ramp to within 2 %."""
        if self.episode is None:
            raise RuntimeError("apply before reset")
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (6,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 6 finite numbers (5 joint targets, gripper), got {a}")
        new = np.array([*np.clip(a[:5], self._q_min, self._q_max),
                        float(G.angle_of_reading(a[5]))])
        old = self._target
        for i in range(1, self.substeps + 1):
            self.d.ctrl[self._act] = old + (new - old) * (i / self.substeps)
            mujoco.mj_step(self.m, self.d)
        self._target = new
        self.steps += 1
        self._raised_steps = self._raised_steps + 1 if self.cube_height() >= LIFT_M else 0

    def cube_height(self) -> float:
        """How far (m) the cube's centre is above where it rested at reset."""
        return float(self.d.xpos[self._cube][2]) - self._cube_z0

    def raised_s(self) -> float:
        """How long (simulated s) the cube has now been at least LIFT_M up, without a break."""
        return self._raised_steps * E.CONTROL_DT

    def success(self) -> tuple[bool, float]:
        """The cube has stayed at least LIFT_M above its start for LIFT_HOLD_S, checked after
        every control step: one that is knocked or thrown upward falls back before that."""
        ok = self._raised_steps >= self.hold_steps
        return ok, 1.0 if ok else 0.0

    def provenance(self) -> dict:
        import os

        return {"embodiment": self.spec.name, "mujoco_version": mujoco.__version__,
                "mujoco_gl": os.environ.get("MUJOCO_GL"),
                "description_sha256": self.spec.arms[0].kinematics.description_sha256}

    def close(self) -> None:
        r, self._renderer = self._renderer, None
        self.task = self.episode = None
        if r is not None:
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass


def make_adapter(*, task_set: str, cameras: str, seed: int | None) -> So101Adapter:
    """The AdapterFactory amp.robots.capgym.client expects of a simulator module."""
    return So101Adapter(task_set=task_set, seed=seed)
