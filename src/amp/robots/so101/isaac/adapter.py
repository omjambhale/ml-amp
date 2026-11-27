"""Kit-side: the SO-101 in RoboLab's BananaInBowl scene as a SimAdapter.

The same interface as the MuJoCo adapter (amp.robots.so101.adapter.So101Adapter), so the same link
loop (amp.robots.capgym.client.run_benchmark) serves it. Import only inside Kit.

The arm's robot description is the pinned Menagerie model's (amp.robots.so101.model), the file
the USD was converted from (asset.py), so AMP's planner chain and the simulated arm agree.
Success is RoboLab's own check for the task (object_in_container with contact and the gripper
detached), read after every control step.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Sequence

import numpy as np

from amp.robots.capgym.adapter import CameraImage, Frame
from amp.robots.so101 import embodiment as E
from amp.robots.so101 import gripper as G
from amp.robots.so101 import model as M
from amp.robots.so101.adapter import _Mp4, _quat_wxyz, video_path

ROBOLAB_TASK = "BananaInBowlTask"
BANANA_IN_BOWL = "banana_in_bowl"
TASK_SET = "so101_isaac"
EMBODIMENT = "so101_isaac"
EPISODES = 1                 # RoboLab's benchmark task has one fixed layout
EPISODE_LENGTH_S = 120.0     # like the MuJoCo tasks; RoboLab's own 20 s is too short for this arm
SETTLE_S = 1.0
INSTRUCTION = "Pick up the banana and place it in the bowl"
TASKS = {
    BANANA_IN_BOWL: {
        "name": BANANA_IN_BOWL,
        "instruction": INSTRUCTION,
        "attributes": [TASK_SET],
        "episode_length_s": EPISODE_LENGTH_S,
    },
}
VIDEO_VIEWS = (("", E.SCENE_CAMERA), ("wrist", E.WRIST_CAMERA))


def _T(pos, quat_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in quat_wxyz)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(pos, dtype=np.float64)
    return T


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy()


class IsaacSo101Adapter:
    """A SimAdapter over RoboLab's BananaInBowl with the SO-101."""

    features: tuple[str, ...] = ()

    def __init__(self, *, device: str = "cuda:0", render: bool = True):
        import torch
        from robolab.core.environments.factory import get_envs
        from robolab.core.environments.runtime import create_env

        from amp.robots.so101.isaac.registration import ENV_POSTFIX, register_so101_envs
        from amp.robots.so101.isaac.robot_cfg import ALL_JOINTS, EE_LINK

        self._torch = torch
        self._render = render
        desc, meshes, sha = M.robot_description()
        self._robot = (desc, meshes)
        self.spec = dataclasses.replace(E.so101(sha), name=EMBODIMENT)
        arm = self.spec.arms[0]
        self._q_min, self._q_max = np.array(arm.q_min), np.array(arm.q_max)
        register_so101_envs(task=ROBOLAB_TASK)
        name = next(n for n in get_envs(task=ROBOLAB_TASK) if n.endswith(ENV_POSTFIX))
        self.env, self.env_cfg = create_env(name, device=device, num_envs=1, use_fabric=True)
        self.env.cfg.episode_length_s = EPISODE_LENGTH_S + 30.0   # RoboLab's timeout never first
        self.control_dt_s = float(self.env.step_dt)
        robot = self.env.scene["robot"]
        self._robot_asset = robot
        self._jidx = [robot.data.joint_names.index(j) for j in ALL_JOINTS]
        self._root_b = robot.data.body_names.index("base")
        self._ee_b = robot.data.body_names.index(EE_LINK)
        self.task: str | None = None
        self.episode: int | None = None
        self.steps = 0
        self._success = False
        self._video: list[_Mp4] | None = None
        self.video_frames = 0
        self._obs = None

    # -- the SimAdapter interface -------------------------------------------------------------
    def embodiment(self):
        return self.spec

    def robot_description(self):
        return self._robot

    def success_checks(self) -> str:
        return "step"

    def tasks(self) -> list[dict]:
        return [dict(t) for t in TASKS.values()]

    def load(self, task: str) -> None:
        if task not in TASKS:
            raise ValueError(f"no so101_isaac task {task!r}; known: {', '.join(TASKS)}")
        self.task = task

    def reset(self, episode: int) -> None:
        if self.task is None:
            raise RuntimeError("reset before load")
        if isinstance(episode, bool) or not isinstance(episode, int) or \
                not 0 <= episode < EPISODES:
            raise ValueError(f"{self.task}: episode {episode!r} is out of range, the task has "
                             f"{EPISODES} episode(s)")
        self._obs, _ = self.env.reset()
        home = [*E.Q_HOME, G.ANGLE_OPEN]
        for _ in range(int(round(SETTLE_S / self.control_dt_s))):
            self._step(home)
        self.episode, self.steps, self._success = episode, 0, False
        self._start_video()

    def horizon(self) -> int | None:
        return max(0, int(round(EPISODE_LENGTH_S / self.control_dt_s)) - self.steps)

    def control_dt(self) -> float:
        return self.control_dt_s

    def _T_w_root(self) -> np.ndarray:
        d = self._robot_asset.data
        return _T(_np(d.body_pos_w[0, self._root_b]), _np(d.body_quat_w[0, self._root_b]))

    def _camera(self, name: str, inv_root: np.ndarray) -> CameraImage:
        cam = next(c for c in self.spec.cameras if c.name == name)
        sensor = self.env.scene[name]
        d = sensor.data
        K = _np(d.intrinsic_matrices[0]).astype(np.float64)
        # quat_w_ros: the ROS optical frame (z forward, x right, y down), which is OpenCV's.
        T = inv_root @ _T(_np(d.pos_w[0]), _np(d.quat_w_ros[0]))
        if not self._render:
            return CameraImage(rgb=np.zeros((cam.height, cam.width, 3), np.uint8),
                               depth=np.zeros((cam.height, cam.width), np.float32), K=K,
                               T_root_cam=T)
        rgb = _np(d.output["rgb"][0])[..., :3].astype(np.uint8)
        depth = _np(d.output["depth"][0]).reshape(cam.height, cam.width).astype(np.float32)
        depth[~np.isfinite(depth)] = 0.0
        return CameraImage(rgb=np.ascontiguousarray(rgb), depth=depth, K=K, T_root_cam=T)

    def observe(self) -> Frame:
        d = self._robot_asset.data
        inv = np.linalg.inv(self._T_w_root())
        T = inv @ _T(_np(d.body_pos_w[0, self._ee_b]), _np(d.body_quat_w[0, self._ee_b]))
        q = _np(d.joint_pos[0, self._jidx]).astype(np.float64)
        hand = self.spec.end_effectors[0].name
        return Frame(q=q[:5].copy(), grippers={hand: float(G.reading_of_angle(float(q[5])))},
                     ee={hand: (T[:3, 3].copy(), _quat_wxyz(T[:3, :3]))},
                     cameras={c.name: self._camera(c.name, inv) for c in self.spec.cameras})

    def _step(self, target: Sequence[float]):
        t = self._torch.tensor([list(map(float, target))], device=self.env.device)
        self._obs, _, terminated, _, _ = self.env.step(t)
        return bool(terminated[0])

    def apply(self, action: Sequence[float]) -> None:
        if self.episode is None:
            raise RuntimeError("apply before reset")
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (6,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 6 finite numbers (5 joint targets, gripper), got {a}")
        target = [*np.clip(a[:5], self._q_min, self._q_max), float(G.angle_of_reading(a[5]))]
        terminated = self._step(target)
        self.steps += 1
        # RoboLab's env resets itself once a termination fires, so read its success term now.
        if terminated and not self._success:
            self._success = self._success_term()
        self._video_frame()

    def _success_term(self) -> bool:
        tm = self.env.termination_manager
        return "success" in tm.active_terms and bool(tm.get_term("success")[0])

    def success(self) -> tuple[bool, float]:
        return self._success, 1.0 if self._success else 0.0

    def provenance(self) -> dict:
        try:
            from importlib.metadata import version
            isaac = version("isaacsim")
        except Exception:  # noqa: BLE001
            isaac = None
        return {"embodiment": self.spec.name, "isaacsim_version": isaac,
                "robolab_task": ROBOLAB_TASK,
                "description_sha256": self.spec.arms[0].kinematics.description_sha256}

    # -- videos: the two cameras the agent sees, one file each, like the MuJoCo adapter --------
    def _start_video(self) -> None:
        self._drop_video()
        if not self._render:
            return
        try:
            self._video = [_Mp4(E.CAMERA_WIDTH, E.CAMERA_HEIGHT, 1.0 / self.control_dt_s)
                           for _ in VIDEO_VIEWS]
        except OSError:
            self._drop_video()
            return
        self._video_frame()

    def _video_frame(self) -> None:
        if self._video is None:
            return
        try:
            for out, (_, cam) in zip(self._video, VIDEO_VIEWS):
                out.write(_np(self.env.scene[cam].data.output["rgb"][0])[..., :3]
                          .astype(np.uint8))
        except OSError:
            self._drop_video()
            return
        self.video_frames += 1

    def save_video(self, path: str) -> bool:
        videos, self._video = self._video, None
        if videos is None:
            return False
        ok = True
        for (tag, _), v in zip(VIDEO_VIEWS, videos):
            if not v.close():
                v.discard()
                ok = False
                continue
            to = video_path(path, tag)
            shutil.move(v.path, to)
            os.chmod(to, 0o644)
        return ok

    def _drop_video(self) -> None:
        videos, self._video = self._video, None
        for v in videos or ():
            v.discard()
        self.video_frames = 0

    def close(self) -> None:
        self._drop_video()
        try:
            self.env.close()
        finally:
            self.task = self.episode = None
