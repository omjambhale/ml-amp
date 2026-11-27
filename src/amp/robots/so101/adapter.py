"""The SO-101 table scene as an AMP SimAdapter (amp.robots.capgym.adapter.SimAdapter).

One process, one MuJoCo scene. Each control step AMP sends 6 numbers (5 joint targets in radians
and a gripper value, 0 open .. 1 closed) and gets back a Frame: joint angles, the gripper reading,
the end-effector pose and both cameras with depth.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence

import mujoco
import numpy as np

from amp.benchmarks.so101 import (
    BOWL_HOLD_S,
    CUBE_IN_BOWL,
    EPISODE_LENGTH_S,
    EPISODES,
    LIFT_CUBE,  # noqa: F401  (the smoke script and the tests import it from here)
    LIFT_HOLD_S,
    LIFT_M,
    TASKS,
)
from amp.contracts.embodiment import EmbodimentSpec, RobotDescription
from amp.link.wire import WARM_COVERS
from amp.robots.capgym.adapter import CameraImage, Frame
from amp.robots.so101 import embodiment as E
from amp.robots.so101 import gripper as G
from amp.robots.so101 import model as M
from amp.robots.so101 import scene as S

SETTLE_S = 0.5
CUBE_X, CUBE_Y = (0.17, 0.27), (-0.08, 0.08)
# cube_in_bowl: both centres are drawn this far from the base (straight-down grasps reach
# 0.11-0.33 m) and this far to either side, and at least BOWL_GAP_M apart (rim 55 mm, the cube's
# corner 21 mm, and room for the open jaw).
BOWL_REACH_M, BOWL_SIDE_M, BOWL_GAP_M = (0.16, 0.29), 0.13, 0.11
# cube_in_bowl counts the gripper as open below this reading (0 open .. 1 closed) and as clear
# when it touches no cube and its tip is this far from the cube's centre.
OPEN_BELOW, CLEAR_M = 0.5, 0.05
TCP_SITE = "gripperframe"
OPENCV_FROM_MUJOCO =np.diag([1.0, -1.0, -1.0, 1.0])
Mesh = tuple[np.ndarray, np.ndarray]
# The episode's videos, one view per file as the other backends keep them (RoboLab: a sensor
# video <name>_<k>.mp4 and a viewport video <name>_<k>_viewport.mp4): the two cameras the agent
# sees, at the size it sees them, and the hero view, which it never receives.
# (file tag, camera, width, height)
VIDEO_VIEWS = (("", E.SCENE_CAMERA, E.CAMERA_WIDTH, E.CAMERA_HEIGHT),
               ("wrist", E.WRIST_CAMERA, E.CAMERA_WIDTH, E.CAMERA_HEIGHT),
               ("viewport", S.HERO_CAMERA, S.HERO_WIDTH, S.HERO_HEIGHT))
# H.264 through ffmpeg (libx264), as RoboDojo's videos are; without ffmpeg, OpenCV's MPEG-4.
FFMPEG_CODEC = ("-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
                "-movflags", "+faststart")
FALLBACK_FOURCC = "mp4v"


def video_path(path: str, tag: str) -> str:
    """Where a view's file goes, given the scene video's path: video_3.mp4 with tag "wrist" is
    video_wrist_3.mp4, and with tag "viewport" video_3_viewport.mp4."""
    if not tag:
        return path
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    base, sep, k = stem.rpartition("_")
    if tag == "viewport" or not (sep and k.isdigit()):
        return os.path.join(folder, f"{stem}_{tag}{ext}")
    return os.path.join(folder, f"{base}_{tag}_{k}{ext}")


class _Mp4:
    """One view's video, written frame by frame into a temp file."""

    def __init__(self, width: int, height: int, fps: float):
        fd, self.path = tempfile.mkstemp(prefix="so101_", suffix=".mp4")
        os.close(fd)
        self._proc = self._cv = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            self._proc = subprocess.Popen(
                [ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-", "-an", *FFMPEG_CODEC,
                 self.path],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        import cv2

        self._cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*FALLBACK_FOURCC), fps,
                                   (width, height))
        if not self._cv.isOpened():
            self.discard()
            raise OSError("no video encoder: neither ffmpeg nor OpenCV's mp4v")

    def write(self, rgb: np.ndarray) -> None:
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        elif self._cv is not None:
            self._cv.write(np.ascontiguousarray(rgb[:, :, ::-1]))  # RGB -> BGR

    def close(self) -> bool:
        """Finish the file; False when the encoder failed."""
        proc, self._proc = self._proc, None
        cv, self._cv = self._cv, None
        if cv is not None:
            cv.release()
        if proc is None:
            return cv is not None
        try:
            proc.stdin.close()
            return proc.wait(120) == 0
        except (OSError, subprocess.TimeoutExpired):
            proc.kill()
            return False

    def discard(self) -> None:
        self.close()
        try:
            os.remove(self.path)
        except OSError:
            pass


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

    # Ask the robot server to build the arm's sphere covers before the first episode needs them.
    features: tuple[str, ...] = (WARM_COVERS,)

    def __init__(self, *, task_set: str = E.TASK_SET, seed: int | None = None,
                 render: bool = True):
        if task_set != E.TASK_SET:
            raise ValueError(f"the SO-101 adapter serves {E.TASK_SET}, not {task_set!r}")
        self.task_set, self.seed, self._render = task_set, 0 if seed is None else int(seed), render
        # One compiled scene without the bowl (lift_cube's, as it always was) and, once a task
        # needs it, one with. The robot in both is the same.
        self.m = S.build()
        self.d = mujoco.MjData(self.m)
        self._scenes = {False: (self.m, self.d)}
        self._bowl_scene = False
        self.substeps = int(round(E.CONTROL_DT / self.m.opt.timestep))
        if abs(self.substeps * self.m.opt.timestep - E.CONTROL_DT) > 1e-9:
            raise ValueError(f"control_dt {E.CONTROL_DT} is not a whole number of "
                             f"{self.m.opt.timestep} s physics steps")
        desc, meshes = M.export(self.m)
        self._robot: tuple[RobotDescription, dict[str, Mesh]] = (desc, meshes)
        self.spec = E.so101(M.description_sha256(desc, meshes))
        arm = self.spec.arms[0]
        self._q_min, self._q_max = np.array(arm.q_min), np.array(arm.q_max)
        self._index()
        self._renderer = None
        self._video_renderer = None
        self._video: list[_Mp4] | None = None
        self.video_frames = 0
        self.task: str | None = None
        self.episode: int | None = None
        self.steps = 0
        self._target = np.zeros(6)
        self._cube_z0 = 0.0
        self.hold_steps = max(1, int(round(LIFT_HOLD_S / E.CONTROL_DT)))
        self._raised_steps = 0

    def _index(self) -> None:
        """Where the current scene keeps the joints, motors and bodies this adapter reads."""
        m, arm = self.m, self.spec.arms[0]
        self._qadr = np.array([int(m.joint(j).qposadr[0]) for j in arm.joints])
        self._jaw = int(m.joint(G.FINGER_JOINT).qposadr[0])
        self._act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
                              for j in (*arm.joints, G.FINGER_JOINT)])
        if np.any(self._act < 0):
            raise ValueError("the model lacks a position motor for a declared joint")
        self._root = m.body(M.ROOT).id
        self._ee = m.body(self.spec.end_effectors[0].ee_link).id
        self._cube = m.body(S.CUBE).id
        self._cube_qadr = int(m.joint(S.CUBE).qposadr[0])
        self._tcp = m.site(TCP_SITE).id
        self._bowl = m.body(S.BOWL).id if self._bowl_scene else -1
        self._bowl_qadr = int(m.joint(S.BOWL).qposadr[0]) if self._bowl_scene else -1

    def _use(self, bowl: bool) -> None:
        """Switch to the scene with or without the bowl; each is compiled once."""
        if bowl == self._bowl_scene:
            return
        if bowl not in self._scenes:
            m = S.build(bowl=bowl)
            self._scenes[bowl] = (m, mujoco.MjData(m))
        self._drop_video()
        self._close_renderers()  # a renderer belongs to one compiled scene
        self.m, self.d = self._scenes[bowl]
        self._bowl_scene = bowl
        self._index()
        self.episode = None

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
        self._use(task == CUBE_IN_BOWL)
        self.task = task
        hold_s = BOWL_HOLD_S if task == CUBE_IN_BOWL else LIFT_HOLD_S
        self.hold_steps = max(1, int(round(hold_s / E.CONTROL_DT)))

    def _place_bowl_task(self, rng) -> None:
        """Seeded cube and bowl poses for cube_in_bowl, both where a straight-down grasp reaches."""
        def spot():
            while True:
                x, y = rng.uniform(0.13, BOWL_REACH_M[1]), rng.uniform(-BOWL_SIDE_M, BOWL_SIDE_M)
                if BOWL_REACH_M[0] <= np.hypot(x, y) <= BOWL_REACH_M[1]:
                    return np.array([x, y])

        while True:
            cube, bowl = spot(), spot()
            if np.linalg.norm(cube - bowl) >= BOWL_GAP_M:
                break
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        q = self.d.qpos
        q[self._cube_qadr:self._cube_qadr + 7] = [
            *cube, E.TABLE_Z_M + S.CUBE_HALF_M, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        q[self._bowl_qadr:self._bowl_qadr + 7] = [*bowl, E.TABLE_Z_M, 1.0, 0.0, 0.0, 0.0]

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
        if self.task == CUBE_IN_BOWL:
            self._place_bowl_task(rng)
        else:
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
        self._start_video()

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
        good = self.in_bowl() if self.task == CUBE_IN_BOWL else self.cube_height() >= LIFT_M
        self._raised_steps = self._raised_steps + 1 if good else 0
        self._video_frame()

    def bowl_checks(self) -> dict[str, bool]:
        """The four conditions of cube_in_bowl, by name, as they stand now."""
        m, d = self.m, self.d
        R = d.xmat[self._bowl].reshape(3, 3)
        p = R.T @ (d.xpos[self._cube] - d.xpos[self._bowl])  # the cube in the bowl's own frame
        robot = int(m.body_rootid[self._ee])
        touching = False
        for c in d.contact[:d.ncon]:
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 == self._cube and m.body_rootid[b2] == robot) or \
                    (b2 == self._cube and m.body_rootid[b1] == robot):
                touching = True
                break
        away = float(np.linalg.norm(d.site_xpos[self._tcp] - d.xpos[self._cube]))
        return {
            "inside": bool(np.hypot(p[0], p[1]) < S.BOWL_BASE_R and 0.0 < p[2] < S.BOWL_HEIGHT_M),
            "upright": bool(R[2, 2] > 0.95),
            "open": float(G.reading_of_angle(float(d.qpos[self._jaw]))) < OPEN_BELOW,
            "clear": not touching and away >= CLEAR_M,
        }

    def in_bowl(self) -> bool:
        """The cube lies inside the upright bowl and the open gripper is off it and away."""
        return all(self.bowl_checks().values())

    def cube_height(self) -> float:
        """How far (m) the cube's centre is above where it rested at reset."""
        return float(self.d.xpos[self._cube][2]) - self._cube_z0

    def raised_s(self) -> float:
        """How long (simulated s) the task's condition has now held, without a break: the cube at
        least LIFT_M up (lift_cube) or in the bowl with the gripper clear (cube_in_bowl)."""
        return self._raised_steps * E.CONTROL_DT

    def success(self) -> tuple[bool, float]:
        """The task's condition has held for its hold time, checked after every control step.
        lift_cube: the cube at least LIFT_M above its start (one that is knocked or thrown upward
        falls back first). cube_in_bowl: in_bowl()."""
        ok = self._raised_steps >= self.hold_steps
        return ok, 1.0 if ok else 0.0

    def provenance(self) -> dict:
        import os

        return {"embodiment": self.spec.name, "mujoco_version": mujoco.__version__,
                "mujoco_gl": os.environ.get("MUJOCO_GL"),
                "description_sha256": self.spec.arms[0].kinematics.description_sha256}

    def _start_video(self) -> None:
        """A fresh episode video in a temp file, its first frame the reset scene."""
        self._drop_video()
        if not self._render:
            return
        try:
            self._video = [_Mp4(w, h, 1.0 / E.CONTROL_DT) for _, _, w, h in VIDEO_VIEWS]
        except OSError:
            self._drop_video()
            return
        if self._video_renderer is None:
            self._video_renderer = [(camera, mujoco.Renderer(self.m, height=h, width=w))
                                    for _, camera, w, h in VIDEO_VIEWS]
        self._video_frame()

    def _video_frame(self) -> None:
        """One frame of every view, each into its own file."""
        if self._video is None:
            return
        try:
            for out, (camera, r) in zip(self._video, self._video_renderer):
                r.update_scene(self.d, camera=camera)
                out.write(r.render())
        except OSError:  # the encoder went away: no video rather than a failed episode
            self._drop_video()
            return
        self.video_frames += 1

    def save_video(self, path: str) -> bool:
        """Close this episode's videos and move them into place: the scene camera's at `path`
        (video_<k>.mp4), the others beside it as video_wrist_<k>.mp4 and video_<k>_viewport.mp4.
        False when there is no video."""
        videos, self._video = self._video, None
        if videos is None:
            return False
        ok = True
        for (tag, *_), v in zip(VIDEO_VIEWS, videos):
            if not v.close():
                v.discard()
                ok = False
                continue
            to = video_path(path, tag)
            shutil.move(v.path, to)
            os.chmod(to, 0o644)  # mkstemp made it owner-only, unlike the other result files
        return ok

    def _drop_video(self) -> None:
        videos, self._video = self._video, None
        for v in videos or ():
            v.discard()
        self.video_frames = 0

    def close(self) -> None:
        self._drop_video()
        self._close_renderers()
        self.task = self.episode = None

    def _close_renderers(self) -> None:
        r, self._renderer = self._renderer, None
        vr, self._video_renderer = self._video_renderer, None
        for x in (r, *(v for _, v in vr or ())):
            if x is not None:
                try:
                    x.close()
                except Exception:  # noqa: BLE001
                    pass


def make_adapter(*, task_set: str, cameras: str, seed: int | None) -> So101Adapter:
    """The AdapterFactory amp.robots.capgym.client expects of a simulator module."""
    return So101Adapter(task_set=task_set, seed=seed)
