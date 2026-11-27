"""A scripted SO-101 episode, with no AMP servers and no model calls.

    python -m amp.robots.so101.demo [--task cube_in_bowl] [--episode 0] [--out DIR]

The script reads the cube's and the bowl's true poses from the simulator (an agent has to find
them in the cameras), plans straight-down poses with AMP's own IK and plays them through the
adapter. It is the proof that a task can be solved, and with --out it saves the episode video.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from amp.benchmarks.so101 import CUBE_IN_BOWL, TASKS
from amp.geometry.embodiment import Embodiment
from amp.link.robot import robot_payload
from amp.planning.candidates import solve_best
from amp.robots.so101 import embodiment as E
from amp.robots.so101.adapter import So101Adapter

ABOVE_M = 0.07     # how far above the cube the gripper travels: the held cube clears the rim
RELEASE_M = 0.045  # the gripper's height above the bowl's underside when it lets go
RETREAT_M = 0.11   # and where it waits afterwards


def top_down(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    """The pose of a gripper at (x, y, z) pointing straight down, closing axis turned by yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = (x, y, z)
    return T


class Script:
    """Joint-space moves on one adapter, planned by AMP's IK."""

    def __init__(self, sim: So101Adapter):
        desc, meshes = sim.robot_description()
        self.sim = sim
        self.tool = Embodiment(sim.spec, desc, robot_payload(desc, meshes)[1]).tool(E.HAND)
        self.grip = 0.0

    def q(self) -> np.ndarray:
        return np.array(self.sim.d.qpos[self.sim._qadr])

    def ik(self, xyz, yaws, seed):
        """Joint angles for a straight-down pose at xyz, at the first yaw that is reachable."""
        for yaw in yaws:
            sol = solve_best(top_down(*xyz, yaw), np.asarray(seed), self.tool)
            if sol.converged:
                return sol.q, yaw
        raise RuntimeError(f"no straight-down pose reaches {np.round(xyz, 3)}")

    def move(self, q_to, speed: float = 0.5) -> None:
        q = self.q()
        n = max(2, int(np.abs(q_to - q).max() / (speed * E.CONTROL_DT)) + 1)
        for i in range(1, n + 1):
            self.sim.apply([*(q + (q_to - q) * i / n), self.grip])
        self.wait(0.25)

    def jaw(self, grip: float, seconds: float = 1.0) -> None:
        q, start = self.q(), self.grip
        n = max(1, int(round(seconds / E.CONTROL_DT)))
        for i in range(1, n + 1):
            self.grip = start + (grip - start) * i / n
            self.sim.apply([*q, self.grip])
        self.wait(0.5)

    def wait(self, seconds: float) -> None:
        q = self.sim._target[:5]
        for _ in range(max(1, int(round(seconds / E.CONTROL_DT)))):
            self.sim.apply([*q, self.grip])


def solve(sim: So101Adapter) -> bool:
    """Play the loaded task's scripted solution on a freshly reset adapter; True on success."""
    d, s = sim.d, Script(sim)
    cube = d.xpos[sim._cube].copy()
    R = d.xmat[sim._cube].reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    yaws = (yaw, yaw + math.pi / 2, yaw - math.pi / 2, yaw + math.pi)
    q_above, yaw = s.ik((cube[0], cube[1], cube[2] + ABOVE_M), yaws, E.Q_HOME)
    q_at, _ = s.ik(cube, (yaw,), q_above)
    s.move(q_above)
    s.move(q_at, 0.3)
    s.jaw(1.0)
    s.move(q_above, 0.3)
    if sim.task == CUBE_IN_BOWL:
        bowl = d.xpos[sim._bowl].copy()
        spins = [k * math.pi / 6 for k in range(12)]
        q_over, spin = s.ik((bowl[0], bowl[1], cube[2] + ABOVE_M), spins, q_above)
        q_drop, _ = s.ik((bowl[0], bowl[1], bowl[2] + RELEASE_M), (spin,), q_over)
        q_away, _ = s.ik((bowl[0], bowl[1], bowl[2] + RETREAT_M), (spin,), q_drop)
        s.move(q_over)
        s.move(q_drop, 0.3)
        s.jaw(0.0)
        s.move(q_away, 0.3)
    for _ in range(sim.hold_steps + 5):
        if sim.success()[0]:
            break
        s.wait(E.CONTROL_DT)
    return sim.success()[0]


def run(task: str = CUBE_IN_BOWL, episode: int = 0, out: Path | None = None,
        render: bool | None = None) -> dict:
    sim = So101Adapter(render=out is not None if render is None else render)
    try:
        sim.load(task)
        sim.reset(episode)
        ok = solve(sim)
        video = None
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"{task}_{episode}.mp4"
            if sim.save_video(str(path)):
                video = str(path)
        return {"task": task, "episode": episode, "success": ok, "control_steps": sim.steps,
                "simulated_s": sim.steps * E.CONTROL_DT, "video": video}
    finally:
        sim.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m amp.robots.so101.demo", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default=CUBE_IN_BOWL, choices=sorted(TASKS))
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--out", type=Path, default=None, help="save the episode video here")
    args = p.parse_args(argv)
    result = run(args.task, args.episode, args.out)
    for k, v in result.items():
        print(f"{k}: {v}")
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
