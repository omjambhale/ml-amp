"""I2 smoke test: the SO-101 in RoboLab's BananaInBowl scene, headless, no agent and no model.

Loads the scene with the SO-101, moves each joint in turn, opens and closes the jaw, and saves the
front and wrist camera images. Prints the joint tracking error and where the banana and bowl lie
in the robot's frame (reach check, docs/so101.md, section 6).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src external/robolab/.venv/bin/python \
        -m amp.robots.so101.isaac.smoke --out /tmp/so101_isaac
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

TASK = "BananaInBowlTask"
SWING = 0.3          # rad each joint swings about home
STEPS_PER_JOINT = 40  # 2 s at 20 Hz


def main() -> int:
    import cv2  # noqa: F401  before isaaclab, as RoboLab's examples do
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("/tmp/so101_isaac"))
    AppLauncher.add_app_launcher_args(ap)
    args, _ = ap.parse_known_args()
    args.headless, args.enable_cameras = True, True
    app = AppLauncher(args).app
    code = 1
    try:
        code = run(args.out, args.device)
    except Exception:
        traceback.print_exc()
    finally:
        sys.stdout.flush()
    # Kit 5.0 often hangs or segfaults in app.close() on this headless setup, after the work is
    # done; everything is saved by now, so leave without it.
    import os
    os._exit(code)


def save(obs, out: Path, tag: str) -> list[str]:
    import cv2
    import numpy as np
    saved = []
    for name, value in obs["image_obs"].items():
        img = value[0].detach().cpu().numpy()
        if img.ndim == 3 and img.shape[-1] in (3, 4):
            p = out / f"{tag}_{name}.png"
            cv2.imwrite(str(p), cv2.cvtColor(img[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR))
            saved.append(str(p))
    return saved


def run(out: Path, device: str) -> int:
    import torch
    from robolab.core.environments.factory import get_envs
    from robolab.core.environments.runtime import create_env

    from amp.robots.so101 import embodiment as E
    from amp.robots.so101.isaac.registration import register_so101_envs
    from amp.robots.so101.isaac.robot_cfg import ALL_JOINTS, BASE_POS

    out.mkdir(parents=True, exist_ok=True)
    register_so101_envs(task=TASK)
    name = [n for n in get_envs(task=TASK) if n.endswith("So101")][0]
    env, env_cfg = create_env(name, device=device, num_envs=1, use_fabric=True)
    report: dict = {"env": name, "control_dt": env_cfg.sim.dt * env_cfg.decimation}
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        report["joints"] = list(robot.data.joint_names)
        report["bodies"] = list(robot.data.body_names)
        report["action_dim"] = int(env.action_manager.total_action_dim)
        origin = env.scene.env_origins[0, :3]
        for obj in ("banana", "bowl"):
            p = (env.scene[obj].data.root_pos_w[0, :3] - origin).tolist()
            rel = [p[i] - BASE_POS[i] for i in range(3)]
            report[obj] = {"env_xyz": [round(v, 3) for v in p],
                           "robot_xyz": [round(v, 3) for v in rel],
                           "radius_m": round(math.hypot(rel[0], rel[1]), 3)}
        report["images_start"] = save(obs, out, "start")
        idx = [robot.data.joint_names.index(j) for j in ALL_JOINTS]
        home = torch.tensor([*E.Q_HOME, 0.34209], device=env.device)
        errors = {}
        for j, joint in enumerate(ALL_JOINTS):
            worst = 0.0
            for k in range(STEPS_PER_JOINT):
                target = home.clone()
                if joint == "gripper":   # jaw: open wide, then close
                    target[j] = 1.2 if k < STEPS_PER_JOINT // 2 else -0.17
                else:
                    target[j] += SWING * math.sin(2 * math.pi * k / STEPS_PER_JOINT)
                obs, *_ = env.step(target.unsqueeze(0))
                if k == STEPS_PER_JOINT // 4 and j == 1:
                    report["images_moving"] = save(obs, out, "moving")
                if k in (STEPS_PER_JOINT // 2 - 1, STEPS_PER_JOINT - 1) or joint != "gripper":
                    q = robot.data.joint_pos[0, idx]
                    worst = max(worst, float(abs(q[j] - target[j])))
            errors[joint] = round(worst, 4)
        report["max_tracking_error_rad"] = errors
        report["images_end"] = save(obs, out, "end")
        report["finite"] = bool(torch.isfinite(robot.data.joint_pos).all())
    finally:
        env.close()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("SMOKE_REPORT " + json.dumps(report), flush=True)
    return 0 if report.get("finite") else 1


if __name__ == "__main__":
    raise SystemExit(main())
