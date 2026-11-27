"""I2 (robot only): the converted SO-101 in a plain Isaac Lab scene, headless, no RoboLab assets.

A table top at z = 0, the robot on its riser, the front and wrist cameras, and a yellow box where
RoboLab puts the banana. Moves each joint in turn, opens and closes the jaw, saves camera images
and prints the joint tracking error. Needs no git-lfs files (smoke.py needs RoboLab's scene).

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src external/robolab/.venv/bin/python \
        -m amp.robots.so101.isaac.robot_smoke --out /tmp/so101_isaac_robot
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

SWING = 0.3
STEPS_PER_JOINT = 40
PHYSICS_DT, DECIMATION = 1 / 120, 6


def _say(msg: str) -> None:
    print(f"[robot_smoke] {msg}", flush=True)


def main() -> int:
    import faulthandler
    faulthandler.dump_traceback_later(240, repeat=True)   # where it is, if it stalls
    import cv2  # noqa: F401
    from isaaclab.app import AppLauncher

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("/tmp/so101_isaac_robot"))
    ap.add_argument("--no-cameras", action="store_true",
                    help="physics only: no RTX renderer (it needs libGLU.so.1, libglu1-mesa)")
    AppLauncher.add_app_launcher_args(ap)
    args, _ = ap.parse_known_args()
    cameras = not args.no_cameras
    args.headless, args.enable_cameras = True, cameras
    app = AppLauncher(args).app
    _say("kit up")
    code = 1
    try:
        code = run(args.out, args.device, cameras)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    finally:
        sys.stdout.flush()
    # Kit 5.0 often hangs or segfaults in app.close() on this headless setup, after the work is
    # done; the report is already printed and saved, so leave without it.
    import os
    os._exit(code)


def run(out: Path, device: str, cameras: bool = True) -> int:
    import cv2
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass

    from amp.robots.so101 import embodiment as E
    from amp.robots.so101 import gripper as G
    from amp.robots.so101.isaac import robot_cfg as R

    rc, fc = R.So101Cfg(), R.FrontCameraCfg()
    # Visual materials go through the MDL library, which needs libGLU like the renderer: the
    # physics-only run leaves them out (it renders nothing anyway).
    look = (lambda rgb: sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)) if cameras else \
        (lambda rgb: None)
    if not cameras:
        rc.riser.spawn.visual_material = None

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        table = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/table",
            spawn=sim_utils.CuboidCfg(
                size=(1.2, 1.2, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=look((0.55, 0.38, 0.22))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.4, 0.0, -0.02)))
        banana_stand_in = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/banana_stand_in",
            spawn=sim_utils.CuboidCfg(
                size=(0.036, 0.15, 0.036),
                visual_material=look((0.95, 0.85, 0.2))),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, 0.19, 0.018)))
        robot = rc.robot
        riser = rc.riser
        if cameras:
            wrist_cam = rc.wrist_cam
            front = fc.front

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device=device,
                                                              render_interval=DECIMATION))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=2.0))
    _say("scene built")
    sim.reset()
    scene.reset()             # writes the cfg's root pose and home joints into the sim
    _say("sim reset")
    robot = scene["robot"]
    report = {"joints": list(robot.data.joint_names), "bodies": list(robot.data.body_names)}
    idx = [robot.data.joint_names.index(j) for j in R.ALL_JOINTS]
    out.mkdir(parents=True, exist_ok=True)

    def step(target):
        q = robot.data.joint_pos.clone()
        q[0, idx] = target
        robot.set_joint_position_target(q)
        for _ in range(DECIMATION):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(PHYSICS_DT)
        if cameras:
            sim.render()
            scene.update(0.0)

    def save(tag):
        if not cameras:
            return
        for cam in ("front", "wrist_cam"):
            d = scene[cam].data.output
            rgb = d["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
            cv2.imwrite(str(out / f"{tag}_{cam}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            dep = d["depth"][0].cpu().numpy().reshape(rgb.shape[:2])
            fin = dep[np.isfinite(dep) & (dep > 0)]
            report[f"{tag}_{cam}_depth_m"] = [round(float(fin.min()), 3),
                                              round(float(fin.max()), 3)] if fin.size else None
            report[f"{tag}_{cam}_rgb_mean"] = round(float(rgb.mean()), 1)

    home = torch.tensor([*E.Q_HOME, G.ANGLE_OPEN], device=sim.device)
    for _ in range(40):          # 2 s at the home pose
        step(home)
    _say("settled at home")
    report["settle_error_rad"] = {j: round(float(robot.data.joint_pos[0, i] - home[k]), 4)
                                  for k, (j, i) in enumerate(zip(R.ALL_JOINTS, idx))}
    b = robot.data.body_names.index("base")
    report["base_pos_env"] = [round(float(v), 3) for v in
                              (robot.data.body_pos_w[0, b] - scene.env_origins[0])]
    save("home")
    errors = {}
    for j, joint in enumerate(R.ALL_JOINTS):
        worst = 0.0
        for k in range(STEPS_PER_JOINT):
            target = home.clone()
            if joint == "gripper":
                target[j] = 1.2 if k < STEPS_PER_JOINT // 2 else -0.17
            else:
                target[j] += SWING * math.sin(2 * math.pi * k / STEPS_PER_JOINT)
            step(target)
            if j == 1 and k == STEPS_PER_JOINT // 4:
                save("moving")
            if joint != "gripper" or k in (STEPS_PER_JOINT // 2 - 1, STEPS_PER_JOINT - 1):
                worst = max(worst, float(abs(robot.data.joint_pos[0, idx[j]] - target[j])))
        errors[joint] = round(worst, 4)
    report["max_tracking_error_rad"] = errors
    # the camera's pose and K as AMP's adapter will read them
    if cameras:
        c = scene["front"].data
        report["front_pos_w"] = [round(float(v), 3) for v in c.pos_w[0]]
        report["front_K"] = [[round(float(v), 1) for v in row] for row in c.intrinsic_matrices[0]]
    # the flange's height above the tabletop at home: the riser must put it where the MuJoCo arm is
    b = robot.data.body_names.index("gripper")
    report["flange_pos_env"] = [round(float(v), 3) for v in
                                (robot.data.body_pos_w[0, b] - scene.env_origins[0])]
    report["finite"] = bool(torch.isfinite(robot.data.joint_pos).all())
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("ROBOT_SMOKE " + json.dumps(report), flush=True)
    return 0 if report["finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
