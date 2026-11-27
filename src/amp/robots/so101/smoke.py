"""A stand-alone check of the SO-101 simulator, with no AMP servers and no model calls.

    python -m amp.robots.so101.smoke [--out DIR]

Resets the scene, holds the home pose for 200 control steps, renders both cameras, and packs the
frame the way AMP's link client does. With --out it also saves the camera images as PNG and the
episode video (hero and wrist views side by side, one frame per control step) as video_0.mp4.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from amp.robots.capgym.client import pack_frame, rig
from amp.robots.so101 import embodiment as E
from amp.robots.so101.adapter import LIFT_CUBE, So101Adapter

HOLD_STEPS = 200


def run(out: Path | None = None, render: bool = True) -> dict:
    a = So101Adapter(render=render)
    try:
        a.load(LIFT_CUBE)
        a.reset(0)
        home = np.array([*E.Q_HOME, 0.0])
        t0 = time.perf_counter()
        for _ in range(HOLD_STEPS):
            a.apply(home)
        step_s = (time.perf_counter() - t0) / HOLD_STEPS
        t0 = time.perf_counter()
        frame = a.observe()
        observe_s = time.perf_counter() - t0
        header, blobs, _ = pack_frame(
            frame, episode=0, step=a.steps, control_dt=a.control_dt(), max_steps=a.horizon(),
            instruction=a.tasks()[0]["instruction"], task=LIFT_CUBE,
            cameras=rig("", a.spec), dof=a.spec.dof, spec=a.spec)
        frames = a.video_frames
        video = None
        if out is not None:
            from PIL import Image

            out.mkdir(parents=True, exist_ok=True)
            if a.save_video(str(out / "video_0.mp4")):
                video = str(out / "video_0.mp4")
            for name, cam in frame.cameras.items():
                Image.fromarray(cam.rgb).save(out / f"{name}_rgb.png")
                near = np.clip(cam.depth, 0.0, 1.2) / 1.2
                Image.fromarray((255 * (1.0 - near)).astype(np.uint8)).save(
                    out / f"{name}_depth.png")
        return {
            "home_error_rad": float(np.abs(frame.q - np.array(E.Q_HOME)).max()),
            "cube_moved_m": abs(a.cube_height()),
            "gripper_reading": frame.grippers[E.HAND],
            "cameras": {n: list(c.rgb.shape) for n, c in frame.cameras.items()},
            "packed_blobs": len(blobs),
            "packed_cameras": sorted(header["cameras"]),
            "physics_ms_per_control_step": 1e3 * step_s,
            "observe_ms": 1e3 * observe_s,
            "rendered": render,
            "video_frames": frames,
            "video": video,
        }
    finally:
        a.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m amp.robots.so101.smoke", description=__doc__)
    p.add_argument("--out", type=Path, default=None, help="save camera PNGs and video_0.mp4 here")
    p.add_argument("--no-render", action="store_true", help="skip the camera renders")
    args = p.parse_args(argv)
    for k, v in run(args.out, render=not args.no_render).items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
