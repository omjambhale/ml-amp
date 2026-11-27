"""Measure how the SO-101 follows joint targets through the adapter, one control step at a time.

    python -m amp.robots.so101.measure_drive

AMP's executor models each joint as a first-order lag: after one control step of control_dt, the
joint has covered the fraction 1 - exp(-control_dt / tau) of a target change (DriveSpec.tau_s).
This script sends targets through So101Adapter.apply, the way AMP does, and reports:

- fraction: how much of a small target step a joint has covered after one control step;
- raw_fraction: the same without the adapter's ramp (the bare Menagerie motor), for comparison;
- lag at speed: how far a joint trails a target moving steadily at a given speed.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from amp.robots.so101 import embodiment as E
from amp.robots.so101 import gripper as G
from amp.robots.so101.adapter import LIFT_CUBE, So101Adapter

STEP_RAD = 0.05
SPEEDS_RAD_S = (0.5, 1.0, 2.0)
RUN_STEPS = 8


def _fresh() -> So101Adapter:
    a = So101Adapter(render=False)
    a.load(LIFT_CUBE)
    a.reset(0)
    return a


def _raw_fraction(k: int) -> float:
    """One control step after a sudden target jump on the bare motor (no ramp)."""
    a = _fresh()
    q0 = float(a.d.qpos[a._qadr[k]])
    target = np.array([*E.Q_HOME, G.ANGLE_OPEN])
    target[k] += STEP_RAD
    a.d.ctrl[a._act] = target
    for _ in range(a.substeps):
        mujoco.mj_step(a.m, a.d)
    return (float(a.d.qpos[a._qadr[k]]) - q0) / STEP_RAD


def measure() -> dict:
    rows = []
    for k, name in enumerate(E.JOINTS):
        row = {"joint": name, "raw_fraction": _raw_fraction(k)}
        for sign, key in ((1.0, "fraction_up"), (-1.0, "fraction_down")):
            a = _fresh()
            q0 = float(a.d.qpos[a._qadr[k]])
            act = np.array([*E.Q_HOME, 0.0])
            act[k] += sign * STEP_RAD
            a.apply(act)
            row[key] = (float(a.d.qpos[a._qadr[k]]) - q0) / (sign * STEP_RAD)
        for speed in SPEEDS_RAD_S:
            a = _fresh()
            act = np.array([*E.Q_HOME, 0.0])
            direction = 1.0 if E.Q_MAX[k] - E.Q_HOME[k] > RUN_STEPS * speed * E.CONTROL_DT + 0.1 \
                else -1.0
            worst = 0.0
            for _ in range(RUN_STEPS):
                act[k] += direction * speed * E.CONTROL_DT
                a.apply(act)
                worst = max(worst, abs(float(a.d.qpos[a._qadr[k]]) - act[k]))
            row[f"worst_lag_rad_at_{speed}_rad_s"] = float(worst)
        rows.append(row)
    return {"mujoco": mujoco.__version__, "control_dt": E.CONTROL_DT, "step_rad": STEP_RAD,
            "joints": rows}


def main() -> int:
    out = measure()
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
