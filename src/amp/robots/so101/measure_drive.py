"""Measure how the SO-101's position motors follow a target in MuJoCo.

    python -m amp.robots.so101.measure_drive

AMP's executor models each joint as a first-order lag: after one control step of control_dt, the
joint has covered the fraction 1 - exp(-control_dt / tau) of a target change. This script steps
each arm joint's target by STEP_RAD from the home pose and reports that fraction and tau, plus the
fastest speed each joint reaches on a large step (a bound for qd_max).
"""

from __future__ import annotations

import json
import math

import mujoco
import numpy as np

from amp.robots.so101 import model as M

STEP_RAD = 0.05
BIG_STEP_RAD = 0.8
SETTLE_S = 2.0


def _hold(m, d, target: np.ndarray, seconds: float) -> None:
    d.ctrl[:len(target)] = target
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)


def _state(m, home, gripper_angle: float):
    d = mujoco.MjData(m)
    adr = [int(m.joint(j).qposadr[0]) for j in M.ARM_JOINTS]
    d.qpos[adr] = home
    d.qpos[int(m.joint(M.GRIPPER_JOINT).qposadr[0])] = gripper_angle
    target = np.array([*home, gripper_angle])
    _hold(m, d, target, SETTLE_S)
    return d, adr, target


def measure(home, control_dt: float, gripper_angle: float = 0.0) -> dict:
    m = M.load()
    home = np.asarray(home, dtype=np.float64)
    rows = []
    for k, name in enumerate(M.ARM_JOINTS):
        row = {"joint": name}
        for sign in (1.0, -1.0):
            d, adr, target = _state(m, home, gripper_angle)
            q0 = float(d.qpos[adr[k]])
            target[k] += sign * STEP_RAD
            _hold(m, d, target, control_dt)
            frac = (float(d.qpos[adr[k]]) - q0) / (target[k] - q0)
            _hold(m, d, target, SETTLE_S)
            row[f"fraction_{'up' if sign > 0 else 'down'}"] = frac
            row[f"hold_offset_{'up' if sign > 0 else 'down'}"] = abs(float(d.qpos[adr[k]])
                                                                     - target[k])
        d, adr, target = _state(m, home, gripper_angle)
        lo, hi = m.joint(name).range
        target[k] = float(np.clip(target[k] + (BIG_STEP_RAD if hi - target[k] > BIG_STEP_RAD
                                               else -BIG_STEP_RAD), lo, hi))
        d.ctrl[:len(target)] = target
        vmax = 0.0
        for _ in range(int(round(1.0 / m.opt.timestep))):
            mujoco.mj_step(m, d)
            vmax = max(vmax, abs(float(d.qvel[int(m.joint(name).dofadr[0])])))
        row["peak_speed_rad_s"] = vmax
        f = min(row["fraction_up"], row["fraction_down"])
        row["tau_s"] = -control_dt / math.log(1.0 - f) if 0.0 < f < 1.0 else None
        rows.append(row)
    return {"mujoco": mujoco.__version__, "control_dt": control_dt, "step_rad": STEP_RAD,
            "home": [float(x) for x in home], "joints": rows}


def main() -> int:
    from amp.robots.so101 import embodiment as E

    out = measure(E.Q_HOME, E.CONTROL_DT)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
