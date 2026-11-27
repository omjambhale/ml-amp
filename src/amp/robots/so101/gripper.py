"""The SO-101 jaw as AMP's "linear" gripper: measured numbers, and reading <-> jaw angle.

AMP reads and commands a gripper as one number, 0 open .. 1 closed, and assumes the gap between
the pads is stroke * (1 - reading) (geometry/embodiment/tool.py). The SO-101 has one rotating
finger, so its gap is not proportional to the jaw angle (worst error 7.9 mm if it were
assumed so). The reading is therefore defined by the gap, through the measured table below, which
keeps AMP's formula exact.

Every MEASURED number comes from `python -m amp.robots.so101.measure_gripper` on the pinned
Menagerie model (MuJoCo 3.5.0; 4.0.1 gives the same values):

    jaw joint range        -0.174533 .. 1.745329 rad
    rests closed at        -0.174533 rad (motor held at its lowest command for 2 s)
    rests open at          1.745330 rad (motor held at its highest command for 2 s)
    pad gap, closed        1.73 mm (the model's pad shapes never touch)
    pad gap, open          111.49 mm
    fingertip gap, open    131.86 mm
    pad gap at 45 deg      67.30 mm

"Pad gap" is the smallest distance between the two jaws' pad shapes, the widest thing that fits.

Only the first 40 mm of the opening is declared to AMP (STROKE_M). AMP's planner pictures two
matching fingers that close evenly on the TCP (planning/jaw.py, LinearProfile). The SO-101's fixed
pad is 20 mm from the TCP (frames.py), so the two pads mirror each other about the TCP only at a
40 mm opening. Declared that way, the planner's finger boxes sit on the real fingers; declared
with the full 111 mm swing, the planner cannot build its gripper model at all.
"""

from __future__ import annotations

import numpy as np

FINGER_JOINT = "gripper"

# MEASURED
ANGLE_CLOSED = -0.17453
JAW_ANGLE_MAX = 1.74533
JAW_GAP_MAX_M = 0.11149
GAP_CLOSED_M = 0.00173
TABLE_ANGLE = (-0.17453, -0.07854, 0.01745, 0.11345, 0.20944, 0.30543, 0.40143,
              0.49742, 0.59341, 0.68941, 0.78540, 0.88139, 0.97738, 1.07338,
              1.16937, 1.26536, 1.36136, 1.45735, 1.55334, 1.64934, 1.74533)
TABLE_GAP_M = (0.00173, 0.00875, 0.01611, 0.02334, 0.03051, 0.03751, 0.04403,
              0.05005, 0.05602, 0.06185, 0.06730, 0.07260, 0.07773, 0.08268,
              0.08745, 0.09201, 0.09637, 0.10050, 0.10441, 0.10807, 0.11149)

# CHOSEN: the opening declared to AMP, twice the fixed pad's 20 mm distance from the TCP.
STROKE_M = 0.040
# DERIVED from the table: the jaw angle whose pad gap is STROKE_M. AMP's "open" (reading 0).
ANGLE_OPEN = 0.34209
# DERIVED: the reading of the empty closed jaw, 1 - GAP_CLOSED_M / STROKE_M.
CLOSED_EMPTY = 0.9568
# CHOSEN: 2 mm of clearance each side of the widest object offered to the grasp planner.
MAX_WIDTH_M = 0.036
# PROVISIONAL, to tune in build step 9: a reading below this, on a closed jaw, means something is
# held. The same 0.035 margin under CLOSED_EMPTY that Apple's robosuite Panda uses.
HELD_BELOW = 0.9218

FINGER_OPEN = (ANGLE_OPEN,)
FINGER_CLOSED = (ANGLE_CLOSED,)

_A, _G = np.array(TABLE_ANGLE), np.array(TABLE_GAP_M)


def gap_of_angle(angle) -> np.ndarray:
    """Pad gap (m) at a jaw angle (rad), over the jaw's whole swing."""
    return np.interp(angle, _A, _G)


def reading_of_angle(angle) -> np.ndarray:
    """AMP's 0 open .. 1 closed reading of a jaw angle: 1 - gap / stroke, 0 at ANGLE_OPEN and
    wider."""
    return np.clip(1.0 - gap_of_angle(angle) / STROKE_M, 0.0, 1.0)


def angle_of_reading(reading) -> np.ndarray:
    """The jaw angle (rad) whose gap a 0 open .. 1 closed command asks for."""
    want = STROKE_M * (1.0 - np.clip(reading, 0.0, 1.0))
    return np.interp(want, _G, _A)
