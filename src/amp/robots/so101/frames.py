"""Where the SO-101's tool centre point (TCP) is, in the axes AMP's grasp planner needs.

AMP plans with a TCP whose z axis is the approach (pointing out of the gripper, away from the
wrist) and whose x or y axis is the closing direction (planning/jaw.py, canonical_rotation).

Measured on the pinned Menagerie model, in the frame of the `gripper` body (the arm's flange):

    wrist_roll axis        +z, through the body origin
    fingers point along    -z (fingertips near z = -0.101)
    jaw hinge axis         -y, so the jaw opens and closes along x
    fixed fingertip        x = -0.0081 (it never moves)
    moving fingertip       x = -0.0052 closed .. +0.0991 open
    `gripperframe` site    at (0.012, -0.000218, -0.098127); its x is the approach, its z closes

So the site sits at the right point but with the wrong axes for AMP. The TCP here keeps the
site's position and turns the axes: TCP z = body -z (approach), TCP x = body +x (closing).

Two things follow from the gripper having one fixed finger:
- The TCP is 12 mm off the wrist_roll axis, so rolling the wrist swings the TCP on a 12 mm circle.
- The fixed pad is 20 mm from the TCP. The pads are centred on the TCP only at a 37 mm opening;
  an object centred on the TCP fits only if it is at most 40 mm wide (gripper.MAX_WIDTH_M).
"""

from __future__ import annotations

EE_LINK = "gripper"
CLOSING_AXIS, APPROACH_AXIS = "x", "z"

# The flange is the end-effector link itself.
T_FLANGE_EE = (1.0, 0.0, 0.0, 0.0,
               0.0, 1.0, 0.0, 0.0,
               0.0, 0.0, 1.0, 0.0,
               0.0, 0.0, 0.0, 1.0)

# MEASURED position (the Menagerie `gripperframe` site), axes turned half a turn about body x.
TCP_POS = (0.012, -0.000218, -0.098127)
T_EE_TCP = (1.0, 0.0, 0.0, TCP_POS[0],
            0.0, -1.0, 0.0, TCP_POS[1],
            0.0, 0.0, -1.0, TCP_POS[2],
            0.0, 0.0, 0.0, 1.0)

# MEASURED, in the TCP frame.
ROLL_AXIS_OFFSET_M = 0.012
FIXED_PAD_X_M = -0.0201
