"""The SO-101 as AMP sees it: 5 arm joints, one jaw, two cameras, a 6-number action.

Numbers marked MEASURED come from the pinned Menagerie model through the scripts named beside
them; PROVISIONAL ones are best guesses to settle once the simulator adapter runs (build steps
6 and 9); CHOSEN ones are this backend's own scene decisions.
"""

from __future__ import annotations

from amp.benchmarks import so101 as B
from amp.contracts.embodiment import (
    ActionSegment,
    ArmSpec,
    CameraSpec,
    DriveSpec,
    EmbodimentSpec,
    EndEffectorSpec,
    GripperSpec,
    Kinematics,
    WorkspaceSpec,
)
from amp.robots.so101 import frames as F
from amp.robots.so101 import gripper as G
from amp.robots.so101 import model as M

NAME, TASK_SET = B.EMBODIMENT, B.TASK_SET
ARM, HAND = "arm", "hand"
ROOT, FLANGE_LINK = M.ROOT, M.FLANGE
JOINTS = M.ARM_JOINTS

# MEASURED: the joint ranges in so101.xml (tests/so101/test_embodiment.py re-reads them).
Q_MIN = (-1.91986, -1.7453293, -1.69, -1.658063, -2.7438473)
Q_MAX = (1.91986, 1.7453293, 1.69, 1.658063, 2.8412063)

# CHOSEN: gripper pointing straight down, 0.20 m ahead of the base and 0.04 m above its plane.
# Found with AMP's own IK; the test checks the pose it gives.
Q_HOME = (0.0, -0.35, 0.63, 1.29, 0.0)

# MEASURED through the adapter (python -m amp.robots.so101.measure_drive): a joint trails a target
# moving at 1 rad/s by at most 0.002 rad; at 2 rad/s the motors' 2.94 N m force limit is reached
# and the elbow falls 0.39 rad behind. So plans move at up to 1 rad/s.
QD_MAX = (1.0,) * 5

CONTROL_DT = B.CONTROL_DT

# MEASURED through the adapter, which ramps each target across the control step: one step after a
# 0.05 rad target change a joint has covered 101-104 % of it, so the lag is close to none. (The
# bare Menagerie motors cover 130-143 %: they overshoot, which is why the adapter ramps.) AMP's
# model needs a positive lag; 0.010 s means 99.3 % per step, and the band spans 91.8-100 %.
TAU_S, TAU_BAND_S = 0.010, (0.005, 0.020)

# CHOSEN: the base stands on an 80 mm riser, so the table top is at z = -0.08 in the robot's frame.
# With the base on the table itself the gripper can point straight down only below z = +0.09,
# which leaves no room to lift; the riser gives a 0.16 m band for straight-down work.
TABLE_Z_M = -0.08
# x min, x max, y min, y max, z min, z max in the robot-root frame (x forward, y left, z up).
WORKSPACE_BOX = (-0.15, 0.50, -0.45, 0.45, -0.15, 0.45)
# x lo, x hi, |y|, table-search z lo, z hi, accepted z lo, z hi (perception/params.py).
TABLE_REGION = (0.08, 0.40, 0.25, TABLE_Z_M - 0.05, TABLE_Z_M + 0.05,
                TABLE_Z_M - 0.02, TABLE_Z_M + 0.02)

CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480
SCENE_CAMERA = "front"
WRIST_CAMERA, WRIST_CAMERA_LINK = "wrist_cam", "camera_mount"


def so101(description_sha256: str | None = None) -> EmbodimentSpec:
    """The SO-101's EmbodimentSpec.

    description_sha256 is the fingerprint of the /sim/robot description this spec goes with. It
    differs between MuJoCo versions, so it is never a constant: pass the one computed from the
    loaded model, or leave it None to compute it from the pinned model here."""
    sha = description_sha256 or M.robot_description()[2]
    arm = ArmSpec(name=ARM, joints=JOINTS, q_min=Q_MIN, q_max=Q_MAX, qd_max=QD_MAX,
                  q_home=Q_HOME, base_link=ROOT, flange_link=FLANGE_LINK,
                  kinematics=Kinematics("chain", sha))
    gripper = GripperSpec(kind="parallel_jaw", model="linear", stroke_m=G.STROKE_M,
                          max_width_m=G.MAX_WIDTH_M, closed_empty=G.CLOSED_EMPTY,
                          held_below=G.HELD_BELOW, finger_joints=(G.FINGER_JOINT,),
                          finger_open=G.FINGER_OPEN, finger_closed=G.FINGER_CLOSED)
    hand = EndEffectorSpec(name=HAND, arm=ARM, ee_link=F.EE_LINK, T_flange_ee=F.T_FLANGE_EE,
                           T_ee_tcp=F.T_EE_TCP, gripper=gripper, closing_axis=F.CLOSING_AXIS,
                           approach_axis=F.APPROACH_AXIS)
    cameras = (CameraSpec(SCENE_CAMERA, CAMERA_WIDTH, CAMERA_HEIGHT, mount="root", depth=True,
                          role="scene"),
               CameraSpec(WRIST_CAMERA, CAMERA_WIDTH, CAMERA_HEIGHT, mount=WRIST_CAMERA_LINK,
                          depth=True, role="wrist"))
    return EmbodimentSpec(
        name=NAME, arms=(arm,), end_effectors=(hand,), cameras=cameras,
        action=(ActionSegment("joint_pos_abs", ARM, len(JOINTS)),
                ActionSegment("gripper01", HAND, 1)),
        control_dt=CONTROL_DT,
        drive=DriveSpec(tau_s=TAU_S, tau_band_s=TAU_BAND_S),
        workspace=WorkspaceSpec(support="table", box=WORKSPACE_BOX, table_region=TABLE_REGION),
    )


EMBODIMENTS = {TASK_SET: so101}
