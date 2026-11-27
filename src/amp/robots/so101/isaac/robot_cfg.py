"""Kit-side: the SO-101 as a RoboLab robot (after robolab/robots/kinova_gen3.py).

Import only inside Kit (RoboLab's Python, after AppLauncher). Placement, riser and cameras follow
docs/so101.md, section 6. The action is 6 absolute joint targets in radians: the 5 arm
joints and the jaw angle; AMP's 0..1 gripper reading is turned into the jaw angle on AMP's side
(amp.robots.so101.gripper), so this env never sees a binary open/close.
"""

from __future__ import annotations

import math

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg
from isaaclab.utils import configclass

from amp.robots.so101 import embodiment as E
from amp.robots.so101 import scene as S
from amp.robots.so101.isaac.asset import usd_path
from amp.robots.so101.isaac.placement import BASE_POS, RISER_POS, RISER_SIZE, to_env

ARM_JOINT_NAMES = list(E.JOINTS)
JAW_JOINT = "gripper"
ALL_JOINTS = [*ARM_JOINT_NAMES, JAW_JOINT]
LINK = "{ENV_REGEX_NS}/robot/base"          # the converted USD keeps links under /<robot>/base/
EE_LINK = "gripper"                          # the flange body (embodiment.FLANGE_LINK)

# MEASURED in the Menagerie MJCF (class sts3215): position kp, kv, force range; joint damping,
# friction loss, armature. The friction loss is not passed on: PhysX's joint friction is a
# coefficient on the joint's constraint force, not a torque, and 0.052 N m is negligible anyway.
KP, KV, EFFORT = 998.22, 2.731, 2.94
JOINT_DAMPING, FRICTION, ARMATURE = 0.60, 0.052, 0.028

CAM_W, CAM_H = E.CAMERA_WIDTH, E.CAMERA_HEIGHT
H_APERTURE = 20.955


def pinhole(fovy_deg: float) -> sim_utils.PinholeCameraCfg:
    """A pinhole with MuJoCo's vertical field of view at CAM_W x CAM_H."""
    v_ap = H_APERTURE * CAM_H / CAM_W
    f = 0.5 * v_ap / math.tan(math.radians(fovy_deg) / 2)
    return sim_utils.PinholeCameraCfg(focal_length=f, focus_distance=400.0,
                                      horizontal_aperture=H_APERTURE, vertical_aperture=v_ap,
                                      clipping_range=(0.01, 20.0))


FRONT_POS = to_env(S.FRONT_CAMERA_POS)
FRONT_ROT = tuple(float(x) for x in S.look_at_quat(FRONT_POS, to_env(S.FRONT_CAMERA_LOOKAT)))

_WRIST_CAM = TiledCameraCfg(
    prim_path=f"{LINK}/camera_mount/{E.WRIST_CAMERA}",
    height=CAM_H, width=CAM_W, data_types=["rgb", "depth"],
    spawn=pinhole(61.0),
    # MEASURED: the MJCF's wrist_cam on camera_mount (MuJoCo cameras look along -z, y up: opengl).
    offset=TiledCameraCfg.OffsetCfg(pos=(-0.00296, 0.05436, -0.05310),
                                    rot=(0.958280, -0.285792, -0.001556, 0.004547),
                                    convention="opengl"),
)


@configclass
class So101Cfg:
    """Fixed-base SO-101 on its riser, joint-position control."""

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path()),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                                                         max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=16,
                solver_velocity_iteration_count=4, fix_root_link=True),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=BASE_POS, rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={**dict(zip(ARM_JOINT_NAMES, E.Q_HOME)), JAW_JOINT: 0.34209},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=1.0,
        actuators={
            "sts3215": ImplicitActuatorCfg(
                joint_names_expr=ALL_JOINTS, effort_limit_sim=EFFORT, velocity_limit_sim=6.0,
                stiffness=KP, damping=KV + JOINT_DAMPING, armature=ARMATURE),
        },
    )

    riser = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/so101_riser",
        spawn=sim_utils.CuboidCfg(
            size=RISER_SIZE, collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.12, 0.14))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=RISER_POS),
    )

    wrist_cam = _WRIST_CAM

    frames = FrameTransformerCfg(
        prim_path=f"{LINK}/base",
        debug_vis=False,
        target_frames=[FrameTransformerCfg.FrameCfg(prim_path=f"{LINK}/{EE_LINK}",
                                                    name="ee_frame")],
    )


So101Cfg.table_fixture = None          # its own riser, no Franka pedestal
So101Cfg.ee_recorder_bodies = {"ee_pose": EE_LINK}


@configclass
class FrontCameraCfg:
    """The scene camera: the MuJoCo backend's `front` pose, moved with the base."""

    front = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/front",
        height=CAM_H, width=CAM_W, data_types=["rgb", "depth"],
        spawn=pinhole(S.FRONT_CAMERA_FOVY),
        offset=TiledCameraCfg.OffsetCfg(pos=FRONT_POS, rot=FRONT_ROT, convention="opengl"),
    )


@configclass
class So101WristCameraCfg:
    """Exposes the robot-mounted camera as an observation (the robot cfg spawns it)."""

    wrist_cam = _WRIST_CAM


def _joint_pos(env: ManagerBasedRLEnv, names, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    idx = [robot.data.joint_names.index(n) for n in names]
    return robot.data.joint_pos[:, idx]


def arm_joint_pos(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    return _joint_pos(env, ARM_JOINT_NAMES, asset_cfg)


def jaw_angle(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """The jaw angle in radians (not RoboLab's 0..1): AMP's side maps it to its reading."""
    return _joint_pos(env, [JAW_JOINT], asset_cfg)


def ee_pos(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("frames")):
    """The flange position in the robot-root frame."""
    return env.scene[asset_cfg.name].data.target_pos_source[:, 0, :]


def ee_quat(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("frames")):
    return env.scene[asset_cfg.name].data.target_quat_source[:, 0, :]


@configclass
class So101ProprioceptionObservationCfg(ObsGroup):
    arm_joint_pos = ObsTerm(func=arm_joint_pos)
    gripper_pos = ObsTerm(func=jaw_angle)
    ee_pos = ObsTerm(func=ee_pos)
    ee_quat = ObsTerm(func=ee_quat)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class So101JointPositionActionCfg:
    joints = mdp.JointPositionActionCfg(asset_name="robot", joint_names=ALL_JOINTS,
                                        preserve_order=True, use_default_offset=False)


contact_gripper = {"gripper": f"{LINK}/moving_jaw_so101_v1"}
