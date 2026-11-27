"""Kit-side: register RoboLab tasks with the SO-101 (after RoboLab's Kinova registration)."""

from __future__ import annotations

ENV_POSTFIX = "So101"
SCENE_CAMERA_TERM = "front"
CONTROL_DECIMATION = 6              # 1/120 s physics x 6 = 0.05 s, the MuJoCo backend's CONTROL_DT


def register_so101_envs(task=None, task_dirs=None) -> None:
    from robolab.constants import DEFAULT_TASK_SUBFOLDERS, TASK_DIR
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.observations.observation_utils import (
        generate_image_obs_from_cameras,
        generate_obs_cfg,
    )
    from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
    from robolab.variations.lighting import SphereLightCfg

    from amp.robots.so101.isaac.robot_cfg import (
        FrontCameraCfg,
        So101Cfg,
        So101JointPositionActionCfg,
        So101ProprioceptionObservationCfg,
        So101WristCameraCfg,
        contact_gripper,
    )

    ImageObsCfg = generate_image_obs_from_cameras([FrontCameraCfg, So101WristCameraCfg])
    ObservationCfg = generate_obs_cfg({"image_obs": ImageObsCfg(),
                                       "proprio_obs": So101ProprioceptionObservationCfg()})
    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        task_subdirs=DEFAULT_TASK_SUBFOLDERS if task_dirs is None else task_dirs,
        tasks=task,
        pattern="*.py",
        env_postfix=ENV_POSTFIX,
        observations_cfg=ObservationCfg(),
        actions_cfg=So101JointPositionActionCfg(),
        robot_cfg=So101Cfg,
        camera_cfg=[FrontCameraCfg],          # the wrist camera comes with So101Cfg
        lighting_cfg=SphereLightCfg,
        background_cfg=HomeOfficeBackgroundCfg,
        contact_gripper=contact_gripper,
        dt=1 / 120,
        render_interval=CONTROL_DECIMATION,
        decimation=CONTROL_DECIMATION,
        seed=1,
    )
