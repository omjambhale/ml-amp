"""The SO-101's table scene, built in memory on top of the pinned Menagerie robot file.

Nothing is written into external/mujoco_menagerie: the robot file is loaded as it is and the
table, the riser under the base, a cube and a fixed camera are added through MuJoCo's MjSpec.
build(bowl=True) also adds a bowl; without it the scene is the one lift_cube has always had.
The robot's `base` body stays at the world origin, so the world frame is the robot-root frame.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from amp.robots.so101 import embodiment as E
from amp.robots.so101 import model as M

CUBE = "cube"
CUBE_HALF_M = 0.015
CUBE_MASS_KG = 0.03
BOWL = "bowl"
# CHOSEN: a shallow bowl the 30 mm cube drops into with room to spare. MuJoCo's basic shapes are
# solid, so the hollow is built from a disc and a ring of slanted plates. The bowl's frame is the
# centre of its underside.
BOWL_BASE_R, BOWL_RIM_R, BOWL_HEIGHT_M = 0.035, 0.055, 0.030
BOWL_THICKNESS_M = 0.004
BOWL_PLATES = 32
BOWL_MASS_KG = 0.3
TABLE_HALF =(0.45, 0.45, 0.02)
TABLE_CENTRE_X = 0.20
RISER_HALF = (0.07, 0.06)
RISER_CENTRE_X = 0.01
# CHOSEN: in front of the robot and to its right, looking back at the middle of the table.
FRONT_CAMERA_POS = (0.62, -0.38, 0.30)
FRONT_CAMERA_LOOKAT = (0.18, 0.0, E.TABLE_Z_M + 0.03)
FRONT_CAMERA_FOVY = 55.0
# CHOSEN: the "hero" camera, a three-quarter view for the episode video only. It is in the scene
# but not in the robot's camera list (embodiment.py), so the agent never receives it.
HERO_CAMERA = "hero"
HERO_WIDTH, HERO_HEIGHT = 1280, 720
HERO_CAMERA_POS = (0.74, -0.60, 0.40)
HERO_CAMERA_LOOKAT = (0.15, 0.01, 0.0)
HERO_CAMERA_FOVY = 34.0
FLOOR_Z_M = E.TABLE_Z_M - 0.74   # CHOSEN: a table of ordinary height
WOOD_PX, WOOD_PLANKS = 1024, 6


def look_at_quat(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """The wxyz quaternion of a MuJoCo camera (it looks along -z, y up) at pos facing target."""
    z = np.asarray(pos, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(np.asarray(up, dtype=np.float64), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.stack([x, y, z], axis=1).reshape(-1))
    return quat


def wood_pixels(n: int = WOOD_PX) -> np.ndarray:
    """An n x n RGB wood-grain image, computed here: no image file is used. The grain runs
    along the first axis; it is the same image every time (fixed random seed)."""
    rng = np.random.default_rng(0)
    u, v = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n), indexing="ij")
    plank = np.minimum((v * WOOD_PLANKS).astype(int), WOOD_PLANKS - 1)
    across = v * WOOD_PLANKS - plank                                   # 0 .. 1 over one plank
    shift, tone = rng.uniform(0, 1, WOOD_PLANKS)[plank], rng.uniform(-1, 1, WOOD_PLANKS)[plank]
    wave = 0.06 * np.sin(2 * np.pi * (1.5 * u + shift)) + 0.02 * np.sin(2 * np.pi * (5 * u + shift))
    bands = 0.5 + 0.5 * np.sin(2 * np.pi * (5.0 * (across + wave) + shift))  # growth bands
    lines = np.convolve(rng.normal(size=n), np.ones(3) / 3, "same")   # fine lines along the grain
    lines = (lines - lines.min()) / np.ptp(lines)
    k = 0.30 * bands + 0.30 * lines[None, :] + 0.12 * tone + 0.15
    k = np.where((across < 0.012) | (across > 0.988), 0.95, k)        # the seams between planks
    light, dark = np.array([0.80, 0.62, 0.42]), np.array([0.50, 0.34, 0.20])
    return np.round(255 * (light + (dark - light) * np.clip(k, 0, 1)[..., None])).astype(np.uint8)


def _add_look(spec) -> None:
    """The scene's looks: wood, a floor, a pale backdrop and soft light with shadows. All of it
    is MuJoCo's built-in textures or computed here; nothing here touches the physics the arm,
    the cube or the bowl feel (the floor and the table legs are far below the table top)."""
    tex, role = mujoco.mjtTexture, mujoco.mjtTextureRole.mjTEXROLE_RGB
    built = mujoco.mjtBuiltin
    spec.add_texture(name="sky", type=tex.mjTEXTURE_SKYBOX, builtin=built.mjBUILTIN_GRADIENT,
                     rgb1=[0.93, 0.94, 0.96], rgb2=[0.70, 0.73, 0.78], width=512, height=3072)
    grain = spec.add_texture(name="wood", type=tex.mjTEXTURE_2D, width=WOOD_PX, height=WOOD_PX,
                             nchannel=3)
    grain.data = wood_pixels().tobytes()
    spec.add_texture(name="floor", type=tex.mjTEXTURE_2D, builtin=built.mjBUILTIN_CHECKER,
                     rgb1=[0.60, 0.61, 0.63], rgb2=[0.575, 0.585, 0.605], width=512, height=512)
    wood = spec.add_material(name="wood", texrepeat=[1.0, 1.0], specular=0.25, shininess=0.4,
                             reflectance=0.03)
    wood.textures[role] = "wood"
    floor = spec.add_material(name="floor", texrepeat=[4.0, 4.0], texuniform=True,
                              specular=0.1, shininess=0.1, reflectance=0.08)
    floor.textures[role] = "floor"
    spec.visual.quality.shadowsize = 4096
    spec.visual.headlight.ambient = [0.36, 0.36, 0.38]
    spec.visual.headlight.diffuse = [0.18, 0.18, 0.18]
    spec.visual.headlight.specular = [0.0, 0.0, 0.0]
    world = spec.worldbody
    # A key light high on one side throws the shadows; a weaker fill from the other side softens
    # them and throws none.
    world.add_light(name="key", pos=[0.55, -0.55, 1.3], dir=[-0.30, 0.42, -0.86],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True,
                    diffuse=[0.62, 0.61, 0.58], specular=[0.25, 0.25, 0.25])
    world.add_light(name="fill", pos=[-0.4, 0.8, 1.0], dir=[0.35, -0.55, -0.76],
                    type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False,
                    diffuse=[0.22, 0.23, 0.26], specular=[0.0, 0.0, 0.0])
    box, top = mujoco.mjtGeom.mjGEOM_BOX, E.TABLE_Z_M - 2 * TABLE_HALF[2]
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05],
                   pos=[TABLE_CENTRE_X, 0.0, FLOOR_Z_M], material="floor")
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        world.add_geom(name=f"table_leg{i}", type=box,
                       size=[0.025, 0.025, 0.5 * (top - FLOOR_Z_M)],
                       pos=[TABLE_CENTRE_X + sx * (TABLE_HALF[0] - 0.05),
                            sy * (TABLE_HALF[1] - 0.05), 0.5 * (top + FLOOR_Z_M)],
                       rgba=[0.50, 0.35, 0.21, 1.0], contype=0, conaffinity=0)
    world.add_camera(name=HERO_CAMERA, pos=list(HERO_CAMERA_POS),
                     quat=look_at_quat(HERO_CAMERA_POS, HERO_CAMERA_LOOKAT),
                     fovy=HERO_CAMERA_FOVY)


def _add_bowl(world) -> None:
    bowl = world.add_body(name=BOWL, pos=[0.22, 0.12, E.TABLE_Z_M])
    bowl.add_freejoint(name=BOWL)
    rgba, t = [0.15, 0.35, 0.85, 1.0], 0.5 * BOWL_THICKNESS_M
    bowl.add_geom(name=BOWL, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BOWL_BASE_R + t, t, 0.0],
                  pos=[0.0, 0.0, t], mass=BOWL_MASS_KG / 3, rgba=rgba,
                  friction=[1.0, 0.005, 0.0001])
    out, up = BOWL_RIM_R - BOWL_BASE_R, BOWL_HEIGHT_M
    slant, tilt = math.hypot(out, up), math.atan2(out, up)
    half_w = (BOWL_RIM_R + t) * math.tan(math.pi / BOWL_PLATES)
    for i in range(BOWL_PLATES):
        a = 2.0 * math.pi * i / BOWL_PLATES
        e_r = np.array([math.cos(a), math.sin(a), 0.0])
        e_t = np.array([-math.sin(a), math.cos(a), 0.0])
        along = math.sin(tilt) * e_r + np.array([0.0, 0.0, math.cos(tilt)])
        normal = np.cross(e_t, along)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.stack([normal, e_t, along], axis=1).reshape(-1))
        # Raised by the plate's lower corner, so the bowl stands on its disc, not on 16 corners.
        centre = 0.5 * (BOWL_BASE_R + BOWL_RIM_R) * e_r + np.array(
            [0.0, 0.0, 0.5 * up + t * math.sin(tilt)])
        bowl.add_geom(name=f"{BOWL}_plate{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[t, half_w, 0.5 * slant], pos=list(centre), quat=quat,
                      mass=BOWL_MASS_KG * 2 / 3 / BOWL_PLATES, rgba=rgba)


def build(root: Path | None = None, bowl: bool = False):
    """The compiled MjModel of the table scene, with the bowl when asked."""
    spec = mujoco.MjSpec.from_file(str(M.model_path(M.ROBOT_XML, root)))
    spec.modelname = "so101_table"
    spec.visual.global_.offwidth = max(E.CAMERA_WIDTH, HERO_WIDTH)
    spec.visual.global_.offheight = max(E.CAMERA_HEIGHT, HERO_HEIGHT)
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX
    _add_look(spec)
    world.add_geom(name="table", type=box, size=list(TABLE_HALF),
                   pos=[TABLE_CENTRE_X, 0.0, E.TABLE_Z_M - TABLE_HALF[2]],
                   material="wood", friction=[1.0, 0.005, 0.0001])
    world.add_geom(name="riser", type=box,
                   size=[RISER_HALF[0], RISER_HALF[1], -0.5 * E.TABLE_Z_M],
                   pos=[RISER_CENTRE_X, 0.0, 0.5 * E.TABLE_Z_M], rgba=[0.25, 0.25, 0.28, 1.0])
    cube = world.add_body(name=CUBE, pos=[0.22, 0.0, E.TABLE_Z_M + CUBE_HALF_M])
    cube.add_freejoint(name=CUBE)
    cube.add_geom(name=CUBE, type=box, size=[CUBE_HALF_M] * 3, mass=CUBE_MASS_KG,
                  rgba=[0.85, 0.15, 0.15, 1.0], friction=[1.0, 0.03, 0.003], condim=4,
                  solref=[0.01, 1.0])
    if bowl:
        _add_bowl(world)
    world.add_camera(name=E.SCENE_CAMERA, pos=list(FRONT_CAMERA_POS),
                     quat=look_at_quat(FRONT_CAMERA_POS, FRONT_CAMERA_LOOKAT),
                     fovy=FRONT_CAMERA_FOVY)
    return spec.compile()


def intrinsics(m, camera: str, width: int, height: int) -> np.ndarray:
    """The pinhole K of a MuJoCo camera: f = 0.5 H / tan(fovy / 2), centre at the image centre."""
    fovy = float(m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, camera)])
    f = 0.5 * height / math.tan(math.radians(fovy) / 2.0)
    return np.array([[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]])
