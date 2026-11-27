"""Where the SO-101 stands in RoboLab's scenes (no Isaac imports: tests read it anywhere).

RoboLab's canonical scenes put the tabletop at env z = 0. The base stands ahead of DROID's spot on
an 80 mm riser, as in the MuJoCo scene, so straight-down grasps reach the banana and the bowl
(docs/so101.md, section 6).
"""

from __future__ import annotations

import math

TABLE_Z_ROBOT = -0.08                       # = amp.robots.so101.embodiment.TABLE_Z_M
RISER_H = -TABLE_Z_ROBOT
# CHOSEN, env frame: on the perpendicular bisector of banana and bowl, 0.22 m from each, the
# middle of the straight-down reach band.
BASE_POS = (0.366, 0.050, RISER_H)
RISER_HALF, RISER_CENTRE_X = (0.07, 0.06), 0.01   # = amp.robots.so101.scene
RISER_SIZE = (2 * RISER_HALF[0], 2 * RISER_HALF[1], RISER_H)
RISER_POS = (BASE_POS[0] + RISER_CENTRE_X, BASE_POS[1], RISER_H / 2)
REACH_M = (0.11, 0.33)                      # straight-down grasps (docs/so101.md, Limits)

# MEASURED (python -m amp.robots.so101.isaac.smoke): where BananaInBowlTask's banana and bowl
# rest after reset, env frame. These are the positions authored in assets/scenes/banana_bowl.usda;
# the task file's init_state, (0.35, 0.19) and (0.33, -0.10), is not what the env uses.
BANANA_XY, BOWL_XY = (0.510, -0.116), (0.561, 0.153)


def to_env(p):
    """A point in the robot-root frame -> env frame."""
    return tuple(float(a + b) for a, b in zip(p, BASE_POS))


def radius(xy) -> float:
    """Horizontal distance (m) from the base to an env-frame point."""
    return math.hypot(xy[0] - BASE_POS[0], xy[1] - BASE_POS[1])
