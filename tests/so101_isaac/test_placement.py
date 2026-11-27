"""The SO-101's placement in RoboLab's BananaInBowl: both objects in straight-down reach."""

import pytest

from amp.robots.so101.isaac import placement as P


def test_banana_and_bowl_are_in_reach_from_the_chosen_base():
    for xy in (P.BANANA_XY, P.BOWL_XY):
        assert P.REACH_M[0] + 0.03 <= P.radius(xy) <= P.REACH_M[1] - 0.05, xy


def test_from_droids_spot_they_are_not():
    """Why the base moves: from the env origin, where DROID stands, both are out of reach."""
    import math
    for xy in (P.BANANA_XY, P.BOWL_XY):
        assert math.hypot(*xy) > P.REACH_M[1]


def test_riser_clears_the_objects():
    x0, x1 = P.RISER_POS[0] - P.RISER_SIZE[0] / 2, P.RISER_POS[0] + P.RISER_SIZE[0] / 2
    y0, y1 = P.RISER_POS[1] - P.RISER_SIZE[1] / 2, P.RISER_POS[1] + P.RISER_SIZE[1] / 2
    bowl_r, banana_half_len = 0.08, 0.09     # YCB bowl radius; half the banana's 178 mm box
    bx, by = P.BOWL_XY
    assert bx - bowl_r > x1 or by + bowl_r < y0, "the bowl stands clear of the riser"
    nx, ny = P.BANANA_XY
    dx, dy = max(x0 - nx, 0, nx - x1), max(y0 - ny, 0, ny - y1)
    assert (dx * dx + dy * dy) ** 0.5 > banana_half_len, "the banana stands clear of the riser"


def test_numbers_match_the_mujoco_backend():
    pytest.importorskip("mujoco")
    from amp.robots.so101 import embodiment as E
    from amp.robots.so101 import scene as S
    assert P.TABLE_Z_ROBOT == E.TABLE_Z_M
    assert (P.RISER_HALF, P.RISER_CENTRE_X) == (S.RISER_HALF, S.RISER_CENTRE_X)
