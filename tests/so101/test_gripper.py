"""Build step 3: the gripper numbers in gripper.py must be what MuJoCo measures today."""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from amp.contracts.embodiment import GripperSpec  # noqa: E402
from amp.robots.so101 import gripper as G  # noqa: E402
from amp.robots.so101 import measure_gripper as MG  # noqa: E402


@pytest.fixture(scope="module")
def measured():
    try:
        return MG.measure()
    except FileNotFoundError as e:
        pytest.skip(str(e))


def test_constants_match_a_fresh_measurement(measured):
    assert G.ANGLE_CLOSED == pytest.approx(measured["rest_closed_rad"], abs=1e-4)
    assert G.JAW_ANGLE_MAX == pytest.approx(measured["rest_open_rad"], abs=1e-4)
    assert G.JAW_GAP_MAX_M == pytest.approx(measured["pad_gap_open_m"], abs=1e-4)
    assert G.GAP_CLOSED_M == pytest.approx(measured["table_pad_gap_m"][0], abs=1e-4)
    assert np.allclose(G.TABLE_ANGLE, measured["table_angle_rad"], atol=1e-4)
    assert np.allclose(G.TABLE_GAP_M, measured["table_pad_gap_m"], atol=1e-4)


def test_table_tracks_mujoco_between_its_points(measured):
    import mujoco

    from amp.robots.so101 import model as M

    m = M.load()
    d = mujoco.MjData(m)
    angles = np.linspace(G.ANGLE_CLOSED, G.JAW_ANGLE_MAX, 97)
    worst = max(abs(float(G.gap_of_angle(a)) - MG.pad_gap(m, d, float(a))) for a in angles)
    print(f"\nworst table error between points: {worst * 1e3:.3f} mm")
    assert worst < 5e-4


def test_gap_grows_as_the_jaw_opens():
    assert np.all(np.diff(G.TABLE_GAP_M) > 0)
    assert np.all(np.diff(G.TABLE_ANGLE) > 0)


def test_reading_convention():
    assert float(G.reading_of_angle(G.ANGLE_OPEN)) == pytest.approx(0.0, abs=1e-4)
    assert float(G.reading_of_angle(G.JAW_ANGLE_MAX)) == 0.0, "wider than declared still reads open"
    assert float(G.gap_of_angle(G.ANGLE_OPEN)) == pytest.approx(G.STROKE_M, abs=1e-5)
    assert G.CLOSED_EMPTY == pytest.approx(1.0 - G.GAP_CLOSED_M / G.STROKE_M, abs=1e-3)
    assert float(G.reading_of_angle(G.ANGLE_CLOSED)) == pytest.approx(G.CLOSED_EMPTY, abs=1e-3)
    assert float(G.angle_of_reading(0.0)) == pytest.approx(G.ANGLE_OPEN, abs=1e-4)
    assert float(G.angle_of_reading(1.0)) == pytest.approx(G.ANGLE_CLOSED)
    for r in np.linspace(0.0, float(G.reading_of_angle(G.ANGLE_CLOSED)), 25):
        assert float(G.reading_of_angle(G.angle_of_reading(r))) == pytest.approx(r, abs=1e-6)
        gap = float(G.gap_of_angle(G.angle_of_reading(r)))
        assert gap == pytest.approx(G.STROKE_M * (1.0 - r), abs=1e-6), "AMP's linear formula"


def test_amp_accepts_the_numbers():
    spec = GripperSpec(kind="parallel_jaw", model="linear", stroke_m=G.STROKE_M,
                       max_width_m=G.MAX_WIDTH_M, closed_empty=G.CLOSED_EMPTY,
                       held_below=G.HELD_BELOW, finger_joints=(G.FINGER_JOINT,),
                       finger_open=G.FINGER_OPEN, finger_closed=G.FINGER_CLOSED)
    assert 0 < spec.max_width_m <= spec.stroke_m
    assert spec.held_below < spec.closed_empty


def test_own_distance_agrees_with_mujoco_4():
    """geom_gap against mujoco.mj_geomDistance, on the MuJoCo that computes box pairs right."""
    import mujoco

    from amp.robots.so101 import model as M

    if int(mujoco.__version__.split(".")[0]) < 4:
        pytest.skip("mj_geomDistance returns 0.0 for some separated box pairs before MuJoCo 4")
    m = M.load()
    d = mujoco.MjData(m)
    fromto = np.zeros(6)
    worst = 0.0
    for angle in np.linspace(G.ANGLE_CLOSED, G.JAW_ANGLE_MAX, 41):
        MG._set(m, d, float(angle))
        for a in MG.FIXED_PADS:
            for b in MG.MOVING_PADS:
                ga, gb = MG._gid(m, a), MG._gid(m, b)
                ref = mujoco.mj_geomDistance(m, d, ga, gb, 1.0, fromto)
                worst = max(worst, abs(MG.geom_gap(m, d, ga, gb) - ref))
    print(f"\nworst difference from MuJoCo's own distance: {worst * 1e3:.3f} mm")
    assert worst < 3e-4
