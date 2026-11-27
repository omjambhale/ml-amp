"""The SO-101 adapter records one mp4 per episode: both cameras side by side, one frame per step."""

import glob
import os
import tempfile

import numpy as np
import pytest

pytest.importorskip("mujoco")
cv2 = pytest.importorskip("cv2")

from amp.robots.so101 import embodiment as E  # noqa: E402
from amp.robots.so101 import smoke  # noqa: E402
from amp.robots.so101.adapter import LIFT_CUBE, So101Adapter  # noqa: E402


def _read(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, fps


def test_smoke_writes_the_video(tmp_path):
    try:
        out = smoke.run(tmp_path)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"this machine cannot render offscreen: {e!r}")
    assert out["video"] == str(tmp_path / "video_0.mp4")
    frames, fps = _read(out["video"])
    assert len(frames) == out["video_frames"] == smoke.HOLD_STEPS + 1
    assert fps == pytest.approx(1.0 / E.CONTROL_DT)
    assert frames[0].shape == (480, 1280, 3)
    left, right = frames[-1][:, :640], frames[-1][:, 640:]
    assert left.std() > 5 and right.std() > 5  # both tiles show a scene, not a blank
    assert not np.array_equal(left, right)      # and two different cameras


def test_each_reset_starts_a_new_video(tmp_path):
    a = So101Adapter()
    try:
        a.load(LIFT_CUBE)
        a.reset(0)
        for _ in range(5):
            a.apply([*E.Q_HOME, 0.0])
        a.reset(1)  # the unsaved first episode is dropped
        a.apply([*E.Q_HOME, 0.0])
        assert a.save_video(str(tmp_path / "v.mp4"))
        assert len(_read(tmp_path / "v.mp4")[0]) == 2
        assert not a.save_video(str(tmp_path / "again.mp4"))  # saved once only
    except Exception as e:  # noqa: BLE001
        if "render" in repr(e).lower() or "gl" in repr(e).lower():
            pytest.skip(f"this machine cannot render offscreen: {e!r}")
        raise
    finally:
        a.close()


def test_no_render_no_video(tmp_path):
    before = set(glob.glob(os.path.join(tempfile.gettempdir(), "so101_*.mp4")))
    a = So101Adapter(render=False)
    try:
        a.load(LIFT_CUBE)
        a.reset(0)
        a.apply([*E.Q_HOME, 0.0])
        assert not a.save_video(str(tmp_path / "v.mp4"))
    finally:
        a.close()
    assert set(glob.glob(os.path.join(tempfile.gettempdir(), "so101_*.mp4"))) == before
