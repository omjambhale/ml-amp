"""The SO-101 adapter records each episode as one mp4 per view (scene camera, wrist camera and
the hero viewport), one frame per control step."""

import glob
import os
import shutil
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
    assert frames[0].shape == (480, 640, 3), "the scene camera, alone, at the agent's size"
    assert sorted(p.name for p in tmp_path.glob("*.mp4")) == [
        "video_0.mp4", "video_0_viewport.mp4", "video_wrist_0.mp4"], "one view per file"
    wrist, _ = _read(tmp_path / "video_wrist_0.mp4")
    hero, _ = _read(tmp_path / "video_0_viewport.mp4")
    assert wrist[0].shape == (480, 640, 3) and hero[0].shape == (720, 1280, 3)
    assert len(wrist) == len(hero) == len(frames)
    for last in (frames[-1], wrist[-1], hero[-1]):
        assert last.std() > 5  # each shows a scene, not a blank
    assert not np.array_equal(frames[-1], wrist[-1])  # and they are different cameras
    if shutil.which("ffmpeg"):
        for p in tmp_path.glob("*.mp4"):
            cap = cv2.VideoCapture(str(p))
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
            cap.release()
            assert fourcc in ("avc1", "h264"), f"{p.name} is H.264 when ffmpeg is installed"


def test_video_file_names():
    from amp.robots.so101.adapter import video_path

    assert video_path("/r/t/video_3.mp4", "") == "/r/t/video_3.mp4"
    assert video_path("/r/t/video_3.mp4", "wrist") == "/r/t/video_wrist_3.mp4"
    assert video_path("/r/t/video_3.mp4", "viewport") == "/r/t/video_3_viewport.mp4"
    assert video_path("v.mp4", "wrist") == "v_wrist.mp4"
    # RoboLab's uploader pattern (robots/robolab/records.py) picks all three up for episode 3.
    from amp.robots.robolab.records import episode_file_names

    names = [os.path.basename(video_path("video_3.mp4", t)) for t in ("", "wrist", "viewport")]
    assert episode_file_names([*names, "video_13.mp4"], 3) == sorted(names)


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


def test_the_look_and_the_hero_camera():
    """Stage 3: wood, floor, pale backdrop, shadows, and a hero camera the agent never gets."""
    import mujoco

    from amp.robots.so101 import scene as S

    a = So101Adapter()
    try:
        a.load(LIFT_CUBE)
        a.reset(0)
        assert S.HERO_CAMERA not in {c.name for c in a.spec.cameras}, "not an agent camera"
        assert [(c.name, c.width, c.height) for c in a.spec.cameras] == [
            (E.SCENE_CAMERA, 640, 480), (E.WRIST_CAMERA, 640, 480)], "the agent's are unchanged"
        try:
            r = mujoco.Renderer(a.m, height=S.HERO_HEIGHT, width=S.HERO_WIDTH)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"this machine cannot render offscreen: {e!r}")
        r.update_scene(a.d, camera=S.HERO_CAMERA)
        hero = r.render().astype(int)
        r.close()
        assert hero.shape == (720, 1280, 3)
        assert (hero.sum(axis=2) < 30).mean() < 0.01, "no black backdrop"
        red = (hero[..., 0] > 140) & (hero[..., 1] < 90) & (hero[..., 2] < 90)
        assert 200 < red.sum() < 6000, "only the cube is red: the wood is not mistaken for it"
        assert a.m.light_castshadow.sum() == 1, "one light throws the shadows"
        wood = S.wood_pixels()
        assert wood.shape == (S.WOOD_PX, S.WOOD_PX, 3) and np.array_equal(wood, S.wood_pixels())
        assert wood[..., 1].min() > 60 and wood.std() > 10, "a grained brown, made in code"
    finally:
        a.close()
