"""The SO-101's arm spheres are built ahead of the first perception pass, and fast enough that the
build does not freeze the robot server (the first smoke episode was lost to a 19 s build)."""

import threading
import time

import numpy as np
import pytest

pytest.importorskip("mujoco")

from amp.geometry.embodiment import Embodiment, spheres as S  # noqa: E402
from amp.link.robot import robot_payload  # noqa: E402
from amp.robot_server.embodiment import warm_async  # noqa: E402
from amp.robots.so101 import embodiment as E  # noqa: E402
from amp.robots.so101 import model as M  # noqa: E402


def _reference_cover(P, cell, margin):
    """cover_points as it was, with np.unique(axis=0)."""
    key = np.floor(P / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = inv.max() + 1
    cnt = np.bincount(inv, minlength=m).astype(np.float64)
    c = np.stack([np.bincount(inv, P[:, k], minlength=m) for k in range(3)], axis=1) / cnt[:, None]
    r = np.zeros(m)
    np.maximum.at(r, inv, np.linalg.norm(P - c[inv], axis=1))
    return np.hstack([c, (r + margin)[:, None]])


@pytest.fixture
def fresh(monkeypatch):
    """A new SO-101 runtime with the process-wide cover cache emptied."""
    monkeypatch.setattr(S, "_COVER_CACHE", {})
    desc, meshes, sha = M.robot_description()
    _, blobs = robot_payload(desc, meshes)
    return Embodiment(E.so101(sha), desc, blobs)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cover_points_unchanged(seed):
    P = np.random.default_rng(seed).uniform(-0.4, 0.5, (50_000, 3))
    np.testing.assert_array_equal(S.cover_points(P, 0.01, 0.002), _reference_cover(P, 0.01, 0.002))


def test_pack_rows_falls_back_on_huge_ranges():
    key = np.array([[0, 0, 0], [2**40, -(2**40), 5], [0, 0, 0]], np.int64)
    _, inv = np.unique(S._pack_rows(key), return_inverse=True)
    _, ref = np.unique(key, axis=0, return_inverse=True)
    np.testing.assert_array_equal(inv.ravel(), ref.ravel())


def test_so101_is_warmed(fresh):
    assert fresh.warmable and not fresh.whole_body
    assert warm_async(fresh) is None, "only when the backend asks for it"
    t = warm_async(fresh, chain_arms=True)
    assert t is not None
    t.join(timeout=60)
    assert not t.is_alive()
    start = time.perf_counter()
    sp = fresh.spheres()
    assert time.perf_counter() - start < 0.05  # already built
    assert {"upper_arm", "lower_arm", "gripper"} <= set(sp.link_names)


def test_build_does_not_freeze_other_threads(fresh):
    """The gateway drops a slot after 3 status polls of 3 s fail; stay far below one."""
    th = threading.Thread(target=fresh.spheres)
    th.start()
    worst, last = 0.0, time.perf_counter()
    while th.is_alive():
        time.sleep(0.01)
        now = time.perf_counter()
        worst, last = max(worst, now - last), now
    th.join()
    assert worst < 1.0, f"main thread stalled {worst:.1f} s"
