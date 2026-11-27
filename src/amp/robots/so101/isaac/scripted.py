"""A scripted solution of BananaInBowl for the SO-101 through AMP1's harness SDK (no model).

Self-contained (numpy and the standard library only): the link test imports it, and the free
launcher check sends this file's source as the agent's code cell, which runs in the sandboxed
kernel where only the SDK exists. solve(ep) finds the banana and the bowl by colour in the camera
point cloud, grasps the banana on a shoulder squared to its local direction, carries it over the
bowl and lets go (docs/so101.md, section 6).
"""

import math

import numpy as np

STROKE_M = 0.040      # amp.robots.so101.gripper.STROKE_M
FIT_M = 0.034         # the widest banana section grasped (36 mm limit less a margin)
SHOULDER_M = 0.045    # the banana's middle ~90 mm is 36-38 mm wide: too tight for the jaw
TABLE_Z = -0.08       # the tabletop in the robot's frame: the base stands on an 80 mm riser


def top_down_quat(yaw):
    """wxyz of a gripper pointing straight down; its closing axis (EE x) points along yaw."""
    return [0.0, math.cos(yaw / 2), math.sin(yaw / 2), 0.0]


def masks(xyz, rgb):
    """(banana, bowl) point masks. MEASURED in this scene's cloud: banana ~(209, 187, 33), bowl
    ~(105, 25, 25), oak table ~(205, 169, 115). Only points standing on the table."""
    on_table = (xyz[:, 2] > TABLE_Z + 0.004) & (xyz[:, 2] < TABLE_Z + 0.12)
    yellow = on_table & (rgb[:, 0] > 150) & (rgb[:, 1] > 130) & (rgb[:, 2] < 80)
    red = on_table & (rgb[:, 0] > 70) & (rgb[:, 0] > 2.5 * rgb[:, 1]) & (rgb[:, 0] > 2.5 * rgb[:, 2])
    return yellow, red


def banana_grasp(P, fit_m=FIT_M, min_off_m=SHOULDER_M):
    """(x, y, yaw, width) of the narrow-enough section nearest the banana's middle, but at least
    min_off_m from it: one camera sees only part of each section, so the seen width runs low, and
    the measured mesh is 33-35 mm only on the shoulders.

    Sections are 1 cm slices across the banana's main direction in xy. The banana is curved:
    across its shoulder its own direction is ~20-40 deg off the whole banana's, and a jaw closing
    that far off square meets a ~41 mm diagonal, so the closing axis is squared up to the points
    within 25 mm of the section."""
    xy = P[:, :2]
    c = xy.mean(0)
    u = np.linalg.svd(xy - c, full_matrices=False)[2][0]
    n = np.array([-u[1], u[0]])
    s, t = (xy - c) @ u, (xy - c) @ n
    best = None
    for a in np.arange(s.min() + 0.01, s.max() - 0.01, 0.005):
        m = np.abs(s - a) < 0.005
        if m.sum() < 20:
            continue
        w = float(np.ptp(t[m]))
        mid = float(0.5 * (t[m].min() + t[m].max()))
        if abs(a) >= min_off_m and w <= fit_m and (best is None or abs(a) < abs(best[0])):
            best = (a, mid, w)
    if best is None:
        raise AssertionError("no banana section narrow enough for the 40 mm stroke")
    a, mid, w = best
    p0 = c + a * u + mid * n
    local = xy[np.linalg.norm(xy - p0, axis=1) < 0.025]
    if len(local) >= 20:
        ul = np.linalg.svd(local - local.mean(0), full_matrices=False)[2][0]
        n = np.array([-ul[1], ul[0]])
        sec = local[np.abs((local - p0) @ ul) < 0.005]
        if len(sec) >= 5:
            ts = (sec - p0) @ n
            w = float(np.ptp(ts))
            p0 = p0 + 0.5 * (ts.min() + ts.max()) * n
    return float(p0[0]), float(p0[1]), math.atan2(n[1], n[0]), w


def plan(xyz, rgb):
    """Everything solve() needs from one point cloud: the grasp, its height and the bowl."""
    yellow, red = masks(xyz, rgb)
    if yellow.sum() <= 100 or red.sum() <= 200:
        raise AssertionError(f"banana {yellow.sum()} / bowl {red.sum()} points: not found")
    B, Q = xyz[yellow], xyz[red]
    x, y, yaw, width = banana_grasp(B)
    top = float(np.percentile(B[:, 2], 98))
    return {"x": x, "y": y, "yaw": yaw, "width": width, "top": top,
            "zc": max(TABLE_Z + 0.012, top - 0.018),           # the TCP at the banana's mid-height
            "bx": float(np.median(Q[:, 0])), "by": float(np.median(Q[:, 1])),
            "rim": float(np.percentile(Q[:, 2], 99)), "n_banana": int(yellow.sum()),
            "n_bowl": int(red.sum())}


def solve(ep, log=print, snap=None):
    """Put the banana in the bowl through the SDK episode `ep`. Returns the plan and the held gap.

    snap(tag), when given, is called at the grasp's key moments (the test saves images there)."""
    cloud = ep.cloud()
    p = plan(np.asarray(cloud.xyz), np.asarray(cloud.rgb).astype(float))
    x, y, zc, rim, bx, by = p["x"], p["y"], p["zc"], p["rim"], p["bx"], p["by"]
    log(f"banana grasp at ({x:.3f}, {y:.3f}) width {p['width'] * 1e3:.1f} mm, top {p['top']:.3f}; "
        f"bowl at ({bx:.3f}, {by:.3f}) rim {rim:.3f}")

    def reach(px, py, pz, yaws):
        for a in yaws:
            if ep.ik([px, py, pz, *top_down_quat(a)])["reachable"]:
                return a
        raise AssertionError(f"the server's IK reaches no straight-down pose at {px, py, pz}")

    up = max(zc + 0.08, rim + 0.06)
    grasp = next(a for a in (p["yaw"], p["yaw"] + math.pi)
                 if ep.ik([x, y, up, *top_down_quat(a)])["reachable"]
                 and ep.ik([x, y, zc, *top_down_quat(a)])["reachable"])
    ep.move_to([x, y, up, *top_down_quat(grasp)], 6.0)
    if snap:
        snap("1_above")
    ep.move_to([x, y, zc, *top_down_quat(grasp)], 3.0)
    if snap:
        snap("2_down")
    ep.gripper(True, 1.5)
    if snap:
        snap("3_closed")
    p["held_gap_m"] = held = ep.observe()["robot"]["gripper_gap_m"]
    log(f"jaw closed at {held * 1e3:.1f} mm")
    if not 0.015 < held < 0.037:
        raise AssertionError(f"the jaw did not stop on the banana (gap {held * 1e3:.1f} mm)")
    ep.move_to([x, y, up, *top_down_quat(grasp)], 4.0)
    over = reach(bx, by, up, [grasp + k * math.pi / 6 for k in range(12)])
    ep.move_to([bx, by, up, *top_down_quat(over)], 6.0)
    ep.move_to([bx, by, rim + 0.03, *top_down_quat(over)], 3.0)
    ep.gripper(False, 1.5)
    try:
        ep.move_to([bx, by, rim + 0.10, *top_down_quat(over)], 4.0)
        ep.hold(2.0)
    except Exception as e:  # noqa: BLE001
        if "over" not in str(e):   # the episode ends, on success, during the retreat or the hold
            raise
    log("released over the bowl")
    return p
