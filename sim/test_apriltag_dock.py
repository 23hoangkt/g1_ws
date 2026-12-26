"""Tests for AprilTag docking perception (pure math + MuJoCo EGL detection while carrying 3 kg tote).
Run: MUJOCO_GL=egl venv/bin/python -m pytest sim/test_apriltag_dock.py"""
import math
import os

import numpy as np
import pytest

import layout as L
from apriltag_dock import MuJoCoAprilTagDetector, PIXEL_SD, aggregate_slot_poses, camera_matrix, good, rack_tags, solve_upright, tag_to_slot_pose, wrap


def test_tag_to_slot_pose_and_median_aggregation():
    # Rack facing -x (yaw = pi): inward normal is (-1, 0, 0) -> tag outward +z is (+1, 0, 0)
    R_wt = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    p_tag = np.array([-14.228, -2.70, L.ARMS_Z_TOP - 0.045])
    sp, zt = tag_to_slot_pose(p_tag, R_wt)
    assert sp[0] == pytest.approx(-13.700, abs=1e-6)
    assert sp[1] == pytest.approx(-2.700, abs=1e-6)
    assert abs(wrap(sp[2] - math.pi)) < 1e-6
    assert zt == pytest.approx(L.ARMS_Z_TOP, abs=1e-6)

    # Aggregation across +-pi wrap
    samples = [((-13.70, -2.70, math.pi - 0.01), 0.86),
               ((-13.71, -2.69, -math.pi + 0.01), 0.861),
               ((-13.69, -2.71, math.pi), 0.859)]
    sp_m, zt_m = aggregate_slot_poses(samples)
    assert sp_m[0] == pytest.approx(-13.70, abs=1e-3)
    assert abs(wrap(sp_m[2] - math.pi)) < 0.01
    assert zt_m == pytest.approx(0.86, abs=1e-3)


def test_mujoco_egl_detects_all_4_tags_on_rack_b_accurately_while_carrying_tote():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arm_reach import CarryEnv
    from dock_domain import DockController, Goal, Params
    from dock_env import POLICY_DT

    env = CarryEnv(scene="scene_arms_mission.xml")
    st_b = L.STATIONS["B"]
    lx, ly = L.to_world(st_b, (-1.4, 0.0))
    env.reset(lx, ly, st_b[2], tote_kg=3.0)
    ctrl = DockController(Goal(lx, ly, st_b[2]), "pi_avg", Params(i_max=0.45, vlim0=0.40), dt=POLICY_DT)
    ctrl.i[:] = (-1.464, -0.05, -0.498)
    for _ in range(int(2.5 / POLICY_DT)):
        env.step(ctrl.step(env.pose))

    det = MuJoCoAprilTagDetector(env.m, env.d)
    samples = []
    try:
        for _ in range(6):
            for _ in range(5):
                env.step(ctrl.step(env.pose))
            obs = det.detect_rack()
            if good(obs):
                samples.append((obs.rack_pose, obs.z_top))
    finally:
        det.close()

    assert len(samples) >= 5, f"rack only detected in {len(samples)}/6 frames"
    rp, zt = aggregate_slot_poses(samples)
    pos_err = math.hypot(rp[0] - st_b[0], rp[1] - st_b[1])
    yaw_err = abs(math.degrees(wrap(rp[2] - st_b[2])))
    assert pos_err < 0.015, f"rack pos_err={1000*pos_err:.1f} mm, est={rp}, true={st_b}"
    assert yaw_err < 1.0, f"rack yaw_err={yaw_err:.2f} deg"
    assert abs(zt - L.ARMS_Z_TOP) < 0.010, f"rack z_top={zt:.3f}"


def test_mujoco_egl_detects_rack_a_tags_10_to_13():
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arm_reach import CarryEnv
    from dock_domain import DockController, Goal, Params
    from dock_env import POLICY_DT

    env = CarryEnv(scene="scene_arms_mission.xml")
    x_look = L.XF + L.BEAM_FRONT - 1.5
    env.reset(x_look, 0.0, 0.0, tote_kg=0.0)
    ctrl = DockController(Goal(x_look, 0.0, 0.0), "pi_avg", Params(), dt=POLICY_DT)
    for _ in range(int(1.5 / POLICY_DT)):
        env.step(ctrl.step(env.pose))

    det = MuJoCoAprilTagDetector(env.m, env.d)
    samples = []
    try:
        for _ in range(6):
            for _ in range(5):
                env.step(ctrl.step(env.pose))
            obs = det.detect_rack("A")
            if good(obs):
                samples.append((obs.rack_pose, obs.z_top))
    finally:
        det.close()

    assert len(samples) >= 5
    rp, zt = aggregate_slot_poses(samples)
    assert math.hypot(rp[0], rp[1]) < 0.015
    assert abs(math.degrees(wrap(rp[2]))) < 1.0
    assert abs(zt - L.ARMS_Z_TOP) < 0.010


def camera_at(x, y, z, yaw, down):
    """(R_wc_cv, p) of a camera looking along `yaw`, `down` rad below the horizon."""
    f = np.array([math.cos(yaw) * math.cos(down), math.sin(yaw) * math.cos(down), -math.sin(down)])
    r = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    return np.column_stack([r, np.cross(f, r), f]), np.array([x, y, z])


def test_known_gravity_keeps_two_small_tags_from_turning_the_rack():
    """The place error the user met on 2026-12-26 (tote 104 mm beside its place): the robot believed pictures in which only two 8 cm tags had been read."""
    K, cad, rng = camera_matrix(848, 480), rack_tags("B"), np.random.default_rng(3)

    def one(ids, x):
        R, p = camera_at(x, 0.05, 1.18, 0.08, math.radians(30))
        obj = np.vstack([cad[i] for i in ids])
        Pc = (obj - p) @ R
        img = np.column_stack([K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2], K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]]) + rng.normal(0, PIXEL_SD, (len(obj), 2))
        c = obj.mean(axis=0)
        q, c0, rms, cov, _ = solve_upright(obj, img, K, R, p, (c[0] + 0.1, c[1] - 0.1, c[2] + 0.05, 0.2))
        return wrap(q[3]), PIXEL_SD * math.sqrt(cov[3, 3]), rms

    far2 = np.array([one((2, 3), -1.4) for _ in range(40)])
    near = np.array([one((23, 24), 0.33) for _ in range(40)])                                     # at the shelf, over the tote
    far = np.array([one((0, 1, 2, 3, *range(20, 28)), -1.4) for _ in range(40)])
    assert np.degrees(np.abs(far2[:, 0])).max() < 1.5                                               # it was 3.6 deg, up to 13, with the tilt left free
    assert np.degrees(np.abs(far[:, 0])).max() < 0.3 and np.degrees(np.abs(near[:, 0])).max() < 1.0
    assert 0.6 < far2[:, 0].std() / far2[:, 1].mean() < 1.6                                         # and the spread it states is the spread it has


def test_the_robot_sees_the_tags_all_the_way_in_with_the_tote_in_its_hands():
    """With 3 kg in the hands, from 1.4 m to the place where the tote is let down: every picture pins the rack down.  Until 2026-12-26 the tote hid the beam's tags."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arm_place import FFDock, PLACE_PARAMS
    from arms_mission import make_env
    from dock_domain import Goal, Params
    from dock_env import POLICY_DT
    st_b = L.STATIONS["B"]
    env = make_env("warehouse")
    det = MuJoCoAprilTagDetector(env.m, env.d)
    try:
        for x, y in ((-1.4, 0.0), (-0.8, 0.3), (-0.3, -0.9), (0.0, 0.9), (0.33, -0.86), (0.33, -0.3), (0.33, 0.3), (0.33, 0.86)):
            wx, wy = L.to_world(st_b, (x, y))
            env.reset(wx, wy, st_b[2], tote_kg=3.0)
            c = FFDock(env, Goal(wx, wy, st_b[2]), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
            for _ in range(int(1.6 / POLICY_DT)):                                                    # until it bows under the load as it does on its way (10 deg): the tote then hangs lower
                env.step(c.step(env.pose))                                                          # in the picture.  Bolt upright it would hide the strip: 5 deg to spare
            ro = det.detect_rack("B")
            assert good(ro), f"at {x}, {y}: {ro}"
            assert math.hypot(ro.rack_pose[0] - st_b[0], ro.rack_pose[1] - st_b[1]) < 0.012 and abs(ro.z_top - L.ARMS_Z_TOP) < 0.006
    finally:
        det.close()


def test_the_tracker_follows_slowly_and_ignores_what_cannot_be():
    from apriltag_dock import RackObs
    from arms_mission import RackTracker
    t = RackTracker((1.0, 2.0, 0.5), 0.70)
    ro = lambda x, y, a, sd=0.002: RackObs((20, 21, 22), (x, y, a), 0.70, (sd, 0.001), ())
    for _ in range(20):
        t.add(ro(1.6, 2.0, 0.5)); t.add(ro(1.02, 2.0, 0.5, sd=0.05)); t.add(None)
    assert t.st == (1.0, 2.0, 0.5) and t.used == 0
    last = t.st
    for _ in range(60):
        t.add(ro(1.02, 2.0, 0.5 + math.radians(1.0)))
        front = lambda s: np.array([s[0] + L.XF * math.cos(s[2]), s[1] + L.XF * math.sin(s[2])])
        assert np.linalg.norm(front(t.st) - front(last)) < 0.0011
        last = t.st
    assert t.st == pytest.approx((1.02, 2.0, 0.5 + math.radians(1.0)), abs=1e-3)


def test_a_tag_half_behind_the_tote_does_not_spoil_the_picture():
    from apriltag_dock import R_GL_TO_CV, detect_rack_in_rgb
    import apriltag_dock as ad
    K, cad = camera_matrix(848, 480), rack_tags("B")
    R, p = camera_at(0.1, 0.1, 1.18, 0.05, math.radians(30))

    def corners(i):
        Pc = (cad[i] - p) @ R
        return np.column_stack([K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2], K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2]])

    img = {i: corners(i) for i in (22, 23, 24, 25)}
    img[23][2:, 1] -= 12.0                                                                          # its lower edge is really the tote's
    old = ad.find_tags
    ad.find_tags = lambda g: ([c[None] for c in img.values()], np.array(list(img))[:, None])
    try:
        ro = detect_rack_in_rgb(np.zeros((480, 848), np.uint8), K, R @ R_GL_TO_CV, p, "B")
    finally:
        ad.find_tags = old
    assert ro.tag_ids == (22, 24, 25) and np.abs(ro.rack_pose).max() < 1e-3
