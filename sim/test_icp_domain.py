"""Tests for the station-relative ICP (pure numpy), the lidar model constants and the rack scene."""
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from icp_domain import (IcpParams, Reference, StationTracker, TrackerParams, inv, make_T, planar_pose, register,
                        se3_exp, se3_log, voxel_downsample)

HERE = Path(__file__).resolve().parent


def plane_pts(rng, origin, u, v, n, size=(1.5, 1.5)):
    a, b = rng.uniform(-size[0] / 2, size[0] / 2, n), rng.uniform(-size[1] / 2, size[1] / 2, n)
    return np.asarray(origin) + a[:, None] * np.asarray(u) + b[:, None] * np.asarray(v)


def three_planes_ref(rng, n=6000):
    """Front wall x=0, side wall y=0.8, floor z=0: every direction is observable."""
    P = np.concatenate([plane_pts(rng, (0, 0, 0.8), (0, 1, 0), (0, 0, 1), n),
                        plane_pts(rng, (-0.3, 0.8, 0.8), (1, 0, 0), (0, 0, 1), n),
                        plane_pts(rng, (-0.3, 0, 0), (1, 0, 0), (0, 1, 0), n)])
    N = np.concatenate([np.tile((1.0, 0, 0), (n, 1)), np.tile((0, 1.0, 0), (n, 1)), np.tile((0, 0, 1.0), (n, 1))])
    return Reference(P, N), P


def scan_from(P, T_true, rng, k=3000, sigma=0.005):
    """Sensor-frame points of the world points P seen from T_true (random subset, range noise along the ray)."""
    Q = P[rng.choice(len(P), k, replace=False)]
    L = (inv(T_true)[:3, :3] @ Q.T).T + inv(T_true)[:3, 3]
    r = np.linalg.norm(L, axis=1, keepdims=True)
    return L * (1 + rng.normal(0, sigma, (k, 1)) / r)


def test_se3_exp_log_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        xi = np.concatenate([rng.normal(0, 0.5, 3), rng.normal(0, 1.0, 3)])
        assert np.allclose(se3_log(se3_exp(xi)), xi, atol=1e-9)
    T = make_T(1.0, -2.0, 0.5, 0.7, 0.1, -0.05)
    assert np.allclose(T @ inv(T), np.eye(4), atol=1e-12)


def test_planar_pose_matches_euler_yaw():
    T = make_T(0.3, -0.4, 0.8, yaw=1.1, pitch=0.12, roll=-0.08)
    x, y, yaw = planar_pose(T)
    assert (x, y) == pytest.approx((0.3, -0.4))
    assert yaw == pytest.approx(Rot.from_matrix(T[:3, :3]).as_euler("ZYX")[0], abs=1e-12)


def test_voxel_downsample_keeps_centroids():
    P = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [1.0, 1.0, 1.0]])
    out = voxel_downsample(P, 0.1)
    assert len(out) == 2 and any(np.allclose(o, (0.005, 0, 0)) for o in out)


def test_register_recovers_pose_from_a_start_5cm_3deg_off():
    rng = np.random.default_rng(1)
    ref, P = three_planes_ref(rng)
    T_true = make_T(-1.0, 0.1, 0.6, 0.05, 0.02, -0.01)
    scan = scan_from(P, T_true, rng)
    T0 = T_true @ se3_exp(np.array([0.03, -0.02, 0.04, 0.05, -0.04, 0.03]))        # ~5 cm, ~3 deg off
    res = register(scan, ref, T0, T0, IcpParams())
    d = se3_log(inv(T_true) @ res.T)
    assert res.ok and res.n_weak == 0
    assert np.linalg.norm(d[3:]) < 3e-3 and np.linalg.norm(d[:3]) < math.radians(0.3)


def test_flat_face_leaves_the_sliding_directions_where_they_started():
    """One plane constrains depth, pitch and yaw only.  A start 3 cm off along the face must stay 3 cm off (frozen,
    not wandering with the noise) while depth is corrected."""
    rng = np.random.default_rng(2)
    P = plane_pts(rng, (0, 0, 0.8), (0, 1, 0), (0, 0, 1), 20000, size=(6.0, 1.6))
    ref = Reference(P, np.tile((1.0, 0, 0), (len(P), 1)))
    T_true = make_T(-1.0, 0.0, 0.5, 0.0)
    scan = scan_from(P, T_true, rng, k=4000)
    T0 = T_true.copy()
    T0[1, 3] += 0.03                  # 3 cm along the face
    T0[0, 3] += 0.02                  # 2 cm in depth
    res = register(scan, ref, T0, T0, IcpParams())
    d = inv(T_true) @ res.T
    assert res.n_weak >= 2
    assert abs(res.T[0, 3] - T_true[0, 3]) < 2e-3                    # depth is observed
    assert res.T[1, 3] - T_true[1, 3] == pytest.approx(0.03, abs=2e-3)  # along the face: no information, held


def test_oracle_and_cv_deskew_undo_the_motion():
    rng = np.random.default_rng(3)
    ref, P = three_planes_ref(rng, n=500)
    tp = TrackerParams()
    T_end = make_T(-1.0, 0.0, 0.6, 0.0)
    xi = np.array([0.0, 0.0, 0.3, 0.2, -0.1, 0.0])                      # body twist [rad/s, m/s]
    age = (tp.n_sub - 1 - np.arange(tp.n_sub)) * tp.step_dt
    Ts = [T_end @ se3_exp(-a * xi) for a in age]                         # sensor pose of every time slice
    Pw = P[:2000]
    sub = rng.integers(0, tp.n_sub, len(Pw))
    pts = np.stack([(inv(Ts[s])[:3, :3] @ q) + inv(Ts[s])[:3, 3] for s, q in zip(sub, Pw)])
    want = (inv(T_end)[:3, :3] @ Pw.T).T + inv(T_end)[:3, 3]
    T_rel = np.stack([inv(T_end) @ T for T in Ts])
    tr = StationTracker(ref, T_end, TrackerParams(deskew="oracle"))
    assert np.allclose(tr.deskew(pts, sub, T_rel), want, atol=1e-9)
    tr = StationTracker(ref, T_end, TrackerParams(deskew="cv"))
    tr.xi = xi
    assert np.allclose(tr.deskew(pts, sub, None), want, atol=1e-9)
    assert not np.allclose(StationTracker(ref, T_end, TrackerParams(deskew="none")).deskew(pts, sub, None), want, atol=1e-4)


def test_first_fix_is_not_turned_into_a_velocity():
    rng = np.random.default_rng(4)
    ref, P = three_planes_ref(rng)
    T_true = make_T(-1.0, 0.1, 0.6, 0.0)
    T0 = T_true.copy()
    T0[1, 3] += 0.05                  # the coarse guess is 5 cm off: converging to the truth is not motion
    tr = StationTracker(ref, T0, TrackerParams(deskew="cv"))
    sub = np.zeros(3000, dtype=np.int32)
    tr.update(scan_from(P, T_true, rng), sub)
    assert np.allclose(tr.xi, 0.0)


def test_lidar_constants_match_the_bag_recorder():
    """lidar_model.py duplicates the sensor model of record_bag.py (which imports ROS); keep them from drifting."""
    import lidar_model as lm
    src = (HERE / "record_bag.py").read_text()
    for line in (f"PTS_PER_FRAME = {lm.PTS_PER_FRAME}", f"STEPS_PER_FRAME = {lm.STEPS_PER_FRAME}",
                 f"RANGE_SIGMA = {lm.RANGE_SIGMA}", f"R2_A1, R2_A2 = {lm.R2_A1!r}, {lm.R2_A2!r}",
                 f"MIN_RANGE, MAX_RANGE = {lm.MIN_RANGE}, {lm.MAX_RANGE}",
                 "EL_MIN, EL_MAX = math.radians(-7.0), math.radians(52.0)"):
        assert line in src, line
    assert (lm.EL_MIN, lm.EL_MAX) == (math.radians(-7.0), math.radians(52.0))


def test_rack_variants_and_lidar_hits():
    import mujoco
    from lidar_model import LidarSim, PTS_PER_STEP
    from station import BEAM_FRONT, HIDDEN, XF, StationScene
    m = mujoco.MjModel.from_xml_path(str(HERE / "scene_station.xml"))
    d = mujoco.MjData(m)
    scene = StationScene(m)
    rng = np.random.default_rng(5)
    assert scene.apply("bare", rng) == []
    assert all(m.geom_group[g] == 0 for g in scene.struct) and all(m.geom_group[g] == HIDDEN for g in scene.totes.values())
    placed = scene.apply("clutter", rng)
    assert 0 < len(placed) < len(scene.totes) and sum(m.geom_group[g] == 0 for g in scene.totes.values()) == len(placed)
    scene.apply("plain", rng)
    assert m.geom_group[scene.panel] == 0 and all(m.geom_group[g] == HIDDEN for g in scene.struct)
    # a sensor 1 m in front of the flat face sees it at x = XF + BEAM_FRONT
    d.qpos[:3] = (XF - 1.0, 0.0, 0.8)
    d.qpos[3:7] = (1, 0, 0, 0)
    mujoco.mj_forward(m, d)
    lidar = LidarSim(m, d, seed=0)
    pts = np.concatenate([(lambda R, p, q: q @ R.T + p)(*lidar.cast(k * PTS_PER_STEP + np.arange(PTS_PER_STEP))) for k in range(40)])
    face = pts[(np.abs(pts[:, 1]) < 0.4) & (pts[:, 0] > 0.3) & (pts[:, 0] < 0.8)]
    assert len(face) > 100 and np.median(face[:, 0]) == pytest.approx(XF + BEAM_FRONT, abs=0.005)


def test_hold_prediction_does_not_extrapolate_but_cv_does():
    rng = np.random.default_rng(6)
    ref, _ = three_planes_ref(rng, n=200)
    T = make_T(-1.0, 0.0, 0.6, 0.0)
    xi = np.array([0, 0, 0.2, 0.3, 0.3, 0])
    hold = StationTracker(ref, T, TrackerParams(predict="hold"))
    hold.xi = xi
    assert np.allclose(hold.predict(), T)
    cv = StationTracker(ref, T, TrackerParams(predict="cv"))
    cv.xi = xi
    assert not np.allclose(cv.predict(), T, atol=1e-3)


def test_global_pose_gate_rejects_a_fix_that_disagrees_and_restarts_from_the_hint():
    rng = np.random.default_rng(7)
    ref, P = three_planes_ref(rng)
    T_true = make_T(-1.0, 0.1, 0.6, 0.0)
    scan = scan_from(P, T_true, rng)
    sub = np.zeros(len(scan), dtype=np.int32)
    near = T_true.copy()
    near[1, 3] += 0.05                                   # a hint 5 cm off: consistent, the scan wins where it can see
    tr = StationTracker(ref, near, TrackerParams())
    res = tr.update(scan, sub, None, near)
    assert res.ok and not res.gated and abs(tr.T[1, 3] - T_true[1, 3]) < 5e-3
    far = T_true.copy()
    far[1, 3] += 0.40                                    # a hint 40 cm off: the (good) fix disagrees with it and is rejected
    tr = StationTracker(ref, T_true, TrackerParams())
    res = tr.update(scan, sub, None, far)
    assert res.gated and not res.ok and np.allclose(tr.T, far) and tr.n_bad == 1


def test_directions_the_scan_cannot_see_follow_the_hint():
    rng = np.random.default_rng(8)
    P = plane_pts(rng, (0, 0, 0.8), (0, 1, 0), (0, 0, 1), 20000, size=(6.0, 1.6))
    ref = Reference(P, np.tile((1.0, 0, 0), (len(P), 1)))
    T_true = make_T(-1.0, 0.0, 0.5, 0.0)
    scan = scan_from(P, T_true, rng, k=4000)
    hint = T_true.copy()
    hint[1, 3] += 0.05                                   # the global pose is 5 cm off along the face
    hint[0, 3] += 0.04                                   # and 4 cm off in depth
    tr = StationTracker(ref, hint, TrackerParams())
    res = tr.update(scan, np.zeros(len(scan), dtype=np.int32), None, hint)
    assert res.ok and res.n_weak >= 2
    assert tr.T[1, 3] - T_true[1, 3] == pytest.approx(0.05, abs=2e-3)      # along the face: from the hint
    assert abs(tr.T[0, 3] - T_true[0, 3]) < 2e-3                           # depth: from the scan
