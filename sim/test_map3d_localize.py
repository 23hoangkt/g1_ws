#!/usr/bin/env python3
"""Unit tests for per-floor 3D .pcd map building and FAST_LIO_LOCALIZATION scan-to-map ICP."""
import math
import time
from pathlib import Path

import numpy as np
import mujoco

import layout_multistory as LMS
from icp_domain import inv, make_T, perturb_planar, planar_pose
from lidar_model import PTS_PER_STEP, LidarSim
from map3d_build import MAPS_DIR, generate_all, load_pcd, save_pcd
from map3d_localize import Map3DLocalizer


def test_pcd_roundtrip(tmp_path):
    pts = np.array([[1.0, 2.0, 3.0], [-4.5, 0.25, 3.40]], dtype=np.float64)
    p = save_pcd(tmp_path / "test.pcd", pts)
    out = load_pcd(p)
    assert out.shape == (2, 3)
    assert np.allclose(out, pts, atol=1e-5)


def test_per_floor_pcd_relocalizes_large_drift_on_floor1_and_floor2():
    if not (MAPS_DIR / "multistory_f1.pcd").exists() or not (MAPS_DIR / "multistory_f2.pcd").exists():
        generate_all()

    m = mujoco.MjModel.from_xml_path("sim/scene_arms_multistory.xml")
    d = mujoco.MjData(m)
    lidar = LidarSim(m, d, seed=7)

    # Open elevator doors on Floor 2 so Floor 2 hallway scan sees full hallway + doorway
    for bn, yv in (("elev_door_f2_l", 3.15), ("elev_door_f2_r", 6.85)):
        mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)])
        d.mocap_pos[mid, 1] = yv

    for floor_name, pose_xyz_yaw, pcd_name in (
        ("F1_hallway", (-7.5, 3.0, 0.0, math.pi / 2), "multistory_f1.pcd"),
        ("F2_elev_exit", (-9.5, 5.0, LMS.Z_FLOOR2, 0.0), "multistory_f2.pcd"),
    ):
        loc = Map3DLocalizer.from_pcd(MAPS_DIR / pcd_name)
        x, y, z0, yaw = pose_xyz_yaw
        d.qpos[0:3] = (x, y, z0 + 0.78)
        d.qpos[3:7] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        mujoco.mj_forward(m, d)
        chunks = []
        for k in range(10):
            R_ws, p_ws, c = lidar.cast(k * PTS_PER_STEP + np.arange(PTS_PER_STEP))
            chunks.append(c)
        pts_s = np.vstack(chunks)
        T_ws_true = np.eye(4)
        T_ws_true[:3, :3], T_ws_true[:3, 3] = R_ws, p_ws

        # Inject large 25 cm + 5 deg drift + 8 cm z-drift (typical after traversing doors/elevator)
        T_ws_bad = perturb_planar(T_ws_true, 0.22, -0.14, math.radians(5.0))
        T_ws_bad[2, 3] += 0.08

        t0 = time.perf_counter()
        fix = loc.localize(pts_s, T_ws_bad, relocalize=True)
        dt_ms = 1000.0 * (time.perf_counter() - t0)
        assert fix.ok, f"{floor_name}: relocalization failed (matches={fix.n_match}, rms={fix.rms:.3f})"

        T_ws_corr = fix.C @ T_ws_bad
        pos_err_mm = 1000.0 * float(np.linalg.norm(T_ws_corr[:3, 3] - T_ws_true[:3, 3]))
        yaw_err_deg = abs(math.degrees(math.atan2(
            (T_ws_corr[:3, :3].T @ T_ws_true[:3, :3])[1, 0],
            (T_ws_corr[:3, :3].T @ T_ws_true[:3, :3])[0, 0],
        )))
        print(f"  [{floor_name}] 260mm/5.0deg/80mm-z drift -> {pos_err_mm:.1f} mm / {yaw_err_deg:.2f} deg in {dt_ms:.1f} ms (matches={fix.n_match}, rms={1000*fix.rms:.1f} mm)")
        assert pos_err_mm < 35.0, f"{floor_name}: pos_err={pos_err_mm:.1f} mm too high ({dt_ms:.1f} ms)"
        assert yaw_err_deg < 0.8, f"{floor_name}: yaw_err={yaw_err_deg:.2f} deg too high ({dt_ms:.1f} ms)"
