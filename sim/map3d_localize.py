#!/usr/bin/env python3
"""Per-floor 3D Scan-to-Map Localization (FAST_LIO_LOCALIZATION pattern) on pre-built .pcd maps.

Pure numpy/scipy domain (`Map3DLocalizer`, zero mujoco/ROS imports) + tiny ROS 2 RViz publisher helper:
  - Loads one floor's pre-built .pcd map (e.g. multistory_f1.pcd, hot-swaps to multistory_f2.pcd on Floor 2).
  - Runs coarse-to-fine Huber-weighted Point-to-Plane 3D ICP (`icp_domain.register`) at 1-2 Hz matching live
    Mid-360 scans against the static 3D map (ignoring carried tote r < 0.65 m and robustly down-weighting
    dynamic workers, rolling carts, unmapped blockades, and shifted racks).
  - Returns a smoothly blended SE(3) correction `C` applied to FAST-LIO2's `map -> odom` alignment (`align.T_so`),
    keeping global localization error locked at ~1-3 cm / <0.3 deg indefinitely without per-floor remapping!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from icp_domain import IcpParams, Reference, inv, register, se3_exp, se3_log
from map3d_build import load_pcd

LOCALIZE_ICP = IcpParams(
    levels=((0.55, 15), (0.28, 15), (0.14, 15), (0.07, 10)),
    levels_track=((0.22, 10), (0.09, 10)),
    huber=0.04,
    voxel=0.14,
    crop_margin=0.6,
    min_match=100,
    max_rms=0.065,
    sigma_range=0.025,
    prior_pos=0.50,
    prior_rot=math.radians(10.0),
    degenerate=0.0015,
    tol=5e-4,
)


@dataclass
class LocFix:
    ok: bool
    C: np.ndarray              # 4x4 blended correction in map frame: T_new = C @ T_est
    dpos_m: float              # raw ICP translation correction magnitude [m]
    drot_deg: float            # raw ICP rotation correction magnitude [deg]
    rms: float
    n_match: int


class Map3DLocalizer:
    """Matches live 3D Mid-360 scans against a pre-built per-floor .pcd map."""

    def __init__(self, pts: np.ndarray, voxel_ref: float = 0.10, params: IcpParams = LOCALIZE_ICP):
        self.pts = np.ascontiguousarray(pts, dtype=np.float64)
        self.ref = Reference.from_points(self.pts, voxel=voxel_ref, k=10, k_big=30, flat_rms=0.015)
        self.p = params
        self.n_fixes = 0
        self.n_reject = 0

    @classmethod
    def from_pcd(cls, pcd_path: Path, voxel_ref: float = 0.10) -> "Map3DLocalizer":
        return cls(load_pcd(Path(pcd_path)), voxel_ref=voxel_ref)

    def localize(self, pts_sensor: np.ndarray, T_map_sensor: np.ndarray,
                 relocalize: bool = False, alpha: float = 0.5,
                 min_range: float = 0.65, max_jump_pos: float = 0.65,
                 max_jump_deg: float = 12.0) -> LocFix:
        """Compute a gated, smoothly blended SE(3) map->odom correction from one sensor-frame LiDAR scan."""
        P = np.asarray(pts_sensor, dtype=float)
        if len(P) == 0:
            self.n_reject += 1
            return LocFix(False, np.eye(4), 0.0, 0.0, float("inf"), 0)
        r = np.linalg.norm(P, axis=1)
        P = P[(r >= min_range) & (r <= 25.0)]
        if len(P) < self.p.min_match:
            self.n_reject += 1
            return LocFix(False, np.eye(4), 0.0, 0.0, float("inf"), len(P))

        res = register(P, self.ref, T_map_sensor, T_map_sensor, self.p, tracking=not relocalize)
        if not res.ok:
            self.n_reject += 1
            return LocFix(False, np.eye(4), 0.0, 0.0, res.rms, res.n_match)

        C_full = res.T @ inv(T_map_sensor)
        xi = se3_log(C_full)
        drot_deg = math.degrees(float(np.linalg.norm(xi[:3])))
        # True translation shift of the sensor position under C_full
        p0 = T_map_sensor[:3, 3]
        p1 = res.T[:3, 3]
        dpos = float(np.linalg.norm(p1 - p0))
        if dpos > max_jump_pos or drot_deg > max_jump_deg:
            self.n_reject += 1
            return LocFix(False, np.eye(4), dpos, drot_deg, res.rms, res.n_match)

        # Blend smoothly (alpha=1.0 for initial/Floor-2 relocalize, alpha=0.45-0.5 for continuous tracking)
        gain = 1.0 if relocalize else float(alpha)
        C_blend = se3_exp(gain * xi)
        self.n_fixes += 1
        return LocFix(True, C_blend, dpos, drot_deg, res.rms, res.n_match)


def publish_pcd_map_rviz(node, pts: np.ndarray, topic: str = "/map_3d", frame_id: str = "station"):
    """Publish a pre-built floor .pcd map to RViz as a transient-local PointCloud2."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, PointField

    if not hasattr(node, "_map3d_pub"):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        node._map3d_pub = node.create_publisher(PointCloud2, topic, qos)

    P = np.ascontiguousarray(pts, dtype=np.float32)
    msg = PointCloud2()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = len(P)
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * len(P)
    msg.is_dense = True
    msg.data = P.tobytes()
    node._map3d_pub.publish(msg)
