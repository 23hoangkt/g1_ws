#!/usr/bin/env python3
"""Frames of a lidar-inertial odometry used as the global pose, pure numpy (no mujoco, no rclpy).

An odometry has no idea where the station is: its world frame is wherever the robot's IMU was when it started.
The chain from the station frame to the pelvis is

    T_station_pelvis(t) = T_station_odom  @  T_odom_imu(t)  @  T_imu_pelvis,

with T_odom_imu from the odometry, T_imu_pelvis a rigid mount, and T_station_odom fixed once, at the start, from the
best available estimate of where the robot is (a map-based localizer such as AMCL).  An error in that initial
estimate is therefore a misalignment of the whole odometry frame: a heading error grows into a position error
with the distance travelled (1 deg over 4 m = 7 cm).
"""
import math

import numpy as np

from icp_domain import inv, perturb_planar, planar_pose  # noqa: F401  (re-exported for callers)


class StationAlignment:
    def __init__(self, T_pelvis_imu):
        self.T_PI = np.asarray(T_pelvis_imu, dtype=float)
        self.T_so = None                       # station <- odom

    @property
    def ready(self):
        return self.T_so is not None

    def initialize(self, T_station_pelvis_est, T_odom_imu0):
        """Pin the odometry frame: at the first odometry pose, the pelvis is where the localizer says it is."""
        self.T_so = np.asarray(T_station_pelvis_est) @ self.T_PI @ inv(T_odom_imu0)

    def pelvis(self, T_odom_imu):
        """Pelvis pose (4x4) in the station frame."""
        return self.T_so @ np.asarray(T_odom_imu) @ inv(self.T_PI)

    # ---- re-anchoring at a station ----------------------------------------------------------------------------------
    @staticmethod
    def correction(pairs):
        """The planar rigid correction C (4x4, about z) that maps the odometry chain's pelvis pose onto a better estimate.
        pairs: [((x, y, yaw) better estimate, (x, y, yaw) from the odometry chain)], taken at the same instants.  Both
        poses of a pair share the gait sway, so it cancels in the difference; averaging over a window removes the rest.
        Returns (C, spread) where spread = (rotation std [rad], translation std [m]) of the pairs."""
        d_th, ts = [], []
        for est, lio in pairs:
            th = math.atan2(math.sin(est[2] - lio[2]), math.cos(est[2] - lio[2]))
            c, s = math.cos(th), math.sin(th)
            ts.append((est[0] - (c * lio[0] - s * lio[1]), est[1] - (s * lio[0] + c * lio[1])))
            d_th.append(th)
        th = math.atan2(float(np.mean(np.sin(d_th))), float(np.mean(np.cos(d_th))))
        t = np.mean(ts, axis=0)
        C = np.eye(4)
        C[:2, :2] = [[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]
        C[:2, 3] = t
        return C, (float(np.std(d_th)), float(np.max(np.std(ts, axis=0))))

    def reanchor(self, pairs):
        """Pin the odometry frame again at a station: the station-relative localizer (ICP) knows where the pelvis is far
        better than the initial alignment did, so every pose from now on is corrected by the mean disagreement.  The
        error that was a heading error times the distance from the start is reset to the localizer's own (here ~0.03 deg).
        Returns the correction as (dx, dy, dyaw) at the origin of the station frame."""
        C, spread = self.correction(pairs)
        self.T_so = C @ self.T_so
        return float(C[0, 3]), float(C[1, 3]), math.atan2(C[1, 0], C[0, 0]), spread
