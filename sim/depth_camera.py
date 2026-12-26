#!/usr/bin/env python3
"""A simulated Intel RealSense D435 depth camera on the G1, by ray casting (no OpenGL), same machinery as the lidar.

Mounted as in the robot's URDF: d435_link on torso_link at (0.058, 0.018, 0.430) m, pitched 47.6 deg DOWN.  In the 12-DoF
model the torso is fused into the pelvis body, so the camera is rigid with the pelvis frame.  Depth FOV 87 x 58 deg,
424 x 240 pixels (every `stride`-th one is cast), depth noise sigma_z = a z^2 + b (stereo: grows with the square of the range;
1 mm at 0.5 m, 1.5 cm at 2 m), no return closer than min_range.  The robot's own body is not a target (it is moved to a
geom group the rays skip) and neither are the arms or the carried tote's mass: only the tote geometry the scene contains.

The camera frame is x forward, y left, z up (the d435_link frame).  A depth image holds z along the optical axis, not the ray length.
"""
import math
from dataclasses import dataclass, replace

import numpy as np
import mujoco

from lidar_model import hide_robot_geoms


@dataclass(frozen=True)
class CameraSpec:
    width: int = 424
    height: int = 240
    hfov_deg: float = 87.0
    vfov_deg: float = 58.0
    stride: int = 2                                   # cast every 2nd pixel in u and v: 212 x 120 = 25 k rays (~12 ms)
    mount_pos: tuple = (0.0576235, 0.01753, 0.42987)  # in the pelvis frame
    mount_pitch: float = 0.8307767239493009           # rad, positive = looking down
    min_range: float = 0.2
    max_range: float = 6.0
    noise_a: float = 0.0037
    noise_b: float = 0.0005

    def with_pitch_deg(self, deg):
        return replace(self, mount_pitch=math.radians(deg))


@dataclass
class DepthFrame:
    depth: np.ndarray        # (Hs, Ws) z along the optical axis [m], nan where there is no return
    pts_cam: np.ndarray      # (M, 3) the valid returns in the camera frame
    T_wc: np.ndarray         # true camera pose in the world (4x4): truth, for evaluation only


class DepthCamera:
    def __init__(self, m, d, pelvis_body, spec: CameraSpec = CameraSpec(), seed: int = 0):
        self.m, self.d, self.pelvis, self.spec = m, d, pelvis_body, spec
        hide_robot_geoms(m)
        self.mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.rng = np.random.default_rng(seed)
        W, H, st = spec.width, spec.height, spec.stride
        fx = (W / 2) / math.tan(math.radians(spec.hfov_deg) / 2)
        fy = (H / 2) / math.tan(math.radians(spec.vfov_deg) / 2)
        us, vs = np.arange(st // 2, W, st), np.arange(st // 2, H, st)
        U, V = np.meshgrid(us, vs)
        self.shape = U.shape
        a = np.stack([np.ones(U.size), -(U.ravel() - W / 2) / fx, -(V.ravel() - H / 2) / fy], axis=1)   # x forward, y left, z up
        self.a = a                                         # the ray with unit depth: p = z * a
        self.norm = np.linalg.norm(a, axis=1)
        self.u = a / self.norm[:, None]
        c, s = math.cos(spec.mount_pitch), math.sin(spec.mount_pitch)
        self.R_pc = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])     # camera -> pelvis (x forward goes down for a positive pitch)
        self.p_pc = np.asarray(spec.mount_pos, dtype=float)
        n = a.shape[0]
        self._geom = np.zeros(n, dtype=np.int32)
        self._dist = np.zeros(n)

    def pose_world(self):
        """True (R, p) of the camera in the world right now."""
        mujoco.mj_kinematics(self.m, self.d)
        R_wp = self.d.xmat[self.pelvis].reshape(3, 3)
        return R_wp @ self.R_pc, R_wp @ self.p_pc + self.d.xpos[self.pelvis]

    def capture(self) -> DepthFrame:
        sp = self.spec
        R, p = self.pose_world()
        mujoco.mj_multiRay(self.m, self.d, p, (self.u @ R.T).reshape(-1), self.mask, True, -1, self._geom, self._dist, None,
                           len(self.u), sp.max_range * 1.5)
        z = np.where(self._geom >= 0, self._dist / self.norm, np.nan)
        z[(z < sp.min_range) | (z > sp.max_range)] = np.nan
        ok = np.isfinite(z)
        z[ok] += self.rng.normal(0.0, sp.noise_a * z[ok] ** 2 + sp.noise_b)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return DepthFrame(z.reshape(self.shape), z[ok, None] * self.a[ok], T)

    # ---- frames ----
    def to_pelvis(self, pts_cam):
        return pts_cam @ self.R_pc.T + self.p_pc

    def to_world(self, pts_cam, T_wp):
        """Camera points in the world through a (true or estimated) pelvis pose T_wp (4x4)."""
        return self.to_pelvis(pts_cam) @ T_wp[:3, :3].T + T_wp[:3, 3]
