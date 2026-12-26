#!/usr/bin/env python3
"""Ray-cast Livox Mid-360 approximation, reusable outside the rosbag recorder (no ROS imports).

Same sensor model as record_bag.py (test_icp_domain.py checks the constants still match): 360 deg azimuth,
-7..+52 deg elevation, 200k pts/s as a non-repeating low-discrepancy pattern, 2 cm range noise.  Adds an optional
constant range bias, to study what a systematic range error does to a station-relative pose.

One physics step (2.5 ms) casts PTS_PER_STEP rays, each from the sensor pose of that instant, so the motion
distortion caused by the walking gait is physical.  A frame is STEPS_PER_FRAME steps (0.1 s, 20 000 rays).
"""
import math
from dataclasses import dataclass

import numpy as np
import mujoco

PTS_PER_FRAME = 20000
STEPS_PER_FRAME = 40                       # 10 Hz
PTS_PER_STEP = PTS_PER_FRAME // STEPS_PER_FRAME
STEP_DT = 0.0025                           # physics step [s] (the recorder's DT); a frame is 0.1 s
IMU_EVERY = 2                              # physics steps per IMU sample (200 Hz)
EL_MIN, EL_MAX = math.radians(-7.0), math.radians(52.0)
MIN_RANGE, MAX_RANGE = 0.1, 40.0
RANGE_SIGMA = 0.02
R2_A1, R2_A2 = 0.7548776662466927, 0.5698402909980532
ROBOT_GROUP = 2                            # robot geoms move here so rays (mask: group 0 only) never test them


def hide_robot_geoms(m):
    """Move the geoms of every body that moves (the robot) to ROBOT_GROUP: rays (mask: group 0 only) never test them, and testing the
    robot's meshes is slow.  A static body (rack B) is welded to the world (weld id 0), a mocap body (mission_tote), and a free
    physical tote (carry_tote) are meant to be seen: all stay targets."""
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if m.body_weldid[b] != 0 and m.body_mocapid[b] < 0 and "tote" not in name:
            m.geom_group[g] = ROBOT_GROUP


def pattern(j):
    """Unit ray directions in the sensor frame for ray indices j (any integer array)."""
    u = (0.5 + R2_A1 * j) % 1.0
    v = (0.5 + R2_A2 * j) % 1.0
    az = 2 * math.pi * u
    el = EL_MIN + (EL_MAX - EL_MIN) * v
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)


class LidarSim:
    def __init__(self, m, d, site="mid360", sigma=RANGE_SIGMA, bias=0.0, seed=0):
        self.m, self.d = m, d
        self.sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
        self.sigma, self.bias = sigma, bias
        self.rng = np.random.default_rng(seed)
        self.mask = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        hide_robot_geoms(m)                            # the robot is not a lidar target
        self._dist = np.zeros(PTS_PER_STEP)
        self._geom = np.zeros(PTS_PER_STEP, dtype=np.int32)

    def sensor_pose(self):
        """(R, p) of the sensor in the world right now."""
        mujoco.mj_kinematics(self.m, self.d)           # site poses are stale right after mj_step
        return self.d.site_xmat[self.sid].reshape(3, 3).copy(), self.d.site_xpos[self.sid].copy()

    def cast(self, j):
        """Cast rays j (int array, PTS_PER_STEP long) from the current sensor pose.
        Returns (R, p, points in the sensor frame (n, 3))."""
        R, p, pts, _ = self.cast_lines(j)
        return R, p, pts

    def cast_lines(self, j):
        """As cast(), plus the scan line (ray index % 4) of every returned point."""
        R, p = self.sensor_pose()
        dirs = pattern(j)
        mujoco.mj_multiRay(self.m, self.d, p, (dirs @ R.T).reshape(-1), self.mask, True, -1,
                           self._geom, self._dist, None, len(j), MAX_RANGE)
        hit = (self._dist > MIN_RANGE) & (self._geom >= 0)
        r = self._dist[hit] + self.bias + self.rng.normal(0.0, self.sigma, int(hit.sum()))
        return R, p, dirs[hit] * r[:, None], (np.asarray(j)[hit] % 4).astype(np.uint8)


@dataclass
class Frame:
    index: int
    t_end: float            # s, end of the frame (= the time of the last slice)
    pts: np.ndarray         # (N, 3) points, each in the sensor frame of its own physics step
    sub: np.ndarray         # (N,) which of the STEPS_PER_FRAME slices the point belongs to
    line: np.ndarray        # (N,) scan line
    Ts: list                # true sensor pose (4x4) at every slice (truth: for oracle deskew and evaluation only)


class FrameCaster:
    """Casts one slice of rays per physics step and assembles frames; also samples the IMU at 200 Hz.

    Hook on_substep() into the robot's physics loop.  It returns (imu, frame): imu = (t, gyro, acc) on the steps that
    carry an IMU sample, frame = a completed Frame on the last step of a frame (otherwise None).  The IMU sample of
    the last step is returned before the frame, as in a bag, so a consumer can publish them in that order."""

    def __init__(self, m, d, sigma=RANGE_SIGMA, bias=0.0, seed=0):
        self.lidar = LidarSim(m, d, sigma=sigma, bias=bias, seed=seed)
        self.d = d
        self.reset()

    def reset(self):
        self.n_sub = 0
        self._pts, self._sub, self._line, self._Ts = [], [], [], []

    def on_substep(self, i):
        self.n_sub += 1
        s = (self.n_sub - 1) % STEPS_PER_FRAME
        frame_idx = (self.n_sub - 1) // STEPS_PER_FRAME
        R, p, pts, line = self.lidar.cast_lines(frame_idx * PTS_PER_FRAME + s * PTS_PER_STEP + np.arange(PTS_PER_STEP))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        self._pts.append(pts)
        self._sub.append(np.full(len(pts), s, dtype=np.int32))
        self._line.append(line)
        self._Ts.append(T)
        imu = None
        if self.n_sub % IMU_EVERY == 0:
            imu = (self.n_sub * STEP_DT, self.d.sensordata[0:3].copy(), self.d.sensordata[3:6].copy())
        frame = None
        if s == STEPS_PER_FRAME - 1:
            frame = Frame(frame_idx, self.n_sub * STEP_DT, np.concatenate(self._pts), np.concatenate(self._sub),
                          np.concatenate(self._line), self._Ts)
            self._pts, self._sub, self._line, self._Ts = [], [], [], []
        return imu, frame
