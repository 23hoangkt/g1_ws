#!/usr/bin/env python3
"""Adapter: MuJoCo lidar rays -> StationTracker -> the pelvis pose a station-relative localizer would deliver.

The robot's own physics loop calls on_substep() after every 2.5 ms physics step; the localizer casts that step's
rays from the sensor pose of that instant, and when 40 steps (one 0.1 s frame) are in, registers the scan against
the taught reference.  The result is delivered `compute_s` after the end of the frame and held until the next one,
so the pose the controller sees is 0.04..0.14 s old and updates at 10 Hz, as with a real stack.

No strategy logic here: the controller only calls measure().
"""
import math
from dataclasses import dataclass, field

import numpy as np

from dock_domain import DockController, Goal
from dock_env import DT, POLICY_DT
from icp_domain import (IcpParams, Reference, StationTracker, TrackerParams, inv, make_T, planar_pose, planar_sigma)
from lidar_model import PTS_PER_FRAME, PTS_PER_STEP, RANGE_SIGMA, STEPS_PER_FRAME, LidarSim
from station import StationScene, plain_reference

REF_BOX = ((0.2, -1.8, 0.2), (1.6, 1.8, 2.5))        # part of the world the teach scan keeps (the rack and a margin)


@dataclass(frozen=True)
class LocalizerParams:
    tracker: TrackerParams = TrackerParams()
    range_sigma: float = RANGE_SIGMA
    range_bias: float = 0.0              # m, constant range error of the live sensor
    compute_s: float = 0.04              # s, from the end of the frame to the pose being available
    init_sigma_pos: float = 0.03         # m, error of the coarse pose the tracker starts from (per axis)
    init_sigma_yaw: float = math.radians(2.0)
    use_hint: bool = False               # fuse with the global localizer's pose every frame (see StationTracker.update)


class StationLocalizer:
    def __init__(self, env, ref: Reference, params: LocalizerParams = LocalizerParams(), seed: int = 0):
        self.env, self.ref, self.p = env, ref, params
        self.lidar = LidarSim(env.m, env.d, sigma=params.range_sigma, bias=params.range_bias, seed=seed)
        self.rng = np.random.default_rng(seed + 1)
        self.T_LP = None
        self._hint = None
        self.active = False
        self.n_valid = 0

    # the pelvis frame -> lidar frame transform is rigid (the 12-DoF model fuses torso, head and arms into the pelvis)
    def _T_world_pelvis(self):
        d, b = self.env.d, self.env.pelvis
        T = np.eye(4)
        T[:3, :3] = d.xmat[b].reshape(3, 3)
        T[:3, 3] = d.xpos[b]
        return T

    def start(self, coarse):
        """Hand-over: start tracking from a coarse pelvis pose (x, y, yaw) from the global localizer.  Roll, pitch and
        height come from the robot's own state estimate (here: the true values)."""
        R, p = self.lidar.sensor_pose()
        T_WL = np.eye(4)
        T_WL[:3, :3], T_WL[:3, 3] = R, p
        T_WP = self._T_world_pelvis()
        self.T_LP = inv(T_WL) @ T_WP                 # lidar -> pelvis (rigid)
        x, y, yaw = coarse
        yaw_true = planar_pose(T_WP)[2]
        T_init_P = T_WP.copy()
        T_init_P[:3, :3] = make_T(0, 0, 0, yaw - yaw_true)[:3, :3] @ T_WP[:3, :3]
        T_init_P[:2, 3] = (x, y)
        self.tracker = StationTracker(self.ref, T_init_P @ inv(self.T_LP), self.p.tracker)
        self.coarse = planar_pose(T_init_P)
        self.latest = self.coarse
        self.n_sub = 0
        self.t0 = self.env.t                       # sim time at which this localizer started
        self.n_valid = 0
        self._pts, self._sub, self._Ts = [], [], []
        self._pending = []
        self.log = []
        self.active = True

    def begin(self, offset=None):
        """Start right away from the true pose plus a localization error (random, or the fixed offset
        (dx, dy, dyaw)).  Call right after env.reset()."""
        x, y, yaw = self.env.pose
        dx, dy = self.rng.normal(0.0, self.p.init_sigma_pos, 2)
        dyaw = float(self.rng.normal(0.0, self.p.init_sigma_yaw))
        if offset is not None:
            dx, dy, dyaw = offset
        self.start((x + dx, y + dy, yaw + dyaw))

    def set_hint(self, pose):
        """Latest pelvis pose (x, y, yaw) of the global localizer; used at the end of each frame when use_hint."""
        self._hint = pose

    def _sensor_pose_from(self, planar, T_end):
        """Sensor pose that has the pelvis at the planar pose (x, y, yaw), roll, pitch and height as at T_end."""
        T_WP = T_end @ self.T_LP
        T = T_WP.copy()
        T[:3, :3] = make_T(0, 0, 0, planar[2] - planar_pose(T_WP)[2])[:3, :3] @ T_WP[:3, :3]
        T[:2, 3] = planar[:2]
        return T @ inv(self.T_LP)

    def on_substep(self, i):
        if not self.active:
            return
        self.n_sub += 1
        s = (self.n_sub - 1) % STEPS_PER_FRAME
        frame = (self.n_sub - 1) // STEPS_PER_FRAME
        R, p, pts = self.lidar.cast(frame * PTS_PER_FRAME + s * PTS_PER_STEP + np.arange(PTS_PER_STEP))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        self._pts.append(pts)
        self._sub.append(np.full(len(pts), s, dtype=np.int32))
        self._Ts.append(T)
        if s == STEPS_PER_FRAME - 1:
            self._finish_frame()

    def feed(self, frame):
        """Register a frame cast elsewhere (a FrameCaster shared with another consumer, e.g. FAST-LIO)."""
        if not self.active:
            return
        self._pts, self._sub, self._Ts = [frame.pts], [frame.sub], list(frame.Ts)
        self._finish_frame(t_end=frame.t_end)

    def _finish_frame(self, t_end=None):
        pts, sub, Ts = np.concatenate(self._pts), np.concatenate(self._sub), self._Ts
        self._pts, self._sub, self._Ts = [], [], []
        T_end = Ts[-1]
        T_rel = None
        if self.p.tracker.deskew == "oracle":
            T_rel = np.stack([inv(T_end) @ T for T in Ts])
        T_hint = self._sensor_pose_from(self._hint, T_end) if (self.p.use_hint and self._hint is not None) else None
        res = self.tracker.update(pts, sub, T_rel, T_hint)
        self.n_valid = self.n_valid + 1 if res.ok else 0
        t_end = self.t0 + self.n_sub * DT if t_end is None else t_end
        est = planar_pose(self.tracker.T @ self.T_LP)         # last accepted pose (stale if this frame was rejected)
        raw = planar_pose(res.T @ self.T_LP)
        true = planar_pose(T_end @ self.T_LP)
        sig = planar_sigma(res.T, res, self.T_LP, self.p.range_sigma) if res.n_match >= 6 else (np.nan,) * 3
        self.log.append(dict(t=t_end, est=est, raw=raw, true=true, ok=bool(res.ok), gated=bool(res.gated), n_match=res.n_match, rms=res.rms,
                             iters=res.iters, sigma=tuple(float(v) for v in sig)))
        ready = math.ceil(round((t_end + self.p.compute_s) / POLICY_DT, 6))
        self._pending.append((ready, est))

    def measure(self):
        """The pelvis pose (x, y, yaw) available at this tick (call before env.step)."""
        while self._pending and self._pending[0][0] <= self.env.tick:
            self.latest = self._pending.pop(0)[1]
        return self.latest


# ---------------------------------------------------------------- teaching the station ----------------------------
_REF_CACHE = {}


def teach_reference(env, scene: StationScene, variant: str, range_bias: float = 0.0, seed: int = 12345,
                    hold_s: float = 8.0, voxel: float = 0.02) -> Reference:
    """Park the empty-handed robot at the dock pose and record the station for hold_s seconds while it marches in
    place; the scans are placed in the world with the true sensor poses (teach-time pose = the definition of the
    goal).  Cached per process."""
    key = (variant, round(range_bias, 6), hold_s, voxel)
    if key in _REF_CACHE:
        return _REF_CACHE[key]
    if variant == "plain":                      # a flat face is given as an exact plane, not taught
        _REF_CACHE[key] = Reference(*plain_reference())
        return _REF_CACHE[key]
    scene.apply(variant, np.random.default_rng(0))
    env.reset(0.0, 0.0, 0.0, tote_kg=0.0)
    lidar = LidarSim(env.m, env.d, bias=range_bias, seed=seed)
    ctrl = DockController(Goal(0, 0, 0), "pi_avg", dt=POLICY_DT)
    n, chunks = [0], []

    def hook(i):
        n[0] += 1
        s, frame = (n[0] - 1) % STEPS_PER_FRAME, (n[0] - 1) // STEPS_PER_FRAME
        R, p, pts = lidar.cast(frame * PTS_PER_FRAME + s * PTS_PER_STEP + np.arange(PTS_PER_STEP))
        if n[0] * DT > 2.0:
            chunks.append(pts @ R.T + p)

    for _ in range(int(round(hold_s / POLICY_DT))):
        env.step(ctrl.step(env.pose), on_substep=hook)
    P = np.concatenate(chunks)
    lo, hi = np.array(REF_BOX[0]), np.array(REF_BOX[1])
    P = P[np.all((P > lo) & (P < hi), axis=1)]
    _REF_CACHE[key] = Reference.from_points(P, voxel=voxel)
    return _REF_CACHE[key]
