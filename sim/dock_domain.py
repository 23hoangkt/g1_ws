#!/usr/bin/env python3
"""Docking logic, pure Python (numpy only: no mujoco, no rclpy).

The controller sees only a pose measurement (x, y, yaw) and returns a base velocity command
(vx, vy, wz) in the body frame.  Today the pose is the simulator's ground truth; later it can be the
SLAM estimate with noise and latency, and the same class can be wrapped as a Nav2 plugin.

Modes (what the experiment compares):
  stop    approach, then command zero once inside a goal-checker tolerance (what a stock AMR stack does)
  p       approach, then keep correcting with a proportional pose servo
  pi      p + integral action (cancels the policy's constant drift)
  pi_avg  pi, fed with the pose averaged over one gait period (rejects stepping sway, adds lag)
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


@dataclass(frozen=True)
class Goal:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def body_error(goal: Goal, pose) -> tuple:
    """Goal pose expressed in the robot's yaw-aligned body frame: (ex, ey, eyaw)."""
    x, y, yaw = pose
    dx, dy = goal.x - x, goal.y - y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, -s * dx + c * dy, wrap(goal.yaw - yaw)


class MovingAverage:
    """Moving average of a pose over n samples, with yaw unwrapped so +-pi does not break the mean."""

    def __init__(self, n: int):
        self.buf = deque(maxlen=n)
        self._yaw_u = None
        self._last = None

    def update(self, pose) -> tuple:
        x, y, yaw = pose
        self._yaw_u = yaw if self._last is None else self._yaw_u + wrap(yaw - self._last)
        self._last = yaw
        self.buf.append((x, y, self._yaw_u))
        mx, my, myaw = np.mean(self.buf, axis=0)
        return float(mx), float(my), wrap(float(myaw))


@dataclass
class Params:
    vmax: float = 0.4        # m/s
    wmax: float = 0.6        # rad/s
    acc: float = 0.5         # m/s^2   command rate limit (the policy was never trained on step changes)
    wacc: float = 1.5        # rad/s^2
    kp: float = 0.8          # 1/s
    kpw: float = 1.0         # 1/s
    ki: float = 0.15         # 1/s^2
    kiw: float = 0.10        # 1/s^2
    i_max: float = 0.25      # m/s   anti-windup bound on the integral term
    iw_max: float = 0.25     # rad/s
    i_zone: float = 0.30     # m     integrate only this close to the goal
    vlim0: float = 0.2       # m/s   speed limit at the goal (grows 0.5 m/s per m of distance); a payload that makes the policy drift faster than this needs more
    near: float = 1.0        # m     switch from drive-to-point to pose servo
    avg_ticks: int = 40      # 0.8 s at 50 Hz = one gait period
    stop_pos: float = 0.05   # m     goal-checker tolerance used by mode "stop"
    stop_yaw: float = math.radians(5)


class DockController:
    MODES = ("stop", "p", "pi", "pi_avg")

    def __init__(self, goal: Goal, mode: str, params: Params | None = None, dt: float = 0.02):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.goal, self.mode, self.p, self.dt = goal, mode, params or Params(), dt
        self.avg = MovingAverage(self.p.avg_ticks) if mode == "pi_avg" else None
        self.use_i = mode in ("pi", "pi_avg")
        self.phase = "far"
        self.frozen = False
        self.i = np.zeros(3)          # integral of body-frame (ex, ey, eyaw)
        self.cmd = np.zeros(3)        # last command (after rate limiting)
        self.bias = np.zeros(3)       # constant command added in the far phase (cancels a known drift, e.g. the policy's with a payload)

    def step(self, pose) -> tuple:
        P, dt = self.p, self.dt
        meas = self.avg.update(pose) if self.avg else pose
        ex, ey, ew = body_error(self.goal, meas)
        dist = math.hypot(ex, ey)

        if self.frozen:
            target = (0.0, 0.0, 0.0)
        else:
            if self.phase == "far" and dist < P.near:
                self.phase = "near"
            elif self.phase == "near" and dist > 1.4 * P.near:
                self.phase = "far"
            if self.phase == "far":                       # drive at the goal point, steer onto it
                bearing = math.atan2(ey, ex)
                target = (P.vmax * clip(1.0 - abs(bearing) / 0.8, 0.0, 1.0) + self.bias[0], self.bias[1],
                          clip(1.5 * bearing, -P.wmax, P.wmax) + self.bias[2])
            else:                                         # holonomic pose servo
                if self.use_i and dist < P.i_zone:
                    self.i += np.array([ex, ey, ew]) * dt
                    lim = np.array([P.i_max / P.ki, P.i_max / P.ki, P.iw_max / P.kiw])
                    self.i = np.clip(self.i, -lim, lim)
                vlim = min(P.vmax, P.vlim0 + 0.5 * dist)
                scale = max(0.3, 1.0 - abs(ew) / 2.0)     # misaligned in yaw: move slower while turning
                ki, kiw = (P.ki, P.kiw) if self.use_i else (0.0, 0.0)
                target = (clip(scale * (P.kp * ex + ki * self.i[0]), -vlim, vlim),
                          clip(scale * (P.kp * ey + ki * self.i[1]), -vlim, vlim),
                          clip(P.kpw * ew + kiw * self.i[2], -P.wmax, P.wmax))
            if self.mode == "stop" and dist < P.stop_pos and abs(ew) < P.stop_yaw:
                self.frozen = True
                target = (0.0, 0.0, 0.0)

        step = np.array([P.acc, P.acc, P.wacc]) * dt      # rate limit each axis
        self.cmd = self.cmd + np.clip(np.array(target) - self.cmd, -step, step)
        return float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])


class ArrivalDetector:
    """'Docked' = gait-averaged pose error stays inside the tolerance for hold_ticks in a row."""

    def __init__(self, goal: Goal, tol_pos: float, tol_yaw: float, avg_ticks: int = 40, hold_ticks: int = 50):
        self.goal, self.tol_pos, self.tol_yaw, self.hold_ticks = goal, tol_pos, tol_yaw, hold_ticks
        self.avg = MovingAverage(avg_ticks)
        self.run = 0

    def update(self, pose) -> bool:
        ex, ey, ew = body_error(self.goal, self.avg.update(pose))
        inside = math.hypot(ex, ey) <= self.tol_pos and abs(ew) <= self.tol_yaw
        self.run = self.run + 1 if inside else 0
        return self.run >= self.hold_ticks


@dataclass(frozen=True)
class SensorSpec:
    """What the SLAM stack hands the controller, relative to the true pose (defaults = a perfect sensor)."""
    rate_hz: float = 50.0         # pose updates per second (the last value is held between updates)
    latency_s: float = 0.0        # age of the pose when it arrives
    sigma_pos: float = 0.0        # m, white noise per update and axis
    sigma_yaw: float = 0.0        # rad
    bias_pos: float = 0.0         # m, constant world-frame offset (map-registration error); direction drawn per trial
    bias_yaw: float = 0.0         # rad, constant offset; sign drawn per trial
    mount: str = "pelvis"         # "pelvis": the pose of the base itself
                                  # "head_2d": sensor on the head, base inferred with a static planar offset (ignores lean)
    lever_xy: tuple = (0.0, 0.0)  # sensor position in the base frame (used by "head_2d")


class PoseSensor:
    """Turns true poses into what a SLAM stack would deliver: sampled, delayed, noisy, biased.

    The bias direction and the noise sequence come from one seeded generator that is always drawn in the same
    order, so two specs with the same seed share their randomness (common random numbers): a sweep over sigma
    compares like with like."""

    def __init__(self, spec: SensorSpec, seed: int, dt: float = 0.02):
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        ang, sgn = self.rng.uniform(0.0, 2 * math.pi), self.rng.choice((-1.0, 1.0))
        self.bias = (spec.bias_pos * math.cos(ang), spec.bias_pos * math.sin(ang), spec.bias_yaw * float(sgn))
        self.period = max(1, round(1.0 / (spec.rate_hz * dt)))
        self.buf = deque(maxlen=int(round(spec.latency_s / dt)) + 1)
        self.k = 0
        self.last = None

    def measure(self, base_pose, sensor_pose=None) -> tuple:
        """base_pose: true (x, y, yaw) of the base; sensor_pose: true (x, y, yaw) of the sensor if it is on the head."""
        s = self.spec
        if s.mount == "head_2d":
            if sensor_pose is None:
                raise ValueError("mount 'head_2d' needs the sensor pose")
            xh, yh, yawh = sensor_pose
            c, sn = math.cos(yawh), math.sin(yawh)
            src = (xh - (c * s.lever_xy[0] - sn * s.lever_xy[1]), yh - (sn * s.lever_xy[0] + c * s.lever_xy[1]), yawh)
        else:
            src = tuple(base_pose)
        self.buf.append(src)
        if self.k % self.period == 0:                      # a new update: the pose from latency_s ago
            x, y, yaw = self.buf[0]
            nx, ny, nw = self.rng.standard_normal(3)
            self.last = (x + self.bias[0] + s.sigma_pos * float(nx), y + self.bias[1] + s.sigma_pos * float(ny),
                         wrap(yaw + self.bias[2] + s.sigma_yaw * float(nw)))
        self.k += 1
        return self.last


def window_stats(poses, goal: Goal, avg_ticks: int = 40, history=()) -> dict:
    """Error statistics over a window of poses (n x 3).

    'inst' = error of each sample (what a hand would see at one instant);
    'avg'  = error of the gait-averaged pose (what a controller can hope to hold).
    `history` = poses just before the window, so the average is already a full gait period at its first sample
    (a moving average that starts from an empty buffer is biased for the first period)."""
    poses = np.asarray(poses, dtype=float)
    inst = np.array([math.hypot(*body_error(goal, p)[:2]) for p in poses])
    yaw_inst = np.array([abs(body_error(goal, p)[2]) for p in poses])
    ma = MovingAverage(avg_ticks)
    for p in history:
        ma.update(tuple(p))
    avg = [body_error(goal, ma.update(tuple(p))) for p in poses]
    avg_pos = np.array([math.hypot(a[0], a[1]) for a in avg])
    avg_yaw = np.array([abs(a[2]) for a in avg])
    return dict(inst_mean=float(inst.mean()), inst_p95=float(np.percentile(inst, 95)), inst_max=float(inst.max()),
                avg_max=float(avg_pos.max()), avg_mean=float(avg_pos.mean()),
                yaw_inst_max=float(yaw_inst.max()), yaw_avg_max=float(avg_yaw.max()))
