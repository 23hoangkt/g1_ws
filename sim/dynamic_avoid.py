#!/usr/bin/env python3
"""Dynamic warehouse actors (patrolling worker & rolling cart) + real LiDAR-based reactive avoidance.

Pure numpy/math (no mujoco, no ROS):
- DynamicActor: deterministic ping-pong patrol segment (x0, y0) <-> (x1, y1) at floor elevation `z0`.
- detect_dynamic_in_body: filters real Mid-360 LiDAR hits against known static map footprints (anything inside
  the free corridor at torso/cart height is a dynamic obstacle — zero ground truth!).
- MoverGuard (in use since 2026-12-24): tracks what moves, remembers and predicts it, and picks go / wait / get out of the way.
- ReactiveAvoid (the old one, kept for comparison): ISO-style forward safety zones for a humanoid carrying a 3 kg tote:
    * Stop/yield zone (x in [0.30, 1.65] m, |y| < 0.72 m): smoothly brake to hold position (`bias`) until clear.
    * Caution zone (x in [1.65, 2.70] m, |y| < 0.90 m): scale forward speed + gentle lateral sidestep away.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dock_domain import clip
from mission_domain import footprint_distance


@dataclass(frozen=True)
class DynamicActor:
    body_name: str
    p0: tuple[float, float]
    p1: tuple[float, float]
    z0: float
    speed: float
    radius: float
    phase0: float = 0.0
    dwell_s: float = 5.0       # realistic pause at each workstation endpoint (loading/unloading)

    def pos_at(self, t: float) -> tuple[float, float, float]:
        dx, dy = self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]
        dist = max(math.hypot(dx, dy), 1e-6)
        t_move = dist / max(self.speed, 1e-3)
        period = 2.0 * (t_move + self.dwell_s)
        tau = (t + self.phase0 * period) % period
        if tau < t_move:
            s = tau / t_move
        elif tau < t_move + self.dwell_s:
            s = 1.0
        elif tau < 2.0 * t_move + self.dwell_s:
            s = 1.0 - (tau - t_move - self.dwell_s) / t_move
        else:
            s = 0.0
        return (self.p0[0] + s * dx, self.p0[1] + s * dy, self.z0)


def actors_for_scene(scene: str) -> list[DynamicActor]:
    """Default patrolling worker + rolling cart positioned to genuinely cross the robot's travel corridor."""
    if scene == "multistory":
        return [
            # Worker patrolling across Floor 1 Transfer Hallway (crosses robot path from Door 1 -> Elevator)
            DynamicActor("dyn_worker_1", (-8.6, 1.4), (-8.6, 5.4), 0.0, speed=0.60, radius=0.30, phase0=0.10, dwell_s=5.0),
            # Rolling cart patrolling across Floor 2 Dispatch Room approach (crosses Door 2 -> Rack B)
            DynamicActor("dyn_cart_1", (-3.8, 6.2), (-3.8, 10.0), 3.40, speed=0.60, radius=0.38, phase0=0.35, dwell_s=5.0),
        ]
    if scene == "multiroom":
        return [
            DynamicActor("dyn_worker_1", (-8.0, 2.2), (-8.0, 7.6), 0.0, speed=0.60, radius=0.30, phase0=0.10, dwell_s=5.0),
            DynamicActor("dyn_cart_1", (-3.8, 6.2), (-3.8, 10.0), 0.0, speed=0.60, radius=0.38, phase0=0.35, dwell_s=5.0),
        ]
    return [
        DynamicActor("dyn_worker_1", (-6.2, -2.5), (-6.2, 2.5), 0.0, speed=0.60, radius=0.30, phase0=0.15, dwell_s=5.0),
    ]


def filter_dynamic_points(pts_world: np.ndarray, floor_z: float, static_footprints,
                          room: dict | None = None, static_margin: float = 0.35) -> np.ndarray:
    """Keep LiDAR points at actor height that lie well inside free map space (rejecting walls, racks, static obstacles)."""
    P = np.asarray(pts_world, dtype=float)
    if len(P) == 0:
        return np.zeros((0, 3))
    mask = (P[:, 2] >= floor_z + 0.25) & (P[:, 2] <= floor_z + 1.85)
    if room is not None:
        mask &= ((P[:, 0] > room["x0"] + static_margin) & (P[:, 0] < room["x1"] - static_margin) &
                 (P[:, 1] > room["y0"] + static_margin) & (P[:, 1] < room["y1"] - static_margin))
    P = P[mask]
    if len(P) == 0:
        return P
    # Vectorized rejection against all static footprints
    keep = np.ones(len(P), dtype=bool)
    for fp in static_footprints:
        if fp[0] == "cyl":
            _, cx, cy, r = fp
            keep &= np.hypot(P[:, 0] - cx, P[:, 1] - cy) > (r + static_margin)
        else:
            _, cx, cy, hx, hy, yaw = fp
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = P[:, 0] - cx, P[:, 1] - cy
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            dist = np.hypot(np.maximum(np.abs(lx) - hx, 0.0), np.maximum(np.abs(ly) - hy, 0.0))
            keep &= dist > static_margin
    return P[keep]


@dataclass
class AvoidParams:
    stop_x: float = 1.70       # m: dynamic obstacle closer than this in forward cone -> yield (closed-loop hold)
    slow_x: float = 2.40       # m: slow down proportionally along the A* path when within this distance
    stop_y: float = 0.78       # m: half-width of stop corridor (covers tote + gait sway + crossing margin)
    slow_y: float = 0.90       # m: half-width of caution corridor
    min_x: float = 0.55        # m: ignore carried tote right in front of chest (front face ~0.43 m + lean)
    min_pts: int = 10          # minimum LiDAR hits to confirm a dynamic obstacle (rejects single-ray noise)
    hold_clear_s: float = 0.50 # s: hysteresis after obstacle clears lane before resuming
    vy_step: float = 0.0       # m/s: keep strictly on A* centerline (never push sideways into doorway jambs!)


class ReactiveAvoid:
    """Stateful forward-corridor reactive safety shield for PathFollower commands."""

    def __init__(self, params: AvoidParams = AvoidParams()):
        self.P = params
        self.mode = "clear"          # clear | slow | yield
        self.min_dist = float("inf")
        self.obs_y = 0.0
        self.yield_until = -1.0

    def update(self, t: float, dyn_pts_world: np.ndarray, robot_pose: tuple[float, float, float]):
        """Update safety state from dynamic points in the robot's current SLAM frame."""
        x, y, yaw = robot_pose
        P = self.P
        if len(dyn_pts_world) == 0:
            self.min_dist = float("inf")
            self.mode = "yield" if t < self.yield_until else "clear"
            return self.mode
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = dyn_pts_world[:, 0] - x, dyn_pts_world[:, 1] - y
        bx = c * dx + s * dy
        by = -s * dx + c * dy

        in_stop = (bx >= P.min_x) & (bx <= P.stop_x) & (np.abs(by) <= P.stop_y)
        in_slow = (bx >= P.min_x) & (bx <= P.slow_x) & (np.abs(by) <= P.slow_y)
        if int(np.sum(in_stop)) >= P.min_pts:
            self.min_dist = float(np.percentile(bx[in_stop], 10))
            self.obs_y = float(np.median(by[in_stop]))
            self.mode = "yield"
            self.yield_until = t + P.hold_clear_s
        elif t < self.yield_until:
            self.mode = "yield"
        elif int(np.sum(in_slow)) >= P.min_pts:
            self.min_dist = float(np.percentile(bx[in_slow], 10))
            self.obs_y = float(np.median(by[in_slow]))
            self.mode = "slow"
        else:
            self.min_dist = float("inf")
            self.mode = "clear"
        return self.mode

    def filter_cmd(self, cmd: tuple[float, float, float], bias: tuple[float, float, float]) -> tuple[float, float, float]:
        """Modulate PathFollower's (vx, vy, wz) command while preserving carry drift bias."""
        vx, vy, wz = cmd
        bx, by, bz = bias
        if self.mode == "yield":
            # Hold position smoothly in front of dynamic obstacle (keep carry bias so robot does not lunge forward!)
            return (bx, by, bz)
        if self.mode == "slow":
            P = self.P
            scale = clip((self.min_dist - P.stop_x) / max(P.slow_x - P.stop_x, 0.1), 0.15, 1.0)
            dvx = (vx - bx) * scale
            # Gently sidestep opposite the obstacle's lateral side (if obstacle is on +y left, nudge -y right)
            side = -P.vy_step if self.obs_y >= 0.0 else P.vy_step
            return (bx + dvx, clip(vy + side * (1.0 - scale), -0.18, 0.18), wz)
        return cmd


# ================================================================ tracking + prediction (2026-12-24) ==================================
# Why: ReactiveAvoid looks at a 1.7 x 1.6 m box in front of the robot, now.  A cart that comes from the side enters it 1-2 s before the collision, the robot then
# stops in the cart's way, and the 0.88 m high cart leaves the Mid-360's view (lowest ray -7 deg, 1.2 m up) when it is beside the robot, which read as "clear".

@dataclass
class GuardParams:
    link: float = 0.35            # m: points closer than this belong to one object
    max_size: float = 1.5         # m: larger clusters are walls / racks the static map does not hold exactly
    min_pts: int = 5
    gate: float = 0.60            # m: largest jump between the predicted and the seen position of a track
    leg_m: float = 0.5            # m an object must have gone to be a mover, and to learn its line and speed from
    v_mover: float = 0.20         # m/s: slower than this is not a mover
    acc: float = 1.0              # m/s^2: how quickly a mover may change its velocity (Kalman process noise)
    sigma: float = 0.05           # m: noise of the middle of a fully seen object
    memory: float = 6.0           # s a mover is kept, moved on by its last velocity, after the last sighting
    v_go: float = 0.36            # m/s: walking speed along the path (what Nav2 asks for; the robot must really walk it: arm_place.CARRY_BIAS)
    end_m: float = 0.8            # m before the goal from which the path follower slows down ...
    v_end: float = 0.12           # ... to this
    v_dash: float = 0.50          # m/s: getting out of the way
    v_back: float = 0.35
    v_side: float = 0.16
    lag: float = 0.6              # s: the gait answers a command this much later
    horizon: float = 6.0          # s of prediction
    patience: float = 12.0        # s: a mover that stopped may set off again, either way along its line, at any moment; after this long it is furniture
    late_s: float = 1.2           # s from now: what a choice can still change
    near_s: float = 0.4           # s of walking on before stopping, for the choice "near"
    r_robot: float = 0.33         # m: half-width of the robot with its elbows and gait sway
    nose: float = 0.32            # m: the tote's centre in front of the pelvis (the robot is a capsule from the pelvis to here)
    gap_go: float = 0.35          # m: predicted gap needed to start walking ...
    gap_keep: float = 0.22        # ... and to keep doing what it does
    static_gap: float = 0.45      # m: pelvis to walls / racks (and things that stand still, seen but not on the map) when leaving the planned path
    shift: float = 0.5            # m beside the planned path, to pass someone who walks along it
    along: float = 0.8            # |cos| between its line of travel and the path from which someone walks along the path; who crosses it is never passed beside it
    v_shift: float = 0.2          # m/s: how fast it gets there while walking on
    look: float = 0.8             # m ahead on the shifted path it steers to
    hold_s: float = 0.6           # s: a choice is kept at least this long unless it became unsafe
    eager_s: float = 15.0         # s of waiting after which it no longer asks for a comfortable gap to walk through: it dashes through one of `gap_keep`
    commit: float = 0.12          # m: when nothing is safe, change the way out only for this much more room
    rest_min: float = 0.8         # s: someone whose turning point is not known yet may stop at any moment and come back after this long ...
    gap_back: float = 0.10        # ... and must still find this much room: until then the robot does not step onto the line (it may watch for `watch_s`)
    watch_s: float = 30.0
    suspect_s: float = 12.0       # s from the first sight of something that stands, is not on the map and was never seen moving: until then it may set off across the path at any moment (0: never) ...
    v_start: tuple = (0.4, 0.65, 0.9)      # ... at one of these speeds [m/s] ...
    suspect_m: float = 4.0        # ... if it stands this close to the path; the robot does not step onto the line from it to the path, one that is there already goes on
    off_line: float = 0.6         # m: how little the place across its line of travel is trusted while a mover is seen in part
    start_m: float = 0.18         # m: something that stood and has gone this far, at `v_mover` or more, is a mover at once (without having stood: leg_m)


class Track:
    """Constant-velocity Kalman filter on the middle of what is seen of an object.  Near the robot the LiDAR sees now a whole cart, now only the beacon on top of
    it, and the middle jumps by 20 cm: a partial view is trusted less.  `u`, `top_speed` = its line of travel and its speed there."""

    def __init__(self, t, c, r):
        self.x, self.C = np.array([*c, 0.0, 0.0]), np.diag([0.01, 0.01, 0.5, 0.5])
        self.leg, self.r = (t, *c), r
        self.t_seen, self.mover, self.top_speed = t, False, 0.0
        self.u, self.t_moved = np.zeros(2), t                     # its line of travel, when it was last seen moving
        self.c0, self.dir = np.array(c, float), 0.0               # zero of the coordinate along that line, direction it goes (+-1)
        self.stop = None                                          # (time, coordinate) where it came to a stand
        self.ends, self.rest = {}, None                           # learned by watching: where it turns round, and the shortest it stood there [s]
        self.t_first, self.fear = t, None                         # first sight of it; where it could step onto the path from here (suspect)
        self.stood = [t, *c, r, 1]                                # since when it stands, mean middle and size there, number of sightings

    @property
    def c(self):
        return self.x[:2]

    @property
    def v(self):
        return self.x[2:]

    def at(self, t):
        return self.c + self.v * (t - self.t_seen)

    def see(self, t, c, r, P: GuardParams):
        dt = max(t - self.t_seen, 1e-3)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x, self.C = F @ self.x, F @ self.C @ F.T + G @ G.T * P.acc ** 2
        part = max(0.0, self.r - r)                               # how much of the object is out of view
        R = np.eye(2) * (P.sigma + 0.8 * part) ** 2
        if self.mover and part > 0.05:                            # half a cart: its middle seems to step off its line of travel, which it does not
            n = np.array([-self.u[1], self.u[0]])
            R = R + np.outer(n, n) * P.off_line ** 2
        S = self.C[:2, :2] + R
        K = self.C[:, :2] @ np.linalg.inv(S)
        self.x, self.C = self.x + K @ (np.asarray(c) - self.x[:2]), self.C - K @ self.C[:2, :]
        self.t_seen, self.r = t, max(r, 0.99 * self.r)
        # line of travel: from legs of 0.5 m, which the 20 cm jumps of the middle cannot fake
        ta, *a = self.leg
        d = self.c - np.array(a)
        far = float(np.hypot(*d))
        if far > P.leg_m:
            if t - ta < P.leg_m / P.v_mover:
                sp, w = far / (t - ta), 0.6 if self.mover else 1.0
                now = float(np.hypot(*self.v))
                u = self.v / now if not self.mover and now > P.v_mover else d / far * (1.0 if not self.mover or d @ self.u >= 0 else -1.0)      # (coming out from behind something, its middle also shifts as more of it shows)
                self.u = self.u + w * (u - self.u)
                self.u /= max(float(np.hypot(*self.u)), 1e-6)
                self.top_speed += w * (sp - self.top_speed) if sp > 0.5 * self.top_speed else 0.0
                self.mover = True
            self.leg, self.t_moved = (t, *self.c), t
        elif not self.mover and self.sets_off(t, r, P):
            self.leg, self.t_moved = (t, *self.c), t
        elif t - ta > 1.0 and far < 0.15:                         # standing: the next leg starts when it does
            self.leg = (t, *a)
        if self.mover:
            q, sp = float((self.c - self.c0) @ self.u), float(self.v @ self.u)
            if abs(sp) < 0.35 * self.top_speed:
                self.stop = self.stop or (t, q)
            elif abs(sp) > 0.6 * self.top_speed and (self.stop is None or abs(q - self.stop[1]) > 0.15):
                new = math.copysign(1.0, sp)
                if self.stop is not None and new == -self.dir:
                    self.ends[self.dir] = self.stop[1]
                    self.rest = min(t - self.stop[0], self.rest if self.rest is not None else 1e9)
                self.dir, self.stop = new, None
            if t - self.t_moved > P.patience:
                self.mover, self.stop, self.ends, self.rest = False, None, {}, None

    def sets_off(self, t, r, P):
        """Something that stood starts to move: seen whole (its middle jumps when a part of it goes out of view), off its place and on its way from there."""
        t0, cx, cy, r0, n = self.stood
        d = self.c - np.array([cx, cy])
        far, sp = float(np.hypot(*d)), float(np.hypot(*self.v))
        if P.start_m > 0 and t - t0 > 0.8 and far > P.start_m + abs(r - r0) and sp > P.v_mover and self.v @ d > 0.9 * sp * far:
            self.u, self.top_speed, self.mover, self.c0, self.dir = self.v / sp, sp, True, np.array([cx, cy]), 1.0
            return True
        if far < 0.10:
            k = min(n, 20)
            self.stood = [t0, cx + (self.c[0] - cx) / (k + 1), cy + (self.c[1] - cy) / (k + 1), r0 + (r - r0) / (k + 1), n + 1]
        elif far > 0.35:
            self.stood = [t, *self.c, r, 1]
        return False

    def suspect(self, t, path, P, fps=()):
        """The unit vector from something that stands there unexplained to the path ahead, if it could step onto it soon; None if there is nothing to fear."""
        if self.mover or t - self.t_first > P.suspect_s or len(path) < 2:
            return None
        D = path - self.c
        k = int(np.argmin(np.hypot(*D.T)))
        far = float(np.hypot(*D[k]))
        if k in (0, len(path) - 1) or not self.r + P.r_robot < far < P.suspect_m:      # behind the robot, beyond the goal, or in the way: that is for the planner
            return None
        for a in np.arange(self.r + 0.1, far - P.r_robot, 0.15):                       # a wall, a rack or a machine in between
            if min((footprint_distance(f, *(self.c + a * D[k] / far)) for f in fps), default=9.0) < 0.05:
                return None
        return D[k] / far

    def known_end(self):
        """Moving towards a turning point it was seen at before (or standing): where it goes next is no guess."""
        sp = float(self.v @ self.u)
        return float(np.hypot(*self.v)) < 0.6 * self.top_speed or self.ends.get(math.copysign(1.0, sp)) is not None

    def turns_back(self, t, T, wait, after):
        """Where it is if it walks on for `after` seconds, stands for `wait` seconds and comes back."""
        tau, sp = T + (t - self.t_seen), float(self.v @ self.u)
        return self.c[None, :] + self.v[None, :] * np.minimum(tau, after)[:, None] - (math.copysign(1.0, sp) * self.top_speed * np.maximum(tau - after - wait, 0.0))[:, None] * self.u[None, :]

    def futures(self, t, T, reverse=False):
        """Where it may be at the times t + T: [positions, ...].  Moving: on at its speed; if it was seen turning round there before, it stops at that end, stands
        0.7 of the shortest stand seen, and comes back.  Standing: it may set off now, either way, unless it was seen to stand longer than this."""
        tau = T + (t - self.t_seen)
        q, sp, v = float((self.c - self.c0) @ self.u), float(self.v @ self.u), self.top_speed
        on_line = lambda s_: self.c[None, :] + (s_ - q)[:, None] * self.u[None, :]
        if float(np.hypot(*self.v)) >= 0.6 * v:
            if abs(sp) < 0.7 * float(np.hypot(*self.v)):
                return [self.c + self.v * tau[:, None]]                                      # off its line: straight on
            g = math.copysign(1.0, sp)
            end = self.ends.get(g)
            if end is None or g * (end - q) < -0.3:
                out = [on_line(q + sp * tau)]
            else:
                te = max(g * (end - q), 0.0) / abs(sp)
                out = [on_line(q + g * abs(sp) * np.minimum(tau, te) - g * v * np.maximum(tau - te - 0.7 * self.rest, 0.0))]
            return out + ([on_line(q - g * v * tau)] if reverse else [])
        wait = 0.0 if self.rest is None else max(0.0, 0.7 * self.rest - (self.t_seen - (self.stop[0] if self.stop else self.t_seen)))
        away = [g for g in (1.0, -1.0) if g in self.ends and abs(q - self.ends[g]) < 0.4]
        return [on_line(np.full(len(tau), q))] + [on_line(q + g * v * np.maximum(tau - wait, 0.0)) for g in ([-away[0]] if away else (1.0, -1.0))]


def cluster(pts_xy, link, min_pts):
    """Euclidean clusters of the points via a grid of link/2 cells -> [(centre, radius)] (centre = middle of the extent)."""
    if len(pts_xy) == 0:
        return []
    cell = np.floor(pts_xy / (link / 2)).astype(int)
    cells, inv_ = np.unique(cell, axis=0, return_inverse=True)
    inv_ = np.asarray(inv_).reshape(-1)
    index = {tuple(c): i for i, c in enumerate(cells)}
    label = -np.ones(len(cells), dtype=int)
    n = 0
    near = [(i, j) for i in range(-2, 3) for j in range(-2, 3)]
    for s in range(len(cells)):
        if label[s] >= 0:
            continue
        label[s], stack = n, [s]
        while stack:
            cx, cy = cells[stack.pop()]
            for i, j in near:
                k = index.get((cx + i, cy + j))
                if k is not None and label[k] < 0:
                    label[k] = n
                    stack.append(k)
        n += 1
    out = []
    for k in range(n):
        Q = pts_xy[label[inv_] == k]
        if len(Q) >= min_pts:
            lo, hi = Q.min(axis=0), Q.max(axis=0)
            out.append(((lo + hi) / 2, float(np.hypot(*(hi - lo)) / 2)))
    return out


class MoverGuard:
    """Tracks what moves, remembers it while it is out of view, predicts it for 6 s and picks what the robot does so that the two never come close:
       go    follow the path          dash  follow the path fast, to get out of its way
       pass_l / pass_r  walk on, 0.5 m to the left / right of the path
       near  walk on, to wait right beside its line          hold  stand still          back / left / right  step out of its way
    Only the LiDAR points in the robot's own (SLAM) frame are used.  update() at 10 Hz, filter_cmd() turns the choice into a velocity command
    ("hold" is a closed-loop position hold and is up to the caller)."""

    PASS = {"pass_l": 1.0, "pass_r": -1.0}
    OUT_OF_WAY = ("back", "left", "right")
    MODES = ("go", "pass_l", "pass_r", "near", "hold", "dash", "back", "left", "right")          # in the order of preference

    def __init__(self, static_footprints, room, params: GuardParams = GuardParams()):
        self.P, self.fps, self.room = params, static_footprints, room
        self.tracks: list[Track] = []
        self.stood = []                                           # (first sight, place, last sight) of everything that was seen standing in the last 20 s
        self.mode, self.t_mode, self.gap = "go", -9.0, float("inf")
        self.last = None                                          # (t, x, y) of the previous update, for the robot's own speed
        self.vel = np.zeros(2)
        self.yaw_ref, self.hurry = 0.0, False
        self.path = np.zeros((0, 2))
        self.waited, self.t_walk = 0.0, None                      # s of waiting since it last walked for 3 s on end; when it started to walk

    @property
    def steers(self):
        """True when filter_cmd() makes the command itself, whatever the path follower wants (even if that one stands)."""
        return self.mode in self.OUT_OF_WAY or self.mode in self.PASS or self.mode == "dash"

    @property
    def yields(self):
        return self.mode == "hold" or self.mode in self.OUT_OF_WAY

    # ---- tracking ---------------------------------------------------------------------------------------------------------------
    def track(self, t, pts_world, pose):
        P = self.P
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        if len(pts_world):
            dx, dy = pts_world[:, 0] - x, pts_world[:, 1] - y
            bx, by = c * dx + s * dy, -s * dx + c * dy
            own = (bx > -0.25) & (bx < 0.58) & (np.abs(by) < 0.32)       # the carried tote
            seen = cluster(pts_world[~own][:, :2], P.link, P.min_pts)
        else:
            seen = []
        seen = [(q, r) for q, r in seen if r <= P.max_size / 2]
        pairs = sorted((float(np.hypot(*(q - tr.at(t)))), i, j) for i, (q, r) in enumerate(seen) for j, tr in enumerate(self.tracks))
        used_i, used_j = set(), set()
        for dist, i, j in pairs:
            tr = self.tracks[j]
            if dist > P.gate + 0.3 * min(t - tr.t_seen, 2.0) or i in used_i or j in used_j:
                continue
            tr.see(t, *seen[i], P)
            used_i.add(i), used_j.add(j)
        for i in range(len(seen)):
            if i not in used_i:
                tr = Track(t, *seen[i])
                tr.t_first = min([a for a, c, _ in self.stood if np.hypot(*(c - tr.c)) < 0.4], default=t)      # it stood there before, out of view for a while
                self.tracks.append(tr)
        now = [(tr.t_first, tr.c.copy(), t) for tr in self.tracks if not tr.mover and t - tr.t_first > 1.0 and tr.t_seen == t]
        self.stood = now + [q for q in self.stood if t - q[2] < 20.0 and not any(np.hypot(*(q[1] - c)) < 0.2 for _, c, _ in now)]
        self.tracks = [tr for tr in self.tracks if t - tr.t_seen <= (P.memory if tr.mover else 0.5 if t - tr.t_first < 1.0 else 1.5)]

    # ---- prediction -------------------------------------------------------------------------------------------------------------
    def rollout(self, mode, pose, path, T):
        """Predicted pelvis positions and headings of the robot at the times T."""
        P = self.P
        p, yaw = np.array(pose[:2]), pose[2]
        h = np.array([math.cos(yaw), math.sin(yaw)])
        side = np.array([-h[1], h[0]])
        eff = np.maximum(T - P.lag, 0.0)
        slide = self.vel[None, :] * np.minimum(T, P.lag)[:, None]                 # it keeps its speed until the gait answers
        if (mode in ("go", "near", "dash") or mode in self.PASS) and len(path) >= 2:
            seg = np.hypot(*np.diff(path, axis=0).T)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            s, dt = np.zeros(len(T)), np.diff(T, prepend=0.0)
            to_goal = cum[-1] if cum[-1] < 3.8 else float("inf")                  # (the path ahead is cut at 4 m)
            for k in range(1, len(T)):
                v = float(self.vel @ h) if T[k] <= P.lag else 0.0 if mode == "near" and T[k] > P.lag + P.near_s else self.speed(mode, to_goal - s[k - 1])
                s[k] = min(max(s[k - 1] + v * dt[k], 0.0), cum[-1])
            X = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])]) + (p - path[0]) * np.exp(-T / 1.5)[:, None]
            A = np.column_stack([np.interp(np.minimum(s + 0.4, cum[-1]), cum, path[:, i]) for i in (0, 1)]) - np.column_stack([np.interp(s, cum, path[:, i]) for i in (0, 1)])
            n = np.hypot(A[:, 0], A[:, 1])
            H = np.where(n[:, None] > 0.05, A / np.maximum(n, 1e-6)[:, None], h)
            if mode in self.PASS:
                N = np.column_stack([-H[:, 1], H[:, 0]])
                off = float((p - path[0]) @ N[0])
                off = off + np.clip(self.PASS[mode] * P.shift - off, -P.v_shift * eff, P.v_shift * eff)
                X = np.column_stack([np.interp(s, cum, path[:, 0]), np.interp(s, cum, path[:, 1])]) + off[:, None] * N
            return X, H
        v = {"back": -P.v_back * h, "left": P.v_side * side, "right": -P.v_side * side}.get(mode, np.zeros(2))
        return p + slide + v * eff[:, None], np.repeat(h[None, :], len(T), axis=0)

    def speed(self, mode, rest):
        """Walking speed along the path with `rest` metres to go: the path follower's, or this class's own when it gets out of someone's way."""
        P = self.P
        return min(P.v_dash, 0.2 + 0.5 * rest) if mode == "dash" else min(P.v_go, max(P.v_go * rest / P.end_m, P.v_end))

    def gap_to(self, tr, O, X, H, T):
        """Gap between the robot (a capsule from the pelvis to the tote) at X, heading H, and a mover at O, at the times T."""
        D = O - X
        a = np.clip(np.sum(D * H, axis=1), 0.0, self.P.nose)
        return np.hypot(*(D - a[:, None] * H).T) - self.P.r_robot - min(max(tr.r, 0.22), 0.45) - 0.02 * T

    def line_gap(self, tr, x, h):
        """Gap between the robot standing at x, heading h (unit vector), and everything the mover sweeps along its line."""
        n = np.array([-tr.u[1], tr.u[0]])
        side = [float((x + a * h - tr.c) @ n) for a in (0.0, self.P.nose)]
        return (0.0 if side[0] * side[1] < 0 else min(abs(side[0]), abs(side[1]))) - self.P.r_robot - min(max(tr.r, 0.22), 0.45)

    def min_gap(self, mode, t, pose, path, reverse=False):
        """Smallest predicted gap to any mover.  One that stands still may start again now, in either direction; with `reverse` one that moves may turn round too."""
        P = self.P
        T = np.arange(0.0, P.horizon + 1e-6, 0.1)
        X, H = self.rollout(mode, pose, path, T)
        if mode in self.PASS and (len(path) < 2 or np.hypot(*(path[-1] - path[0])) < 1.2):
            return -1.0                                                           # too close to the goal to leave the path
        if mode in self.OUT_OF_WAY or mode in self.PASS:
            still = [tr for tr in self.tracks if not tr.mover]
            room_to = lambda q: min([footprint_distance(f, *q) for f in self.fps] + [math.hypot(*(q - tr.c)) - tr.r for tr in still])
            room, now = self.room, room_to(np.array(pose[:2]))
            for q in X[::5]:
                if room_to(q) < min(P.static_gap, now - 0.02) or not (
                        room["x0"] + P.static_gap < q[0] < room["x1"] - P.static_gap and room["y0"] + P.static_gap < q[1] < room["y1"] - P.static_gap):
                    return -1.0
        best, self.late = float("inf"), float("inf")
        for tr in self.tracks:
            if not tr.mover:
                u = tr.fear if mode in ("go", "near", "dash", *self.PASS) else None
                if u is None:
                    continue
                tr.u = u
                if self.line_gap(tr, X[0], H[0]) < 0.05:                          # on its line already: go on, away from it
                    continue
                if mode == "near":
                    if self.line_gap(tr, X[-1], H[-1]) < P.gap_go:
                        return -1.0
                    continue
                g = min(float(np.min(self.gap_to(tr, tr.c + v * T[:, None] * u, X, H, T))) for v in P.v_start)
                self.late, best = min(self.late, g), min(best, g)
                continue
            beside = self.line_gap(tr, X[0], H[0]) >= P.gap_keep                   # not on its line yet
            if mode == "near" and beside and self.line_gap(tr, X[-1], H[-1]) < P.gap_go:
                return -1.0                                                       # no place to wait
            if mode in ("go", "dash", *self.PASS) and beside and self.waited < P.watch_s and not tr.known_end():
                if min(float(np.min(self.gap_to(tr, tr.turns_back(t, T, P.rest_min, a), X, H, T))) for a in np.arange(0.2, 5.0, 0.8)) < P.gap_back:
                    return -1.0                                                   # it could come back while the robot is on its line
            for O in tr.futures(t, T, reverse):
                g = self.gap_to(tr, O, X, H, T)
                k = int(np.argmin(g))
                self.late = min(self.late, float(np.min(g[T >= P.late_s])))
                if mode in self.PASS and g[k] < 1.0 and abs(float(tr.u @ H[k])) < P.along:
                    return -1.0
                best = min(best, float(g[k]))
        return best

    def across(self, t, pose):
        """True if the robot is on the line of someone who is coming, and is off it sooner by walking on than by stepping back."""
        P = self.P
        p, x = np.array(pose[:2]), self.path
        if len(x) < 8:
            return False
        h = x[7] - x[0]
        h = h / max(float(np.hypot(*h)), 1e-6)
        for tr in self.tracks:
            n = np.array([-tr.u[1], tr.u[0]])
            n = n if n @ h >= 0 else -n
            R = P.r_robot + min(max(tr.r, 0.22), 0.45)
            c = tr.at(t)
            s, far = float((p - c) @ n), abs(float((p - c) @ tr.u)) - R
            if not tr.mover or n @ h < 0.6 or not -R - P.nose < s < R or far < 0.05:
                continue
            v = float(self.vel @ h)
            ahead, back = (R - s) / P.v_dash + P.lag * max(0.0, 1.0 - v / P.v_go), (s + P.nose + R) / P.v_back + P.lag * (1.0 + max(v, 0.0) / P.v_back)
            if ahead < back:
                return True
        return False

    # ---- decision ---------------------------------------------------------------------------------------------------------------
    def update(self, t, pts_world, pose, path):
        P = self.P
        if self.last is not None and t > self.last[0]:
            if self.mode in ("go", "dash") or self.mode in self.PASS:
                self.t_walk = self.t_walk if self.t_walk is not None else t
                self.waited = 0.0 if t - self.t_walk > 3.0 else self.waited
            else:
                self.waited, self.t_walk = self.waited + t - self.last[0], None
            v = (np.array(pose[:2]) - self.last[1:]) / (t - self.last[0])
            self.vel += (v - self.vel) * min(1.0, (t - self.last[0]) / 0.4)
        self.last = np.array([t, *pose[:2]])
        self.track(t, pts_world, pose)
        self.path = path = np.asarray(path, dtype=float).reshape(-1, 2)
        for tr in self.tracks:                                                    # (not for ever, whatever the tracker makes of a flickering cluster)
            tr.fear = tr.suspect(t, path, P, self.fps) if self.waited < P.suspect_s + 3.0 else None
        order = self.MODES
        gaps, late = {}, {}
        for k in order:
            gaps[k] = self.min_gap(k, t, pose, path)
            late[k] = min(self.late, 1.0) if gaps[k] > -1.0 else -1.0
        # "near" is chosen anew every time, so it needs the full gap every time: with less it crept on, 0.4 s of walking at a time, onto the line
        choice = next((k for k in order if gaps[k] >= (P.gap_keep if k == self.mode and k != "near" else P.gap_go)), None)
        if self.waited > P.eager_s and choice != "go" and gaps["dash"] >= P.gap_keep:
            choice = "dash"
        if choice is None:                                                        # nothing is comfortable: the way out with the most room later on (now is as it is), without dithering
            choice = max((k for k in order if k != "near"), key=lambda k: late[k] + (P.commit if k == self.mode else 0.0))
        if choice not in ("go", "dash") and self.across(t, pose):                 # over its line already, or nearly: the short way off it is ahead, not back across it
            choice = "dash"
        if choice != self.mode and (t - self.t_mode >= P.hold_s or gaps[self.mode] < P.gap_keep):
            self.mode, self.t_mode, self.yaw_ref = choice, t, pose[2]
        self.gap, self.gaps = gaps[self.mode], gaps
        # crossing the line of something that could turn round: do not linger there
        self.hurry = self.mode == "go" and self.min_gap("go", t, pose, path, reverse=True) < P.gap_keep
        return self.mode

    def filter_cmd(self, cmd, bias, pose):
        """(vx, vy, wz) for the current choice from the path follower's command; `bias` cancels the drift of carrying the tote."""
        P = self.P
        if self.mode in ("go", "near", "hold") and not self.hurry:
            return cmd
        if self.mode in ("go", "dash") or self.mode in self.PASS:                 # along the path by itself: the path follower slows down for bends and the goal
            q = path_from_here(self.path, pose, step=0.05, length=P.look + 0.2)
            if len(q) < 6:
                return cmd
            a = q[-1] - q[-6]
            a = a / max(float(np.hypot(*a)), 1e-6)
            to = q[-1] + self.PASS.get(self.mode, 0.0) * P.shift * np.array([-a[1], a[0]]) - np.array(pose[:2])
            v = P.v_go if self.mode in self.PASS else self.speed("dash", float(np.hypot(*np.diff(self.path, axis=0).T).sum()))
            err = math.atan2(to[1], to[0]) - pose[2]
            err = math.atan2(math.sin(err), math.cos(err))
            return (bias[0] + v * max(math.cos(err), 0.0) ** 2, bias[1], bias[2] + clip(1.5 * err, -0.5, 0.5))
        wz = clip(1.5 * math.atan2(math.sin(self.yaw_ref - pose[2]), math.cos(self.yaw_ref - pose[2])), -0.4, 0.4)
        v = {"back": (-P.v_back, 0.0), "left": (0.0, P.v_side / 0.8), "right": (0.0, -P.v_side / 0.8)}[self.mode]
        return (bias[0] + v[0], bias[1] + v[1], wz)

    def moving_points(self, t, pts_world):
        """Mask of the points that belong to a tracked mover (they are not for the costmap: this class handles them)."""
        mask = np.zeros(len(pts_world), dtype=bool)
        for tr in self.tracks:
            if tr.mover and t - tr.t_seen < 0.5:
                mask |= np.hypot(pts_world[:, 0] - tr.c[0], pts_world[:, 1] - tr.c[1]) < tr.r + 0.25
        return mask


def path_from_here(pts, pose, step=0.1, length=4.0):
    """The part of a polyline that is still ahead of the robot, resampled every `step` m from the point closest to it."""
    A = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(A) < 2:
        return np.zeros((0, 2))
    seg = np.diff(A, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    u = np.clip(np.sum((np.array(pose[:2]) - A[:-1]) * seg, axis=1) / np.maximum(L * L, 1e-9), 0.0, 1.0)
    i = int(np.argmin(np.hypot(*(A[:-1] + u[:, None] * seg - np.array(pose[:2])).T)))
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s = np.arange(cum[i] + u[i] * L[i], cum[-1] + 1e-9, step)[: int(length / step)]
    return np.column_stack([np.interp(s, cum, A[:, 0]), np.interp(s, cum, A[:, 1])])
