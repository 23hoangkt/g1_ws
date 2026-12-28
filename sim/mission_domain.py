#!/usr/bin/env python3
"""The tote run as a mission: dock at A, pick the tote, walk to B, dock, place it.  Pure Python (numpy + scipy; no mujoco,
no rclpy).

The mission sees only a pose measurement (x, y, yaw) in the world frame and returns a base velocity command plus the
payload the robot should carry; where the pose comes from (FAST-LIO, the station ICP, the truth) is the adapter's business.

    stand -> dock_a -> hold_a -> load -> leave_a -> travel -> dock_b -> hold_b -> unload -> done
              |  every dock_*: DockController (pi_avg) + ArrivalDetector, as in Steps 1-3
              |  hold_*:  the manipulation window: the controller keeps servoing for hold_s seconds (the adapter judges the true
              |           pose over exactly this window)
              |  load / unload: the payload changes over ramp_s; the controller's integral term is preloaded with the value that
              |           carrying the tote needs (feed-forward) so the robot does not lunge; then wait until it has settled
              |  leave_a: back away from the rack, travel: A* on the known floor plan + pure pursuit to the pre-dock point of B

Why the preload: loading 3 kg in front of the chest makes the policy lean back 11 deg and drift toward the rack at ~0.16 m/s;
a PI servo whose integral term starts at 0 lets the robot lunge 21 cm before it catches up (probe in CLAUDE.md, Step 4).
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.ndimage import distance_transform_edt

from dock_domain import ArrivalDetector, DockController, Goal, Params, clip, wrap


# ------------------------------------------------------------------------------- floor plan and planner ------------
class GridMap:
    """Occupancy of the floor with a clearance map: free = farther than `inflate` from every footprint and from the walls.

    footprints: ("obox", cx, cy, hx, hy, yaw) | ("cyl", cx, cy, r)  (see layout.footprints)."""

    def __init__(self, room, footprints, res=0.1, inflate=0.7):
        self.res, self.inflate = res, inflate
        self.x0, self.y0, self.x1, self.y1 = room["x0"], room["y0"], room["x1"], room["y1"]
        self.nx, self.ny = int(math.ceil((self.x1 - self.x0) / res)), int(math.ceil((self.y1 - self.y0) / res))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * res
        ys = self.y0 + (np.arange(self.ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        for fp in footprints:
            if fp[0] == "cyl":
                _, cx, cy, r = fp
                occ |= np.hypot(X - cx, Y - cy) <= r
            else:
                _, cx, cy, hx, hy, yaw = fp
                c, s = math.cos(yaw), math.sin(yaw)
                lx, ly = c * (X - cx) + s * (Y - cy), -s * (X - cx) + c * (Y - cy)
                occ |= (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
        padded = np.pad(occ, 1, constant_values=True)                 # the walls
        self.clear = np.maximum(distance_transform_edt(~padded)[1:-1, 1:-1] * res - res / 2, 0.0)
        self.clear[occ] = 0.0
        self.blocked = self.clear < inflate

    def cell(self, x, y):
        return int(math.floor((x - self.x0) / self.res)), int(math.floor((y - self.y0) / self.res))

    def center(self, i, j):
        return self.x0 + (i + 0.5) * self.res, self.y0 + (j + 0.5) * self.res

    def inside(self, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny

    def free_at(self, x, y):
        i, j = self.cell(x, y)
        return self.inside(i, j) and not self.blocked[i, j]

    def clearance_at(self, x, y):
        i, j = self.cell(x, y)
        return float(self.clear[i, j]) if self.inside(i, j) else 0.0

    def line_free(self, a, b):
        n = max(2, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / (self.res / 2))))
        for t in np.linspace(0.0, 1.0, n):
            if not self.free_at(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])):
                return False
        return True

    def nearest_free(self, x, y, max_r=1.0):
        """The closest free cell centre to (x, y) (itself if it is free), or None."""
        if self.free_at(x, y):
            return x, y
        i0, j0 = self.cell(x, y)
        best, R = None, int(max_r / self.res)
        for i in range(i0 - R, i0 + R + 1):
            for j in range(j0 - R, j0 + R + 1):
                if self.inside(i, j) and not self.blocked[i, j]:
                    c = self.center(i, j)
                    d = math.hypot(c[0] - x, c[1] - y)
                    if d <= max_r and (best is None or d < best[0]):
                        best = (d, c)
        return None if best is None else best[1]


def plan(gm: GridMap, start, goal, pref=1.2, w_clear=1.0):
    """A* on the inflated grid (8-connected, a mild preference for staying away from obstacles), then shortcut by line of
    sight.  Returns the waypoints [(x, y), ...] from start to goal, or None."""
    s = gm.nearest_free(*start)
    g = gm.nearest_free(*goal)
    if s is None or g is None:
        return None
    si, gi = gm.cell(*s), gm.cell(*g)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    best = {si: 0.0}
    parent = {}
    pq = [(0.0, si)]
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == gi:
            break
        gc = best[cur]
        for di, dj in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if not gm.inside(*nb) or gm.blocked[nb]:
                continue
            step = gm.res * (math.sqrt(2.0) if di and dj else 1.0)
            cost = gc + step * (1.0 + w_clear * max(0.0, (pref - gm.clear[nb]) / pref))
            if cost < best.get(nb, 1e18):
                best[nb] = cost
                parent[nb] = cur
                heapq.heappush(pq, (cost + math.hypot(nb[0] - gi[0], nb[1] - gi[1]) * gm.res, nb))
    if gi not in parent and gi != si:
        return None
    cells = [gi]
    while cells[-1] != si:
        cells.append(parent[cells[-1]])
    pts = [gm.center(*c) for c in reversed(cells)]
    pts[0], pts[-1] = tuple(start) if gm.free_at(*start) else s, tuple(goal) if gm.free_at(*goal) else g
    out, k = [pts[0]], 0                                               # line-of-sight shortcut
    while k < len(pts) - 1:
        j = len(pts) - 1
        while j > k + 1 and not gm.line_free(pts[k], pts[j]):
            j -= 1
        out.append(pts[j])
        k = j
    return out


def path_length(path):
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])))


def footprint_distance(fp, x, y):
    """Distance from a point to a footprint (0 inside)."""
    if fp[0] == "cyl":
        return max(math.hypot(x - fp[1], y - fp[2]) - fp[3], 0.0)
    _, cx, cy, hx, hy, yaw = fp
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * (x - cx) + s * (y - cy), -s * (x - cx) + c * (y - cy)
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


# ------------------------------------------------------------------------------- path following ------------------
@dataclass
class FollowParams:
    vmax: float = 0.4
    wmax: float = 0.6
    acc: float = 0.5
    wacc: float = 1.5
    lookahead: float = 0.6       # m
    k_yaw: float = 1.5           # 1/s
    turn_enter: float = 0.6      # rad: a heading error beyond this -> stop walking and turn on the spot
    turn_exit: float = 0.15      # rad: ... until it is below this (hysteresis, as Nav2's rotation shim)
    k_cross: float = 0.6         # 1/s: sidestep toward the path (the humanoid can strafe)
    vy_max: float = 0.15
    end_tol: float = 0.35        # m: done when this close to the end of the path


class PathFollower:
    """Pure pursuit with rate-limited velocity commands.  A heading error beyond turn_enter is first turned away on the spot
    (walking while turning drew arcs of ~1 m off the path with the real policy), then the robot walks, steering at the point
    `lookahead` ahead and sidestepping a little toward the path."""

    def __init__(self, path, params: FollowParams = FollowParams(), dt: float = 0.02, cmd0=(0.0, 0.0, 0.0), bias=(0.0, 0.0, 0.0)):
        self.P, self.dt = params, dt
        self.bias = np.asarray(bias, dtype=float)       # constant command that cancels a known drift of the policy
        self.path = np.asarray(path, dtype=float)
        seg = np.diff(self.path, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])
        self.s = 0.0
        self.cmd = np.array(cmd0, dtype=float)
        self.turning = False
        self.turn_dir = 1.0
        self.cross = 0.0

    def _project(self, x, y):
        """Arc length of the closest point of the path at or beyond the current progress."""
        best_s, best_d = self.s, 1e18
        for i in range(len(self.seg_len)):
            if self.cum[i + 1] < self.s - 1e-9:
                continue
            a, b = self.path[i], self.path[i + 1]
            L = self.seg_len[i]
            t = 0.0 if L < 1e-9 else clip(((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / (L * L), 0.0, 1.0)
            t = t if L < 1e-9 else max(t, min((self.s - self.cum[i]) / L, 1.0))      # stepping back must not make the next corner the closest point
            d = math.hypot(x - (a[0] + t * (b[0] - a[0])), y - (a[1] + t * (b[1] - a[1])))
            s_i = self.cum[i] + t * L
            if s_i >= self.s - 1e-9 and d < best_d:
                best_s, best_d = s_i, d
            if self.cum[i] > self.s + 3.0:        # the path can come back near itself: only look a little ahead
                break
        return max(best_s, self.s)

    def point_at(self, s):
        s = clip(s, 0.0, self.length)
        i = int(np.searchsorted(self.cum, s, side="right") - 1)
        i = min(max(i, 0), len(self.seg_len) - 1)
        t = 0.0 if self.seg_len[i] < 1e-9 else (s - self.cum[i]) / self.seg_len[i]
        return self.path[i] + t * (self.path[i + 1] - self.path[i])

    def step(self, pose):
        """-> (cmd, done)"""
        P, x, y, yaw = self.P, *pose
        self.s = self._project(x, y)
        remaining = self.length - self.s
        tx, ty = self.point_at(self.s + P.lookahead)
        bearing = wrap(math.atan2(ty - y, tx - x) - yaw)
        if not self.turning and abs(bearing) > P.turn_enter:
            self.turning, self.turn_dir = True, (1.0 if bearing >= 0 else -1.0)
        if self.turning:
            b = bearing                                                  # keep turning the same way across +-pi
            if self.turn_dir > 0 and b < -2.5:
                b += 2 * math.pi
            elif self.turn_dir < 0 and b > 2.5:
                b -= 2 * math.pi
            if abs(b) < P.turn_exit:
                self.turning = False
            target = np.array([0.0, 0.0, clip(P.k_yaw * b, -P.wmax, P.wmax)]) + self.bias
        if not self.turning:
            px, py = self.point_at(self.s)                               # closest path point -> sidestep toward it
            c, sn = math.cos(yaw), math.sin(yaw)
            ey_body = -sn * (px - x) + c * (py - y)
            self.cross = ey_body
            v = min(P.vmax, 0.2 + 0.5 * remaining) * clip(1.0 - abs(bearing) / P.turn_enter, 0.0, 1.0)
            target = np.array([v, clip(P.k_cross * ey_body, -P.vy_max, P.vy_max), clip(P.k_yaw * bearing, -P.wmax, P.wmax)]) + self.bias
        step = np.array([P.acc, P.acc, P.wacc]) * self.dt
        self.cmd = self.cmd + np.clip(target - self.cmd, -step, step)
        return (float(self.cmd[0]), float(self.cmd[1]), float(self.cmd[2])), remaining < P.end_tol


# ------------------------------------------------------------------------------- the mission --------------------
PHASES = ("stand", "approach_a", "look_a", "decide_a", "dock_a", "hold_a", "load", "leave_a", "travel", "approach_b", "look_b", "decide_b",
          "dock_b", "hold_b", "unload", "done", "fail", "abort")


@dataclass
class MissionParams:
    kg: float = 3.0                      # the tote
    t_stand: float = 3.0                 # s, standing for the odometry to initialize
    hold_s: float = 5.0                  # s, the manipulation window at each station
    ramp_s: float = 1.0                  # s, payload change
    arrive_pos: float = 0.01             # arrival declared when the MEASURED gait-averaged error stays inside this for 1 s
    arrive_yaw: float = math.radians(1.0)
    settle_pos: float = 0.02             # after the payload changed: wait until the measured error is inside this for 1 s
    settle_yaw: float = math.radians(2.0)
    settle_min_s: float = 4.0            # ... but never earlier than this after the ramp (the policy reacts 2-4 s late: the lunge peaks ~4 s after)
    settle_max_s: float = 25.0
    dock_max_s: float = 60.0
    leave_max_s: float = 20.0
    travel_max_s: float = 150.0
    back_m: float = 0.6                  # backing away from the rack before turning
    ff: tuple | None = None              # integral term that carrying the tote needs (body-frame x, y, yaw); None = no preload
    look: bool = False                   # Step 5: approach to a look pose, stand and look at the shelf, decide where to dock (else dock at the station pose)
    look_dist: float = 1.5               # m from the beams' front plane: where the head Mid-360 sees chest-height shelf slots completely
    look_s: float = 2.0                  # s standing for the sensors
    look_tol_pos: float = 0.03           # the look pose need not be exact: the sensors work from the estimated pose
    look_tol_yaw: float = math.radians(3.0)
    look_hold_s: float = 0.6
    dock: Params = field(default_factory=Params)
    follow: FollowParams = field(default_factory=FollowParams)


@dataclass
class Out:
    cmd: tuple
    kg: float                            # payload the robot should carry now
    phase: str
    events: list


class Mission:
    def __init__(self, stations: dict, gridmap: GridMap, pre_dock_b, params: MissionParams = MissionParams(), dt: float = 0.02):
        self.st, self.gm, self.pre_b, self.P, self.dt = stations, gridmap, pre_dock_b, params, dt
        self.k = 0
        self.phase = "stand"
        self.cmd = np.zeros(3)
        self.kg = 0.0
        self.ctrl = self.det = self.follower = None
        self.path = None
        self.k_phase = 0
        self.dock_goal = {}              # station -> the goal the dock was commanded to (the look can shift it)
        self.k_arr = {}                  # station -> tick of the arrival
        self.window = {}                 # station -> (first tick, last tick) of the judged window
        self.i_empty = np.zeros(3)       # the integral term of the empty-handed robot at A
        self.i_hold = np.zeros(3)
        self.reason = None
        self.bias = np.zeros(3)          # drift compensation while carrying (from the learned integral term)
        self.n = lambda s: int(round(s / dt))

    # ---- helpers ----
    def look_goal(self, name):
        """The pose to stand at to look at the rack: look_dist from the beams' front plane, on the station's axis."""
        x, y, yaw = self.st[name]
        back = self.P.look_dist - 0.53                                    # the dock goal is 0.53 m from the beams
        return Goal(x - back * math.cos(yaw), y - back * math.sin(yaw), yaw)

    def goal_at(self, name, y_rack):
        """The dock goal of a station shifted sideways along the rack by y_rack (the station frame's y)."""
        x, y, yaw = self.st[name]
        return Goal(x - math.sin(yaw) * y_rack, y + math.cos(yaw) * y_rack, yaw)

    def _start_approach(self, name, events):
        goal = self.look_goal(name)
        self.ctrl = DockController(goal, "pi_avg", self.P.dock, dt=self.dt)
        self.ctrl.cmd = self.cmd.copy()
        if name == "B" and self.P.ff is not None:
            self.ctrl.i = np.asarray(self.P.ff, dtype=float).copy()
            self.ctrl.bias = self.bias.copy()
        self.det = ArrivalDetector(goal, self.P.look_tol_pos, self.P.look_tol_yaw, hold_ticks=self.n(self.P.look_hold_s))
        self._enter("approach_" + name.lower(), events)

    def decide(self, name, y_rack):
        """After the look: dock at the station, shifted sideways to y_rack (the tote's or the free slot's centre).  Returns events."""
        events = []
        assert self.phase == "decide_" + name.lower(), self.phase
        self._start_dock(name, events, goal=self.goal_at(name, y_rack))
        return events

    def abort(self, reason):
        events = []
        self.reason = reason
        self._enter("abort", events, "abort:" + reason)
        return events

    def _enter(self, phase, events, tag=None):
        self.phase, self.k_phase = phase, self.k
        events.append(tag or phase)

    def _start_dock(self, name, events, goal=None):
        goal = goal if goal is not None else Goal(*self.st[name])
        keep_i = self.ctrl.i.copy() if (self.P.look and self.ctrl is not None) else None
        self.ctrl = DockController(goal, "pi_avg", self.P.dock, dt=self.dt)
        self.ctrl.cmd = self.cmd.copy()                                   # no step in the command at the hand-over
        if keep_i is not None:                                            # continue from the look pose: the integral term is already right
            self.ctrl.i = keep_i
            self.ctrl.bias = self.bias.copy() if name == "B" else np.zeros(3)
        elif name == "B" and self.P.ff is not None:                       # carrying: start from the integral term learned for it
            self.ctrl.i = np.asarray(self.P.ff, dtype=float).copy()
            self.ctrl.bias = self.bias.copy()
        self.dock_goal[name] = goal
        self.det = ArrivalDetector(goal, self.P.arrive_pos, self.P.arrive_yaw)
        self._enter("dock_" + name.lower(), events)

    def _servo(self, meas):
        self.cmd = np.array(self.ctrl.step(meas))
        return tuple(float(v) for v in self.cmd)

    def _fail(self, reason, events):
        self.reason = reason
        self._enter("fail", events, "fail:" + reason)

    def _ramp(self, up):
        w = clip((self.k - self.k_phase) / max(self.n(self.P.ramp_s), 1), 0.0, 1.0)
        return w if up else 1.0 - w, w

    # ---- one tick ----
    def step(self, meas) -> Out:
        """meas: pelvis pose (x, y, yaw) in the world frame, or None (not available yet)."""
        events, P = [], self.P
        self.k += 1
        ph = self.phase
        cmd = (0.0, 0.0, 0.0)
        if meas is None and ph not in ("done", "fail"):
            return Out(tuple(float(v) for v in self.cmd), self.kg, ph, events)
        if ph == "stand":
            if self.k >= self.n(P.t_stand):
                (self._start_approach if P.look else self._start_dock)("A", events)
        elif ph in ("approach_a", "approach_b"):
            cmd = self._servo(meas)
            if self.det.update(meas):
                self._enter("look_" + ph[-1], events, "at_look_" + ph[-1])
            elif self.k - self.k_phase > self.n(P.dock_max_s):
                self._fail("timeout_" + ph, events)
        elif ph in ("look_a", "look_b"):
            cmd = self._servo(meas)
            if self.k - self.k_phase >= self.n(P.look_s):
                self._enter("decide_" + ph[-1], events, "look_done_" + ph[-1])
        elif ph in ("decide_a", "decide_b"):
            cmd = self._servo(meas)                                         # the caller decides (decide / abort) before the next tick
            if self.k - self.k_phase > self.n(2.0):
                self._fail("no_decision", events)
        elif ph in ("dock_a", "dock_b"):
            name = ph[-1].upper()
            cmd = self._servo(meas)
            if self.det.update(meas):
                self.k_arr[name] = self.k
                self.window[name] = (self.k + 1, self.k + self.n(P.hold_s))
                self._enter("hold_" + ph[-1], events, "arrived_" + ph[-1])
            elif self.k - self.k_phase > self.n(P.dock_max_s):
                self._fail("timeout_" + ph, events)
        elif ph in ("hold_a", "hold_b"):
            cmd = self._servo(meas)
            if self.k >= self.window[ph[-1].upper()][1]:
                self.i_hold = self.ctrl.i.copy()
                if ph == "hold_a":
                    self.i_empty = self.i_hold.copy()
                    self.settle = ArrivalDetector(self.dock_goal.get("A", Goal(*self.st["A"])), P.settle_pos, P.settle_yaw, hold_ticks=50)
                    self._enter("load", events, "window_done_a")
                else:
                    self.settle = ArrivalDetector(self.dock_goal.get("B", Goal(*self.st["B"])), P.settle_pos, P.settle_yaw, hold_ticks=50)
                    self._enter("unload", events, "window_done_b")
        elif ph in ("load", "unload"):
            up = ph == "load"
            f, w = self._ramp(up)
            self.kg = P.kg * f
            if P.ff is not None and w < 1.0 + 1e-9 and self.k - self.k_phase <= self.n(P.ramp_s):
                target = np.asarray(P.ff) if up else self.i_empty
                self.ctrl.i = self.i_hold + w * (target - self.i_hold)
            cmd = self._servo(meas)
            done = self.settle.update(meas) and self.k - self.k_phase > self.n(P.ramp_s + P.settle_min_s)
            if done or self.k - self.k_phase > self.n(P.settle_max_s):
                if not done:
                    events.append("settle_timeout_" + ph)
                events.append(("loaded" if up else "unloaded"))
                if up:
                    g_a = self.dock_goal.get("A", Goal(*self.st["A"]))            # back straight off the rack from where it docked
                    back = Goal(g_a.x - P.back_m * math.cos(g_a.yaw), g_a.y - P.back_m * math.sin(g_a.yaw), g_a.yaw)
                    # the same pi_avg servo, goal moved back and slowed: its integral term is what cancels the tote's drift
                    # (a plain P servo stalled 0.2 m short: drift 0.16 m/s / kp 0.8)
                    self.ctrl.goal = back
                    self.ctrl.p = replace(P.dock, vmax=0.2, near=2.0)
                    if P.ff is not None:
                        self.bias = np.array([P.dock.ki * P.ff[0], P.dock.ki * P.ff[1], P.dock.kiw * P.ff[2]])
                    self.back_goal = back
                    self._enter("leave_a", events)
                else:
                    self._enter("done", events)
        elif ph == "leave_a":
            cmd = self._servo(meas)
            near = math.hypot(meas[0] - self.back_goal.x, meas[1] - self.back_goal.y) < 0.10
            if near or self.k - self.k_phase > self.n(P.leave_max_s):
                path = plan(self.gm, meas[:2], self.pre_b)
                if path is None:
                    self._fail("no_path", events)
                else:
                    self.path = path
                    self.follower = PathFollower(path, P.follow, self.dt, cmd0=tuple(self.cmd), bias=self.bias)
                    self._enter("travel", events, "left_a")
        elif ph == "travel":
            cmd, done = self.follower.step(meas)
            self.cmd = np.array(cmd)
            if done:
                (self._start_approach if P.look else self._start_dock)("B", events)
            elif self.k - self.k_phase > self.n(P.travel_max_s):
                self._fail("timeout_travel", events)
        elif ph == "done":
            cmd = self._servo(meas)                                         # keep holding the place
        return Out(cmd, self.kg, self.phase, events)

    @property
    def window_a(self):
        return self.window.get("A")

    @property
    def window_b(self):
        return self.window.get("B")
