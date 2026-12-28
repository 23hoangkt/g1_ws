"""Tests of the mission logic (pure: a kinematic robot stands in for MuJoCo).  Run: venv/bin/python -m pytest sim/test_mission_domain.py"""
import math

import numpy as np
import pytest

import layout
from dock_domain import Goal, body_error, wrap
from icp_domain import Reference, make_T
from lio_domain import StationAlignment
from mission_domain import (FollowParams, GridMap, Mission, MissionParams, PathFollower, footprint_distance, path_length, plan)

DT = 0.02


@pytest.fixture(scope="module")
def gm():
    return GridMap(layout.ROOM, layout.footprints(), res=0.1, inflate=0.7)


class KinRobot:
    """What the policy looks like to a controller: first-order velocity tracking (tau 0.25 s), a constant drift at zero
    command (2.5 cm/s as measured), and a lateral gait sway on the measured pose (7.5 cm peak to peak at 1.23 Hz)."""

    def __init__(self, pose, tau=0.25, drift=(0.0, -0.02, -0.0087), sway=0.0375):
        self.x, self.y, self.yaw = pose
        self.v = np.zeros(3)
        self.tau, self.drift, self.sway, self.t = tau, np.array(drift), sway, 0.0

    def step(self, cmd):
        self.v += (np.array(cmd) + self.drift - self.v) * DT / self.tau
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * self.v[0] - s * self.v[1]) * DT
        self.y += (s * self.v[0] + c * self.v[1]) * DT
        self.yaw = wrap(self.yaw + self.v[2] * DT)
        self.t += DT

    @property
    def pose(self):
        return self.x, self.y, self.yaw

    @property
    def measured(self):
        a = self.sway * math.sin(2 * math.pi * 1.23 * self.t)
        return self.x - a * math.sin(self.yaw), self.y + a * math.cos(self.yaw), self.yaw


def test_planner_finds_a_clear_path_around_the_machines(gm):
    start, goal = (-0.6, 0.0), layout.pre_dock("B")
    path = plan(gm, start, goal)
    assert path is not None and path[0] == start and path[-1] == pytest.approx(goal)
    # the straight line is blocked (machine B), so the path must bend
    assert path_length(path) > math.hypot(goal[0] - start[0], goal[1] - start[1]) + 0.05
    fps = layout.footprints()
    for a, b in zip(path, path[1:]):
        for t in np.linspace(0, 1, 40):
            x, y = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
            assert min(footprint_distance(fp, x, y) for fp in fps) > 0.65
            assert layout.ROOM["x0"] + 0.65 < x < layout.ROOM["x1"] - 0.65 and layout.ROOM["y0"] + 0.65 < y < layout.ROOM["y1"] - 0.65


def test_planner_returns_none_when_walled_in(gm):
    assert plan(gm, (-0.6, 0.0), (-30.0, 0.0)) is None


def test_station_footprints_match_station_py():
    import station
    assert layout.RACK_X0 == pytest.approx(station.XF + station.BEAM_FRONT)
    assert layout.RACK_X1 == pytest.approx(station.XF + station.BOARD_DEPTH)
    assert layout.RACK_HALF_Y == pytest.approx(station.POSTS_Y[-1] + station.POST_HALF[1])
    assert layout.PRE_DOCK_M == 3.0 and layout.pre_dock("A") == pytest.approx((-3.0, 0.0))
    assert layout.pre_dock("B") == pytest.approx((-10.7, -3.0))


def test_follower_reaches_the_end_of_a_path(gm):
    path = plan(gm, (-0.6, 0.0), layout.pre_dock("B"))
    r = KinRobot((-0.6, 0.0, 0.0), drift=(0, 0, 0))
    f = PathFollower(path, FollowParams(), DT)
    for _ in range(int(150 / DT)):
        cmd, done = f.step(r.pose)
        assert abs(cmd[0]) <= 0.4 + 1e-9 and abs(cmd[2]) <= 0.6 + 1e-9
        r.step(cmd)
        if done:
            break
    assert done and math.hypot(r.x - path[-1][0], r.y - path[-1][1]) < 0.4


def test_command_has_no_steps(gm):
    path = plan(gm, (-0.6, 0.0), layout.pre_dock("B"))
    r = KinRobot((-0.6, 0.0, 0.0), drift=(0, 0, 0))
    f = PathFollower(path, FollowParams(), DT)
    prev = np.zeros(3)
    for _ in range(3000):
        cmd, done = f.step(r.pose)
        c = np.array(cmd)
        assert np.all(np.abs(c - prev) <= np.array([0.5, 0.5, 1.5]) * DT + 1e-9)
        prev = c
        r.step(cmd)
        if done:
            break


def run_mission(gm, start, ff=None, kg=3.0, seed=0, measure_noise=0.0):
    rng = np.random.default_rng(seed)
    P = MissionParams(kg=kg, ff=ff)
    mi = Mission(layout.STATIONS, gm, layout.pre_dock("B"), P, DT)
    r = KinRobot(start)
    seen, poses = [], []
    for _ in range(int(400 / DT)):
        m = r.measured
        m = (m[0] + rng.normal(0, measure_noise), m[1] + rng.normal(0, measure_noise), m[2])
        out = mi.step(m)
        seen += out.events
        r.step(out.cmd)
        poses.append(r.pose)
        if out.phase in ("done", "fail"):
            break
    return mi, seen, np.array(poses)


def test_mission_visits_both_stations_in_order(gm):
    mi, seen, poses = run_mission(gm, (-4.0, 1.5, 2.0))
    assert mi.phase == "done", (mi.phase, mi.reason, seen)
    order = [e for e in seen if e in ("arrived_a", "window_done_a", "loaded", "left_a", "arrived_b", "window_done_b", "unloaded")]
    assert order == ["arrived_a", "window_done_a", "loaded", "left_a", "arrived_b", "window_done_b", "unloaded"]
    # judged windows: 5 s each, right after the arrival
    for name in ("A", "B"):
        w0, w1 = mi.window[name]
        assert w1 - w0 + 1 == 250 and w0 == mi.k_arr[name] + 1
        win = poses[w0 - 1:w1]
        e = np.array([body_error(Goal(*layout.STATIONS[name]), p) for p in win])
        assert np.hypot(e[:, 0], e[:, 1]).mean() < 0.03 and np.abs(e[:, 2]).mean() < math.radians(3)


def test_payload_follows_the_ramp(gm):
    P = MissionParams(kg=3.0, ff=(-1.08, 0.03, -0.21))
    mi = Mission(layout.STATIONS, gm, layout.pre_dock("B"), P, DT)
    r = KinRobot((-4.0, 1.5, 2.0))
    kgs = []
    for _ in range(int(400 / DT)):
        out = mi.step(r.measured)
        kgs.append((out.phase, out.kg))
        r.step(out.cmd)
        if out.phase == "done":
            break
    assert kgs[0][1] == 0.0 and kgs[-1][1] == 0.0
    carried = [kg for ph, kg in kgs if ph in ("leave_a", "travel", "dock_b", "hold_b")]
    assert carried and min(carried) == pytest.approx(3.0) and max(carried) == pytest.approx(3.0)
    steps = np.abs(np.diff([kg for _, kg in kgs]))
    assert steps.max() <= 3.0 / (1.0 / DT) + 1e-9          # a 1 s ramp: never more than 3 kg / 50 per tick


def test_mission_fails_cleanly_when_the_dock_never_converges(gm):
    P = MissionParams(dock_max_s=2.0)
    mi = Mission(layout.STATIONS, gm, layout.pre_dock("B"), P, DT)
    r = KinRobot((-4.0, 1.5, 2.0))
    for _ in range(int(30 / DT)):
        out = mi.step(r.measured)
        r.step(out.cmd)
        if out.phase == "fail":
            break
    assert mi.phase == "fail" and mi.reason == "timeout_dock_a"


def test_reference_transform_preserves_geometry():
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, (200, 3))
    N = rng.normal(size=(200, 3))
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    ref = Reference(P, N)
    T = make_T(-13.7, -3.0, 0.0, math.pi)
    r2 = ref.transformed(T)
    assert np.allclose(np.linalg.norm(r2.Q[:5] - r2.Q[5:10], axis=1), np.linalg.norm(P[:5] - P[5:10], axis=1))
    assert np.allclose(np.linalg.norm(r2.N, axis=1), 1.0)
    assert np.allclose(r2.Q, P @ T[:3, :3].T + T[:3, 3]) and np.allclose(r2.N, N @ T[:3, :3].T)


def test_reanchor_removes_a_heading_error():
    al = StationAlignment(np.eye(4))
    al.T_so = make_T(0.03, -0.01, 0.0, math.radians(1.0))                 # the initial alignment was off by 1 deg and 3 cm
    truth = [make_T(x, y, 0.8, yaw) for x, y, yaw in [(0.0, 0.0, 0.0), (0.01, -0.02, 0.05), (-0.01, 0.015, -0.03)]]
    pairs = [((T[0, 3], T[1, 3], math.atan2(T[1, 0], T[0, 0])), None) for T in truth]
    chain = [al.T_so @ T for T in truth]
    pairs = [(p[0], (c[0, 3], c[1, 3], math.atan2(c[1, 0], c[0, 0]))) for p, c in zip(pairs, chain)]
    al.reanchor(pairs)
    far = make_T(-13.7, -3.0, 0.8, math.pi)                                 # 14 m away, where a 1 deg error would be 24 cm
    before = make_T(0.03, -0.01, 0.0, math.radians(1.0)) @ far
    after = al.T_so @ (np.linalg.inv(make_T(0.03, -0.01, 0.0, math.radians(1.0))) @ before)
    assert np.allclose(after[:3, 3], far[:3, 3], atol=1e-9)


def test_lidar_sees_rack_b_in_the_mission_scene():
    """The lidar must hit BOTH racks.  (LidarSim once moved every geom of a body with id != 0 out of the ray mask, which hid
    rack B, a static body: the ICP at B found no match and FAST-LIO never saw it.)"""
    import mujoco
    from dock_env import G1Env
    from lidar_model import PTS_PER_STEP, LidarSim
    env = G1Env("scene_mission.xml")
    lidar = LidarSim(env.m, env.d, sigma=0.0)
    for name in "AB":
        env.reset(*layout.STATIONS[name])
        mujoco.mj_forward(env.m, env.d)
        chunks = [lidar.cast(i * PTS_PER_STEP + np.arange(PTS_PER_STEP)) for i in range(40)]       # one frame, robot standing
        world = np.concatenate([pts @ R.T + p for R, p, pts in chunks])
        x, y, yaw = layout.STATIONS[name]
        c, s = math.cos(yaw), math.sin(yaw)
        local_x = c * (world[:, 0] - x) + s * (world[:, 1] - y)
        local_y = -s * (world[:, 0] - x) + c * (world[:, 1] - y)
        on_rack = (np.abs(local_x - 0.53) < 0.06) & (np.abs(local_y) < 1.3) & (world[:, 2] > 0.9) & (world[:, 2] < 2.2)
        assert on_rack.sum() > 300, (name, int(on_rack.sum()))


def test_follower_turns_on_the_spot_before_it_walks(gm):
    path = plan(gm, (-0.6, 0.0), layout.pre_dock("B"))
    r = KinRobot((-0.6, 0.0, 0.0), drift=(0, 0, 0))                    # facing east, the path goes west: 180 deg off
    f = PathFollower(path, FollowParams(), DT)
    first_walk = None
    for k in range(int(20 / DT)):
        cmd, _ = f.step(r.pose)
        r.step(cmd)
        if first_walk is None and abs(cmd[0]) > 0.02:
            first_walk = k
            break
    bearing = wrap(math.atan2(path[1][1] - r.y, path[1][0] - r.x) - r.yaw)
    assert first_walk is not None and abs(bearing) < 0.5               # it only started walking once nearly aligned
    assert math.hypot(r.x + 0.6, r.y) < 0.05                           # and had not moved while it turned


def run_look_mission(gm, decisions, start=(-4.0, 1.5, 2.0), t_max=400):
    """A mission with the look phases: decisions = {"A": y_rack or ("abort", why), "B": ...} are made when the mission waits for them."""
    P = MissionParams(kg=3.0, ff=None, look=True)
    mi = Mission(layout.STATIONS, gm, layout.pre_dock("B"), P, DT)
    r = KinRobot(start)
    seen, poses = [], []
    for _ in range(int(t_max / DT)):
        out = mi.step(r.measured)
        seen += out.events
        if mi.phase in ("decide_a", "decide_b"):
            name = mi.phase[-1].upper()
            d_ = decisions[name]
            seen += mi.abort(d_[1]) if isinstance(d_, tuple) else mi.decide(name, d_)
            out.cmd = tuple(mi.cmd)
        r.step(out.cmd)
        poses.append(r.pose)
        if mi.phase in ("done", "fail", "abort"):
            break
    return mi, seen, np.array(poses)


def test_look_phases_and_shifted_docks(gm):
    mi, seen, poses = run_look_mission(gm, {"A": 0.3, "B": -0.3})
    assert mi.phase == "done", (mi.phase, mi.reason, seen)
    i = {e: k for k, e in enumerate(seen)}
    order = ["at_look_a", "look_done_a", "arrived_a", "window_done_a", "loaded", "left_a", "at_look_b", "look_done_b", "arrived_b", "window_done_b", "unloaded"]
    assert [e for e in seen if e in order] == order
    ga, gb = mi.dock_goal["A"], mi.dock_goal["B"]
    assert (ga.x, ga.y, ga.yaw) == pytest.approx((0.0, 0.3, 0.0)) and (gb.x, gb.y) == pytest.approx((-13.7, -2.7))
    for name, goal in (("A", ga), ("B", gb)):                                     # the judged window is at the decided goal
        w0, w1 = mi.window[name]
        e = np.array([body_error(goal, p) for p in poses[w0 - 1:w1]])
        assert np.hypot(e[:, 0], e[:, 1]).mean() < 0.03 and np.abs(e[:, 2]).mean() < math.radians(3)


def test_the_look_pose_is_1p5_m_from_the_beams(gm):
    mi = Mission(layout.STATIONS, gm, layout.pre_dock("B"), MissionParams(look=True), DT)
    a, b = mi.look_goal("A"), mi.look_goal("B")
    assert (a.x, a.y) == pytest.approx((0.53 - 1.5, 0.0)) and (b.x, b.y) == pytest.approx((-13.7 + 0.97, -3.0))
    assert math.hypot(a.x - 0.53, a.y) == pytest.approx(1.5) and math.hypot(b.x - (-13.7 - 0.53), b.y + 3.0) == pytest.approx(1.5)


def test_abort_at_the_look_ends_the_mission_cleanly(gm):
    mi, seen, poses = run_look_mission(gm, {"A": ("abort", "tote missing"), "B": 0.0})
    assert mi.phase == "abort" and mi.reason == "tote missing" and "abort:tote missing" in seen and "arrived_a" not in seen


def test_follower_that_steps_back_does_not_jump_to_the_next_corner():
    f = PathFollower([(0.0, 0.0), (2.0, 0.0), (2.0, 3.0)], FollowParams(), DT)
    f.step((1.0, 0.0, 0.0))
    f.step((0.6, 0.0, 0.0))                       # it stepped out of someone's way
    assert f.s == pytest.approx(1.0)
