#!/usr/bin/env python3
"""Unit tests for dynamic warehouse actors and LiDAR reactive obstacle avoidance."""
import numpy as np

import layout_multistory as LMS
from dynamic_avoid import MoverGuard, ReactiveAvoid, actors_for_scene, filter_dynamic_points, path_from_here


def test_filter_rejects_static_walls_and_keeps_corridor_worker():
    # Static points on partition wall (x = -5.8) and floor (z = 0.05) + 20 points on a worker at (-8.5, 3.5, z = 1.0)
    wall_pts = np.column_stack([np.full(30, -5.8), np.linspace(-3.0, 0.5, 30), np.full(30, 1.0)])
    floor_pts = np.column_stack([np.linspace(-9.0, -7.0, 20), np.full(20, 3.5), np.full(20, 0.05)])
    worker_pts = np.column_stack([np.full(20, -8.5), np.linspace(3.3, 3.7, 20), np.full(20, 1.1)])
    all_pts = np.vstack([wall_pts, floor_pts, worker_pts])

    dyn = filter_dynamic_points(all_pts, floor_z=0.0, static_footprints=LMS.footprints_f1(), room=LMS.ROOM_F1)
    assert len(dyn) == 20, f"expected 20 dynamic worker points, got {len(dyn)}"
    assert np.allclose(dyn[:, 0], -8.5)


def test_reactive_avoid_yields_and_recovers_with_carry_bias():
    av = ReactiveAvoid()
    bias = (-0.28, 0.0, 0.0)
    robot = (-7.0, 3.5, np.pi)                         # facing -x toward worker at x = -8.2 (1.2 m ahead)
    # Carried tote front face at 0.43 m ahead must be ignored (never yield to our own tote!)
    tote_pts = np.column_stack([np.full(25, -7.43), np.linspace(3.35, 3.65, 25), np.full(25, 1.0)])
    assert av.update(0.5, tote_pts, robot) == "clear"

    worker_pts = np.column_stack([np.full(25, -8.2), np.linspace(3.3, 3.7, 25), np.full(25, 1.1)])
    assert av.update(1.0, worker_pts, robot) == "yield"
    assert av.filter_cmd((0.12, 0.0, 0.1), bias) == bias

    # Worker steps out of corridor -> hysteresis holds for 0.50 s then clears
    assert av.update(1.30, np.zeros((0, 3)), robot) == "yield"
    assert av.update(1.60, np.zeros((0, 3)), robot) == "clear"
    assert av.filter_cmd((0.12, 0.0, 0.1), bias) == (0.12, 0.0, 0.1)


def test_multistory_actors_cover_both_floors():
    actors = actors_for_scene("multistory")
    zs = {a.z0 for a in actors}
    assert 0.0 in zs and LMS.Z_FLOOR2 in zs


# ---- MoverGuard (tracking + prediction) -------------------------------------------------------------------------------------------------
BIAS = (-0.10, 0.0, 0.0)
OPEN = dict(x0=-20.0, x1=20.0, y0=-20.0, y1=20.0)
FAR_WALL = [("obox", 15.0, 15.0, 0.1, 0.1, 0.0)]


def cart_points(cx, cy, n=60, partial=False):
    """What the LiDAR returns of a 0.5 x 0.45 m cart; partial = only the beacon on one corner of it."""
    rng = np.random.default_rng(int(1000 * abs(cx + 7 * cy)) % 2**31)
    if partial:
        return np.column_stack([cx + 0.22 + rng.uniform(-0.04, 0.04, 6), cy + rng.uniform(-0.04, 0.04, 6), np.full(6, 0.96)])
    return np.column_stack([cx + rng.uniform(-0.25, 0.25, n), cy + rng.uniform(-0.22, 0.22, n), rng.uniform(0.3, 0.85, n)])


def straight(x, y, length=4.0):
    s = np.arange(0.0, length, 0.1)
    return np.column_stack([x + s, np.full(len(s), y)])


def test_guard_ignores_standing_objects_and_own_tote():
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(50):
        pts = np.vstack([cart_points(1.5, 0.0), cart_points(0.35, 0.0)[:, :] * [0.3, 0.3, 1.0] + [0.25, 0.0, 0.0]])
        assert g.update(0.1 * k, pts, (0.0, 0.0, 0.0), straight(0, 0)) == "go"       # standing things are Nav2's business
    assert not any(tr.mover for tr in g.tracks)


def test_guard_waits_outside_the_line_of_a_crossing_cart_then_goes():
    g = MoverGuard(FAR_WALL, OPEN)
    modes = {}
    for k in range(170):
        t = 0.1 * k
        y = -3.0 + 0.6 * t                                                          # crosses the robot's path 1.4 m ahead at t = 5 s
        modes[k] = g.update(t, cart_points(1.4, y), (0.0, 0.0, 0.0), straight(0, 0))
    assert modes[35] in ("hold", "back", "near"), "must not walk into the line of a cart that is about to cross"
    assert modes[70] in ("hold", "back", "near"), "it has only just passed: it could turn round while the robot is on its line"
    assert modes[160] == "go", "must go on once the cart is too far to come back in time"


def test_track_survives_partial_views_and_keeps_its_line():
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(120):
        t = 0.1 * k
        y = min(-3.0 + 0.6 * t, 0.0)                                                # arrives after 5 s, then stands; half of the time only its beacon is seen
        g.update(t, cart_points(3.0, y, partial=(k // 3) % 2 == 1 and k > 50), (0.0, 0.0, 0.0), straight(0, 0))
    movers = [tr for tr in g.tracks if tr.mover]
    assert len(movers) == 1
    assert abs(movers[0].u[1]) > 0.95 and 0.45 < movers[0].top_speed < 0.75          # still: along y, about 0.6 m/s


def test_a_cart_that_stopped_beside_the_path_may_start_again():
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(80):
        t = 0.1 * k
        g.update(t, cart_points(1.2, max(3.0 - 0.6 * t, 1.6)), (0.0, 0.0, 0.0), straight(0, 0))
    assert g.gaps["go"] < 0.0 < g.gaps["hold"], "crossing in front of it is not safe, waiting here is"


def test_guard_learns_turning_point_and_rest():
    from dynamic_avoid import DynamicActor
    a, g = DynamicActor("c", (4.0, -2.0), (4.0, 2.0), 0.0, speed=0.6, radius=0.3, dwell_s=4.0), MoverGuard(FAR_WALL, OPEN)
    for k in range(400):
        x, y, _ = a.pos_at(0.1 * k)
        g.update(0.1 * k, cart_points(x, y), (0.0, 0.0, 0.0), straight(0, 0))
    tr = next(tr for tr in g.tracks if tr.mover)
    assert len(tr.ends) == 2 and abs(abs(tr.ends[1.0] - tr.ends[-1.0]) - 4.0) < 0.4
    assert 2.5 < tr.rest < 5.0


def test_path_from_here_starts_beside_the_robot():
    p = path_from_here([(0, 0), (2, 0), (2, 3)], (1.0, 0.2, 0.0), step=0.1, length=1.5)
    assert np.allclose(p[0], (1.0, 0.0)) and len(p) == 15 and np.allclose(p[-1], (2.0, 0.4))


def walk_towards(g, y_line, room_pts=None, n=40, vx=-0.6):
    """Someone comes towards the robot, 0.6 m beside its path."""
    mode = None
    for k in range(n):
        t = 0.1 * k
        P = cart_points(5.0 + vx * t, y_line)
        mode = g.update(t, P if room_pts is None else np.vstack([P, room_pts]), (0.0, 0.0, 0.0), straight(0, 0))
    return mode


def test_guard_steps_aside_for_someone_walking_along_the_path():
    left, right = MoverGuard(FAR_WALL, OPEN), MoverGuard(FAR_WALL, OPEN)
    assert walk_towards(left, 0.6) == "pass_r" and walk_towards(right, -0.6) == "pass_l"
    vx, vy, wz = left.filter_cmd((0.0, 0.0, 0.0), BIAS, (0.0, 0.0, 0.0))             # it steers by itself, even when the path follower stands
    assert left.steers and not left.yields and wz < -0.2 and vx > BIAS[0]


def test_guard_does_not_step_aside_into_a_wall_or_an_unmapped_crate():
    walled = MoverGuard([("obox", 2.0, -0.75, 4.0, 0.1, 0.0)], OPEN)
    assert walk_towards(walled, 0.6) != "pass_r"
    rng = np.random.default_rng(1)
    crate = np.column_stack([1.5 + rng.uniform(-0.3, 0.3, 80), -0.85 + rng.uniform(-0.3, 0.3, 80), rng.uniform(0.2, 0.9, 80)])
    assert walk_towards(MoverGuard(FAR_WALL, OPEN), 0.6, crate) != "pass_r"


def test_guard_never_passes_beside_someone_who_crosses():
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(90):
        assert not g.update(0.1 * k, cart_points(1.4, -3.0 + 0.06 * k), (0.0, 0.0, 0.0), straight(0, 0)).startswith("pass")


def drive(g, mover, x0=0.0, T=30.0, path_len=6.0, v=(0.36, 0.5, 0.35)):
    """A point robot that does what the guard says, with the real lag of the gait, on a straight path along x.  -> smallest distance to the mover, final x, modes"""
    x, vx, near, modes = x0, 0.0, 9.0, []
    for k in range(int(T / 0.1)):
        t = 0.1 * k
        cx, cy = mover(t)
        q = straight(x, 0.0, max(path_len - x, 0.15))[:40]
        modes.append(g.update(t, cart_points(cx, cy), (x, 0.0, 0.0), q))
        want = {"go": v[0], "near": v[0], "dash": v[1], "back": -v[2]}.get(modes[-1], 0.0)
        vx += (want - vx) * 0.1 / 0.6
        x += 0.1 * vx
        a = min(max(cx - x, 0.0), 0.32)
        near = min(near, float(np.hypot(cx - x - a, cy)))
        if x > path_len - 0.4:
            break
    return near, x, modes


def test_guard_does_not_creep_onto_the_line_while_waiting():
    """"near" (0.4 s of walking on, then wait) used to be chosen again and again until the robot stood on the line."""
    near, x, modes = drive(MoverGuard(FAR_WALL, OPEN), lambda t: (2.0, -4.0 + 0.45 * t))
    assert near > 0.33 + 0.25 + 0.20, near
    assert x > 5.5 or modes[-1] in ("go", "near", "hold"), modes[-1]


def test_guard_does_not_step_onto_the_line_of_someone_who_may_turn_back():
    """The person walks past, stops 1.3 m further, turns round after 1.3 s and comes back."""
    def person(t):
        y = -3.0 + 0.72 * t
        end = 1.3
        te = (end + 3.0) / 0.72
        return 2.0, y if t < te else end - 0.72 * max(t - te - 1.3, 0.0)
    near, x, modes = drive(MoverGuard(FAR_WALL, OPEN), person, T=40.0)
    assert near > 0.33 + 0.25 + 0.15, near
    assert x > 5.5, "and it does get past once the person has gone"


def test_guard_knows_that_the_robot_slows_down_before_the_goal():
    g = MoverGuard(FAR_WALL, OPEN)
    T = np.arange(0.0, 6.01, 0.1)
    g.vel = np.array([0.36, 0.0])
    far, _ = g.rollout("go", (0.0, 0.0, 0.0), straight(0, 0, 4.0), T)
    end, _ = g.rollout("go", (0.0, 0.0, 0.0), straight(0, 0, 1.6), T)
    assert abs(far[-1, 0] - 0.36 * 6.0) < 0.03
    assert 1.2 < end[-1, 0] < 1.5, "0.36 m/s all the way would have reached 1.5 m after 4.2 s"


def test_the_robot_really_walks_at_the_speeds_the_guard_predicts_with():
    """The physics with the tote in the hands: the guard once took 0.34 / 0.50 m/s for granted while the robot did 0.23 / 0.36, and people caught up with it."""
    from arm_place import CARRY_BIAS
    from arm_reach import CarryEnv
    from dock_env import POLICY_DT
    env, P = CarryEnv(), MoverGuard(FAR_WALL, OPEN).P
    path = straight(0.0, 0.0, 12.0)
    for mode, want in (("go", P.v_go), ("dash", P.v_dash), ("back", -P.v_back)):
        env.reset(0.0, 0.0, 0.0, tote_kg=3.0)
        g = MoverGuard(FAR_WALL, OPEN)
        g.mode, g.path, cmd, X = mode, path, np.array(CARRY_BIAS), []
        for _ in range(int(6.0 / POLICY_DT)):
            raw = np.array(g.filter_cmd((CARRY_BIAS[0] + P.v_go, 0.0, 0.0), CARRY_BIAS, env.pose))
            cmd = cmd + np.clip(raw - cmd, -0.02, 0.02)
            env.step(tuple(cmd))
            X.append(env.pose[0])
        got = (X[-1] - X[-161]) / (160 * POLICY_DT)                                  # the last four gait periods
        assert not env.fell and abs(got - want) < 0.07, (mode, got, want)


def test_guard_waits_for_a_stranger_who_may_step_out_and_then_takes_it_for_furniture():
    """A cart that was never seen moving stands 2 m beside the path; it sets off when the robot is about to cross (mission #90)."""
    y0 = -2.0
    for leaves, speed in ((4.0, 0.4), (4.0, 0.9), (6.0, 0.6)):
        near, x, modes = drive(MoverGuard(FAR_WALL, OPEN), lambda t: (2.0, y0 + speed * max(t - leaves, 0.0)), T=45.0)
        assert near > 0.33 + 0.25 + 0.15, (leaves, speed, near)
        assert x > 5.5, "and it goes on once the cart has gone"
    near, x, modes = drive(MoverGuard(FAR_WALL, OPEN), lambda t: (2.0, y0), T=45.0)
    assert x > 5.5 and sum(m not in ("go", "dash") for m in modes) < 130, "a crate must not keep it for ever"


def test_guard_does_not_wait_for_something_behind_a_wall():
    g = MoverGuard([("obox", 2.0, -1.0, 2.0, 0.1, 0.0)], OPEN)
    near, x, modes = drive(g, lambda t: (2.0, -2.0), T=30.0)
    assert set(modes) == {"go"}


def test_guard_does_not_turn_back_across_the_line():
    """The robot is over the line of a cart that comes at it: ahead is the short way out."""
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(30):
        g.update(0.1 * k, cart_points(2.0, -4.0 + 0.5 * 0.1 * k), (-1.0, 0.0, 0.0), straight(-1.0, 0))
    g.vel = np.array([0.4, 0.0])
    for x, want in ((1.95, True), (1.0, False)):
        g.path = straight(x, 0.0)
        assert g.across(3.0, (x, 0.0, 0.0)) == want


def test_a_cart_that_sets_off_is_a_mover_within_a_second():
    g = MoverGuard(FAR_WALL, OPEN)
    for k in range(60):
        t = 0.1 * k
        g.update(t, cart_points(3.0, -3.0 + 0.6 * max(t - 4.0, 0.0)), (0.0, 0.0, 0.0), straight(0, 0))
        if any(tr.mover for tr in g.tracks):
            break
    assert 4.0 < t < 5.1, t
