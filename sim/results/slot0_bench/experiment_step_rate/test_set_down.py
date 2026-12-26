"""The set-down at Rack B beside an upright, where the tote next to it leaves each hand 10-16 cm: the faster gait clock, the hands that give way, the touch, and the whole
set-down with physics and true poses (~15 s a run).  Until 2026-12-25 the left hand went into the next tote in 1 of 3 set-downs in slot 0.
Run: venv/bin/python -m pytest sim/test_set_down.py"""
import math
from collections import deque

import numpy as np
import pytest

import arms_mission as am
from arm_pick import FF_CARRY, PickEnv
from arm_place import FFDock, PLACE_PARAMS, hold_command
from arm_reach import CarryEnv
from dock_domain import Goal, Params
from dock_env import GAIT_PERIOD, POLICY_DT


def test_the_gait_clock_is_the_one_the_policy_was_trained_with_unless_it_is_changed():
    env = CarryEnv()
    env.reset(0, 0, 0, tote_kg=3.0)
    for _ in range(130):                                                        # more than three gait periods
        phase = (env.tick * POLICY_DT % GAIT_PERIOD) / GAIT_PERIOD
        env.step((0.0, 0.0, 0.0))
        assert env.obs[-2] == np.float32(math.sin(2 * math.pi * phase)) and env.obs[-1] == np.float32(math.cos(2 * math.pi * phase))
    env.clock_rate, seen = 1.25, []
    for _ in range(64):                                                         # two periods of 0.64 s
        env.step((0.0, 0.0, 0.0))
        seen.append(float(env.obs[-2]))
    assert np.allclose(seen[:32], seen[32:], atol=1e-5)
    env.reset(0, 0, 0, tote_kg=3.0)
    assert (env.clock_rate, env.clock_shift) == (1.0, 0.0)


def sway(rate):
    """Amplitude [m] of the tote's sideways swing over 6 s of stepping on the spot with the tote raised as it is taken over the shelf."""
    env = CarryEnv(tote_rel=am.RAISED_REL)
    env.reset(0, 0, 0, tote_kg=3.0)
    y = []
    for k in range(500):
        env.clock_rate = 1.0 + (rate - 1.0) * min(1.0, k / 75)
        env.step(hold_command(*env.held_in_pelvis()[[0, 2]]))
        c, s = math.cos(env.pose[2]), math.sin(env.pose[2])
        y.append(-s * env.d.xpos[env.tote_body][0] + c * env.d.xpos[env.tote_body][1])
    assert not env.fell
    n = int(round(GAIT_PERIOD / rate / POLICY_DT))
    y = np.array(y[200:])
    return math.sqrt(2) * float(np.std(y[n // 2:n // 2 + len(y) - n + 1] - np.convolve(y, np.ones(n) / n, "valid")))


def test_stepping_faster_the_tote_sways_less():
    slow, fast = sway(1.0), sway(am.STEP_RATE)
    assert fast < 0.8 * slow, (slow, fast)


def held_over_the_shelf(still=am.IN_STILL, lead=am.HOLD_LEAD, twist=None, again=False):
    """The robot steps on the spot at STEP_RATE with the tote raised as it is taken over the shelf, the arms hold it on a line sideways.  `twist`: how far [rad] it remembers its
    hands to be pitched against each other (they are flat on the tote), `again`: it looks at that once more before the arms take over.
    -> how far [m] the body swings where the tote is, how far the tote does (amplitude at the gait's own frequency), and the tote's yaw [deg]"""
    env, rel = PickEnv(), np.array(am.RAISED_REL)
    env.reset(-3.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    env.d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    c = FFDock(env, Goal(-3.0, 0.0, 0.0), "pi_avg", Params(**am.RACK_PARAMS), dt=POLICY_DT)
    c.i[:] = FF_CARRY
    n = int(round(GAIT_PERIOD / am.STEP_RATE / POLICY_DT))
    for _ in range(100):
        env.step(c.step(env.pose))
    c.p.avg_ticks, c.avg.buf = n, deque(c.avg.buf, maxlen=n)
    if twist is not None:
        env.in_twist = twist
    t0, t1, seats = env.hold_target.copy(), env.target_for(rel, 0.0), []
    for k in range(300):
        env.clock_rate = 1.0 + (am.STEP_RATE - 1.0) * min(1.0, k / 75)
        env.hold_target = t0 + (t1 - t0) * min(1.0, (k + 1) / 200)
        env.step(c.step(env.pose))
        seats.append(env.seat())
    if again:
        env.note_seat(seats[-n:])
    p, R = env.held_tote()
    reach, pitch = p[0] - env.pose[0], math.asin(R[2, 0])
    want = np.array([[math.cos(pitch), 0.0, -math.sin(pitch)], [0.0, 1.0, 0.0], [math.sin(pitch), 0.0, math.cos(pitch)]])
    y = []
    for _ in range(400):
        env.servo_held(np.array([env.pose[0] + reach, 0.0, p[2]]), want, step_max=am.SERVO_STEP, gain=am.IN_GAIN, still=still, lead=lead)
        env.step(c.step(env.pose))
        tote = env.d.xmat[env.tote_body].reshape(3, 3)
        y.append(((env.d.xpos[env.pelvis] + env.d.xmat[env.pelvis].reshape(3, 3) @ rel)[1], env.d.xpos[env.tote_body][1], math.degrees(math.atan2(tote[1, 0], tote[0, 0]))))
    assert not env.fell
    y = np.array(y[-10 * n:])                                                   # whole periods
    turn = np.exp(-2j * np.pi * np.arange(len(y)) / n)
    return *np.abs(2.0 * (y[:, :2] * turn[:, None]).mean(axis=0)), float(y[:, 2].mean())


def test_the_arms_keep_the_tote_on_its_line_while_the_body_sways():
    body, tote, _ = held_over_the_shelf()
    trailing = held_over_the_shelf(still=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0), lead=0.0)[1]          # asked for the body's motion and no more, motors told places only
    assert body > 0.02 and tote < 0.25 * body and tote < 0.6 * trailing, (body, tote, trailing)


def test_the_grip_is_noted_again_before_the_arms_hold_the_tote_as_a_pair():
    """The hands meet the tote on the shelf pitched up to 8 deg against each other and settle flat on it in the lift.  Held in the old pose they turned it until 2026-12-25."""
    was = [held_over_the_shelf(twist=math.radians(v))[2] for v in (-7.0, 7.0)]
    now = [held_over_the_shelf(twist=math.radians(v), again=True)[2] for v in (-7.0, 7.0)]
    assert was[0] - was[1] > 3.5 and abs(now[0] - now[1]) < 0.3 and np.abs(now).max() < 1.0, (was, now)            # deg: 4.6 / 0.0 / 0.4


def test_joint_speeds_are_told_to_the_motors_for_one_step_only():
    env = PickEnv()
    env.reset(-1.0, 0.0, 0.0, tote_kg=3.0)
    p, R = env.held_tote()
    env.servo_held(p + np.array([0.0, 0.03, 0.0]), R)
    assert not env.hold_dq.any()                                                # not unless asked for
    env.servo_held(p + np.array([0.0, 0.03, 0.0]), R, lead=1.0)
    told = env.hold_dq.copy()
    assert np.abs(told).max() > 0.05                                            # rad/s
    env.step((0.0, 0.0, 0.0))
    assert np.array_equal(env.hold_dq_sent, told) and not env.hold_dq.any()
    env.step((0.0, 0.0, 0.0))
    assert not env.hold_dq_sent.any()


def test_the_board_is_felt_wherever_the_robot_believes_the_corner_to_be():
    assert not am.touched(0.93, 0.005) and not am.touched(0.75, 0.015)          # swinging in the air, close to the board or not
    assert am.touched(0.75, 0.005)                                              # a part of the weight gone, close to the board
    assert am.touched(0.35, 0.011) and am.touched(0.45, 0.030)                  # it lay flat, but had turned in the hands: pressed on for 1.5 s until 2026-12-25


def test_hands_on_a_tote_that_stands_give_way_sideways_and_in_turning():
    """yield_v with three numbers: neither the place nor the heading asked for counts, the hands go at the speeds they are given."""
    env, went = PickEnv(), []
    yaw = lambda R: math.atan2(R[1, 0], R[0, 0])
    turned = np.array([[math.cos(0.3), -math.sin(0.3), 0.0], [math.sin(0.3), math.cos(0.3), 0.0], [0.0, 0.0, 1.0]])
    for vy, wz in ((0.0, 0.0), (0.03, 0.15)):
        env.reset(-1.0, 0.0, 0.0, tote_kg=3.0)
        env.set_mu(0.6)
        c = FFDock(env, Goal(*env.pose), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
        for _ in range(int(3.0 / POLICY_DT)):
            env.step(c.step(env.pose))
        p0, R0 = env.held_tote()
        way = []
        for _ in range(int(1.0 / POLICY_DT)):                                   # it is asked to go 20 cm aside and turn by 17 deg: must be ignored
            env.servo_held(p0 + np.array([0.0, 0.20, 0.0]), turned, yield_v=(0.0, vy, wz))
            env.step(c.step(env.pose))
            p, R = env.held_tote()
            way.append((p[1] - p0[1], yaw(R) - yaw(R0)))
        assert not env.fell
        went.append(np.array(way))
    still, moved = went                                                         # m, rad
    assert np.abs(still[:, 0]).max() < 0.02 and np.abs(still[:, 1]).max() < math.radians(5.0), np.abs(still).max(axis=0)
    more = (moved - still)[-20:].mean(axis=0)                                   # about 0.8 s after the start; the same sway in both
    assert 0.015 < more[0] < 0.035 and 0.05 < more[1] < 0.17, more


@pytest.mark.parametrize("seed", [34, 98])
def test_a_tote_is_set_down_beside_the_upright_without_touching_the_next_one(monkeypatch, tmp_path, seed):
    rows = []

    class Watch(am.ContactMonitor):
        def __call__(self, env, phase):
            super().__call__(env, phase)
            rows.append((phase, float(env.d.xpos[env.tote_body][1]), env.clock_rate))

    monkeypatch.setattr(am, "ContactMonitor", Watch)
    monkeypatch.setattr(am, "_w_domain", 0, raising=False)
    opts = dict(use_slam=False, use_nav2=False, localize=False, blocked=False, dynamic=False, from_b=True)
    r = am.batch_trial((seed, 1, 0.0, (0.0, 0.0, 0.0), "multiroom", opts, str(tmp_path), None, 0.6))
    assert r["ok"] and not r["rack_touch"], r["why"]
    assert min(r["gaps_b"]) < 0.16                                              # it did stand in a narrow gap
    line = rows[-1][1] - r["err_aim"][1]                                        # the line in the middle of the gap the robot aims the tote at
    for part in ([y for p, y, _ in rows if p == "place_adv"][-150:], [y for p, y, _ in rows if p == "place_low"]):       # over the shelf at last, and on its way down
        assert np.abs(np.array(part) - line).max() < 0.022                      # m: was 0.035-0.039, now 0.011-0.016
    assert max(c for *_, c in rows) == am.STEP_RATE and rows[-1][2] == 1.0      # and it walks away with the clock it was trained with
