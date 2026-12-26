"""The set-down at Rack B beside an upright, where the tote next to it leaves each hand 10-16 cm: the grip noted again, the arms that keep the tote on its line, the hands that
give way, the touch, and the whole set-down with physics and true poses.  Until 2026-12-25 the left hand went into the next tote in 1 of 3 set-downs in slot 0.
Run: venv/bin/python -m pytest sim/test_set_down.py"""
import math

import numpy as np
import pytest

import arms_mission as am
from arm_pick import FF_CARRY, PickEnv
from arm_place import FFDock, PLACE_PARAMS
from dock_domain import Goal, Params
from dock_env import GAIT_PERIOD, POLICY_DT


def held_over_the_shelf(still=am.IN_STILL, twist=None, again=False):
    """The robot steps on the spot with the tote raised as it is taken over the shelf, the arms hold it on a line sideways.  `twist`: how far [rad] it remembers its
    hands to be pitched against each other (they are flat on the tote), `again`: it looks at that once more before the arms take over.
    -> how far [m] the body swings where the tote is, how far the tote does (amplitude at the gait's own frequency), and the tote's yaw [deg]"""
    env, rel = PickEnv(), np.array(am.RAISED_REL)
    env.reset(-3.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    env.d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    c = FFDock(env, Goal(-3.0, 0.0, 0.0), "pi_avg", Params(**am.RACK_PARAMS), dt=POLICY_DT)
    c.i[:] = FF_CARRY
    n = int(round(GAIT_PERIOD / POLICY_DT))
    for _ in range(100):
        env.step(c.step(env.pose))
    if twist is not None:
        env.in_twist = twist
    t0, t1, seats = env.hold_target.copy(), env.target_for(rel, 0.0), []
    for k in range(300):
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
        env.servo_held(np.array([env.pose[0] + reach, 0.0, p[2]]), want, step_max=am.SERVO_STEP, gain=am.IN_GAIN, still=still)
        env.step(c.step(env.pose))
        tote = env.d.xmat[env.tote_body].reshape(3, 3)
        y.append(((env.d.xpos[env.pelvis] + env.d.xmat[env.pelvis].reshape(3, 3) @ rel)[1], env.d.xpos[env.tote_body][1], math.degrees(math.atan2(tote[1, 0], tote[0, 0]))))
    assert not env.fell
    y = np.array(y[-10 * n:])                                                   # whole periods
    turn = np.exp(-2j * np.pi * np.arange(len(y)) / n)
    return *np.abs(2.0 * (y[:, :2] * turn[:, None]).mean(axis=0)), float(y[:, 2].mean())


def test_the_arms_keep_the_tote_on_its_line_while_the_body_sways():
    body, tote, _ = held_over_the_shelf()
    riding = held_over_the_shelf(still=(0.0,) * 6)[1]                           # the arms only bring it back to its place on average
    assert body > 0.025 and tote < 0.55 * body and tote < 0.6 * riding, (body, tote, riding)


def test_the_grip_is_noted_again_before_the_arms_hold_the_tote_as_a_pair():
    """The hands meet the tote on the shelf pitched up to 8 deg against each other and settle flat on it in the lift.  Held in the old pose they turned it until 2026-12-25."""
    was = [held_over_the_shelf(twist=math.radians(v))[2] for v in (-7.0, 7.0)]
    now = [held_over_the_shelf(twist=math.radians(v), again=True)[2] for v in (-7.0, 7.0)]
    assert was[0] - was[1] > 3.5 and abs(now[0] - now[1]) < 0.3 and np.abs(now).max() < 1.0, (was, now)            # deg: 4.4 / 0.0 / 0.3


def test_the_board_is_felt_wherever_the_robot_believes_the_corner_to_be():
    assert not am.touched(0.93, 0.005) and not am.touched(0.75, 0.015)          # swinging in the air, close to the board or not
    assert am.touched(0.75, 0.005)                                              # a part of the weight gone, close to the board
    assert am.touched(0.35, 0.011) and am.touched(0.45, 0.030)                  # it lay flat, but had turned in the hands: pressed on for 1.5 s until 2026-12-25


def test_hands_on_a_tote_that_stands_give_way_sideways_and_in_turning():
    """yield_v with three numbers: the heading asked for does not count, the hands turn at the speed they are given; sideways that speed comes on top of going for the place, so
    the push they feel moves them off it as a spring would."""
    env, went = PickEnv(), []
    yaw = lambda R: math.atan2(R[1, 0], R[0, 0])
    turned = np.array([[math.cos(0.3), -math.sin(0.3), 0.0], [math.sin(0.3), math.cos(0.3), 0.0], [0.0, 0.0, 1.0]])
    for vy, wz in ((0.0, 0.0), (0.10, 0.15)):
        env.reset(-1.0, 0.0, 0.0, tote_kg=3.0)
        env.set_mu(0.6)
        c = FFDock(env, Goal(*env.pose), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
        for _ in range(int(3.0 / POLICY_DT)):
            env.step(c.step(env.pose))
        p0, R0 = env.held_tote()
        way = []
        for _ in range(int(1.0 / POLICY_DT)):                                   # it is asked to turn by 17 deg: must be ignored
            env.servo_held(p0, turned, yield_v=(0.0, vy, wz))
            env.step(c.step(env.pose))
            p, R = env.held_tote()
            way.append((p[1] - p0[1], yaw(R) - yaw(R0)))
        assert not env.fell
        went.append(np.array(way))
    still, moved = went                                                         # m, rad
    rest = np.abs(still[-40:].mean(axis=0))                                     # over one gait period: it sways by +-1 cm and +-5 deg
    assert rest[0] < 0.01 and rest[1] < math.radians(4.5), rest
    more = (moved - still)[-20:].mean(axis=0)                                   # about 0.8 s after the start; the same sway in both
    assert 0.008 < more[0] < 0.025 and 0.05 < more[1] < 0.17, more               # m, rad: 0.10 m/s against a pull of 0.12 of the way per tick is 17 mm


@pytest.mark.parametrize("seed", [34, 98])
def test_a_tote_is_set_down_beside_the_upright_without_touching_the_next_one(monkeypatch, tmp_path, seed):
    rows = []

    class Watch(am.ContactMonitor):
        def __call__(self, env, phase):
            super().__call__(env, phase)
            rows.append((phase, float(env.d.xpos[env.tote_body][1])))

    monkeypatch.setattr(am, "ContactMonitor", Watch)
    monkeypatch.setattr(am, "_w_domain", 0, raising=False)
    opts = dict(use_slam=False, use_nav2=False, localize=False, blocked=False, dynamic=False, from_b=True)
    r = am.batch_trial((seed, 1, 0.0, (0.0, 0.0, 0.0), "multiroom", opts, str(tmp_path), None, 0.6))
    assert r["ok"] and not r["rack_touch"], r["why"]
    assert min(r["gaps_b"]) < 0.16                                              # it did stand in a narrow gap
    line = rows[-1][1] - r["err_aim"][1]                                        # the line in the middle of the gap the robot aims the tote at
    for part in ([y for p, y in rows if p == "place_adv"][-150:], [y for p, y in rows if p == "place_low"]):       # over the shelf at last, and on its way down
        assert np.abs(np.array(part) - line).max() < 0.022                      # m: was 0.035-0.039, now 0.015-0.017
