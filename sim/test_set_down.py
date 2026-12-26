"""The set-down at Rack B beside an upright, where the tote next to it leaves each hand 10-16 cm: the tote must come down square to the shelf, however the hands met it at Rack A.
With physics and true poses.  Until 2026-12-25 it came down turned by 3 deg (up to 6) and the left hand went into the next tote in 1 of 3 set-downs in slot 0.
Run: venv/bin/python -m pytest sim/test_set_down.py"""
import dataclasses
import math

import numpy as np
import pytest

import arms_mission as am
from arm_pick import FF_CARRY, PickEnv
from arm_place import FFDock
from dock_domain import Goal, Params
from dock_env import GAIT_PERIOD, POLICY_DT


def yaw_held_over_the_shelf(twist, again):
    """The robot steps on the spot with the tote raised as it is taken over the shelf, then the arms hold it square for 8 s.  `twist`: how far [rad] it remembers its hands to be
    pitched against each other (they lie flat on the tote), `again`: it looks at that once more before the arms take over.  -> yaw [deg] of the tote, mean of the last 4 s"""
    env, rel = PickEnv(), np.array(am.RAISED_REL)
    env.reset(-3.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    env.d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    c = FFDock(env, Goal(-3.0, 0.0, 0.0), "pi_avg", Params(**am.RACK_PARAMS), dt=POLICY_DT)
    c.i[:] = FF_CARRY
    for _ in range(100):
        env.step(c.step(env.pose))
    env.in_twist = twist
    t0, t1, seats = env.hold_target.copy(), env.target_for(rel, 0.0), []
    for k in range(300):
        env.hold_target = t0 + (t1 - t0) * min(1.0, (k + 1) / 200)
        env.step(c.step(env.pose))
        seats.append(env.seat())
    if again:
        env.note_seat(seats[-int(round(GAIT_PERIOD / POLICY_DT)):])
    p, R = env.held_tote()
    reach, pitch = p[0] - env.pose[0], math.asin(R[2, 0])
    square = np.array([[math.cos(pitch), 0.0, -math.sin(pitch)], [0.0, 1.0, 0.0], [math.sin(pitch), 0.0, math.cos(pitch)]])
    yaw = []
    for _ in range(400):
        env.servo_held(np.array([env.pose[0] + reach, 0.0, p[2]]), square, step_max=am.SERVO_STEP, gain=am.RIDE_GAIN, still=am.RIDE_STILL)
        env.step(c.step(env.pose))
        tote = env.d.xmat[env.tote_body].reshape(3, 3)
        yaw.append(math.degrees(math.atan2(tote[1, 0], tote[0, 0])))
    assert not env.fell
    return float(np.mean(yaw[-200:]))


def test_the_grip_is_noted_again_before_the_arms_hold_the_tote_as_a_pair():
    """The hands meet the tote on the shelf pitched up to 8 deg against each other and settle flat on it in the lift.  Held in the old pose they turn it."""
    was = [yaw_held_over_the_shelf(math.radians(v), again=False) for v in (-7.0, 7.0)]
    now = [yaw_held_over_the_shelf(math.radians(v), again=True) for v in (-7.0, 7.0)]
    print("deg:", was, now)
    assert was[0] - was[1] > 3.5 and abs(now[0] - now[1]) < 0.3 and np.abs(now).max() < 1.0, (was, now)


@pytest.mark.parametrize("slot,seen_off,dy", [(1, 0.025, 0.0), (2, -0.02, -0.02)])
def test_a_tote_that_the_hands_met_unevenly_is_set_down_square_beside_the_upright(monkeypatch, tmp_path, slot, seen_off, dy):
    """Pick, carry and place; the tote is seen `seen_off` m beside its place at Rack A.  Before, the first of these ended with the tote on the floor, the second with a hand on the
    upright: it came down turned by -3.5 and +4.3 deg."""
    yaw = []

    class Watch(am.ContactMonitor):
        def __call__(self, env, phase):
            super().__call__(env, phase)
            if phase == "place_low":
                tote = env.d.xmat[env.tote_body].reshape(3, 3)
                yaw.append(math.degrees(math.atan2(tote[1, 0], tote[0, 0])))

    see = am.check_pick
    monkeypatch.setattr(am, "check_pick", lambda *a, **k: (lambda r: dataclasses.replace(r, y_center=r.y_center + seen_off))(see(*a, **k)))
    monkeypatch.setattr(am, "ContactMonitor", Watch)
    monkeypatch.setattr(am, "_w_domain", 0, raising=False)
    opts = dict(use_slam=False, use_nav2=False, localize=False, blocked=False, dynamic=False)
    r = am.batch_trial((1000, slot, dy, (0.0, 0.0, 0.0), "multiroom", opts, str(tmp_path), None, 0.6))
    assert r["ok"] and not r["hits"] and not r["rack_touch"], r["why"]
    assert min(r["gaps_b"]) < 0.16                                              # it did stand in a narrow gap
    assert abs(np.mean(yaw)) < 1.5, np.mean(yaw)                                # deg, Rack B stands at 0
