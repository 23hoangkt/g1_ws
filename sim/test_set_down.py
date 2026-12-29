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
from arm_reach import GRIP_DZ, set_tote_pose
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


def pitch_after_a_walk(grip_dx, start_deg=12.0, secs=35.0):
    """The robot walks with the tote gripped `grip_dx` m beyond its middle, which starts nose up as it leaves the shelf.  -> pitch [deg, nose up > 0] over the last gait periods"""
    env = PickEnv()
    env.reset(-3.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    env.d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    a = math.radians(start_deg)
    grip = env.d.xpos[env.tote_body] + np.array([0.0, 0.0, GRIP_DZ])
    R = np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0], [math.sin(a), 0.0, math.cos(a)]])
    set_tote_pose(env, env.tote_qadr, grip - R @ [grip_dx, 0.0, GRIP_DZ], np.array([math.cos(a / 2), 0.0, -math.sin(a / 2), 0.0]))
    pitch = []
    for k in range(int(secs / POLICY_DT)):
        env.step((0.3, 0.0, 0.3 if k * POLICY_DT > 4.0 else 0.0))                 # in a circle, away from the rack of this scene
        pitch.append(math.degrees(math.asin(env.d.xmat[env.tote_body].reshape(3, 3)[2, 0])))
    assert not env.fell and env.hand_gap() > 0.38
    return float(np.mean(pitch[-160:]))


def test_the_tote_hangs_level_after_a_walk():
    """It turns between the fingertips until its centre of mass hangs below the grip.  Gripped 7.5 mm behind its middle it got to Rack B 10 deg nose down and
    was set down 14 mm short."""
    now, was = pitch_after_a_walk(am.GRIP_DX), pitch_after_a_walk(-0.0075)
    print("deg:", now, was)
    assert abs(now) < 5.0 and was < now - 5.0, (now, was)


@pytest.mark.parametrize("slot,seen_off,dy", [(1, 0.025, 0.0), (2, -0.02, -0.02)])
def test_a_tote_that_the_hands_met_unevenly_is_set_down_square_beside_the_upright(monkeypatch, tmp_path, slot, seen_off, dy):
    """Pick, carry and place; the tote is seen `seen_off` m beside its place at Rack A.  Before, the first of these ended with the tote on the floor, the second with a hand on the
    upright: it came down turned by -3.5 and +4.3 deg.  And when the hands let go they stay beside it: until 2026-12-28 they rested on the tote with their weight, fell off it
    as the squeeze faded and sprang out up to 6 cm, onto the next tote or the upright (2 of 80 missions)."""
    yaw, out = [], []

    class Watch(am.ContactMonitor):
        def __call__(self, env, phase):
            super().__call__(env, phase)
            if phase == "place_low":
                tote = env.d.xmat[env.tote_body].reshape(3, 3)
                yaw.append(math.degrees(math.atan2(tote[1, 0], tote[0, 0])))
            if phase in ("release", "open"):                                    # each hand's distance from the tote's middle, across the rack
                out.append((phase, [abs(float(env.d.geom_xpos[h.geom][1] - env.d.xpos[env.tote_body][1])) for h in env.hands]))

    see = am.check_pick
    monkeypatch.setattr(am, "check_pick", lambda *a, **k: (lambda r: dataclasses.replace(r, y_center=r.y_center + seen_off))(see(*a, **k)))
    monkeypatch.setattr(am, "ContactMonitor", Watch)
    monkeypatch.setattr(am, "_w_domain", 0, raising=False)
    opts = dict(use_slam=False, use_nav2=False, localize=False, blocked=False, dynamic=False)
    r = am.batch_trial((1000, slot, dy, (0.0, 0.0, 0.0), "multiroom", opts, str(tmp_path), None, 0.6))
    assert r["ok"] and not r["hits"] and not r["rack_touch"], r["why"]
    assert min(r["gaps_b"]) < 0.16                                              # it did stand in a narrow gap
    assert abs(np.mean(yaw)) < 1.5, np.mean(yaw)                                # deg, Rack B stands at 0
    k = [q for q, _ in out].index("open")
    jump = 1000 * (np.max([v for _, v in out[k:k + 15]], axis=0) - out[k - 1][1])
    print("mm out in the first 0.3 s after the squeeze:", jump)
    assert jump.max() < 12.0, jump
