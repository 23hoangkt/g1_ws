"""The 3 kg tote between the 23-DoF robot's hands: held by squeezing it with the fingertips, nothing else.  Needs MuJoCo and the policy; ~20 s."""
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

import arm_reach as A
from arm_pick import PickEnv
from arm_place import FFDock, PLACE_PARAMS
from dock_domain import Goal, Params
from dock_env import POLICY_DT
from layout import SLOT_Y

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def env():
    return PickEnv()


def slip(env):
    """How far the tote is from where the encoders say it is [m], and its pitch against the hands [deg]: truth, for the test only."""
    p, R = env.held_tote()
    Rt = env.d.xmat[env.tote_body].reshape(3, 3)
    return float(np.linalg.norm(env.d.xpos[env.tote_body] - p)), abs(math.degrees(math.asin((R.T @ Rt)[2, 0])))


def test_ik_poses_are_mirror_images_and_reach_the_tote():
    m = mujoco.MjModel.from_xml_path(str(HERE / "scene_arms_tote.xml"))
    pose = A.solve_pose(m, 0.0, A.TOTE_REL)
    for j in A.ARM:
        l, r = pose[f"left_{j}_joint"], pose[f"right_{j}_joint"]
        sign = 1.0 if j in ("elbow", "shoulder_pitch") else -1.0           # roll / yaw / wrist roll flip sign between the arms
        assert abs(l - sign * r) < 0.05, (j, l, r)
    for side in ("left", "right"):
        _, e_pos, _, _ = A.solve_side(m, side, A.TOTE_REL, A.TOTE_HALF, 0.0, clearance=0.0, pen_w=1.0)
        assert e_pos < 0.03


@pytest.mark.parametrize("scene", sorted(p.name for p in HERE.glob("scene_arms_*.xml")))
def test_nothing_but_contact_can_hold_the_tote(scene):
    m = mujoco.MjModel.from_xml_path(str(HERE / scene))
    assert m.neq == 0                                                     # no weld, no equality constraint of any kind
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "carry_tote") >= 0:
        tote, name = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "carry_tote_geom"), lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        others = [name(g2 if g1 == tote else g1) for g1, g2 in zip(m.pair_geom1, m.pair_geom2) if tote in (g1, g2)]
        on_shelf = [n for n in others if n.startswith(("tote_1_", "b_tote_1_"))]                                # the totes standing on the shelves are solid too
        assert sorted(set(others) - set(on_shelf)) == sorted(f"{s}_tip_{i}" for s in ("left", "right") for i in range(4))       # the robot holds it by 8 fingertips only
        assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio >= 100                           # the default cone lets a held box creep down


def dock(env):
    return FFDock(env, Goal(*env.pose), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)


def test_tote_stays_in_the_hands_while_walking_and_stopping_dead(env):
    env.reset(-1.0, 0.0, math.pi, tote_kg=3.0)                            # facing away from the rack: the tote must not touch anything
    env.set_mu(0.6)
    c = dock(env)
    for _ in range(int(4.0 / POLICY_DT)):
        env.step(c.step(env.pose))
    s0 = slip(env)[0]
    for _ in range(3):
        hold, res, x0 = c.i * np.array([c.p.ki, c.p.ki, c.p.kiw]), c.res.copy(), env.pose[0]
        for _ in range(int(2.0 / POLICY_DT)):
            env.step(hold + [0.4, 0.0, 0.0])
        assert x0 - env.pose[0] > 0.3, "the robot did not walk"
        c = dock(env)                                                     # the goal jumps to where the robot is: it stops at once
        c.res = res
        for _ in range(int(2.0 / POLICY_DT)):
            env.step(c.step(env.pose))
    assert not env.fell
    assert slip(env)[0] - s0 < 0.010 and slip(env)[1] < 10.0, slip(env)
    assert abs(env.hand_gap() - 2 * A.TOTE_HALF[1]) < 0.006


def test_a_tote_that_is_too_slippery_falls_and_the_encoders_show_it(env):
    env.reset(-1.0, 0.0, math.pi, tote_kg=3.0)
    env.set_mu(0.15)
    c, seen = dock(env), None
    for k in range(int(4.0 / POLICY_DT)):
        env.step(c.step(env.pose))
        if seen is None and env.hand_gap() < 0.37:                         # the mission's drop test: the hands have closed on nothing
            seen = k
    env.set_mu(0.6)
    assert seen is not None and env.d.xpos[env.tote_body][2] < 0.3


def test_both_arms_move_the_held_tote_without_turning_it_between_the_fingers(env):
    env.reset(-1.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    c = dock(env)
    for _ in range(int(3.0 / POLICY_DT)):
        env.step(c.step(env.pose))
    p0 = env.held_tote()[0].copy()
    err = []
    for k in range(int(4.0 / POLICY_DT)):
        s = min(1.0, k * POLICY_DT / 2.0)
        goal = p0 + np.array([0.02, 0.03, 0.06]) * s
        env.servo_held(goal, np.eye(3))
        env.step(c.step(env.pose))
        err.append(np.linalg.norm(env.held_tote()[0] - goal))
    assert not env.fell
    assert np.mean(err[-50:]) < 0.012, np.mean(err[-50:])                    # the tote stands still in the world while the pelvis sways +-4 cm under it
    d_mm, deg = slip(env)
    assert d_mm < 0.010 and deg < 6.0, (d_mm, deg)


def test_mean_pose_averages_jitter_and_stays_a_rotation():
    from arms_mission import mean_pose
    rng, Ts = np.random.default_rng(0), []
    for _ in range(400):
        a = rng.normal(0.0, 0.01)
        T = np.eye(4)
        T[:2, :2] = [[math.cos(1.0 + a), -math.sin(1.0 + a)], [math.sin(1.0 + a), math.cos(1.0 + a)]]
        T[:3, 3] = np.array([3.0, -8.0, 0.8]) + rng.normal(0.0, 0.005, 3)
        Ts.append(T)
    M = mean_pose(Ts)
    assert np.allclose(M[:3, :3] @ M[:3, :3].T, np.eye(3), atol=1e-9) and np.linalg.det(M[:3, :3]) > 0
    assert abs(math.atan2(M[1, 0], M[0, 0]) - 1.0) < 0.002 and np.abs(M[:3, 3] - [3.0, -8.0, 0.8]).max() < 0.001


def test_a_localization_error_can_be_taken_and_put_back():
    from arms_mission import T_of, add_pose_error, pose_error
    from scipy.spatial.transform import Rotation
    T_true = T_of(Rotation.from_euler("zyx", [2.0, 0.2, -0.05]).as_matrix(), np.array([3.0, -8.0, 0.8]))
    T_est = T_of(Rotation.from_euler("zyx", [2.02, 0.19, -0.06]).as_matrix(), np.array([3.01, -8.02, 0.79]))
    e = pose_error(T_est, T_true)
    assert np.allclose(add_pose_error(T_true, e), T_est, atol=1e-9) and np.allclose(e[:3], [0.01, -0.02, -0.01], atol=1e-9)


def test_hands_that_give_way_do_not_follow_the_body(env):
    """yield_v: the body backs off 8+ cm, the tote is not dragged along: along the shelf's depth it stands still, or moves at the speed asked for."""
    for speed in (0.0, 0.02):
        env.reset(-1.0, 0.0, 0.0, tote_kg=3.0)
        env.set_mu(0.6)
        c = dock(env)
        for _ in range(int(3.0 / POLICY_DT)):
            env.step(c.step(env.pose))
        p0, x0, y0 = env.held_tote()[0].copy(), env.pose[0], c.goal.y
        c.learn, body, tote = False, [], []
        for k in range(int(3.0 / POLICY_DT)):
            c.goal, c.v_ff = Goal(x0 - 0.08 * min(1.0, k / 100), y0, 0.0), np.array([-0.04 / 1.28 if k < 100 else 0.0, 0.0, 0.0])
            env.servo_held(p0 + np.array([0.30, 0.0, 0.0]), np.eye(3), yield_v=speed)              # the 30 cm along the depth must be ignored
            env.step(c.step(env.pose))
            body.append(env.pose[0] - x0)
            tote.append(env.held_tote()[0][0] - p0[0] - speed * (k + 1) * POLICY_DT)
        assert not env.fell
        assert min(body) < -0.07, min(body)
        assert np.abs(tote).max() < 0.03, (speed, np.abs(tote).max())


def test_a_tote_that_rides_with_the_body_leaves_it_in_peace(env):
    """`still`: the tote held as over the shelf, balance command frozen.  Riding with the body in x and y, the body hardly moves in 3 s (held still in the world it is drawn
    in 6-30 cm, which made the robot fall into the rack while it set the tote down)."""
    env.reset(-3.0, 0.0, 0.0, tote_kg=3.0)
    env.set_mu(0.6)
    c = FFDock(env, Goal(-3.0, 0.0, 0.0), "pi_avg", Params(**dict(PLACE_PARAMS, kp=0.3, ki=0.05, kpw=0.8)), dt=POLICY_DT)
    for _ in range(int(3.0 / POLICY_DT)):
        env.step(c.step(env.pose))
    t0, t1 = env.hold_target.copy(), env.target_for(np.array([0.36, 0.0, 0.25]), 0.0)
    for k in range(int(3.0 / POLICY_DT)):
        env.hold_target = t0 + (t1 - t0) * min(1.0, (k + 1) * POLICY_DT / 3.0)
        env.step(c.step(env.pose))
    cmd, z = [], []
    for _ in range(int(8.0 / POLICY_DT)):
        cmd.append(c.step(env.pose))
        env.step(cmd[-1])
        z.append(env.held_tote()[0])
    u, x0, p0, R0 = np.mean(cmd[-160:], axis=0), env.pose[0], np.mean(z[-40:], axis=0), env.held_tote()[1]
    x, h = [], []
    for _ in range(int(3.0 / POLICY_DT)):
        env.servo_held(p0, R0, gain=(0.02, 0.02, 0.12, 0.12, 0.12, 0.12), still=(0, 0, 1, 1, 1, 1))
        env.step(u)
        x.append(env.pose[0] - x0)
        h.append(env.held_tote()[0][2] - p0[2])
    assert not env.fell
    assert np.abs(x).max() < 0.06, np.abs(x).max()
    assert np.abs(h[25:]).max() < 0.02, np.abs(h[25:]).max()              # its height is still held in the world


def test_the_tote_is_set_down_on_rack_b_without_the_body_falling_in():
    """`from_b`: one whole set-down with exact poses, from in front of Rack B.  Friction of the fingertips only."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arms_mission import ContactMonitor, judge, make_env, run_mission
    e = make_env("multiroom")
    mon = ContactMonitor(e)
    log = run_mission(slot_a=1, dy=0.0, recess_a=0.0, seed=100, verbose=False, env=e, use_apriltag=True, shift_b=(0.05, -0.04, 2.0), scene="multiroom", on_tick=mon, mu=0.6, from_b=True)
    ok, outcome, why, _ = judge(log, mon.hits)
    assert ok and outcome == "placed", (outcome, why)
    assert abs(log["err_aim"][0]) < 0.05 and abs(log["err_aim"][1]) < 0.05, log["err_aim"]
    assert log["max_in_b"] < 0.42, log["max_in_b"]                         # the chest meets the beam at 0.45


@pytest.mark.parametrize("scene", ["warehouse", "multiroom", "multistory"])
def test_the_totes_on_the_shelf_are_solid_where_the_clutter_put_them(scene):
    """They are static geoms moved at run time: without the explicit contact pairs a hand goes through them unnoticed.  The ones that are not there must not be felt."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arm_reach import set_tote_pose
    from arms_mission import make_env, shift_level1_clutter
    from station import StationScene
    e = make_env(scene)
    m, d = e.m, e.d
    e.reset(-3.0, 0.0, 0.0, tote_kg=0.0)
    totes = StationScene(m, "b_")
    totes.apply("clutter", np.random.default_rng(3), fill=0.0, force_on=[(1, 2)])
    g = totes.totes[(1, 2)]
    m.geom_pos[g][1] = 0.345
    shift_level1_clutter(m, "b_")
    mujoco.mj_forward(m, d)

    def touching(slot, offset):
        p = d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ np.array([0.0, SLOT_Y[slot] - SLOT_Y[2], 0.0]) + offset
        set_tote_pose(e, e.tote_qadr, p, d.xquat[m.geom_bodyid[g]].copy())
        mujoco.mj_forward(m, d)
        return any({int(c.geom1), int(c.geom2)} == {e.tote_geom, totes.totes[(1, slot)]} for c in d.contact[:d.ncon])

    assert touching(2, np.array([0.0, 0.0, 0.19])) and not touching(2, np.array([0.0, 0.0, 0.21]))
    assert not touching(1, np.zeros(3))
    p0, R0 = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()
    for side in ("left", "right"):                                    # ... and a hand is stopped as well
        h = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_hand_hull")
        q = e.d.qpos[:3].copy()
        e.d.qpos[:3] += p0 + R0 @ np.array([0.0, 0.0, 0.1]) - d.geom_xpos[h]
        mujoco.mj_forward(m, d)
        assert any({int(c.geom1), int(c.geom2)} == {h, g} for c in d.contact[:d.ncon]), side
        e.d.qpos[:3] = q
        mujoco.mj_forward(m, d)


def test_the_hands_fit_between_the_upright_and_the_next_tote():
    """`from_b` at slot 3 (slots 0-2 are taken): nothing but the tote's own bottom touches the rack, and nothing touches the tote next to it.  Until 2026-12-25 the outer
    hand hit the upright in 22 of 22 such runs."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")
    from arms_mission import ContactMonitor, judge, make_env, run_mission
    e = make_env("multiroom")
    mon = ContactMonitor(e)
    log = run_mission(slot_a=1, dy=0.0, recess_a=0.0, seed=101, verbose=False, env=e, use_apriltag=True, shift_b=(0.05, -0.04, 2.0), scene="multiroom", on_tick=mon, mu=0.6, from_b=True)
    assert judge(log, mon.hits)[:2] == (True, "placed") and log["slot_b"] == 3
    assert not mon.hits, mon.hits
    assert min(log["gaps_b"]) > 0.08, log["gaps_b"]

