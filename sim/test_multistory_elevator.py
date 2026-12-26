#!/usr/bin/env python3
"""Tests for the 2-story freight-elevator warehouse: Floor 1 & Floor 2 A* planning + real physics lift test
(23-DoF G1 carrying the physical 3 kg tote rides the mocap elevator from z = 0.0 to z = 3.40 m and walks onto Floor 2)."""
import math

import numpy as np
import mujoco

import layout_multistory as LMS
from arm_pick import FF_CARRY, PickEnv
from arm_place import FFDock, PLACE_PARAMS
from dock_domain import Goal, Params
from dock_env import POLICY_DT
from mission_domain import GridMap, footprint_distance, plan


def test_multistory_floor1_and_floor2_planning():
    gm1 = GridMap(LMS.ROOM_F1, LMS.footprints_f1(), res=0.1, inflate=0.8)
    p1 = plan(gm1, (-0.8, 0.0), LMS.ELEVATOR["pre_xy"])
    assert p1 is not None, "Floor 1 A* failed to reach elevator"

    gm2 = GridMap(LMS.ROOM_F2, LMS.footprints_f2(), res=0.1, inflate=0.8)
    look_b = LMS.to_world(LMS.STATIONS["B"], (-1.5, 0.0))
    p2 = plan(gm2, LMS.ELEVATOR["pre_xy"], look_b)
    assert p2 is not None, "Floor 2 A* failed to reach Rack B"

    for label, path, fps in (("F1", p1, LMS.footprints_f1()), ("F2", p2, LMS.footprints_f2())):
        min_clr = min(
            footprint_distance(fp, a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            for a, b in zip(path, path[1:])
            for t in np.linspace(0.0, 1.0, 30)
            for fp in fps
        )
        assert min_clr >= 0.75, f"{label} path clearance too small: {min_clr:.3f} m"


def test_robot_carrying_tote_rides_elevator_to_floor2_and_walks_out():
    env = PickEnv.__new__(PickEnv)
    PickEnv.__bases__[0].__init__(env, scene="scene_arms_multistory.xml")
    m, d = env.m, env.d
    cab_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "elev_cab")])
    d2l_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "elev_door_f2_l")])
    d2r_mid = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "elev_door_f2_r")])

    # Start robot inside the elevator cab at (-12.85, 5.0, yaw=0) holding the physical 3 kg tote in carry pose
    cx, cy = LMS.ELEVATOR["cab_xy"]
    env.reset(cx, cy, 0.0, tote_kg=3.0)                       # squeezed between the fingertips, no weld

    ctrl = FFDock(env, Goal(cx, cy, 0.0), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
    ctrl.i[:] = FF_CARRY
    # Settle 2 s at z = 0
    for _ in range(int(2.0 / POLICY_DT)):
        env.step(ctrl.step(env.pose))
        assert d.qpos[2] > 0.45, "fell before lift"

    # Ride elevator smoothly from z = 0.000 to z = 3.400 over 10 s (updated every 400 Hz physics substep!)
    n_lift = int(10.0 / POLICY_DT)
    z_now = [0.0]
    for k in range(n_lift):
        def lift_sub(sub_i, k=k):
            s = (k + (sub_i + 1) / 8.0) / n_lift
            z_now[0] = LMS.Z_FLOOR2 * 0.5 * (1.0 - math.cos(math.pi * s))
            d.mocap_pos[cab_mid] = (cx, cy, z_now[0])
        env.step(ctrl.step(env.pose), on_substep=lift_sub)
        assert (d.qpos[2] - z_now[0]) > 0.45, f"fell during elevator lift at z={z_now[0]:.2f}"

    # Open Floor 2 landing doors and walk straight out onto Floor 2 (x = -9.7) across the x = -11.5 seam
    d.mocap_pos[d2l_mid] = (-11.53, 3.15, LMS.Z_FLOOR2 + 1.20)
    d.mocap_pos[d2r_mid] = (-11.53, 6.85, LMS.Z_FLOOR2 + 1.20)
    for _ in range(int(1.0 / POLICY_DT)):
        env.step(ctrl.step(env.pose))

    # Walk straight east onto Floor 2 slab (x > -10.5)
    hold = ctrl.i * np.array([ctrl.p.ki, ctrl.p.ki, ctrl.p.kiw])          # the command that keeps the robot in place with this load
    for _ in range(int(12.0 / POLICY_DT)):
        px, py, yaw = env.pose
        cmd = (0.30 + hold[0], np.clip(0.8 * (cy - py), -0.15, 0.15) + hold[1], np.clip(-1.5 * yaw, -0.5, 0.5) + hold[2])
        env.step(cmd)
        assert (d.qpos[2] - LMS.Z_FLOOR2) > 0.45, f"fell walking onto Floor 2 at x={px:.2f}, z={d.qpos[2]:.2f}"
        if px > -10.5:
            break
    assert env.pose[0] > -10.5, f"did not exit elevator onto Floor 2: x={env.pose[0]:.2f}"
    assert abs(d.qpos[2] - (LMS.Z_FLOOR2 + 0.74)) < 0.15, f"unexpected Floor 2 pelvis height: {d.qpos[2]:.3f}"
    assert abs(env.hand_gap() - 0.40) < 0.006 and np.linalg.norm(d.xpos[env.tote_body] - env.held_tote()[0]) < 0.02, "the tote did not stay in the hands"
