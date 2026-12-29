#!/usr/bin/env python3
"""Step 6a end-to-end: 23-DoF robot performs the full physical pick-carry-place warehouse mission with
REAL FAST-LIO2 SLAM (optional --slam) + AprilTag station docking (both Rack A & Rack B) + depth perception.

  stand (3.5 s: FAST-LIO2 initializes when --slam is on)
    -> look_a (AprilTag IDs 10..13 locks Rack A & re-anchors SLAM; Mid-360 + D435-20 locates carry_tote)
    -> pick_a (approach -> raise arms -> insert/close Jacobian servo -> grasp -> lift -> carry -> turn 180 -> leave)
    -> travel (12 m A* path through warehouse gate to Rack B on FAST-LIO2 SLAM pose with carry bias)
    -> look_b (AprilTag IDs 0..3 locks Rack B in SLAM frame while carrying tote; depth chooses a free slot)
    -> place_b (dock -> raise outside rack -> advance over the board -> lower -> release -> open -> retract)

Both Rack A and Rack B are physical collision racks (contype/conaffinity=3, z_top = layout.ARMS_Z_TOP = 0.70 m, open 2.4 m bay).
Usage:
  MUJOCO_GL=egl ../venv/bin/python arms_mission.py --shift-b 0.12 -0.15 5.0
  sim/arms_mission_live.sh --shift-b 0.12 -0.15 5.0 --speed 2.0 --cam track   # MuJoCo + RViz + real FAST-LIO2!
"""
import argparse
import dataclasses
import math
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

import layout as L_WH
import layout_multiroom as L_MR
import layout_multistory as L_MS
import vision_study as V
from apriltag_dock import MuJoCoAprilTagDetector, aggregate_slot_poses, detect_rack_in_rgb, good
from arm_pick import CARRY_PARAMS, CARRY_REL, FF_CARRY, PickEnv, REACH_X, TurnCtrl, WalkCtrl, pick_x, smooth, wrap
from arm_place import CARRY_BIAS, FFDock, PLACE_PARAMS
from arm_reach import ARM, GRIP_DZ, GRIP_N, GRIP_RATE, Hand, grasp, release, set_tote_pose
from depth_camera import CameraSpec, DepthCamera
from dock_domain import DockController, Goal, Params
from dock_env import POLICY_DT
from dynamic_avoid import MoverGuard, actors_for_scene, filter_dynamic_points, path_from_here
from icp_domain import inv, make_T, perturb_planar, planar_pose
from lidar_model import FrameCaster, LidarSim
from lio_domain import StationAlignment
from mission_domain import FollowParams, GridMap, PathFollower, footprint_distance, path_length, plan
from shelf_perception import ShelfObserver, check_pick, choose_place, place_y, side_room
from station import StationScene
from tote_perception import tote_from_top

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RVIZ_BIN = "/opt/ros/humble/bin/rviz2"
RVIZ_W = 1060                                    # px: RViz on the left with the robot's camera in it, MuJoCo beside it (place_window)
Z_TOP = L_WH.ARMS_Z_TOP

SCENES = {
    "warehouse": dict(xml="scene_arms_mission.xml", layout=L_WH, map_f1="warehouse.yaml", map_f2=None,
                      pcd_f1="warehouse.pcd", pcd_f2=None,
                      rviz_focal=(-7.0, -1.0, 0.0), rviz_dist=24.0, top_look=(-7.0, -1.0, 0.0), top_dist=20.0),
    "multiroom": dict(xml="scene_arms_multiroom.xml", layout=L_MR, map_f1="multiroom.yaml", map_f2=None,
                      pcd_f1="multiroom.pcd", pcd_f2=None,
                      rviz_focal=(-4.5, 3.5, 0.0), rviz_dist=26.0, top_look=(-4.5, 3.5, 0.0), top_dist=22.0),
    "multistory": dict(xml="scene_arms_multistory.xml", layout=L_MS, map_f1="multistory_f1.yaml", map_f2="multistory_f2.yaml",
                       pcd_f1="multistory_f1.pcd", pcd_f2="multistory_f2.pcd",
                       rviz_focal=(-5.5, 4.0, 1.8), rviz_dist=28.0, top_look=(-5.5, 4.0, 1.8), top_dist=24.0),
}


X_CLEAR = -0.30                                  # pelvis x [m, station frame] where the robot turns / raises the tote: every part of it and of the tote stays >= 0.15 m off the rack
RAISED_REL = CARRY_REL                           # commanded tote centre in the pelvis frame while it passes over a shelf edge: over a shelf at hip height (layout.ARMS_Z_TOP) that is
                                                 # how it is carried anyway, its lowest edge ~5 cm above the board, the hands 10 cm below the shoulders
# The lift at Rack A, times in s from its start.  The tote is drawn in over LIFT_S and leaves the board at LIFT_UP: with the arms still straight (0.42 m) its weight pulls the
# robot into the rack, and the longer it stays on the board in stiff arms the more the body's sway builds up against it (+-1 -> +-6 cm in 1.7 s, then the tote swung out 14 cm).
LIFT_S = 3.5
LIFT_UP = (1.2, 0.8)                             # s, when it goes up and how long LIFT_H[0] takes
LIFT_H = (0.05, 0.09)                            # m above the board: at the end of LIFT_UP, at the end of the lift.  Held in the world: the body bows by 10 deg under the weight
LIFT_LOAD = (-0.8, 2.2)                          # s, ramp of the balance command from empty hands to the full weight: ahead of the weight, the policy answers late
LIFT_ARMS = (0.9, 1.4)                           # s, ramp of the weight in the arm torques (CarryEnv.lift_n)
LIFT_GAIN = (0.0, 0.08, 0.12, 0.04, 0.0, 0.04)   # servo_held x y z, roll pitch yaw: along x and in pitch the joint path to RAISED_REL leads
LIFT_STILL = (0.0, 0.5, 1.0, 0.5, 1.0, 0.5)      # all of the body's sideways sway taken out (1.0) draws the body into the rack
LIFT_RET = 1.0                                   # s, afterwards the arms go back to the plain raised pose: a tote left 6 cm beside the body's middle makes the robot drift 10 cm that way
LIFT_BRAKE = (1.6, 1.0, 0.03)                    # m/s back per m/s forward, m/s back per m deeper than the goal + this much [m] ...
LIFT_BRAKE_W, LIFT_BRAKE_T = 10, 1.0             # ... over windows of this many ticks, from this time on: without it 1 body in 50 swung on into the beam
LIFT_BACK = 0.08                                 # m, how far the robot backs off while it lifts the tote
PLACE_INSET = 0.018                              # m, the tote's rear edge is aimed this far behind the front edge of the board (the touchdown leaves it ~1.5 cm nearer)
LOWER_S = 4.0                                    # s, from above the board onto it
LEVEL_PART = 0.55                                # first part of LOWER_S: the tote is levelled over its place with its lowest rear corner EDGE_UP above the board, then it goes down
EDGE_UP, EDGE_DOWN = 0.04, -0.015                # m, height of that corner over the board: held at, and led to at the end of LOWER_S; from there on at the same speed ...
EDGE_MIN = -0.04                                 # m, ... to here at most (below 0: until the board is felt)
BACK_OFF = 0.03                                  # m, the body backs off this much meanwhile: at touchdown it is not on its way in
REACH_CAP = 0.40                                 # m, the hands never carry the tote's centre further in front of the pelvis (its mean over one gait period) than this.  Without it a tote that hangs nose
                                                 # down was held 3-4 cm further out, the balance command could not hold that, and the body swung in after it: 42-44 cm deep, hips at the beam at 43
SWING_BRAKE = (1.0, 0.5, 0.03)                   # while the hands stand still in the world: m/s back per m/s forward, m/s back per m deeper than the goal, both beyond this much [m/s, m]
RIDE_GAIN = (0.04, 0.04, 0.12, 0.12, 0.12, 0.12)          # servo gain of the held tote (x y z, roll pitch yaw) while it hangs in the air and rides with the body
RIDE_STILL = (0.0, 0.35, 1.0, 1.0, 1.0, 1.0)     # ... and how much of the body's own motion the hands take out meanwhile (arm_pick.servo_held)
LAND_UP = 0.02                                   # m over the board: from here on the tote stands still in the world instead
STILL_FF = 0.0                                   # m/s, balance command added while the hands hold the tote still in the world (0.03 until the reach was capped; the command it adds to is now
                                                 # the one of the moment, not the weaker mean of the 0.8 s before)
TOUCH_LAG, TOUCH_SHARE, TOUCH_UP = 0.1, 0.8, 0.008        # the board is felt: smoothing [s], share of the weight left in the hands, corner at most this high over the board [m]
OFF_FF = 3.0                                     # the balance command goes over to that of empty hands this much faster than the weight goes from the hands to the board (0: stays at full load until they let go).
                                                 # Low and far out the robot stands still only by walking back at 0.24 m/s against the weight: kept up while the board carried it, the body stepped back 14 cm (up to 23)
                                                 # and then walked in again, hips against the beam (2 of 20 missions)
FREEZE = 1                                       # from LAND_UP on the balance command stays what it was: computed from the reach of hands that stand still in the world it gets weaker as the body
                                                 # comes in, which lets it come in further (11 cm once, a hip against the beam)
ONLY_BACK = 1                                    # once the board has the tote the body's goal is never in front of where it stands: a body that stepped back does not walk in again
SINK, OFF_SHARE = 0.20, 0.3                      # m/s of the hands once the board is felt (0.05 left the tote on its front edge for 0.8 s), until this share of the weight is left in them
LAND_PITCH = math.radians(3.0)                   # nose up: the rear edge lands first, then the tote lies down away from the robot
LAY_MAX = 1.0                                    # s, longest hand-over of the weight to the board
FF_EASE_S = 0.8                                  # s, easing the balance command to that of empty hands, from the moment they let go
YIELD_B = 600.0                                  # N s/m: from LAND_UP on, the hands stand still in the world along the shelf's depth and give way to the push they feel
FROM_B_FRAMES = 620                              # lidar frames (0.1 s) a mission takes from the look at Rack B to its end
ARM_AVG_FRAMES = 10                              # lidar frames (0.1 s each) over which the arm servo averages the localization error
LOAD_LAG = 0.3                                   # s, smoothing of the load sensor
POST_FACE = 1.17                                 # m, inner faces of the uprights (y in the rack frame; CAD)
HAND_OPEN, HAND_OPEN_MIN, HAND_T = 0.045, 0.025, 0.07    # m, how far the hands stay off the tote's sides while they go in: half of what the seen gap to the neighbour leaves
                                                 # beside a hand of HAND_T, within these bounds
GRIP_DX = 0.0                                    # m, how far beyond the tote's middle (away from the robot) the hands close on it.  Between the fingertips the tote is a pendulum: it leaves the
                                                 # shelf 12-16 deg nose up and on the walk turns to where its centre of mass hangs below the grip, atan(offset / 4 cm); besides, the fingertips
                                                 # creep ~1 mm towards the robot per 12 s of walking (in this simulation).  Closed 7.5 mm nearer to the robot (right for the chest-high shelf, until
                                                 # 2026-12-28) it reached Rack B 10 deg nose down, too far for REACH_CAP to make up, and was set down 14-18 mm short.  At +8 mm it is nose up,
                                                 # lands on its rear edge and the body swings in to 44 cm.  A load 1 cm off the tote's middle uses that margin up: towards the robot 1 hip on the
                                                 # beam in 22 runs, away from it none (with -7.5 mm: none, and 4 of 22 went wrong)
FEEL_K, FEEL_DEAD = 60.0, 3.0                    # N s/m, N: how the closing hands give way sideways to the one that feels the tote first ...
FEEL_V, FEEL_MAX = 0.08, 0.035                   # ... m/s, m at most
OUT_UP = 0.10                                    # m, how far they go up meanwhile: over the tops of the totes beside it.  At 0.03 the body, which sways and turns after it let go, brushed a hand along one in 4 of 84
LET_SHARE = 0.7                                  # over this part of the time in which the squeeze fades the motors take over the weight of the arms.  Led down onto the board the arms end up resting on the
                                                 # tote; when the grip went they fell 2-6 cm and sprang out up to 5 cm, onto what stands beside it (2 of 80 missions, until 2026-12-28)
TRACK_OUT = 0.05                                 # m/s: from then on the hands follow the rack as its tags show it (localization alone wanders by up to 1 cm meanwhile); 0: they do not
OUT_LEAD, OUT_STEP = 1.0, 0.06                   # share of the joints' speed the motors are told (`dq`), and rad per tick at most: the open hands lag less behind the body's sway
OPEN_GAP = 0.012                                 # m, how far each hand moves off the tote before it leaves
ARM_TAU_MAX = 25.0                               # Nm, the G1's shoulder / elbow / wrist-roll motors
SERVO_GAIN = 0.2                                 # share of the hands' error taken out per tick (50 Hz); at 0.5 the arms' own lag makes them swing +-1 cm
SERVO_STEP = 0.03                                # rad per tick (1.5 rad/s): enough to follow the body's sway; 0.01 let the hands swing +-2 cm against the tote
LOCK_IMAGES, LOCK_MIN, LOCK_S = 8, 4, 4.0        # good pictures of the tags for a lock, at least; s, how long to wait for them
TOUCH_N = 12.0                                   # N, the hands close on the tote with this force until both feel it, then squeeze with GRIP_N
# servo at the racks: the loop has ~1 s of delay (policy + gait average) and a gain that grows from 1.3 to 1.9 as the tote goes up; kp 0.8 / ki 0.15
# left it oscillating by +-10 cm with the tote at x 0.28, z 0.41.
RACK_PARAMS = dict(PLACE_PARAMS, kp=0.60, ki=0.08, kpw=0.8)
V_BASE = 0.07                                    # m/s, mean speed of the straight moves in front of a rack


TOTE_CORNERS = np.array([[sx * L_WH.TOTE_HALF[0], sy * L_WH.TOTE_HALF[1], sz * L_WH.TOTE_HALF[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


V_GAIN, V_LAG = (1.28, 0.8), 0.8                   # command -> velocity of the policy with the tote: gain (x, y) and answer time [s]
WALK_FF = (-0.09, -0.27)                           # (m/s, rad/s) per m/s forward: what it takes to walk STRAIGHT in with the raised tote.  The hold command is measured standing;
                                                   # at 0.1 m/s the robot veered 2 deg and 2 cm to the left with it, the tote 4 cm, the same in every run


def ramp_goal(ctrl, start, end, tick, v=V_BASE, walk=(0.0, 0.0)):
    """Move the goal of an FFDock servo (yaw 0) from `start` to `end` (x, y) along a smoothstep, the speed fed forward (command -> velocity gain 1.28 forward,
    0.8 sideways).  The policy answers a command after ~0.8 s and the servo sees the pose averaged over one gait period (half a period old), so it is given
    the goal of 0.8 + 0.4 s ago: where the averaged pose should be now.  A step of the goal instead makes the robot run at it and 5 cm (from 0.35 m) to
    38 cm (from 1.2 m) past it, into the rack.  `walk`: sideways and turning command per m/s of the forward speed the robot has by now (WALK_FF)."""
    p0, p1 = np.array(start, float), np.array(end, float)
    T = max(1.0, float(np.linalg.norm(p1 - p0)) / v)
    n, lag = int(T / POLICY_DT), ctrl.p.avg_ticks // 2 + int(V_LAG / POLICY_DT)
    at = lambda k: p0 + (p1 - p0) * smooth(min(1.0, max(0.0, k / n)))
    ctrl.learn = False
    for k in range(1, n + lag + 1):
        ctrl.goal = Goal(*at(k - lag), 0.0)
        v_now, v_is = ((at(j) - at(j - 1)) / POLICY_DT for j in (k, k - int(V_LAG / POLICY_DT)))
        ctrl.v_ff = np.array([v_now[0] / V_GAIN[0], v_now[1] / V_GAIN[1] + walk[0] * v_is[0], walk[1] * v_is[0]])
        tick()
    ctrl.v_ff, ctrl.learn = np.zeros(3), True
    ctrl.goal = Goal(*p1, 0.0)


class RackTracker:
    """Where the rack is, in the robot's own frame, corrected by every picture while the robot walks up to it.  The median of the last pictures, followed slowly (the servo
    must not see it jump); a picture that says something quite different is not believed."""

    def __init__(self, st, z, n=15, v=0.01, w=math.radians(0.5), far=0.10, turned=math.radians(4.0)):
        self.st, self.z, self.n, self.v, self.w, self.far, self.turned = tuple(st), float(z), n, v, w, far, turned
        self.buf, self.tried, self.used, self.age = [], 0, 0, 0

    def add(self, ro):
        self.tried, self.age = self.tried + 1, self.age + 1
        if good(ro) and math.hypot(ro.rack_pose[0] - self.st[0], ro.rack_pose[1] - self.st[1]) < self.far and abs(wrap(ro.rack_pose[2] - self.st[2])) < self.turned:
            self.buf = (self.buf + [(ro.rack_pose, ro.z_top)])[-self.n:]
            self.used, self.age = self.used + 1, 0
        if len(self.buf) < 5 or self.age > 10:
            return
        (x, y, yaw), z = aggregate_slot_poses(self.buf)
        # the place at the shelf is what counts, so the rack is moved and turned about its front, not about the dock point 0.55 m before it
        dt, c0, s0, c1, s1 = 0.1, math.cos(self.st[2]), math.sin(self.st[2]), math.cos(yaw), math.sin(yaw)
        a = L_WH.XF
        e = np.array([x + a * c1 - self.st[0] - a * c0, y + a * s1 - self.st[1] - a * s0])
        e *= min(1.0, self.v * dt / max(1e-9, float(np.hypot(*e))))
        yaw_n = wrap(self.st[2] + float(np.clip(wrap(yaw - self.st[2]), -self.w * dt, self.w * dt)))
        f = np.array(self.st[:2]) + a * np.array([c0, s0]) + e
        self.st = (float(f[0] - a * math.cos(yaw_n)), float(f[1] - a * math.sin(yaw_n)), yaw_n)
        self.z += float(np.clip(z - self.z, -self.v * dt, self.v * dt))


class LoadSensor:
    """Share of the tote's weight that hangs in the hands, from the arm joint torques (PD torque minus the arms' own gravity / inertia, mapped to a force at each
    palm through its Jacobian), low-passed over 0.3 s.  A real G1 reports the same torques."""

    def __init__(self, env, kg=3.0):
        self.env, self.w, self.f = env, kg * 9.81, None                   # f: force of both hands on the tote, world axes [N]
        self.each, self.side_push = [], 0.0                                  # force of the left and of the right hand, not low-passed; for the use of centre() at Rack A
        self.side = [(Hand(env.m, s_), [env.hold_names.index(f"{s_}_{j}_joint") for j in ARM]) for s_ in ("left", "right")]

    def __call__(self):
        env, m, d = self.env, self.env.m, self.env.d
        tau = env.hold_kp * (env.hold_target - d.qpos[env.hold_qadr]) - env.hold_kd * d.qvel[env.hold_vadr] + env.hold_tau
        self.each = []
        for h, idx in self.side:
            jac = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jac, None, d.geom_xpos[h.geom], h.body)
            dof = np.array(env.hold_vadr)[idx]
            self.each.append(np.linalg.lstsq(jac[:, dof].T, tau[idx] - d.qfrc_bias[dof], rcond=0.05)[0])
        f = self.each[0] + self.each[1]
        self.raw = f[2] / self.w                                             # not low-passed
        self.f = f if self.f is None else self.f + (f - self.f) * POLICY_DT / LOAD_LAG
        return self.f[2] / self.w


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def world_to_station(pose, st):
    """(x, y, yaw) in world/SLAM frame -> (x, y, yaw) in station `st` frame."""
    x, y, yaw = pose
    sx, sy, syaw = st
    c, s = math.cos(syaw), math.sin(syaw)
    dx, dy = x - sx, y - sy
    return (c * dx + s * dy, -s * dx + c * dy, wrap(yaw - syaw))


def to_rack(pts, st):
    """3D point(s) in world/SLAM frame -> station `st` rack frame."""
    sx, sy, syaw = st
    c, s = math.cos(syaw), math.sin(syaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(pts, float) - np.array([sx, sy, 0.0])) @ R


def rack_to_world(pt, st):
    sx, sy, syaw = st
    c, s = math.cos(syaw), math.sin(syaw)
    return np.array([sx + c * pt[0] - s * pt[1], sy + s * pt[0] + c * pt[1], pt[2]])


def make_env(scene="warehouse"):
    env = PickEnv.__new__(PickEnv)
    PickEnv.__bases__[0].__init__(env, scene=SCENES[scene]["xml"])
    m = env.m
    env.rack = {g for g in range(m.ngeom) if ("rack_" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")) and m.geom_contype[g]}
    env.support = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pick_support")
    env.support_mocap = int(m.body_mocapid[m.geom_bodyid[env.support]])
    env.rack.add(env.support)
    env.tote_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "carry_tote_geom")
    for prefix in ("", "b_"):
        shift_level1_clutter(m, prefix)                              # no tote is on the shelves yet
    return env


def shift_level1_clutter(m, prefix=""):
    """Lower the level-1 clutter totes that StationScene has put on the shelf from 0.995 m to Z_TOP, and park the hidden ones far below: they are solid."""
    for s in range(4):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}tote_1_{s}")
        if g >= 0:
            m.geom_pos[g, 2] = Z_TOP + L_WH.TOTE_HALF[2] if int(m.geom_group[g]) == 0 else -5.0


def write_view_cfg():
    RES.mkdir(exist_ok=True)
    out = []
    for line in (HERE / "mid360_live.yaml").read_text().splitlines():
        out.append(re.sub(r"^(\s*(?:path_en|map_en|scan_publish_en):\s*)false", r"\1true", line))
    p = RES / "mid360_arms_view.yaml"
    p.write_text("\n".join(out) + "\n")
    return p


def dock_picture(state, name, width=560, list_h=250, pic_h=420):
    """RViz's saved window layout (Qt's QMainWindow::saveState, hex) with one more panel in the left column, below the list of displays, wide enough to read the tags in."""
    x = lambda v: f"{v:08x}"
    head = "000000ff00000000fd0000000400000000"
    shown = "fb000000100044006900730070006c006100790073" + "01"                # the panel "Displays", visible
    if not state.startswith(head) or state.count(shown) != 1:
        return state                                                     # another RViz version: the picture opens where RViz puts it
    i = len(head)
    assert state[i + 16:i + 20] == "fc02"                                # the left column, stacked
    n = int(state[i + 20:i + 28], 16)
    pic = "fb" + x(2 * len(name)) + name.encode("utf-16-be").hex() + "01" + x(0x3D + list_h) + x(pic_h) + x(40) + "00ffffff"
    state = state[:i] + x(width) + x(list_h + pic_h) + "fc02" + x(n + 1) + state[i + 28:]
    j = state.index(shown) + len(shown)
    end = j + 32
    return state[:j] + x(0x3D) + x(list_h) + state[j + 16:end] + pic + state[end:]


def place_window(title, x, w, h, y=40, wait=3.0):
    """Move this program's window (its title contains `title`) beside RViz instead of on top of the camera picture.  Plain Xlib; does nothing without X11.  Returns True if it was moved."""
    import ctypes as ct
    try:
        X = ct.CDLL("libX11.so.6")
    except OSError:
        return False
    X.XOpenDisplay.restype = ct.c_void_p
    X.XDefaultRootWindow.restype = ct.c_ulong
    X.XDefaultRootWindow.argtypes = X.XFlush.argtypes = X.XCloseDisplay.argtypes = [ct.c_void_p]
    X.XQueryTree.argtypes = [ct.c_void_p, ct.c_ulong] + [ct.c_void_p] * 4
    X.XFetchName.argtypes = [ct.c_void_p, ct.c_ulong, ct.POINTER(ct.c_char_p)]
    X.XMoveResizeWindow.argtypes = [ct.c_void_p, ct.c_ulong, ct.c_int, ct.c_int, ct.c_uint, ct.c_uint]
    X.XFree.argtypes = [ct.c_void_p]
    dpy = X.XOpenDisplay(None)
    if not dpy:
        return False
    # another program may close a window while the list is read: Xlib's default answer to that is to end this process
    keep = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_void_p)(lambda *_: 0)
    X.XSetErrorHandler.restype = ct.c_void_p
    X.XSetErrorHandler.argtypes = [ct.c_void_p]
    old = X.XSetErrorHandler(ct.cast(keep, ct.c_void_p))

    def find(win, depth):
        name = ct.c_char_p()
        if X.XFetchName(dpy, win, ct.byref(name)) and name.value:
            hit = title.encode() in name.value
            X.XFree(name)
            if hit:
                return win
        if depth == 0:
            return None
        root, parent, kids, n = ct.c_ulong(), ct.c_ulong(), ct.POINTER(ct.c_ulong)(), ct.c_uint()
        if not X.XQueryTree(dpy, win, ct.byref(root), ct.byref(parent), ct.byref(kids), ct.byref(n)) or not n.value:
            return None
        ids = kids[:n.value]
        X.XFree(kids)
        return next((f for f in (find(k, depth - 1) for k in ids) if f), None)

    t0, win = time.time(), None
    while win is None and time.time() - t0 < wait:
        win = find(X.XDefaultRootWindow(dpy), 3)
        time.sleep(0.1)
    if win:
        X.XMoveResizeWindow(dpy, win, x, y, w, h)
        X.XSync.argtypes = [ct.c_void_p, ct.c_int]
        X.XSync(dpy, 0)
    X.XSetErrorHandler(old)
    X.XCloseDisplay(dpy)
    return bool(win)


def write_rviz_cfg(scene="warehouse", with_nav2=False, with_localize=False):
    import yaml
    RES.mkdir(exist_ok=True)
    cfg = yaml.safe_load((HERE / "fastlio_sim.rviz").read_text())
    vm = cfg["Visualization Manager"]
    vm["Global Options"]["Fixed Frame"] = "station"
    for d in vm["Displays"]:
        if d["Name"] == "TF":
            d["Enabled"], d["Value"] = True, True
            d["Show Names"] = False
        elif d["Name"] == "CloudRegistered":
            d["Decay Time"] = 0.4
        elif with_localize and d["Name"] == "LaserMap":
            # In Localization mode, show the pre-built per-floor .pcd (/map_3d) instead of remapping from scratch
            d["Enabled"], d["Value"] = False, False
    if with_localize:
        vm["Displays"].insert(1, {
            "Alpha": 0.45, "Class": "rviz_default_plugins/PointCloud2", "Color": "175; 210; 240",
            "Color Transformer": "FlatColor", "Decay Time": 0, "Enabled": True,
            "Name": "PrebuiltMap3D", "Position Transformer": "XYZ", "Size (m)": 0.045, "Style": "Flat Squares",
            "Topic": {"Value": "/map_3d", "Reliability Policy": "Reliable", "Durability Policy": "Transient Local"},
            "Use Fixed Frame": True, "Value": True,
        })
    if with_nav2:
        vm["Displays"].extend([
            {"Alpha": 0.45, "Class": "rviz_default_plugins/Map", "Color Scheme": "costmap", "Draw Behind": True,
             "Enabled": True, "Name": "Nav2GlobalCostmap", "Topic": {"Value": "/global_costmap/costmap", "Reliability Policy": "Reliable", "Durability Policy": "Transient Local"}, "Value": True},
            {"Alpha": 0.65, "Class": "rviz_default_plugins/Map", "Color Scheme": "costmap", "Draw Behind": False,
             "Enabled": True, "Name": "Nav2LocalCostmap", "Topic": {"Value": "/local_costmap/costmap", "Reliability Policy": "Reliable", "Durability Policy": "Transient Local"}, "Value": True},
            {"Alpha": 1.0, "Buffer Length": 1, "Class": "rviz_default_plugins/Path", "Color": "40; 255; 80",
             "Enabled": True, "Line Style": "Billboards", "Line Width": 0.07, "Name": "Nav2Plan",
             "Topic": {"Value": "/plan", "Reliability Policy": "Reliable"}, "Value": True},
            {"Alpha": 1.0, "Class": "rviz_default_plugins/LaserScan", "Color": "255; 45; 45", "Color Transformer": "FlatColor",
             "Enabled": True, "Name": "Nav2Scan", "Size (m)": 0.06, "Style": "Flat Squares",
             "Topic": {"Value": "/scan", "Reliability Policy": "Best Effort"}, "Value": True},
        ])
    vm["Displays"].append({"Class": "rviz_default_plugins/Image", "Enabled": True, "Name": "D435 + AprilTags", "Max Value": 1, "Min Value": 0, "Median window": 5,
                           "Normalize Range": False, "Topic": {"Value": "/d435/tags/image", "Reliability Policy": "Best Effort", "Durability Policy": "Volatile", "Depth": 1}, "Value": True})
    cfg["Window Geometry"].update({"D435 + AprilTags": {"collapsed": False}, "QMainWindow State": dock_picture(cfg["Window Geometry"]["QMainWindow State"], "D435 + AprilTags"),
                                   "Width": RVIZ_W, "Height": 940, "X": 0, "Y": 40})
    sc = SCENES[scene]
    fx, fy, fz = sc["rviz_focal"]
    vm["Views"]["Current"].update({"Distance": sc["rviz_dist"], "Pitch": 1.15, "Yaw": math.pi + 0.45,
                                   "Focal Point": {"X": fx, "Y": fy, "Z": fz}})
    tag = f"{'_nav2' if with_nav2 else ''}{'_loc' if with_localize else ''}"
    p = RES / f"arms_{scene}{tag}_view.rviz"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def publish_static_tf(link, T):
    """station (building frame) <- camera_init (FAST-LIO world) for RViz."""
    from geometry_msgs.msg import TransformStamped
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from scipy.spatial.transform import Rotation as Rot
    from tf2_msgs.msg import TFMessage

    if not hasattr(link, "_tf_pub"):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        link._tf_pub = link.node.create_publisher(TFMessage, "/tf_static", qos)
    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id = "station", "camera_init"
    msg.header.stamp = link.node.get_clock().now().to_msg()
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, T[:3, 3])
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    msg.transform.rotation.x, msg.transform.rotation.y, msg.transform.rotation.z, msg.transform.rotation.w = map(float, q)
    link._tf_pub.publish(TFMessage(transforms=[msg]))


def pose_error(T_est, T_true):
    """(dx, dy, dz, rotation vector) of an estimated pelvis pose, world axes, at the pelvis."""
    return np.r_[T_est[:3, 3] - T_true[:3, 3], Rotation.from_matrix(T_est[:3, :3] @ T_true[:3, :3].T).as_rotvec()]


def add_pose_error(T_true, e):
    return T_of(Rotation.from_rotvec(e[3:]).as_matrix() @ T_true[:3, :3], T_true[:3, 3] + e[:3])


def tilts(R):
    """(nose up, left side up) of a body, degrees."""
    return math.degrees(math.asin(np.clip(R[2, 0], -1, 1))), math.degrees(math.asin(np.clip(R[2, 1], -1, 1)))


def mean_pose(Ts):
    """Mean of nearby 4x4 poses: mean position, and the rotation closest to the mean of the rotation matrices."""
    M = np.mean(Ts, axis=0)
    U, _, Vt = np.linalg.svd(M[:3, :3])
    M[:3, :3] = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    return M


def run_mission(slot_a=2, dy=0.02, recess_a=0.0, seed=7, verbose=True, on_tick=None, env=None,
                use_apriltag=True, shift_b=(0.0, 0.0, 0.0), force_b_slots=False,
                use_slam=False, eps_pos=0.03, eps_yaw_deg=1.0, domain_id=77, publish_rviz=False,
                scene="warehouse", dynamic=False, avoid=True, use_nav2=False, blocked=False,
                localize=False, on_log=None, actor_seed=None, mu=None, loc_err=None, stop_before=None, from_b=False):
    L = SCENES[scene]["layout"]
    if env is None:
        env = make_env(scene)
    m, d = env.m, env.d
    if isinstance(loc_err, str):
        loc_err = np.load(loc_err)
    if loc_err is not None and from_b:
        loc_err = loc_err[-FROM_B_FRAMES:]                          # the end of the recorded mission: the robot stood at Rack B then, as it does now
    assert m.neq == 0, "no weld / equality constraint may hold the tote"
    if mu is not None:
        env.set_mu(mu)
    st_a, st_b_nom = L.STATIONS["A"], L.STATIONS["B"]
    z_floor_b = float(getattr(L, "STATION_Z", {}).get("B", 0.0))
    z_top_b_true = z_floor_b + Z_TOP
    st_b_true = (st_b_nom[0] + shift_b[0], st_b_nom[1] + shift_b[1], wrap(st_b_nom[2] + math.radians(shift_b[2])))
    b_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "b_station")
    if b_body >= 0:
        m.body_pos[b_body] = (st_b_true[0], st_b_true[1], z_floor_b)
        m.body_quat[b_body] = (math.cos(st_b_true[2] / 2.0), 0.0, 0.0, math.sin(st_b_true[2] / 2.0))
    A_sc, B_sc = StationScene(m, ""), StationScene(m, "b_")
    rng = np.random.default_rng(seed)

    # Start empty-handed at Rack A look point (-1.5 m from rack front)
    x_look = L.XF + L.BEAM_FRONT - 1.5
    env.reset(x_look, 0.0, 0.0, tote_kg=0.0)
    A_sc.apply("clutter", rng, fill=0.5, recess=(0.0, 0.04), force_off=[(1, slot_a)])
    if force_b_slots:
        placed_b = B_sc.apply("clutter", rng, fill=0.5, recess=(0.0, 0.04), force_off=[(1, 1)], force_on=[(1, 2)])
    else:
        placed_b = B_sc.apply("clutter", rng, fill=0.5, recess=(0.0, 0.04))
    shift_level1_clutter(m, "")
    shift_level1_clutter(m, "b_")

    # Elevator mocap bodies (if multistory scene)
    elev_mids = {}
    if scene == "multistory":
        for bn in ("elev_cab", "elev_door_f1_l", "elev_door_f1_r", "elev_door_f2_l", "elev_door_f2_r"):
            elev_mids[bn] = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)])
        cx_e, cy_e = L.ELEVATOR["cab_xy"]
        d.mocap_pos[elev_mids["elev_cab"]] = (cx_e, cy_e, L.Z_FLOOR1)
        d.mocap_pos[elev_mids["elev_door_f1_l"]] = (-11.53, 4.40, 1.20)
        d.mocap_pos[elev_mids["elev_door_f1_r"]] = (-11.53, 5.60, 1.20)
        d.mocap_pos[elev_mids["elev_door_f2_l"]] = (-11.53, 4.40, L.Z_FLOOR2 + 1.20)
        d.mocap_pos[elev_mids["elev_door_f2_r"]] = (-11.53, 5.60, L.Z_FLOOR2 + 1.20)

    # Dynamic warehouse actors (parked at z = -5 unless --dynamic is active)
    dyn_actors = []
    dyn_geoms = set()
    actor_rng = np.random.default_rng(actor_seed) if actor_seed is not None else None          # None: the fixed patrol, the same in every run
    for a in actors_for_scene(scene):
        if actor_rng is not None:
            a = dataclasses.replace(a, phase0=float(actor_rng.uniform()), speed=float(actor_rng.uniform(0.35, 0.9)), dwell_s=float(actor_rng.uniform(1.0, 8.0)))
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, a.body_name)
        if bid >= 0:
            mid = int(m.body_mocapid[bid])
            if dynamic:
                dyn_actors.append((a, mid))
                if actor_rng is not None and verbose:
                    print(f"  {a.body_name}: speed {a.speed:.2f} m/s, stands {a.dwell_s:.1f} s at each end, starts at {a.phase0:.2f} of its round", flush=True)
                d.mocap_pos[mid] = a.pos_at(0.0)
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == bid and m.geom_contype[g]:
                        dyn_geoms.add(g)
            else:
                d.mocap_pos[mid] = (0.0, 0.0, -5.0)
    # Unmapped stationary aisle blockades (--blocked: NOT in Nav2 static map! Tests live /scan costmap + Nav2 detour replanning!)
    unmapped_blocks = []
    block_specs = [
        ("unmapped_block_1", (-3.1, 1.3, 0.0), (0.45, 0.60)),           # blocks Room 1 direct line Rack A -> Doorway 1
        ("unmapped_block_2", (-3.8, 8.3, z_floor_b), (0.40, 0.50)),     # blocks Room 2 direct line Doorway 2 -> Rack B
    ]
    for bname, bpos, bhalf in block_specs:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            mid = int(m.body_mocapid[bid])
            if blocked:
                d.mocap_pos[mid] = bpos
                unmapped_blocks.append((bname, bpos, bhalf))
                for g in range(m.ngeom):
                    if m.geom_bodyid[g] == bid and m.geom_contype[g]:
                        dyn_geoms.add(g)
            else:
                d.mocap_pos[mid] = (0.0, 0.0, -5.0)
    robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and g not in dyn_geoms and g not in env.rack}

    # Place physical 3 kg carry_tote on Rack A
    m.body_mass[env.tote_body] = 3.0
    pos_a = np.array([L.XF + recess_a + L.TOTE_HALF[0], L.SLOT_Y[slot_a] + dy, Z_TOP + L.TOTE_HALF[2] + 0.002])
    set_tote_pose(env, env.tote_qadr, pos_a, np.array([1.0, 0, 0, 0]))
    d.mocap_pos[env.support_mocap] = (5.0, 5.0, -1.0)
    m.body_gravcomp[env.tote_body] = 0.0
    mujoco.mj_forward(m, d)

    # Rigid sensor extrinsics in pelvis frame (for transforming sensor data into SLAM frame without ground truth)
    sid_i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
    sid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360")
    T_WP0 = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
    T_PI = inv(T_WP0) @ T_of(d.site_xmat[sid_i].reshape(3, 3), d.site_xpos[sid_i])
    T_PL = inv(T_WP0) @ T_of(d.site_xmat[sid_l].reshape(3, 3), d.site_xpos[sid_l])

    # Optional per-floor 3D .pcd Scan-to-Map Localizer (FAST_LIO_LOCALIZATION pattern)
    loc3d_box = [None]
    if localize:
        from map3d_build import MAPS_DIR as PCD_DIR, generate_all as gen_pcds
        from map3d_localize import Map3DLocalizer
        pcd_f1 = PCD_DIR / SCENES[scene]["pcd_f1"]
        if not pcd_f1.exists():
            gen_pcds()
        loc3d_box[0] = Map3DLocalizer.from_pcd(pcd_f1)
        if verbose:
            print(f"  [Loc3D] loaded pre-built 3D map {pcd_f1.name} ({len(loc3d_box[0].pts)} pts)", flush=True)

    # Optional real FAST-LIO2 SLAM bridge
    link = feed = None
    align_box = [None]
    slam_st = dict(latest_T=None, lat_ms=[], missing=0, row=0, init_eps=(0.0, 0.0, 0.0), paused=False,
                   T_se=np.eye(4), T_se_hist=[], init_pose_override=None, frame_cnt=0, want_reloc=localize, loc_fixes=0, loc_ms=[], max_slam_err_mm=0.0)
    if use_slam:
        from fastlio_bridge import FastLioLink, LioFeed
        ang = rng.uniform(0.0, 2 * math.pi)
        sgn = float(rng.choice((-1.0, 1.0)))
        eps = (eps_pos * math.cos(ang), eps_pos * math.sin(ang), sgn * math.radians(eps_yaw_deg))
        slam_st["init_eps"] = eps
        align_box[0] = StationAlignment(T_PI)
        cfg = write_view_cfg() if publish_rviz else (HERE / "mid360_live.yaml")
        link = FastLioLink(domain_id=domain_id, cfg=cfg, log_path=str(RES / f"arms_fastlio_{domain_id}.log"),
                           clean_ports=(not publish_rviz) and (not use_nav2))
        link.start()
        caster = FrameCaster(m, d, seed=seed + 9)
        lidar = caster.lidar

        def on_lio_frame(frame, T_oi, lat):
            if T_oi is None:
                slam_st["missing"] += 1
                slam_st["row"] += 1
                if slam_st["row"] >= 10 and link.odom:                             # 1 s of driving on dead reckoning: the link is gone, not one scan lost.  Stop, instead of 3 s of waiting per scan
                    raise RuntimeError("FAST-LIO2 stopped answering (10 lidar frames in a row): the ROS link broke, run it again")
                return
            slam_st["row"] = 0
            if lat is not None:
                slam_st["lat_ms"].append(1000.0 * lat)
            al = align_box[0]
            if not al.ready:
                T_WP_now = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
                if slam_st["init_pose_override"] is not None:
                    # Floor-2 handoff: preserve Floor-1 SLAM planar pose (with its real drift!) + Floor-2 elevator z
                    ox, oy, oz_floor, oyaw = slam_st["init_pose_override"]
                    tp_now = env.pose
                    dyaw = wrap(oyaw - tp_now[2])
                    c, s = math.cos(dyaw), math.sin(dyaw)
                    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                    T_init = np.eye(4)
                    T_init[:3, :3] = Rz @ T_WP_now[:3, :3]
                    T_init[:3, 3] = (ox, oy, oz_floor + (float(T_WP_now[2, 3]) - oz_floor))
                else:
                    T_init = perturb_planar(T_WP_now, *eps)
                al.initialize(T_init, T_oi)
                if publish_rviz:
                    publish_static_tf(link, al.T_so)
            slam_st["latest_T"] = al.pelvis(T_oi)
            slam_st["frame_cnt"] += 1

            # Continuous 1 Hz Scan-to-Map 3D ICP Localization against the current floor's pre-built .pcd!
            # Skip inside the elevator shaft (x <= -11.0) where only cab walls are visible.
            loc = loc3d_box[0]
            if loc is not None and not slam_st["paused"] and slam_st["latest_T"][0, 3] > -11.0 and (slam_st["want_reloc"] or slam_st["frame_cnt"] % 10 == 0):
                t_icp0 = time.perf_counter()
                T_map_s = slam_st["latest_T"] @ T_PL
                do_reloc = bool(slam_st["want_reloc"])
                fix = loc.localize(frame.pts[::4], T_map_s, relocalize=do_reloc, alpha=0.50)
                slam_st["loc_ms"].append(1000.0 * (time.perf_counter() - t_icp0))
                if fix.ok:
                    al.T_so = fix.C @ al.T_so
                    slam_st["latest_T"] = fix.C @ slam_st["latest_T"]
                    slam_st["loc_fixes"] += 1
                    if do_reloc:
                        slam_st["want_reloc"] = False
                        if verbose:
                            ep_l, tp_l = planar_pose(slam_st["latest_T"]), env.pose
                            pe_l = 1000.0 * math.hypot(ep_l[0] - tp_l[0], ep_l[1] - tp_l[1])
                            ye_l = math.degrees(wrap(ep_l[2] - tp_l[2]))
                            print(f"    [Loc3D reloc] locked to .pcd (dpos={1000*fix.dpos_m:.0f}mm drot={fix.drot_deg:.2f}d rms={1000*fix.rms:.1f}mm) -> true err={pe_l:.1f}mm {ye_l:+.2f}d", flush=True)
                    if publish_rviz:
                        publish_static_tf(link, al.T_so)

            slam_st["T_se"] = slam_st["latest_T"] @ inv(T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis]))
            slam_st["T_se_hist"] = (slam_st["T_se_hist"] + [slam_st["T_se"]])[-ARM_AVG_FRAMES:]
            log["loc_err"].append(pose_error(slam_st["latest_T"], T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])))
            ep_chk, tp_chk = planar_pose(slam_st["latest_T"]), env.pose
            pe_chk = 1000.0 * math.hypot(ep_chk[0] - tp_chk[0], ep_chk[1] - tp_chk[1])
            if pe_chk > slam_st["max_slam_err_mm"]:
                slam_st["max_slam_err_mm"] = pe_chk

        feed = LioFeed(caster, link, on_lio_frame)
    else:
        lidar = LidarSim(m, d, seed=seed)

    cam = DepthCamera(m, d, env.pelvis, CameraSpec().with_pitch_deg(20.0), seed=seed + 1)
    fps = L.footprints_f1() if scene == "multistory" else L.footprints()
    gm = GridMap(L.ROOM, fps, res=0.1, inflate=0.8)

    state = dict(phase="stand" if use_slam else "look_a", floor_z=0.0, holding=False, lost=0)
    log = dict(events=[], tags=[], loc_err=[], set_down=[], guard=[], min_rack_clear_b=float("inf"), min_obs_clear=float("inf"),
               min_grip_n=float("inf"), max_arm_tau=0.0, tau_sat_s=0.0, mu=float(m.pair_friction[env.tip_pairs[0], 0]), min_dyn_clear=float("inf"), dyn_hits=0, dyn_yield_s=0.0, nav2_replans=0,
               use_slam=use_slam, use_nav2=use_nav2, scene=scene, dynamic=dynamic, avoid=avoid, blocked=blocked)
    log["truth_b_occupied"] = sorted({int(q[1]) for q in placed_b if q[0] == 1})     # for judging a run only; the robot never reads it
    if on_log is not None:
        on_log(log)                                                                  # so a caller still has the log of a run that raises
    nav2 = None
    if use_nav2:
        from nav2_bridge import Nav2Bridge
        from nav2_maps import MAPS_DIR, generate_all
        map_f1 = MAPS_DIR / SCENES[scene]["map_f1"]
        if not map_f1.exists():
            generate_all()
        nav2 = Nav2Bridge(domain_id=domain_id, map_yaml=map_f1)
        try:
            for attempt in range(3):                                 # normally up in 2-5 s; now and then a lifecycle service answer is lost and it hangs for good: start it afresh
                try:
                    nav2.start(t_sim=0.0, init_pose=(x_look, 0.0, 0.0), floor_z=0.0, timeout=(20.0, 30.0, 45.0)[attempt])
                    break
                except RuntimeError as e:
                    if "did not reach ACTIVE" not in str(e) or attempt == 2:
                        raise
                    log["nav2_restarts"] = attempt + 1
                    print(f"  [Nav2] {e}: starting it again", flush=True)
        except BaseException:
            # the cleanup at the end of run_mission is not armed yet: without this the FAST-LIO2 started above survives, stays on this ROS domain and
            # mixes its odometry into the next runs (batch of 2026-12-24: trials 13 and 19 were lost to one such leftover)
            if link is not None:
                link.stop()
            raise
        if verbose:
            print(f"  [Nav2] ROS 2 Humble Nav2 ACTIVE (map={map_f1.name}, RotationShim+RPP+Navfn A*)", flush=True)

    def publish_current_pcd():
        if not (localize and publish_rviz and loc3d_box[0] is not None):
            return
        from map3d_localize import publish_pcd_map_rviz
        pub_node = nav2.node if nav2 is not None else (link.node if link is not None else None)
        if pub_node is not None:
            publish_pcd_map_rviz(pub_node, loc3d_box[0].pts, topic="/map_3d", frame_id="station")

    publish_current_pcd()

    def est_T_wp():
        """Pelvis 4x4 pose used by controllers & perception: FAST-LIO2 when --slam is on, ground truth otherwise."""
        if slam_st["latest_T"] is not None:
            return slam_st["latest_T"]
        return T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])

    def sim_from_est():
        """Estimated frame -> simulator frame, for the arm servo (which computes in simulator coordinates): it aims at where the robot BELIEVES a thing is, so
        the arms inherit the localization error, averaged over the last ARM_AVG_FRAMES lidar frames as a robot smooths its map->odom correction: the pelvis
        motion within that second is taken as known (on a robot: leg odometry + IMU).  Following every frame's own jitter (~5 mm, 0.3 deg, 10 times a second)
        made the hands push and turn the tote already standing on the board, which pulled the chest into rack B's beam (6 of 28 runs, up to 309 N)."""
        if slam_st["latest_T"] is None or not slam_st["T_se_hist"]:
            return np.eye(4)
        T_wp = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
        return inv(mean_pose([T @ T_wp for T in slam_st["T_se_hist"]]) @ inv(T_wp))           # averaged AT the pelvis: an average about the far-away origin would mix the turning into the place

    def rack_ref(st, p, pitch=0.0):
        """(position, rotation) in simulator coordinates of a tote at `p` in the rack frame of the estimated station `st`, nose up by `pitch`."""
        T = sim_from_est() @ make_T(st[0], st[1], 0.0, st[2])
        c, s = math.cos(pitch), math.sin(pitch)
        return T[:3, :3] @ np.asarray(p) + T[:3, 3], T[:3, :3] @ np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

    def est_pose():
        """Planar (x, y, yaw) pose used by controllers."""
        if slam_st["latest_T"] is not None:
            return planar_pose(slam_st["latest_T"])
        return env.pose

    def slam_err_str():
        if slam_st["latest_T"] is None:
            return ""
        ep = est_pose()
        tp = env.pose
        pe = 1000.0 * math.hypot(ep[0] - tp[0], ep[1] - tp[1])
        ye = math.degrees(wrap(ep[2] - tp[2]))
        return f" [SLAM err {pe:.0f}mm {ye:+.2f}d]"

    def phase(name, note=""):
        if name == stop_before:
            raise RuntimeError(f"stopped before {name}, as asked")
        state["phase"] = name
        log["events"].append((round(env.t, 1), name, note))
        if verbose:
            R = d.xmat[env.pelvis].reshape(3, 3)
            lean = math.degrees(math.asin(-R[2, 0]))
            print(f"  t {env.t:5.1f}  {name:11s} pelvis ({env.pose[0]:+6.2f}, {env.pose[1]:+6.2f}, {math.degrees(env.pose[2]):+5.0f}d) "
                  f"lean {lean:+5.1f}d{slam_err_str()}  {note}", flush=True)

    def tick(cmd, extra_substep=None):
        for a, mid in dyn_actors:
            d.mocap_pos[mid] = a.pos_at(env.t)

        def _sub(i):
            if extra_substep is not None:
                extra_substep(i)
            if feed is not None and not slam_st["paused"]:
                feed.on_substep(i)

        env.step(cmd, on_substep=_sub if (feed is not None or extra_substep is not None) else None)
        if nav2 is not None:
            # Nav2 limits its turn rate around the one in /odom.  Told what the hips really do (sd 0.5, up to 1.2 rad/s with every step) it answered with the hips' own sway, up to 1.6 rad/s
            # with changing sign, and stood turning on the spot for up to 34 s while the robot drifted into a wall (2026-12-28).  So it is told the velocity the robot is walking by.
            nav2.publish_state(env.t, est_pose(), state.get("nav_twist", (0.0, 0.0, 0.0)))
            if env.tick % 5 == 0:
                nav2.spin_nav(0.0)
        if dyn_actors or unmapped_blocks:
            tx, ty, _ = env.pose
            for a, mid in dyn_actors:
                if abs(state["floor_z"] - a.z0) < 0.5:
                    ap = d.mocap_pos[mid]
                    dc = math.hypot(tx - float(ap[0]), ty - float(ap[1])) - a.radius
                    if dc < log["min_dyn_clear"]:
                        log["min_dyn_clear"] = dc
                    if env.tick % 5 == 0:                            # truth (robot, mover) and what the guard makes of it, to look at an encounter afterwards
                        g, near = state.get("guard"), None
                        if g is not None and g.tracks:
                            near = min(g.tracks, key=lambda q: math.hypot(*(q.at(env.t) - ap[:2])))
                        log["guard"].append((env.t, *env.pose, *ap[:2], a.radius, -1 if g is None else MoverGuard.MODES.index(g.mode), 9.0 if g is None else min(g.gap, 9.0),
                                             *(state.get("nav_v") or (0.0, 0.0)), *((*near.c, *near.v, near.mover, env.t - near.t_seen, near.r) if near else (np.nan,) * 7)))
            for _, (bx, by, bz), (bhx, bhy) in unmapped_blocks:
                if abs(state["floor_z"] - bz) < 0.5:
                    dc = math.hypot(max(abs(tx - bx) - bhx, 0.0), max(abs(ty - by) - bhy, 0.0))
                    if dc < log["min_dyn_clear"]:
                        log["min_dyn_clear"] = dc
            for ci in range(d.ncon):
                c = d.contact[ci]
                if (c.geom1 in dyn_geoms and c.geom2 in robot_geoms) or (c.geom2 in dyn_geoms and c.geom1 in robot_geoms):
                    log["dyn_hits"] += 1
                    break
        if state["holding"]:
            # the robot's own check: hands closer than the tote is wide = nothing between them any more (encoders)
            state["lost"] = state["lost"] + 1 if env.hand_gap() < 2 * L.TOTE_HALF[1] - 0.03 else 0
            f = env.tip_forces()                                                                # truth, for the log only
            log["min_grip_n"] = min(log["min_grip_n"], float(f[:, 0].min()))
            want = float(np.abs(d.actuator_force[env.hold_act]).max())              # asked of the motors; the joints deliver 25 Nm at most (actuatorfrcrange)
            log["max_arm_tau"] = max(log["max_arm_tau"], want)
            log["tau_sat_s"] += POLICY_DT * (want > ARM_TAU_MAX)
            if state["lost"] >= 10:
                raise RuntimeError(f"dropped the tote in phase {state['phase']} at t = {env.t:.1f}")
        if loc_err is not None and env.tick % 5 == 0:                # replayed localization error: a new pose every 0.1 s, held in between, as from FAST-LIO2
            T_true = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
            slam_st["latest_T"] = add_pose_error(T_true, loc_err[(env.tick // 5) % len(loc_err)])
            slam_st["T_se"] = slam_st["latest_T"] @ inv(T_true)
            slam_st["T_se_hist"] = (slam_st["T_se_hist"] + [slam_st["T_se"]])[-ARM_AVG_FRAMES:]
        on_camera()
        if on_tick:
            on_tick(env, state["phase"])
        if (env.d.qpos[2] - state["floor_z"]) < 0.45:
            raise RuntimeError(f"fell in phase {state['phase']} at t = {env.t:.1f} (z={env.d.qpos[2]:.2f}, floor={state['floor_z']:.2f})")

    def wait_fresh_odom(ctrl_fn):
        if not use_slam:
            for _ in range(5):
                tick(ctrl_fn())
            return
        n0 = len(link.odom)
        for _ in range(15):
            tick(ctrl_fn())
            if len(link.odom) > n0:
                return

    eye = dict(det=None, stream=None, station="A", track=None, n=-1)

    def look():
        """One D435 picture: the pose of the rack the robot works at, in the robot's CURRENT pose frame (FAST-LIO2 if --slam), from its tags (apriltag_dock).  None: no tag read."""
        if eye["det"] is None:
            eye["det"] = MuJoCoAprilTagDetector(m, d)
        det = eye["det"]
        rgb, R_wc_gl, p_wc = det._capture()
        if slam_st["latest_T"] is not None:
            # Internal robot FK from pelvis to d435_rgb camera (only uses waist_yaw encoder, zero world ground truth!)
            T_sc_gl = est_T_wp() @ inv(T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])) @ T_of(R_wc_gl, p_wc)
            R_wc_gl, p_wc = T_sc_gl[:3, :3], T_sc_gl[:3, 3]
        ro = detect_rack_in_rgb(rgb, det.K, R_wc_gl, p_wc, eye["station"])
        ids = ro.tag_ids if ro is not None else ()
        base = L_WH.TAG_RAIL_ID[eye["station"]]
        log["tags"].append((round(env.t, 2), state["phase"], sum(t < base for t in ids), sum(t >= base for t in ids), good(ro)))
        if publish_rviz and link is not None:
            if eye["stream"] is None:
                from camera_stream import CameraStream
                eye["stream"] = CameraStream(domain_id, det.K, det.width, det.height)
            eye["stream"].publish(env.t, rgb, ro, eye["station"], state["phase"], eye["track"] is not None)
        return ro

    def on_camera():
        """After every tick: a picture for RViz each 0.1 s, and while the robot docks each new pose (0.1 s) corrects where it believes the rack to be."""
        n = slam_st["frame_cnt"] if use_slam else env.tick // 5
        if n == eye["n"]:
            return
        eye["n"] = n
        if eye["track"] is not None:
            eye["track"].add(look())
        elif publish_rviz:
            look()

    def lock_rack(station, ctrl_fn, n=LOCK_IMAGES, secs=LOCK_S):
        """The rack's pose from `n` pictures that pin it down well (apriltag_dock.good), waiting `secs` for them at most: a robot that cannot see says so and does not guess."""
        eye["station"] = station
        got, tried, t0 = [], 0, env.t
        while len(got) < n and env.t - t0 < secs:
            wait_fresh_odom(ctrl_fn)
            ro, tried = look(), tried + 1
            if good(ro):
                got.append((ro.rack_pose, ro.z_top))
        if len(got) < LOCK_MIN:
            raise RuntimeError(f"look_{station.lower()} AprilTag failed: {len(got)} usable pictures of {tried}")
        return (*aggregate_slot_poses(got), f"{len(got)}/{tried}")

    def scan_rack(st, ctrl_fn, n_frames=8, z_top=Z_TOP):
        """Scan shelf occupancy & tote face using depth transformed through the robot's ESTIMATED pose.
        `z_top` is expressed in the same frame as `st` (e.g. from AprilTag), canceling any 12 m SLAM z-drift."""
        ob = ShelfObserver(level_z_top={1: z_top})
        for k in range(n_frames):
            for _ in range(5):
                tick(ctrl_fn())
            T_wp_true = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
            T_est = est_T_wp()
            T_corr = T_est @ inv(T_wp_true)                          # maps true world points -> robot's SLAM frame
            o, P = V.lidar_frame(lidar, int(env.t * 10) + k)
            o_s = (T_corr[:3, :3] @ o) + T_corr[:3, 3]
            P_s = P @ T_corr[:3, :3].T + T_corr[:3, 3]
            ob.add(to_rack(o_s, st), to_rack(P_s, st))
            fr = cam.capture()
            T_pc = inv(T_wp_true) @ fr.T_wc
            T_sc = T_est @ T_pc
            ob.add(to_rack(T_sc[:3, 3], st), to_rack(cam.to_world(fr.pts_cam, T_est), st))
        return ob.result()

    try:
        # ============================================================ 0. STAND FOR FAST-LIO2 INIT ==
        if use_slam:
            phase("stand", f"initializing FAST-LIO2 (init eps {100*eps_pos:.0f} cm, {eps_yaw_deg:.1f} deg)")
            for _ in range(int(3.5 / POLICY_DT)):
                tick((0.0, 0.0, 0.0))
            if not align_box[0].ready or slam_st["latest_T"] is None:
                raise RuntimeError("FAST-LIO2 did not initialize within 3.5 s")

        # ============================================================ 1. LOOK AT RACK A ============
        if from_b:                                                   # tuning the set-down only: in front of Rack B, the tote already in the hands (no pick, no walk)
            assert z_floor_b == 0.0 and not use_slam
            p0_b = L.to_world(st_b_nom, (-1.5 + rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1)))
            env.reset(p0_b[0], p0_b[1], st_b_nom[2] + float(rng.uniform(-0.1, 0.1)), tote_kg=3.0)
            # how the tote sits between the hands after a real pick (the 60 trials of 2026-12-24): turned nose down against a level grip, a little further out and lower
            turn, yaw0 = math.radians(rng.normal(2.0, 2.0)), env.pose[2]
            set_tote_pose(env, env.tote_qadr, d.xpos[env.tote_body] + rng.normal(0.008, 0.003) * np.array([math.cos(yaw0), math.sin(yaw0), 0.0]) - [0.0, 0.0, 0.009],
                          np.array([math.cos(yaw0 / 2) * math.cos(turn / 2), -math.sin(yaw0 / 2) * math.sin(turn / 2), math.cos(yaw0 / 2) * math.sin(turn / 2), math.sin(yaw0 / 2) * math.cos(turn / 2)]))
            mujoco.mj_forward(m, d)
            env.note_grasp(d.xpos[env.tote_body], d.xmat[env.tote_body].reshape(3, 3))
            state["holding"], tag_err_a, y_pick = True, None, float(pos_a[1])
            c_open = np.array([-0.068, 0.017, -0.039])               # what the pick measures (the same in 10/10 runs)
        else:
            phase("look_a", f"scanning Rack A (AprilTag IDs 10..13 + depth) for slot {slot_a}")
            ctrl = DockController(Goal(x_look, 0.0, 0.0), "pi_avg", Params(), dt=POLICY_DT)
            for _ in range(int(2.5 / POLICY_DT)):
                tick(ctrl.step(est_pose()))

            tag_err_a = None
            if use_apriltag:
                st_a_est, z_top_a, n_img = lock_rack("A", lambda: ctrl.step(est_pose()))
                # Re-anchor FAST-LIO2 to Rack A (including z so SLAM floor height is exact!)
                if use_slam:
                    T_a_slam = make_T(st_a_est[0], st_a_est[1], z_top_a - Z_TOP, st_a_est[2])
                    T_a_map = make_T(st_a[0], st_a[1], 0.0, st_a[2])
                    C = T_a_map @ inv(T_a_slam)
                    align_box[0].T_so = C @ align_box[0].T_so
                    slam_st["latest_T"] = C @ slam_st["latest_T"]
                    slam_st["T_se_hist"] = [C @ T for T in slam_st["T_se_hist"]]
                    if publish_rviz:
                        publish_static_tf(link, align_box[0].T_so)
                    st_a_est, z_top_a = st_a, Z_TOP
                    ep, tp = est_pose(), env.pose
                    tag_err_a = (math.hypot(ep[0] - tp[0], ep[1] - tp[1]), abs(math.degrees(wrap(ep[2] - tp[2]))), 0.0)
                    phase("reanchor_a", f"FAST-LIO2 re-anchored via Rack A AprilTag ({n_img} pictures): residual SLAM err={1000*tag_err_a[0]:.1f}mm {tag_err_a[1]:.2f}d")
                else:
                    tag_err_a = (math.hypot(st_a_est[0] - st_a[0], st_a_est[1] - st_a[1]),
                                 abs(math.degrees(wrap(st_a_est[2] - st_a[2]))), abs(z_top_a - Z_TOP))
                    phase("tag_lock_a", f"Rack A AprilTag locked ({n_img} pictures): err pos={1000*tag_err_a[0]:.1f}mm yaw={tag_err_a[1]:.2f}d z={1000*tag_err_a[2]:.1f}mm")
            else:
                st_a_est, z_top_a = st_a, Z_TOP

            obs_a = scan_rack(st_a_est, lambda: ctrl.step(est_pose()), z_top=z_top_a)
            pick = check_pick(obs_a, 1, slot_a)
            if not pick.ok:
                raise RuntimeError(f"look_a failed: {pick.reason}")
            y_pick = float(pick.y_center)
            rec_pick = float(np.clip((pick.x_front or L.XF) - L.XF, 0.0, 0.12))
            room_a = side_room(obs_a, 1, slot_a, y_pick, POST_FACE)
            open_a = float(np.clip(0.5 * (room_a - HAND_T), HAND_OPEN_MIN, HAND_OPEN))
            log["room_a"], log["open_a"] = room_a, open_a
            phase("pick_dock", f"perceived y={y_pick:+.3f} (true {pos_a[1]:+.3f}), recess={rec_pick:.3f}")

            # ============================================================ 2. PICK AT RACK A ============
            ctrl = DockController(Goal(0.0, y_pick, 0.0), "pi_avg", Params(**CARRY_PARAMS), dt=POLICY_DT)
            cmds = []

            eye["track"] = RackTracker(st_a_est, z_top_a) if use_apriltag else None

            def tick_a(c=None):
                nonlocal st_a_est
                if eye["track"] is not None:
                    st_a_est = eye["track"].st
                cmd = ctrl.step(world_to_station(est_pose(), st_a_est)) if c is None else c
                cmds.append(cmd)
                tick(cmd)

            def move_a(target_vec, secs):
                t0 = env.hold_target.copy()
                n = max(1, int(secs / POLICY_DT))
                for k in range(n):
                    env.hold_target = t0 + (target_vec - t0) * smooth((k + 1) / n)
                    tick_a()

            for _ in range(int(14.0 / POLICY_DT)):
                tick_a()
                sp = world_to_station(est_pose(), st_a_est)
                if math.hypot(sp[0], sp[1] - y_pick) < 0.04 and abs(wrap(sp[2])) < 0.08:
                    break
            for _ in range(int(2.0 / POLICY_DT)):
                tick_a()

            zc = Z_TOP + L.TOTE_HALF[2] - 0.78
            pos, q = env.pelvis_pose()
            future = (pos + np.array([pick_x(rec_pick) - pos[0], 0.0, 0.0]), q)
            nominal = np.array([REACH_X, 0.0, zc + GRIP_DZ])
            p_tote_a = np.array([L.XF + rec_pick + L.TOTE_HALF[0], y_pick, z_top_a + L.TOTE_HALF[2]])       # where the robot SAW the tote; the arms never read its true pose
            phase("pick_raise")
            move_a(env.target_for(nominal + np.array([-0.18, 0.0, 0.03]), -open_a, pel=future), 3.0)
            for _ in range(int(0.8 / POLICY_DT)):
                tick_a()

            phase("pick_adv")
            ctrl.goal = Goal(pick_x(rec_pick), y_pick, 0.0)
            for _ in range(int(10.0 / POLICY_DT)):
                tick_a()

            feel = LoadSensor(env)

            def centre():
                """Follow the hand that feels the tote first.  The tote stands 1-2.5 cm beside where it was seen, and firmly: a hand that goes on closing against it pushes
                the ROBOT away (10-20 cm and as many degrees).  So the place the hands close around moves towards that hand until both push alike."""
                feel()
                push = float((feel.each[0] + feel.each[1]) @ [-math.sin(st_a_est[2]), math.cos(st_a_est[2]), 0.0])              # > 0: it is the right hand, pushing to the left
                feel.side_push += (push - feel.side_push) * POLICY_DT / 0.1
                v = -math.copysign(min(FEEL_V, max(0.0, abs(feel.side_push) - FEEL_DEAD) / FEEL_K), feel.side_push)
                p_tote_a[1] = y_pick + float(np.clip(p_tote_a[1] - y_pick + v * POLICY_DT, -FEEL_MAX, FEEL_MAX))

            def servo_a(dx0, dx1, d0, d1, secs, tol, settle_s=0.4, each_tick=lambda: None):
                n, ok, err = int(secs / POLICY_DT), 0, None
                for k in range(n + int(5.0 / POLICY_DT)):
                    s = smooth(min(1.0, (k + 1) / n))
                    err = env.servo_pads(dx0 + (dx1 - dx0) * s, d0 + (d1 - d0) * s, 0.0, gain=SERVO_GAIN, step_max=SERVO_STEP, ref=rack_ref(st_a_est, p_tote_a))
                    tick_a()
                    each_tick()
                    ok = ok + 1 if (k >= n and err < tol) else 0
                    if ok >= settle_s / POLICY_DT:
                        break
                return err

            eye["track"] = None                                          # from here on the hands are led to the tote: nothing may move under them
            phase("pick_ins"); servo_a(-0.18, GRIP_DX, -open_a, -open_a, 4.0, 0.012)
            phase("pick_cls"); servo_a(GRIP_DX, GRIP_DX, -open_a, -0.012, 2.5, 0.010, each_tick=centre)
            # Close gently until both hands feel the tote (their distance stops shrinking), then squeeze.  Friction is all that holds it from here on.
            phase("touch")
            grasp(env, TOUCH_N)
            gaps_h, felt = [], 0
            for k in range(int(3.0 / POLICY_DT)):
                env.servo_pads(GRIP_DX, 0.0, 0.0, gain=SERVO_GAIN, step_max=SERVO_STEP, ref=rack_ref(st_a_est, p_tote_a))
                tick_a()
                centre()
                gaps_h.append(env.hand_gap())
                felt = felt + 1 if abs(gaps_h[-1] - 2 * L.TOTE_HALF[1]) < 0.005 else 0
                if felt >= 6:
                    break
            else:
                raise RuntimeError(f"no tote between the hands: they stopped {1000 * gaps_h[-1]:.0f} mm apart")
            phase("grasp", f"hands {1000 * gaps_h[-1]:.0f} mm apart (tote 400), squeezing to {GRIP_N:.0f} N; true side gaps L={1000 * env.pad_gaps()[0]:+.1f} R={1000 * env.pad_gaps()[1]:+.1f} mm")
            grasp(env)
            # the hands now belong to the tote, which rests on the board: servoing them on would push the robot away from the rack (15 cm in 1 s).  Squeeze and lift.
            for _ in range(int((GRIP_N / GRIP_RATE + 0.1) / POLICY_DT)):
                tick_a()
            env.note_grasp(*rack_ref(st_a_est, p_tote_a))
            log["grip_shift"] = p_tote_a[1] - y_pick                     # how far the tote stood beside where it was seen, as the hands felt it
            state["holding"] = True
            c_open = ctrl.i * np.array([ctrl.p.ki, ctrl.p.ki, ctrl.p.kiw])   # the command that holds the robot still with the arms out and empty (used again at B)
            # Raise the tote off the board and towards the chest, back straight out of the rack with it, and only then lower it and turn.  (Turning at the pick
            # pose, with the tote still resting on the board, hit rack A in 20/20 runs of the 2026-12-24 batch.)
            x_pick = pick_x(rec_pick)
            ctrl = FFDock(env, Goal(x_pick, y_pick, 0.0), "pi_avg", Params(**RACK_PARAMS), dt=POLICY_DT)
            ctrl.ff_empty = c_open                                       # the shelf hands the weight over to the arms during the lift
            log["rel_flat"] = [float(v) for v in env.tote_in_pelvis()]
            phase("lift", f"hold command with empty arms ({c_open[0]:+.3f}, {c_open[1]:+.3f}, {c_open[2]:+.3f})")
            t_from, t_to = env.hold_target.copy(), env.target_for(np.array(RAISED_REL), 0.0)
            ramp = lambda t_, a0, a1: smooth(min(1.0, max(0.0, (t_ - a0) / (a1 - a0))))
            up0, up1, w, xs = LIFT_UP[0], sum(LIFT_UP), LIFT_BRAKE_W, []
            ctrl.learn = False                                           # the sway of these seconds is not a drift to learn
            for k in range(int(LIFT_S / POLICY_DT)):
                t_ = (k + 1) * POLICY_DT
                env.hold_target = env.hold_target + (t_to - t_from) * (ramp(t_, 0.0, LIFT_S) - ramp(t_ - POLICY_DT, 0.0, LIFT_S))
                env.lift_n = 3.0 * 9.81 * ramp(t_, *LIFT_ARMS) * (1.0 - ramp(t_, LIFT_ARMS[1] + 0.5, LIFT_S))
                h = LIFT_H[0] * ramp(t_, up0, up1) + (LIFT_H[1] - LIFT_H[0]) * ramp(t_, 0.5 * (up0 + up1), LIFT_S)
                gain, still = np.array(LIFT_GAIN), np.array(LIFT_STILL)
                if t_ < up0:
                    gain[2] = still[2] = 0.0                             # on the board: its height is the board's
                env.servo_held(*rack_ref(st_a_est, p_tote_a + np.array([0.0, 0.0, h])), gain=gain, step_max=2 * SERVO_STEP, still=still)
                ctrl.load = ramp(t_, *LIFT_LOAD)
                ctrl.goal = Goal(x_pick - LIFT_BACK * ramp(t_, 0.0, LIFT_S), y_pick, 0.0)       # already backing off: the elbows drop as the tote comes in and up
                xs.append(world_to_station(est_pose(), st_a_est)[0])
                if t_ > LIFT_BRAKE_T and len(xs) > 2 * w:
                    x1, x0_ = np.mean(xs[-w:]), np.mean(xs[-2 * w:-w])
                    ctrl.v_ff = np.array([-LIFT_BRAKE[0] * max(0.0, (x1 - x0_) / (w * POLICY_DT)) - LIFT_BRAKE[1] * max(0.0, x1 - ctrl.goal.x - LIFT_BRAKE[2]), 0.0, 0.0])
                tick_a()
            env.lift_n = 0.0
            off = env.hold_target - t_to
            n = int(LIFT_RET / POLICY_DT)
            for k in range(n):
                env.hold_target = t_to + off * (1.0 - smooth((k + 1) / n))
                tick_a()
            ctrl.learn, ctrl.v_ff = True, np.zeros(3)
            for _ in range(int(0.8 / POLICY_DT)):
                tick_a()
            phase("back_out")
            ramp_goal(ctrl, (x_pick - LIFT_BACK, y_pick), (X_CLEAR, y_pick), tick_a)
            phase("carry_pose"); move_a(env.target_for(np.array(CARRY_REL), 0.0), 3.0)
            for _ in range(int(6.0 / POLICY_DT)):
                tick_a()

            bias = np.mean(np.array(cmds[-int(2.0 / POLICY_DT):])[:, :2], axis=0)
            ep0 = est_pose()
            x0, y0 = ep0[0], ep0[1]
            tctrl = TurnCtrl(x0, y0, bias)
            phase("turn_a", f"bias=({bias[0]:+.2f}, {bias[1]:+.2f})")
            for _ in range(int(20.0 / POLICY_DT)):
                ep = est_pose()
                tick_a(tctrl.step(ep))
                if abs(wrap(math.pi - ep[2])) < math.radians(10):
                    break
            wctrl = WalkCtrl(y0)
            phase("leave_a")
            for _ in range(int(8.0 / POLICY_DT)):
                ep = est_pose()
                tick_a(wctrl.step(ep))
                if ep[0] < min(x0 - 0.3, -0.65):
                    break

        # ============================================================ 3. TRAVEL A -> B (SLAM + NAV2 + ELEVATOR + DYNAMIC) ==
        def follow_leg(label, cur_gm, cur_fps, cur_room, target_xy, goal_yaw=0.0):
            ep_start = est_pose()
            travel_bias = CARRY_BIAS
            av = MoverGuard(cur_fps, cur_room) if (dynamic and avoid) else None      # moving people / carts; what stands still is for Nav2
            hold_ctrl = None
            state["guard"] = av

            def hold_here(ep):
                c_ = FFDock(env, Goal(ep[0], ep[1], ep[2]), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
                c_.i[:] = FF_CARRY
                return c_

            def note_mode(was, tag):
                if verbose and av.mode != was and {was, av.mode} - {"go", "near", "dash"}:
                    print(f"    [{tag} t={env.t:5.1f}] {was} -> {av.mode}  (predicted gap {av.gap:.2f} m, {sum(tr.mover for tr in av.tracks)} mover)", flush=True)
            prev_cmd = np.array(travel_bias, dtype=float)

            if nav2 is not None:
                # Real ROS 2 Nav2 navigation: NavigateToPose + live 2D /scan into local/global costmaps!
                t_max = 150.0 + (50.0 if (dynamic or blocked) else 0.0)
                mode_tag = ("Nav2 + mover guard" if avoid else "dyn NO-AVOID") if dynamic else ("pure Nav2 replan" if blocked else "Nav2")
                phase(label, f"ROS 2 Nav2 -> {np.round(target_xy, 2)} ({'FAST-LIO2' if use_slam else 'oracle'}, {mode_tag})")
                # Publish one clean /scan before sending the goal so Nav2 costmaps are fresh
                T_wp_true = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
                T_corr = est_T_wp() @ inv(T_wp_true)
                _, P_w = V.lidar_frame(lidar, int(env.t * 10))
                P_s = P_w @ T_corr[:3, :3].T + T_corr[:3, 3]
                nav2.publish_scan(env.t, P_s, ep_start, state["floor_z"])
                plans0 = nav2.plan_count
                last_plan_c, t_nav_moving = plans0, 0.0
                nav2.send_goal(env.t, target_xy[0], target_xy[1], goal_yaw)
                retries = 0
                try:
                    for step_k in range(int(t_max / POLICY_DT)):
                        ep = est_pose()
                        if step_k % 5 == 0:
                            T_wp_true = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
                            T_corr = est_T_wp() @ inv(T_wp_true)
                            _, P_w = V.lidar_frame(lidar, int(env.t * 10) + step_k)
                            P_s = P_w @ T_corr[:3, :3].T + T_corr[:3, 3]
                            if av is not None:
                                was = av.mode
                                stuck = step_k * POLICY_DT - t_nav_moving > 0.5                # Nav2 itself stands or turns on the spot: "go" is not an option
                                ahead = [] if stuck else path_from_here(nav2.plan_pts if nav2.plan_count > plans0 else [ep[:2], target_xy], ep)
                                av.update(env.t, filter_dynamic_points(P_s, state["floor_z"], cur_fps, cur_room), ep, ahead)
                                note_mode(was, "Nav2+guard")
                                if av.mode != "hold" and was == "hold":
                                    hold_ctrl = None
                                P_s = P_s[~av.moving_points(env.t, P_s)]                       # movers are the guard's business: in the costmap they are walls that jump
                            # Feed tilt-compensated 2D /scan into Nav2 costmaps
                            if (not dynamic) or avoid or blocked:
                                nav2.publish_scan(env.t, P_s, ep, state["floor_z"])

                        nav_st = nav2.spin_nav(0.004 if (step_k % 2 == 0) else 0.0)
                        if nav2.plan_count > last_plan_c:
                            if last_plan_c == plans0 and verbose:
                                print(f"    [Nav2 t={env.t:5.1f}] initial global plan: {nav2.plan_len:.2f} m ({len(nav2.plan_pts)} poses)", flush=True)
                            elif verbose and (nav2.plan_count - plans0) % 10 == 0:
                                print(f"    [Nav2 t={env.t:5.1f}] live replan #{nav2.plan_count - plans0}: remaining {nav2.plan_len:.2f} m", flush=True)
                            last_plan_c = nav2.plan_count
                        dist_goal = math.hypot(ep[0] - target_xy[0], ep[1] - target_xy[1])
                        if nav_st == "succeeded" or dist_goal < 0.42:
                            break
                        waiting = av is not None and av.mode == "hold"                          # Nav2 gives up after 25 s without progress: not a failure while we let someone pass
                        if nav_st == "failed" and (retries < 3 or waiting):
                            retries += 0 if waiting else 1
                            if verbose:
                                print(f"    [Nav2 t={env.t:5.1f}] goal aborted/replanning (retry {retries}/3)", flush=True)
                            nav2.send_goal(env.t, target_xy[0], target_xy[1], goal_yaw)

                        vx_n, vy_n, wz_n = nav2.cmd_vel
                        state["nav_v"] = (vx_n, wz_n)
                        nav_stopped = (abs(vx_n) < 0.02 and abs(wz_n) < 0.05)
                        if not nav_stopped or step_k == 0:
                            t_nav_moving = step_k * POLICY_DT
                        evade = av is not None and av.steers
                        if av is not None and av.yields:
                            log["dyn_yield_s"] += POLICY_DT
                        if not evade and (nav_stopped or (av is not None and av.mode == "hold")):
                            if hold_ctrl is None:
                                hold_ctrl = hold_here(ep)
                            raw = np.array(hold_ctrl.step(ep), dtype=float)
                        else:
                            hold_ctrl = None
                            cmd_nav = (vx_n + travel_bias[0], vy_n + travel_bias[1], wz_n + travel_bias[2])
                            if av is not None:
                                cmd_nav = av.filter_cmd(cmd_nav, travel_bias, ep)
                            raw = np.array(cmd_nav, dtype=float)

                        lim = np.array([0.02, 0.02, 0.04])
                        prev_cmd = prev_cmd + np.clip(raw - prev_cmd, -lim, lim)
                        state["nav_twist"] = tuple(float(v) for v in prev_cmd - np.array(travel_bias))
                        tick((float(prev_cmd[0]), float(prev_cmd[1]), float(prev_cmd[2])))
                        tx, ty, _ = env.pose
                        clr = min(footprint_distance(fp, tx, ty) for fp in cur_fps)
                        if clr < log["min_obs_clear"]:
                            log["min_obs_clear"] = clr
                    else:
                        raise RuntimeError(f"{label} (Nav2) timeout before reaching {target_xy}")
                finally:
                    state["nav_twist"] = (0.0, 0.0, 0.0)
                    log["nav2_replans"] += (nav2.plan_count - plans0)
                    nav2.cancel_goal()
                return

            path = plan(cur_gm, (ep_start[0], ep_start[1]), target_xy)
            if path is None:
                raise RuntimeError(f"A* failed to plan {label}")
            plen = path_length(path)
            t_max = max(80.0, plen / 0.16 + 35.0) + (35.0 if dynamic else 0.0)
            pf = PathFollower(path, FollowParams(), dt=POLICY_DT, bias=travel_bias)
            phase(label, f"{len(path)} wpts ({plen:.1f} m) -> {np.round(target_xy, 2)} ({'FAST-LIO2' if use_slam else 'oracle'}{', dyn+avoid' if (dynamic and avoid) else (', dyn NO-AVOID' if dynamic else '')})")
            for step_k in range(int(t_max / POLICY_DT)):
                ep = est_pose()
                cmd, done = pf.step(ep)
                if av is not None:
                    if step_k % 5 == 0:
                        T_wp_true = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
                        T_corr = est_T_wp() @ inv(T_wp_true)
                        _, P_w = V.lidar_frame(lidar, int(env.t * 10) + step_k)
                        P_s = P_w @ T_corr[:3, :3].T + T_corr[:3, 3]
                        was = av.mode
                        av.update(env.t, filter_dynamic_points(P_s, state["floor_z"], cur_fps, cur_room), ep, path_from_here(path, ep))
                        note_mode(was, "guard")
                    if av.yields:
                        log["dyn_yield_s"] += POLICY_DT
                    if av.mode == "hold":
                        hold_ctrl = hold_ctrl or hold_here(ep)
                        pf.cmd = prev_cmd.copy()                                               # start again from standing, not from the speed it would have now
                        raw = np.array(hold_ctrl.step(ep), dtype=float)
                    else:
                        hold_ctrl = None
                        raw = np.array(av.filter_cmd(cmd, travel_bias, ep), dtype=float)
                    lim = np.array([0.02, 0.02, 0.04])
                    prev_cmd = prev_cmd + np.clip(raw - prev_cmd, -lim, lim)
                    cmd = (float(prev_cmd[0]), float(prev_cmd[1]), float(prev_cmd[2]))
                tick(cmd)
                tx, ty, _ = env.pose
                clr = min(footprint_distance(fp, tx, ty) for fp in cur_fps)
                if clr < log["min_obs_clear"]:
                    log["min_obs_clear"] = clr
                if done:
                    break
            else:
                raise RuntimeError(f"{label} timeout before reaching {target_xy}")

        look_b_xy = L.to_world(st_b_nom, (-1.5, 0.0))
        if from_b:
            pass
        elif scene == "multistory":
            # --- Leg 1: Floor 1 Room A -> Doorway 1 -> Freight Elevator Landing ---
            pre_xy = L.ELEVATOR["pre_xy"]
            cab_xy = L.ELEVATOR["cab_xy"]
            follow_leg("travel_f1", gm, fps, L.ROOM_F1, pre_xy)

            def set_doors(floor_idx, frac):
                y_l = 4.40 - 1.25 * frac
                y_r = 5.60 + 1.25 * frac
                zf = L.Z_FLOOR1 if floor_idx == 1 else L.Z_FLOOR2
                kl = f"elev_door_f{floor_idx}_l"
                kr = f"elev_door_f{floor_idx}_r"
                d.mocap_pos[elev_mids[kl]] = (-11.53, y_l, zf + 1.20)
                d.mocap_pos[elev_mids[kr]] = (-11.53, y_r, zf + 1.20)

            phase("elev_open1", "aligning at Floor 1 elevator & opening doors")
            ctrl_e = FFDock(env, Goal(pre_xy[0], pre_xy[1], math.pi), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
            ctrl_e.i[:] = FF_CARRY
            n_door = int(2.0 / POLICY_DT)
            for k in range(int(7.0 / POLICY_DT)):
                if k < n_door:
                    set_doors(1, smooth((k + 1) / n_door))
                ep = est_pose()
                tick(ctrl_e.step(ep))
                if k >= n_door and math.hypot(ep[0] - pre_xy[0], ep[1] - pre_xy[1]) < 0.14 and abs(wrap(ep[2] - math.pi)) < 0.15:
                    break

            phase("elev_enter", f"walking into Freight Elevator cab {cab_xy}")
            ctrl_e.v_ff = np.array([0.16 / 1.25, 0.0, 0.0])
            n_in = int(abs(pre_xy[0] - cab_xy[0]) / 0.16 / POLICY_DT)
            for k in range(n_in):
                gx_e = pre_xy[0] + (cab_xy[0] - pre_xy[0]) * ((k + 1) / n_in)
                ctrl_e.goal = Goal(gx_e, cab_xy[1], math.pi)
                tick(ctrl_e.step(est_pose()))
            ctrl_e.v_ff = np.zeros(3)
            ctrl_e.goal = Goal(cab_xy[0], cab_xy[1], math.pi)
            cmds_e = []
            for _ in range(int(4.5 / POLICY_DT)):
                c_e = ctrl_e.step(est_pose())
                cmds_e.append(c_e)
                tick(c_e)

            phase("elev_turn", "turning 180 deg inside elevator cab to face Floor 2 exit")
            bias_e = np.mean(np.array(cmds_e[-int(1.5 / POLICY_DT):])[:, :2], axis=0)
            ep_cab = est_pose()
            tctrl_e = TurnCtrl(ep_cab[0], ep_cab[1], bias_e, target_yaw=0.0)
            for _ in range(int(20.0 / POLICY_DT)):
                ep = est_pose()
                tick(tctrl_e.step(ep))
                if abs(wrap(0.0 - ep[2])) < math.radians(10):
                    break

            phase("elev_close1", "closing Floor 1 doors & preparing vertical lift")
            ctrl_e = FFDock(env, Goal(cab_xy[0], cab_xy[1], 0.0), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
            ctrl_e.i[:] = FF_CARRY
            for k in range(n_door):
                set_doors(1, 1.0 - smooth((k + 1) / n_door))
                tick(ctrl_e.step(est_pose()))

            # Pause FAST-LIO2 during vertical lift (real-world multi-floor SLAM rule: static cab walls vs vertical IMU a_z!)
            # Integrate the real IMU gyro_z during the 10 s lift so any small heading trim inside the cab is tracked cleanly!
            elev_est_pose = list(est_pose())
            slam_st["paused"] = True
            phase("elev_ride", f"lifting smoothly Floor 1 (0.0 m) -> Floor 2 ({L.Z_FLOOR2:.2f} m), FAST-LIO2 paused (gyro yaw tracked)")
            n_lift = int(10.0 / POLICY_DT)
            gyro_dyaw = [0.0]

            def track_gyro():
                # Project body-frame Mid-360 gyro into world z via IMU gravity tilt (purely onboard IMU, zero ground truth!)
                R_imu = d.site_xmat[sid_i].reshape(3, 3)
                g_w = R_imu @ d.sensordata[0:3]
                gyro_dyaw[0] += float(g_w[2]) * 0.0025

            for k in range(n_lift):
                def lift_sub(sub_i, k=k):
                    s = (k + (sub_i + 1) / 8.0) / n_lift
                    z_now = L.Z_FLOOR2 * 0.5 * (1.0 - math.cos(math.pi * s))
                    d.mocap_pos[elev_mids["elev_cab"]] = (cab_xy[0], cab_xy[1], z_now)
                    state["floor_z"] = z_now
                    track_gyro()
                # Hold balance centered inside moving cab (equivalent to local cab-wall LiDAR distance hold)
                tick(ctrl_e.step(env.pose), extra_substep=lift_sub)

            phase("elev_open2", f"arrived at Floor 2 (z={L.Z_FLOOR2:.2f} m) — opening Floor 2 doors")
            for k in range(n_door):
                set_doors(2, smooth((k + 1) / n_door))
                tick(ctrl_e.step(env.pose), extra_substep=lambda _i: track_gyro())

            if localize and SCENES[scene]["pcd_f2"]:
                from map3d_build import MAPS_DIR as PCD_DIR
                from map3d_localize import Map3DLocalizer
                pcd_f2 = PCD_DIR / SCENES[scene]["pcd_f2"]
                loc3d_box[0] = Map3DLocalizer.from_pcd(pcd_f2)
                publish_current_pcd()
                # Wait until exiting elevator cab (clear view of Floor 2 hallway) before firing Floor-2 relocalization!
                slam_st["want_reloc"] = False
                phase("loc3d_f2", f"hot-swapped pre-built 3D map -> {pcd_f2.name} ({len(loc3d_box[0].pts)} pts)")

            if use_slam:
                phase("slam_f2", f"resetting FAST-LIO2 ikd-Tree for Floor 2 (gyro dyaw={math.degrees(gyro_dyaw[0]):+.2f}d)")
                for f2_try in range(3):
                    if hasattr(link, "_tf_pub"):
                        delattr(link, "_tf_pub")
                    link.start()
                    feed.reset()
                    align_box[0] = StationAlignment(T_PI)
                    slam_st["latest_T"], slam_st["T_se_hist"] = None, []
                    slam_st["paused"] = False
                    for _ in range(int(3.0 / POLICY_DT)):
                        slam_st["init_pose_override"] = (elev_est_pose[0], elev_est_pose[1], L.Z_FLOOR2, wrap(elev_est_pose[2] + gyro_dyaw[0]))
                        tick(ctrl_e.step(env.pose), extra_substep=lambda _i: track_gyro())
                        if align_box[0].ready and slam_st["latest_T"] is not None:
                            break
                    if align_box[0].ready and slam_st["latest_T"] is not None:
                        for _ in range(int(1.0 / POLICY_DT)):
                            tick(ctrl_e.step(env.pose))
                        break
                    slam_st["paused"] = True
                if not align_box[0].ready or slam_st["latest_T"] is None:
                    raise RuntimeError("Floor 2 FAST-LIO2 did not initialize after 3 attempts")
                publish_current_pcd()
                phase("slam_f2_ok", f"Floor 2 FAST-LIO2 active at z=+3.40 m (try {f2_try + 1})")
            else:
                slam_st["paused"] = False

            phase("elev_exit", f"exiting elevator onto Floor 2 hallway {pre_xy}")
            ctrl_e = FFDock(env, Goal(cab_xy[0], cab_xy[1], 0.0), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
            ctrl_e.i[:] = FF_CARRY
            ctrl_e.v_ff = np.array([0.16 / 1.25, 0.0, 0.0])
            n_out = int(abs(pre_xy[0] - cab_xy[0]) / 0.16 / POLICY_DT)
            for k in range(n_out):
                gx_e = cab_xy[0] + (pre_xy[0] - cab_xy[0]) * ((k + 1) / n_out)
                ctrl_e.goal = Goal(gx_e, cab_xy[1], 0.0)
                tick(ctrl_e.step(est_pose()))
            ctrl_e.v_ff = np.zeros(3)
            ctrl_e.goal = Goal(pre_xy[0], pre_xy[1], 0.0)
            if localize:
                slam_st["want_reloc"] = True
            for k in range(n_door):
                set_doors(2, 1.0 - smooth((k + 1) / n_door))
                tick(ctrl_e.step(est_pose()))

            # --- Leg 2: Floor 2 Hallway -> Floor 2 Doorway -> Floor 2 Dispatch Room (Rack B) ---
            if nav2 is not None and SCENES[scene]["map_f2"]:
                from nav2_maps import MAPS_DIR
                map_f2 = MAPS_DIR / SCENES[scene]["map_f2"]
                nav2.switch_floor_map(map_f2, env.t, est_pose(), L.Z_FLOOR2)
                phase("nav2_f2", f"Nav2 map_server hot-swapped -> {map_f2.name} (z=+3.40 m)")
            fps2 = L.footprints_f2()
            gm2 = GridMap(L.ROOM_F2, fps2, res=0.1, inflate=0.90)
            follow_leg("travel_f2", gm2, fps2, L.ROOM_F2, look_b_xy)
        else:
            follow_leg("travel", gm, fps, L.ROOM, look_b_xy)

        # ============================================================ 4. LOOK AT RACK B ============
        eye["station"] = "B"
        phase("look_b", "aligning & scanning Rack B (AprilTag IDs 0..3 + depth) while carrying tote")
        ctrl_b = FFDock(env, Goal(-1.5, 0.0, 0.0), "pi_avg", Params(**PLACE_PARAMS), dt=POLICY_DT)
        ctrl_b.i[:] = FF_CARRY
        for _ in range(int(10.0 / POLICY_DT)):
            sp = world_to_station(est_pose(), st_b_nom)
            tick(ctrl_b.step(sp))
            if math.hypot(sp[0] + 1.5, sp[1]) < 0.10 and abs(wrap(sp[2])) < 0.12:
                break
        for _ in range(int(1.5 / POLICY_DT)):
            tick(ctrl_b.step(world_to_station(est_pose(), st_b_nom)))

        tag_err_b = None
        if use_apriltag:
            # st_b is Rack B's exact pose expressed directly in the CURRENT FAST-LIO2 SLAM frame!
            st_b, z_top_b, n_img = lock_rack("B", lambda: ctrl_b.step(world_to_station(est_pose(), st_b_nom)))
            # Measure true relative accuracy (how accurately st_b predicts pelvis pose relative to true Rack B)
            sp_est = world_to_station(est_pose(), st_b)
            sp_true = world_to_station(env.pose, st_b_true)
            tag_err_b = (math.hypot(sp_est[0] - sp_true[0], sp_est[1] - sp_true[1]),
                         abs(math.degrees(wrap(sp_est[2] - sp_true[2]))), abs(z_top_b - z_top_b_true))
            phase("tag_lock_b", f"Rack B AprilTag locked ({n_img} pictures): rel err pos={1000*tag_err_b[0]:.1f}mm yaw={tag_err_b[1]:.2f}d z={1000*tag_err_b[2]:.1f}mm")
        else:
            st_b, z_top_b = st_b_nom, z_top_b_true

        obs_b = scan_rack(st_b, lambda: ctrl_b.step(world_to_station(est_pose(), st_b_nom)), z_top=z_top_b)
        ch = choose_place(obs_b, 1, prefer_y=0.0)
        if ch.slot is None:
            phase("abort_b", f"Rack B full / unseen: {ch.reason}")
            log.update(slot_a=slot_a, slot_b=None, outcome="rack_b_full", tag_err_a=tag_err_a, tag_err_b=tag_err_b, t_total=env.t)
            return log
        slot_b = int(ch.slot)
        y_b = place_y(obs_b, 1, slot_b, POST_FACE)                    # the slot's centre, or next to an upright the middle of the gap that is really there
        target_b_rack = np.array([L.XF + 0.0 + L.TOTE_HALF[0], y_b, z_top_b + L.TOTE_HALF[2]])
        phase("place_dock", f"chose free slot {slot_b} (y_b={y_b:+.3f}), free={ch.free}")

        # ============================================================ 5. PLACE AT RACK B ===========
        ctrl_b = FFDock(env, Goal(X_CLEAR, y_b, 0.0), "pi_avg", Params(**RACK_PARAMS), dt=POLICY_DT)
        ctrl_b.i[:] = FF_CARRY
        eye["track"] = RackTracker(st_b, z_top_b) if use_apriltag else None

        def follow_rack():
            """Rack B is where the tags say it is NOW, not where they were from 1.5 m away."""
            nonlocal st_b, z_top_b
            if eye["track"] is not None and state["phase"] not in ("place_low", "lay_flat", "release"):
                st_b, z_top_b = eye["track"].st, eye["track"].z

        def tick_dock():
            follow_rack()
            tick(ctrl_b.step(world_to_station(est_pose(), st_b)))

        ramp_goal(ctrl_b, world_to_station(est_pose(), st_b)[:2], (X_CLEAR, y_b), tick_dock, v=0.25)
        settled_ticks = 0
        for _ in range(int(14.0 / POLICY_DT)):
            tick_dock()
            sp = world_to_station(est_pose(), st_b)
            avg_sp = tuple(np.mean(ctrl_b.avg.buf, axis=0)) if len(ctrl_b.avg.buf) >= 20 else sp
            if math.hypot(avg_sp[0] - X_CLEAR, avg_sp[1] - y_b) < 0.035 and abs(wrap(avg_sp[2])) < 0.05:
                settled_ticks += 1
                if settled_ticks >= int(1.2 / POLICY_DT):
                    break
            else:
                settled_ticks = 0
        for _ in range(int(1.5 / POLICY_DT)):
            tick_dock()

        load_b_box = []

        def tick_b():
            follow_rack()
            sp = world_to_station(est_pose(), st_b)
            cmd = ctrl_b.step(sp)
            tick(cmd)
            if state["phase"] in ("place_low", "lay_flat", "release", "open"):
                log["max_in_b"] = max(log.get("max_in_b", -1.0), float(world_to_station(env.pose, st_b_true)[0]))       # truth, for the log only
                pt_, tt_ = world_to_station(env.pose, st_b_true), to_rack(d.xpos[env.tote_body], st_b_true)
                R_t = d.xmat[env.tote_body].reshape(3, 3)
                low = min(to_rack(d.xpos[env.tote_body] + R_t @ c, st_b_true)[2] for c in TOTE_CORNERS) - z_top_b_true
                force = load_b_box[0].f if load_b_box and load_b_box[0].f is not None else (0.0, 0.0, 0.0)
                log["set_down"].append((env.t, ("place_low", "lay_flat", "release", "open").index(state["phase"]), *pt_, *tt_, float(cmd[0]), float((ctrl_b.ff_now if ctrl_b.ff_fix is None else ctrl_b.ff_fix)[0]),
                                        math.asin(-d.xmat[env.pelvis].reshape(3, 3)[2, 0]), float(sp[0]), *env.held_in_pelvis(), *force, *tilts(R_t), low))
            if state["phase"] in ("place_raise", "place_adv"):
                cor = to_rack(d.xpos[env.tote_body] + TOTE_CORNERS @ d.xmat[env.tote_body].reshape(3, 3).T, st_b_true)
                over = cor[:, 0] > L.RACK_X0
                if over.any():                                       # lowest true corner over the rack: the tote is pitched ~30 deg while raised, its centre says little
                    log["min_rack_clear_b"] = min(log["min_rack_clear_b"], float(cor[over, 2].min() - z_top_b_true))

        def move_b(target_vec, secs):
            t0 = env.hold_target.copy()
            n = max(1, int(secs / POLICY_DT))
            for k in range(n):
                env.hold_target = t0 + (target_vec - t0) * smooth((k + 1) / n)
                tick_b()

        def est_tote():
            """(centre, lowest bottom edge, pitch) of the tote in Rack B's frame, from the estimated pelvis pose and the arm encoders (held_tote: the tote is taken to
            move with the hands).  The 5-joint arms cannot level it: over a hip-high shelf it hangs 5-15 deg nose down (the body bows) and its FRONT edge lands first;
            held up at the chest it was nose up and the rear edge did.  Which one it is, is looked at every time: led by the wrong edge the touch goes unnoticed and
            the hands push on for 2 s, the robot off the rack."""
            p, R = env.held_tote()
            T_t = inv(sim_from_est()) @ T_of(R, p)
            front = 1.0 if T_t[2, 0] < 0.0 else -1.0
            edge = T_t[:3, 3] + T_t[:3, :3] @ np.array([front * L.TOTE_HALF[0], 0.0, -L.TOTE_HALF[2]])
            edge[2] -= L.TOTE_HALF[1] * abs(T_t[2, 1])                # its lower corner: the tote also tilts sideways while the body sways
            return to_rack(T_t[:3, 3], st_b), to_rack(edge, st_b), math.asin(np.clip(T_t[2, 0], -1.0, 1.0))

        views = []

        def watch_tote():
            """Every 0.1 s: where the tote sits between the hands, as the depth camera sees its top (tote_perception)."""
            if env.tick % 5 == 0:
                Rp, pp = d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis]
                (Rh, ph), (c_, R_) = env.hands_frame(), env.held_tote()
                seen = tote_from_top(cam.to_pelvis(cam.capture().pts_cam), Rp.T @ (c_ - pp), Rp.T @ R_)      # camera, hands and encoders: all in the pelvis frame
                if seen is not None:
                    views.append((Rh.T @ (pp + Rp @ seen[0] - ph), Rh.T @ Rp @ seen[1]))

        def believe_tote(n=12):
            """Take the tote to sit in the hands as the last `n` views say (median place, mean rotation)."""
            if len(views) >= n // 2:
                u, _, vt = np.linalg.svd(np.mean([R_ for _, R_ in views[-n:]], axis=0))
                c_ = np.median([c_ for c_, _ in views[-n:]], axis=0)
                env.in_hands = (np.array([c_[0], 0.0, c_[2]]), u @ vt)
            return len(views)

        phase("place_raise")
        move_b(env.target_for(np.array(RAISED_REL), 0.0), 4.5)
        seats = []
        for _ in range(int(2.0 / POLICY_DT)):
            tick_b()
            watch_tote()
            seats.append(env.seat())
        # From place_low on both arms are led as a pair around the tote: what the robot remembers of its grip must be what it is NOW, not what it was when the hands closed at
        # Rack A.  With the old memory the tote was turned by 3 deg (up to 6) while it came down, and the heel of the left hand, 21 cm behind the tote's middle, stuck out 1-2 cm:
        # it hit the next tote in 5 of 14 set-downs in slot 0, until 2026-12-25.
        env.note_seat(seats[-ctrl_b.p.avg_ticks:])
        n_seen = believe_tote()

        # Where is the tote's centre relative to the pelvis?  (mean of one gait period; includes the grasp offset from Rack A)
        S = []
        for _ in range(ctrl_b.p.avg_ticks):
            tick_b()
            sp = world_to_station(est_pose(), st_b)
            cen, edge, _ = est_tote()
            S.append((cen[0] - sp[0], cen[1] - sp[1], edge[2] - z_top_b))
        reach_x, off_y, edge_z = (float(v) for v in np.mean(S, axis=0))
        gx = float(np.clip(target_b_rack[0] + PLACE_INSET - reach_x, 0.15, 0.33))
        gy = y_b - float(np.clip(off_y, -0.04, 0.04))
        phase("place_adv", f"tote reach {reach_x:.3f} m, side offset {1000 * off_y:+.0f} mm, lowest edge {1000 * edge_z:+.0f} mm above the board, tote seen {n_seen}x -> pelvis goal ({gx:.3f}, {gy:+.3f})")
        ramp_goal(ctrl_b, (X_CLEAR, y_b), (gx, gy), lambda: (tick_b(), watch_tote()), walk=WALK_FF)
        ok_ticks = 0
        for _ in range(int(6.0 / POLICY_DT)):
            tick_b()
            watch_tote()
            ax, ay, aw = np.mean(ctrl_b.avg.buf, axis=0)
            ok_ticks = ok_ticks + 1 if (abs(ax - gx) < 0.012 and abs(ay - gy) < 0.012 and abs(aw) < 0.04) else 0
            if ok_ticks >= int(0.4 / POLICY_DT):
                break

        log["tote_views"] = believe_tote()
        # after the tote stands, the hands leave by what the tags show; until then this one only listens
        out_trk = RackTracker(st_b, z_top_b, n=ARM_AVG_FRAMES, v=TRACK_OUT, w=math.radians(3.0)) if use_apriltag and TRACK_OUT else None
        trk, eye["track"], tag_note = eye["track"], None, ""             # from here on the hands lead the tote down: nothing may move under them
        if trk is not None:
            target_b_rack[2] = z_top_b + L.TOTE_HALF[2]
            sp_e, sp_t = world_to_station(est_pose(), st_b), world_to_station(env.pose, st_b_true)
            tag_err_b2 = (math.hypot(sp_e[0] - sp_t[0], sp_e[1] - sp_t[1]), abs(math.degrees(wrap(sp_e[2] - sp_t[2]))), abs(z_top_b - z_top_b_true))
            log["tag_err_b2"], log["tag_n_b2"] = tag_err_b2, trk.used
            tag_note = f"{trk.used} pictures of {trk.tried} used on the way in, last {trk.age * 0.1:.1f} s ago: err pos={1000*tag_err_b2[0]:.1f}mm yaw={tag_err_b2[1]:.2f}d z={1000*tag_err_b2[2]:.1f}mm"
        eye["track"] = out_trk
        p_t, R_t = env.held_tote()                                    # truth, for the log only: what the tote slipped in the hands since Rack A
        R_true = d.xmat[env.tote_body].reshape(3, 3)
        log["slip"] = [float(v) for v in R_true.T @ (d.xpos[env.tote_body] - p_t)] + [math.degrees(math.asin(R_true[2, 0]) - math.asin(R_t[2, 0]))]

        # Lower the tote onto its place.  While it hangs in the air it RIDES with the body's sway and the arms only correct where it is on average.  Held still in the world
        # against the sway, sideways above all, it draws the body in 5-10 cm/s or makes it swing +-10 cm (open floor, balance command frozen; without it the body stays within
        # 2 cm for 4 s).  That takes ~1 s to build up, so the hands hold it still only for the last LAND_UP of the way down and until they let go, ~1 s in all.
        # Taking out a THIRD of the sideways sway (RIDE_STILL) does no such harm: the tote swings 3.6 cm instead of 4.2, which is what the hands need between an upright and the
        # next tote, and the body comes in less often (88 paired set-downs: > 6 cm in 5 instead of 21).
        phase("place_low", tag_note)
        load_b, seat = LoadSensor(env), 0
        load_b_box.append(load_b)
        ctrl_b.learn = False
        p0, _, pitch0 = est_tote()
        p0[1] = y_b                                                  # where it is on AVERAGE (gy was chosen for that), not where the gait's sway has it just now (+-3 cm)
        p1 = target_b_rack + np.array([PLACE_INSET, 0.0, -0.01])
        n, w0 = int(LOWER_S / POLICY_DT), []

        def push_x():
            """How hard the hands push the tote into the shelf [N] (joint torques), along the estimated rack axis."""
            return float(load_b.f @ [math.cos(st_b[2]), math.sin(st_b[2]), 0.0])

        def carry_to(p, want, still):
            """One servo step: the hands go where they have to be for the tote's centre to be at `p` (rack frame), turning it towards the pitch `want`.  Without `still` it
            rides with the body's sway.  With it the hands stand still in the world, and along the shelf's depth they do not go for its place but give way to the push they
            feel (the body may move, the tote does not follow it)."""
            how = dict(yield_v=float(np.clip(-push_x() / YIELD_B, -0.15, 0.15))) if still else dict(gain=RIDE_GAIN, still=RIDE_STILL)
            env.servo_held(*rack_ref(st_b, p, want), step_max=SERVO_STEP, **how)

        # The lowest bottom edge is what meets the board first, so its lower corner is what is led: kept up while the tote is levelled over its place and the body backs off,
        # then down at a steady speed.  (Led by its centre, a tote pitched or rolled a little more than planned touched down up to 3 s early and still nose up; the board
        # then could not take the weight over, the hands pushed on the tote and the body fell in 6-13 cm.)
        lag = ctrl_b.p.avg_ticks // 2 + int(V_LAG / POLICY_DT)
        up = max(edge_z, EDGE_UP)
        ffs, landing, share, hang, depth = [], False, 1.0, [], []

        def brake():
            """Command back [m/s] against a body that swings in, from its estimated depth over the last two 0.16 s."""
            depth.append(world_to_station(est_pose(), st_b)[0])
            w = 8
            if not landing or len(depth) < 2 * w:
                return 0.0
            x1, x0 = float(np.mean(depth[-w:])), float(np.mean(depth[-2 * w:-w]))
            return SWING_BRAKE[0] * max(0.0, (x1 - x0) / (w * POLICY_DT) - SWING_BRAKE[2]) + SWING_BRAKE[1] * max(0.0, x1 - ctrl_b.goal.x - SWING_BRAKE[2])

        def back(k):
            return gx - BACK_OFF * smooth(min(1.0, max(0.0, k / (LEVEL_PART * n))))

        for k in range(n + int(1.5 / POLICY_DT)):
            a = (k + 1) / n
            s = smooth(min(1.0, a / LEVEL_PART))
            want_z = max(EDGE_MIN, up + (EDGE_DOWN - up) * max(0.0, a - LEVEL_PART) / (1.0 - LEVEL_PART))
            cen, corner, pitch = est_tote()
            hang.append(max(0.0, -pitch))                                # nose down: it will tip flat about its front edge, which brings its middle this much nearer to the robot
            nose = float(np.mean(hang[-ctrl_b.p.avg_ticks:]))
            tip = L.TOTE_HALF[0] * (1.0 - math.cos(nose)) + L.TOTE_HALF[2] * math.sin(nose)
            body = float(np.mean(ctrl_b.avg.buf, axis=0)[0])
            p_c = np.array([min(p0[0] + (p1[0] + tip - p0[0]) * s, body + REACH_CAP), p0[1] + (p1[1] - p0[1]) * s, cen[2] + z_top_b + want_z - corner[2]])
            if not landing and a > LEVEL_PART and corner[2] - z_top_b < LAND_UP:
                landing = True
                if FREEZE:                                           # at its value of NOW without the gait's ripple: end of a straight line through the last period (their mean is 0.4 s old, 0.05 m/s too weak while the arms reach out)
                    F = np.array(ffs[-ctrl_b.p.avg_ticks:])
                    q = np.arange(len(F)) - (len(F) - 1) / 2
                    ctrl_b.ff_fix = F.mean(axis=0) + (q @ F) / (q @ q) * q[-1]
            carry_to(p_c, pitch0 + (LAND_PITCH - pitch0) * s, still=landing)
            ctrl_b.goal = Goal(back(k - lag), gy, 0.0)
            ctrl_b.v_ff = np.array([(back(k + 1) - back(k)) / POLICY_DT / V_GAIN[0] + STILL_FF * landing - brake(), 0.0, 0.0])
            tick_b()
            ffs.append(ctrl_b.ff_now.copy())
            w0.append(load_b())
            w_full = np.mean(w0[5:25] or w0)
            share += (load_b.raw / w_full - share) * POLICY_DT / TOUCH_LAG
            seat = seat + 1 if landing and share < TOUCH_SHARE and est_tote()[1][2] - z_top_b < TOUCH_UP else 0
            if seat >= 2:                                            # the board carries a part of it
                break
        # Hand the weight over: the hands go on sinking until the board has it, then let go at once.  The balance command is frozen at what it was just before the touch until
        # they do: computed from the arm pose it gets WEAKER as a body that comes in shortens the reach, which lets it come in further.
        phase("lay_flat")
        ctrl_b.goal, ctrl_b.v_ff = Goal(gx - BACK_OFF, gy, 0.0), np.zeros(3)
        hold_b = ctrl_b.ff_fix = (ctrl_b.ff_fix if FREEZE and ctrl_b.ff_fix is not None else np.mean(ffs[-60:-20], axis=0)) + np.array([STILL_FF, 0.0, 0.0])       # one gait period, up to 0.4 s before the touch
        seat = 0
        for _ in range(int(LAY_MAX / POLICY_DT)):
            p_c = np.array([p_c[0], p1[1], max(p_c[2] - SINK * POLICY_DT, min(p_c[2], target_b_rack[2] - 0.015))])       # not below where a tote lying flat has its middle: the hands would slide down its sides onto the board
            carry_to(p_c, 0.0, still=True)
            tick_b()
            load_b()
            share += (load_b.raw / w_full - share) * POLICY_DT / TOUCH_LAG
            ctrl_b.ff_fix = hold_b + float(np.clip(OFF_FF * (1.0 - share), 0.0, 1.0)) * (c_open - hold_b)
            seat = seat + 1 if share < OFF_SHARE else 0
            if seat >= 2:
                break
        log["ff_hand_over"] = [list(map(float, v)) for v in (hold_b, ctrl_b.ff_fix, c_open)]
        hold_b = ctrl_b.ff_fix
        ctrl_b.learn = True
        log["load_at_release"] = float(share)                        # share of the weight still in the hands when they let go (joint torques)
        log["z_at_release"] = float(to_rack(d.xpos[env.tote_body], st_b_true)[2] - L.TOTE_HALF[2] - z_top_b_true)

        def stay_back():
            if ONLY_BACK:
                ctrl_b.goal = Goal(min(ctrl_b.goal.x, float(np.mean(ctrl_b.avg.buf, axis=0)[0])), gy, 0.0)

        phase("release")
        state["holding"] = False
        release(env)
        arm_j = np.array([n_ != "waist_yaw_joint" for n_ in env.hold_names])             # the waist stays straight

        def own_weight():
            """Joint targets that hold the arms where they are (encoders) and carry their weight (arm model), and push on nothing."""
            return d.qpos[env.hold_qadr] + d.qfrc_bias[env.hold_vadr] / env.hold_kp

        n_let = max(1, int(LET_SHARE * GRIP_N / GRIP_RATE / POLICY_DT))
        for k in range(int(GRIP_N / GRIP_RATE / POLICY_DT) + 1):     # the squeeze fades out; the hands go on standing still in the world, or they drag the tote with the body
            carry_to(p_c, 0.0, still=True)
            own = own_weight()
            env.hold_target = np.where(arm_j, own + max(0.0, 1.0 - (k + 1) / n_let) * (env.hold_target - own), env.hold_target)
            r = min(1.0, (k + 1) * POLICY_DT / FF_EASE_S)
            ctrl_b.ff_fix = (1.0 - r) * hold_b + r * c_open
            stay_back()
            tick_b()
        env.hold_target = np.where(arm_j, own_weight(), env.hold_target)       # nothing is left of the push the arm targets had built up against the shelf
        ctrl_b.ff_on = False
        ctrl_b.i[:] = c_open / np.array([ctrl_b.p.ki, ctrl_b.p.ki, ctrl_b.p.kiw])
        if out_trk is not None and out_trk.age < 10:                  # the tags are in view (a picture in the last second): the rack is where they show it
            st_b, z_top_b = out_trk.st, out_trk.z
        else:
            eye["track"] = None
        mid_b = to_rack((inv(sim_from_est()) @ np.append(env.hands_frame()[1], 1.0))[:3], st_b)         # where the hands let go, in Rack B's frame: the tote stays there

        def hands_beside(gap, dz):
            """Hands `gap` off the tote's sides and dz above the grip, as deep in the rack as the pelvis takes them."""
            ref = rack_ref(st_b, mid_b - np.array([0.0, 0.0, GRIP_DZ]))
            dx = float((env.hands_frame()[1] - ref[0]) @ ref[1][:, 0])
            env.servo_pads(dx, -gap, dz, gain=SERVO_GAIN, step_max=OUT_STEP, ref=ref, lead=OUT_LEAD)
            return dx

        phase("open")
        n = int(1.0 / POLICY_DT)
        for k in range(n):
            a_ = smooth((k + 1) / n)
            hands_beside(OPEN_GAP * a_, OUT_UP * a_)
            stay_back()
            tick_b()

        # walk the open hands straight back out instead of pulling the elbows back over the shelf edge
        phase("retract")
        out = dict(dx=0.0)

        def tick_out():
            if out["dx"] > -0.27:                                    # palms still level with the rack (its front is 0.185 m from the middle of the tote left there)
                out["dx"] = hands_beside(OPEN_GAP, OUT_UP)
            tick_b()

        ramp_goal(ctrl_b, tuple(np.mean(ctrl_b.avg.buf, axis=0)[:2]), (X_CLEAR, gy), tick_out)
        for _ in range(int(1.0 / POLICY_DT)):
            tick_b()

        # Evaluate final placement against Rack B's TRUE pose (st_b_true)
        target_b_true_rack = np.array([L.XF + 0.0 + L.TOTE_HALF[0], L.SLOT_Y[slot_b], z_top_b_true + L.TOTE_HALF[2]])
        tote_final_b = to_rack(d.xpos[env.tote_body], st_b_true)
        err_b = tote_final_b - target_b_true_rack
        # against the place the robot chose itself (they differ next to an upright), and the true free width left on both sides of the tote
        err_aim = tote_final_b[:2] - target_b_rack[:2]
        sides = {-1.0: -POST_FACE, 1.0: POST_FACE}
        for l_, _, y_, _ in placed_b:
            if l_ == 1:
                k_ = 1.0 if y_ > tote_final_b[1] else -1.0
                sides[k_] = k_ * min(k_ * sides[k_], k_ * y_ - L.TOTE_HALF[1])
        gaps_b = [abs(sides[k_] - tote_final_b[1]) - L.TOTE_HALF[1] for k_ in (-1.0, 1.0)]
        Rt = d.xmat[env.tote_body].reshape(3, 3)
        tilt = math.degrees(math.acos(np.clip(Rt[2, 2], -1, 1)))
        lat_med = float(np.median(slam_st["lat_ms"])) if slam_st["lat_ms"] else 0.0
        slam_note = f"  FAST-LIO2 med={lat_med:.1f}ms miss={slam_st['missing']}" if use_slam else ""
        loc_med = float(np.median(slam_st["loc_ms"])) if slam_st["loc_ms"] else 0.0
        loc_note = f"  Loc3D fixes={slam_st['loc_fixes']} med={loc_med:.1f}ms max_err={slam_st['max_slam_err_mm']:.0f}mm" if localize else ""
        dyn_note = f"  obs_dyn_clr={log['min_dyn_clear']:.2f}m hits={log['dyn_hits']} yield={log['dyn_yield_s']:.1f}s" if (dynamic or blocked) else ""
        nav_note = f"  nav2_plans={log['nav2_replans']}" if use_nav2 else ""
        phase("done", f"placed at B slot {slot_b}: err=({1000*err_b[0]:+.0f}, {1000*err_b[1]:+.0f}, {1000*err_b[2]:+.0f}) mm, off the aimed place ({1000*err_aim[0]:+.0f}, {1000*err_aim[1]:+.0f}) mm, free beside the tote {1000*gaps_b[0]:.0f} / {1000*gaps_b[1]:.0f} mm, tilt={tilt:.1f} deg, min_clear_b={1000*log['min_rack_clear_b']:+.0f} mm, min_obs_clr={log['min_obs_clear']:.2f} m{dyn_note}{nav_note}{loc_note}{slam_note}")
        log.update(slot_a=slot_a, slot_b=slot_b, y_pick_err=y_pick - pos_a[1], err_b=err_b, err_aim=err_aim, gaps_b=gaps_b, tilt=tilt,
                   tag_err_a=tag_err_a, tag_err_b=tag_err_b, slam_lat_ms=lat_med, slam_missing=slam_st["missing"], t_total=env.t)
        return log
    finally:
        if eye["det"] is not None:
            eye["det"].close()
        if eye["stream"] is not None:
            eye["stream"].close()
        if nav2 is not None:
            nav2.stop()
        if link is not None:
            link.stop()


_w_domain = None


def _batch_init(q):
    """Each worker process owns one ROS domain for its whole life: two trials that overlap in time can never talk to each other."""
    global _w_domain
    _w_domain = q.get()


class ContactMonitor:
    """Independent judge (runs on the simulator's truth, 50 Hz): what did the robot or the carried tote touch that it should not have?
    Allowed: feet on anything flat (floor, slab, elevator cab), tote on a rack board / its own support, tote or robot with each other."""

    def __init__(self, env):
        m = env.m
        self.env, self.hits = env, {}
        nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
        self.bname = [nm(mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
        self.gname = [nm(mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom)]
        root = env.pelvis
        self.robot = {i for i in range(m.nbody) if m.body_rootid[i] == m.body_rootid[root]}
        self.cab = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "elev_cab")

    def floors(self, d):
        """Heights of the surfaces the robot walks on: ground, second floor, elevator cab (all flush where they meet)."""
        return (0.0, L_MS.Z_FLOOR2, float(d.xpos[self.cab][2])) if self.cab >= 0 else (0.0,)

    def __call__(self, env, phase):
        m, d = env.m, env.d
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in self.robot, b2 in self.robot
            t1, t2 = b1 == env.tote_body, b2 == env.tote_body
            if (r1 or t1) == (r2 or t2):                            # both ours, or neither
                continue
            mine, other = (b1, int(c.geom2)) if (r1 or t1) else (b2, int(c.geom1))
            flat = abs(float(c.frame[2])) > 0.7
            on = self.gname[other]
            if "ankle" in self.bname[mine] and (flat or min(abs(float(c.pos[2]) - z) for z in self.floors(d)) < 0.003):
                continue                                            # walking: also on the seam between two flush slabs, where the normal is tilted
            if mine == env.tote_body and flat and ("rack_board" in on or "pick_support" in on):
                continue
            key = (phase, self.bname[mine], on or self.bname[int(m.geom_bodyid[other])])
            f = np.zeros(6)
            mujoco.mj_contactForce(m, d, i, f)
            n, t0, fmax = self.hits.get(key, (0, round(env.t, 1), 0.0))
            self.hits[key] = (n + 1, t0, max(fmax, float(f[0])))     # contact points x ticks, first time, peak normal force of one contact point [N]


def judge(log, hits):
    """(ok, outcome, why, strict): the verdict of a finished run against the truth.  ok = the tote stands flat on the shelf, in a slot that really was free,
    x -5..+14 cm and |y| < 8 cm from the place the robot aimed at (the tolerance of the 2026-12-22 batch; the aimed place is the slot's centre at the front edge, or
    next to an upright the middle of the free gap, still inside the slot), or the robot correctly reported that no slot was free.  strict = the 3 cm of Steps 1-5
    in both axes.  Until 2026-12-25 y was judged from the slot's centre in the outer slots too; `err_b` still is."""
    occ = set(log["truth_b_occupied"])
    free = [s for s in range(4) if s not in occ]
    if log.get("outcome") == "rack_b_full":
        return (True, "full_reported", "", None) if not free else (False, "wrong_abort", f"reported a full rack but slots {free} are free", None)
    (ex, ey), ez = (float(v) for v in log["err_aim"]), float(log["err_b"][2])
    err = f"off the aimed place ({1000 * ex:+.0f},{1000 * ey:+.0f},{1000 * ez:+.0f}) mm tilt={log['tilt']:.1f}d"
    if int(log["slot_b"]) in occ:
        return False, "wrong_slot", f"slot {log['slot_b']} was occupied; {err}", False
    if not (abs(ez) < 0.015 and log["tilt"] < 6.0):
        return False, "not_on_shelf", err, False
    if not (-0.05 < ex < 0.14 and abs(ey) < 0.08):
        return False, "off_slot", err, False
    return True, "placed", "", bool(abs(ex) < 0.03 and abs(ey) < 0.03)


def batch_trial(args):
    import contextlib
    import traceback
    idx, slot_a, dy, shift_b, scene, opts, log_dir, actor_seed, mu = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = dict(idx=idx, scene=scene, slot_a=slot_a, dy=dy, shift_b=list(shift_b), opts=opts, actor_seed=actor_seed, ok=False, outcome="error", why="", tries=0, strict=None)
    t0 = time.time()
    path = Path(log_dir) / f"trial_{idx:02d}.log"
    with open(path, "w", buffering=1) as f, contextlib.redirect_stdout(f):
        for attempt in range(3):
            out["tries"] = attempt + 1
            env = make_env(scene)                                     # a fresh simulation for every try: nothing carries over between trials
            mon, box = ContactMonitor(env), {}
            try:
                log = run_mission(slot_a=slot_a, dy=dy, recess_a=0.0, seed=100 + idx, verbose=True, env=env, use_apriltag=True, shift_b=shift_b,
                                  domain_id=_w_domain, scene=scene, on_tick=mon, on_log=lambda l: box.update(log=l), actor_seed=actor_seed, mu=mu, **opts)
                out["ok"], out["outcome"], out["why"], out["strict"] = judge(log, mon.hits)
            except RuntimeError as e:
                log = box.get("log")
                # only a stack that never came up is retried (and counted in `tries`); anything that happens to the robot is a result
                if ("did not initialize within" in str(e) or "did not reach ACTIVE" in str(e) or "exited early" in str(e)) and attempt < 2:
                    print("RETRY:", e)
                    continue
                out["outcome"], out["why"] = next((w for w in ("fell", "dropped") if str(e).startswith(w)), "stopped"), str(e)
            except Exception as e:                                    # a bug must not take the other trials down
                log = box.get("log")
                out["outcome"], out["why"] = "error", f"{type(e).__name__}: {e}"
                traceback.print_exc(file=f)
            break
        if log is not None:
            for k in ("mu", "min_grip_n", "max_arm_tau", "tau_sat_s", "load_at_release", "z_at_release", "min_obs_clear", "min_dyn_clear", "min_rack_clear_b", "dyn_hits", "dyn_yield_s", "nav2_replans", "tilt", "slam_lat_ms", "t_total", "slot_b", "y_pick_err", "max_in_b", "room_a", "open_a", "grip_shift"):
                if log.get(k) is not None and np.isfinite(float(log[k])):
                    out[k] = float(log[k])
            for k in ("err_b", "err_aim", "gaps_b", "tag_err_a", "tag_err_b", "tag_err_b2", "slip"):
                if log.get(k) is not None:
                    out[k] = [float(v) for v in log[k]]
            out["truth_b_occupied"] = log["truth_b_occupied"]
            for k in ("loc_err", "set_down", "guard"):                # localization error per lidar frame (to replay with --loc-err), the set-down tick by tick, robot and mover
                if len(log[k]):
                    np.save(Path(log_dir) / f"trial_{idx:02d}_{k}.npy", np.array(log[k], np.float32))
            out["events"] = [[t, n] for t, n, _ in log["events"]]
        H = [[*k, n, t, round(fm, 1)] for k, (n, t, fm) in mon.hits.items()]
        out["rack_touch"] = [h for h in H if "rack_" in h[2]]         # working at a rack: reported (which part, how hard), not a failure by itself
        out["hits"] = [h for h in H if "rack_" not in h[2]]           # walls, doors, elevator, crates, people, machines, shelf totes: a failure
        if out["ok"] and out["hits"]:
            out["ok"], out["why"] = False, "touched " + ", ".join(sorted({f"{h[2]} ({h[1]}, {h[0]})" for h in out["hits"]}))[:200]
            out["outcome"] = "contact"
        out["wall_s"] = time.time() - t0
        print("VERDICT", {k: v for k, v in out.items() if k != "events"})
    return out


def tag_report(rows):
    """What the D435 read of the rack's tags in every phase at a rack: lines of text from log["tags"]."""
    out = ["  AprilTag trong tầm nhìn của D435 (trung bình số tag đọc được; % ảnh đủ tin để định vị kệ):"]
    names = [("look_a", "nhìn kệ A"), ("pick_dock", "tiến tới kệ A"), ("pick_adv", "vào sát kệ A"), ("look_b", "nhìn kệ B, đang bê thùng"), ("tag_lock_b", "khóa kệ B"),
             ("place_dock", "tiến tới kệ B, đang bê thùng"), ("place_adv", "đưa thùng vào kệ B"), ("place_low", "hạ thùng")]
    for ph, vn in names:
        R = np.array([q[2:] for q in rows if q[1] == ph], float)
        if len(R):
            out.append(f"    {vn:30s} mép trước {R[:, 0].mean():.1f}/4   lưng kệ {R[:, 1].mean():.1f}/8   dùng được {100 * R[:, 2].mean():3.0f}%  ({len(R)} ảnh)")
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    q = k / n
    c, h = (q + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def summarize_batch(rows, wall_s=None):
    n, n_ok = len(rows), sum(r["ok"] for r in rows)
    lo, hi = wilson(n_ok, n)
    print(f"\nSUMMARY [{rows[0]['scene']}]: {n_ok}/{n} ({100 * n_ok / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%) succeeded" + (f" in {wall_s:.0f} s" if wall_s else ""))
    from collections import Counter
    print("  outcomes:", dict(Counter(r["outcome"] for r in rows)), "  first try:", sum(r["tries"] == 1 for r in rows), f"/ {n}")
    pl = [r for r in rows if r.get("err_b") is not None]
    if pl:
        E = np.array([r["err_b"] for r in pl]) * 1000
        A_ = np.array([r["err_aim"] for r in pl]) * 1000
        print(f"  tote vs aimed place [mm] ({len(pl)} placed): x {A_[:, 0].mean():+.0f}+-{A_[:, 0].std():.0f} (max |x| {abs(A_[:, 0]).max():.0f}), y {A_[:, 1].mean():+.0f}+-{A_[:, 1].std():.0f} (max |y| {abs(A_[:, 1]).max():.0f}); "
              f"within 3 cm in x and y: {sum(bool(r['strict']) for r in pl)}/{len(pl)}; least free width beside a tote {1000 * min(min(r['gaps_b']) for r in pl):.0f} mm")
        print(f"  tote vs slot centre [mm]: x {E[:, 0].mean():+.0f}+-{E[:, 0].std():.0f} (max |x| {abs(E[:, 0]).max():.0f}), y {E[:, 1].mean():+.0f}+-{E[:, 1].std():.0f} (max |y| {abs(E[:, 1]).max():.0f}); "
              f"within 3 cm in x and y: {int((abs(E[:, :2]).max(axis=1) < 30).sum())}/{len(pl)}")
    for key, lab, sc in (("min_obs_clear", "closest pelvis-to-obstacle distance [m]", 1), ("t_total", "mission time [s sim]", 1), ("nav2_replans", "Nav2 plans", 1), ("slam_lat_ms", "FAST-LIO2 latency [ms]", 1)):
        v = [r[key] * sc for r in rows if key in r]
        if v:
            print(f"  {lab}: median {np.median(v):.2f}, min {min(v):.2f}, max {max(v):.2f}")
    touch = {}
    for r in rows:
        for part, lab in ((lambda h: h[1] == "carry_tote", "tote"), (lambda h: h[1] != "carry_tote", "arms / body")):
            F = [h[5] for h in r.get("rack_touch", []) if part(h)]
            if F:
                touch.setdefault(lab, []).append(max(F))
    for lab, F in touch.items():
        print(f"  {lab} touched a rack in {len(F)}/{n} runs; peak force of one contact point: median {np.median(F):.0f} N, max {max(F):.0f} N")
    for r in rows:
        if not r["ok"]:
            print(f"  #{r['idx']:2d} {r['outcome']}: {r['why']}")


def run_batch(n, workers, use_slam, out_prefix, base_domain=40, scene="warehouse", nav2=False, localize=False, blocked=False, dynamic=False, only=None, vary_actors=False, mu=None, loc_err=None, stop_before=None, from_b=False):
    import json
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rng = np.random.default_rng(42)
    opts = dict(use_slam=use_slam or localize, use_nav2=nav2, localize=localize, blocked=blocked, dynamic=dynamic)
    if stop_before:
        opts["stop_before"] = stop_before
    if from_b:
        opts["from_b"] = True
    out_prefix = out_prefix or str(RES / f"arms_batch_{scene}")
    log_dir = Path(out_prefix + "_trials")
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i in range(n):
        slot_a = int(rng.integers(1, 3))
        dy = float(rng.uniform(-0.03, 0.03))
        sh = (float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-5.0, 5.0)))
        jobs.append((i, slot_a, dy, sh, scene, opts, str(log_dir), 1000 + i if vary_actors else None,
                     None if not mu else float(mu[0]) if len(mu) == 1 else float(np.random.default_rng(2000 + i).uniform(*mu))))
    if loc_err:                                                       # replay recorded localization errors instead of running FAST-LIO2
        files = sorted(str(f) for f in Path(loc_err).glob("*_loc_err.npy"))
        jobs = [(*j[:5], dict(j[5], loc_err=files[j[0] % len(files)]), *j[6:]) for j in jobs]
    if only:                                                          # some trials of the same draw of n, unchanged
        jobs = [j for j in jobs if j[0] in set(only)]
        n = len(jobs)
    if nav2 or localize:                                              # make the maps once, before the workers race for them
        from nav2_maps import MAPS_DIR, generate_all
        if not (MAPS_DIR / (SCENES[scene]["map_f1"])).exists():
            generate_all()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    for k in range(workers):
        q.put(base_domain + k)
    t0, rows = time.time(), []
    print(f"Running {n} end-to-end trials [{scene}] {opts}, {workers} workers, started {time.strftime('%H:%M:%S')}; one log per trial in {log_dir}", flush=True)
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_batch_init, initargs=(q,)) as ex:
        futs = [ex.submit(batch_trial, j) for j in jobs]
        for k, fu in enumerate(as_completed(futs), 1):
            r = fu.result()
            rows.append(r)
            el = time.time() - t0
            sh = r["shift_b"]
            det = f"  slot {r['slot_b']:.0f} err={[round(1000 * v) for v in r['err_aim']]} mm" if r.get("err_aim") else ""
            print(f"[{k:2d}/{n}] {el:5.0f} s (ETA {el * (n - k) / k / 60:4.1f} min)  #{r['idx']:2d} slotA={r['slot_a']} dy={r['dy']:+.2f} rackB=({sh[0]:+.2f},{sh[1]:+.2f},{sh[2]:+.1f}d) "
                  f"{'OK  ' if r['ok'] else 'FAIL'} {r['outcome']}{det}  {r['why']}" + (f"  tries {r['tries']}" if r["tries"] > 1 else ""), flush=True)
            json.dump(sorted(rows, key=lambda q_: q_["idx"]), open(out_prefix + ".json", "w"), indent=1)      # after every trial: an interrupted batch keeps its results
    summarize_batch(sorted(rows, key=lambda q_: q_["idx"]), time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=tuple(SCENES), default="warehouse",
                    help="warehouse | multiroom | multistory (2-story warehouse with working Freight Elevator)")
    ap.add_argument("--dynamic", action="store_true", help="enable moving warehouse worker + rolling cart obstacles")
    ap.add_argument("--from-b", action="store_true", help="with --batch, without --slam: every trial begins in front of Rack B with the tote in the hands (to tune the set-down: ~3x faster; not a mission)")
    ap.add_argument("--stop-before", default=None, metavar="PHASE", help="with --batch: end every trial when this phase would begin (e.g. elev_open1: only the walk on floor 1)")
    ap.add_argument("--vary-actors", action="store_true", help="with --batch --dynamic: random speed (0.35-0.9 m/s), stand (1-8 s) and phase of the worker and the cart in every trial")
    ap.add_argument("--actor-seed", type=int, default=None, help="the same for a single run: trial i of a batch has seed 1000 + i")
    ap.add_argument("--mu", type=float, nargs="+", default=None, help="friction of the fingertips on the tote (default 0.6); with --batch two numbers = a random value between them in every trial")
    ap.add_argument("--no-avoid", action="store_true", help="disable reactive LiDAR avoidance (for A/B test with --dynamic)")
    ap.add_argument("--nav2", action="store_true", help="use REAL ROS 2 Humble Nav2 stack (map_server + costmap_2d + Navfn A* + RotationShim + RPP + BT) for travel")
    ap.add_argument("--blocked", action="store_true", help="drop unmapped crate blockades right on the nominal aisle (NOT in static map) to prove live Nav2 costmap detour replanning")
    ap.add_argument("--localize", action="store_true", help="FAST_LIO_LOCALIZATION mode: load pre-built per-floor .pcd maps and run 1 Hz 3D ICP scan-to-map drift correction")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--only", type=int, nargs="+", default=None, help="with --batch: run only these trial numbers of the draw of --n")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--loc-err", default=None, metavar="DIR", help="with --batch, without --slam: replay the localization errors recorded by an earlier FAST-LIO2 batch (its *_trials directory); needs no ROS, ~10x faster")
    ap.add_argument("--out", default=None)
    ap.add_argument("--slot-a", type=int, default=2)
    ap.add_argument("--dy", type=float, default=0.02)
    ap.add_argument("--recess", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--slam", action="store_true", help="run real FAST-LIO2 SLAM (requires ROS 2 Humble sourced)")
    ap.add_argument("--rviz", action="store_true", help="launch RViz alongside MuJoCo to view the live 3D FAST-LIO2 map (implies --slam)")
    ap.add_argument("--domain", type=int, default=77, help="ROS_DOMAIN_ID for FAST-LIO2 / RViz")
    ap.add_argument("--no-apriltag", action="store_true", help="use nominal Rack poses instead of AprilTag")
    ap.add_argument("--shift-b", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DYAW_DEG"),
                    help="perturb Rack B true pose from map (m, m, deg)")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--cam", choices=("track", "top"), default="track")
    ap.add_argument("--countdown", type=int, default=3)
    a = ap.parse_args()
    if a.batch:
        return run_batch(a.n, a.workers, a.slam, a.out, base_domain=a.domain, scene=a.scene, nav2=a.nav2, localize=a.localize, blocked=a.blocked, dynamic=a.dynamic, only=a.only, vary_actors=a.vary_actors, mu=a.mu, loc_err=a.loc_err, stop_before=a.stop_before, from_b=a.from_b)
    if a.rviz or a.localize:
        a.slam = True
    if not a.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")

    rviz = None
    if a.rviz:
        from fastlio_bridge import clean_shm_ports
        clean_shm_ports(a.domain)
        os.environ["ROS_DOMAIN_ID"] = str(a.domain)
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        rviz = subprocess.Popen([RVIZ_BIN, "-d", str(write_rviz_cfg(a.scene, with_nav2=a.nav2, with_localize=a.localize))], env=os.environ.copy(),
                                stdout=open(RES / "arms_view_rviz.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)

    env = make_env(a.scene)
    viewer = None
    on_tick = None
    if a.viewer:
        from mujoco import viewer as mjviewer
        m = env.m
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("wh_wall_") or name.startswith("dec_dado_"):
                m.geom_rgba[g, 3] = 0.14
            elif name.startswith("wh_shaft_"):
                m.geom_rgba[g, 3] = 0.16
            elif name.startswith("elev_cab_"):
                m.geom_rgba[g, 3] = 0.42
            elif name.startswith("wh_part_") or name.startswith("f2_part_"):
                m.geom_rgba[g, 3] = 0.62
            elif name == "wh_ceiling":
                m.geom_rgba[g, 3] = 0.04
        threads_before = set(threading.enumerate())
        viewer = mjviewer.launch_passive(m, env.d, show_left_ui=not a.rviz, show_right_ui=not a.rviz)        # beside RViz there is no room for its panels: Tab / Shift+Tab brings them back
        viewer_threads = [t for t in threading.enumerate() if t not in threads_before]
        if a.rviz:
            place_window("MuJoCo", RVIZ_W + 80, 1920 - RVIZ_W - 85, 940)     # 70 px: the desktop's own bar on the left
        sc = SCENES[a.scene]
        with viewer.lock():
            if a.cam == "track":
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = env.pelvis
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 3.2, 130, -22
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = sc["top_look"]
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = sc["top_dist"], 90, -85
        for i in range(a.countdown, 0, -1):
            print(f"  bắt đầu sau {i} s ...", flush=True)
            time.sleep(1)
        t_wall0 = [None]

        def on_tick(e, ph):
            if not viewer.is_running():
                return
            if t_wall0[0] is None:
                t_wall0[0] = time.time() - e.t / a.speed
            viewer.sync()
            rem = t_wall0[0] + e.t / a.speed - time.time()
            if rem > 0:
                time.sleep(rem)

    box = {}
    try:
        run_mission(a.slot_a, a.dy, a.recess, a.seed, verbose=True, on_tick=on_tick, env=env, on_log=lambda l: box.update(log=l),
                    use_apriltag=not a.no_apriltag, shift_b=tuple(a.shift_b),
                    use_slam=a.slam, domain_id=a.domain, publish_rviz=a.rviz, scene=a.scene,
                    dynamic=a.dynamic, avoid=not a.no_avoid, use_nav2=a.nav2, blocked=a.blocked,
                    localize=a.localize, actor_seed=a.actor_seed, mu=a.mu[0] if a.mu else None)
    except (RuntimeError, KeyboardInterrupt) as e:
        print("  STOPPED:", e)
    finally:
        if box.get("log", {}).get("tags"):
            print("\n".join(tag_report(box["log"]["tags"])), flush=True)
        if viewer is not None:
            print("  xong — giữ cửa sổ mở 5 s (hoặc tự đóng) ...", flush=True)
            for _ in range(50):
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(0.1)
            viewer.close()
            # close() only asks the render thread to stop; exiting while it still draws crashes in GLFW
            for t in viewer_threads:
                t.join(timeout=5.0)
        if rviz is not None:
            try:
                os.killpg(rviz.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            from fastlio_bridge import clean_shm_ports
            clean_shm_ports(a.domain)


if __name__ == "__main__":
    main()
