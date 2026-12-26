#!/usr/bin/env python3
"""Step 5: the tote run with eyes.  The robot is told WHAT to do (take the tote from chest-level slot s of rack A; put it into a free
chest-level slot of rack B) but not where the tote is or which slot is free: it looks.

    ... approach the rack to a look pose 1.5 m from the beams (the ICP locks on the way) -> stand and look for 2 s ->
        decide from what the sensors saw -> dock at the decided pose (centred on the tote / on the free slot) -> hold, pick or place

What is real: the sensors (Mid-360 rays and/or D435 depth rays against the scene's geometry, with noise), the pose they are placed with (the
ICP estimate of the FAST-LIO + ICP chain of Step 4, re-anchored at A), the decision logic, and the tote: a box in the scene that the lidar
and the camera see, that slides off its shelf to the robot's chest and from there into the chosen slot (no jump, no disappearing).
What is still symbolic: the robot has no controllable arms (the model's arms are fixed meshes), so the tote's trip is scripted; the robot's
3 kg is the same payload as in Step 4.

Cells (sensor):  none    blind: nominal slots, as a robot without eyes would do
                 oracle  decisions from the true shelf contents (the upper bound of any perception)
                 lidar   the head Mid-360           d435_urdf  the D435 where the URDF mounts it (47.6 deg down)
                 d435_20 a D435 pitched 20 deg down (a different mount)       lidar+d435_20  both
Outcome per trial: did it do the right thing?  Pick: dock on the tote (<= 3 cm) or, if the tote is not there, abort.  Place: a slot that is
really free and a tote that really fits, or abort if there is no free slot (or none it can see).

Usage (ROS sourced):
  venv/bin/python sim/vision_mission.py --n 20 --workers 10 --out sim/results/vision > sim/results/vision_run.log 2>&1
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import layout
import lio_experiment as le
from depth_camera import CameraSpec, DepthCamera
from dock_domain import DockController, Goal, Params, body_error, wrap, window_stats
from dock_env import G1Env, POLICY_DT, TOTE_HALF as PAYLOAD_HALF, TOTE_POS
from dock_experiment import EVAL_SEED, TOL_POS, TOL_YAW, wilson
from fastlio_bridge import FastLioLost, LioFeed
from icp_domain import TrackerParams, inv, make_T, perturb_planar, planar_pose
from lidar_model import FrameCaster
from lio_domain import StationAlignment
from mission_domain import GridMap, Mission, MissionParams, footprint_distance
from shelf_perception import ShelfObserver, check_pick, choose_place
from station import StationScene
from station_sensor import LocalizerParams, StationLocalizer, teach_reference

SCENE = "scene_vision.xml"
STATIONS = layout.STATIONS
T_STAND, T_TOTAL = 3.0, 420.0
LEVEL = 1                                          # chest height: where both the pick and the place happen
P_MISSING = 0.15                                   # the order asks for a tote that is not on the shelf
P_OCCUPIED_B = 0.55                                # chest-level slots of rack B that are already taken
NOMINAL_PLACE_SLOT = 1                             # where a blind robot would put the tote
RAMP_S = 2.0                                       # the tote's trip between shelf and chest, and the payload change
STATION_OF_PHASE = {"approach_a": "A", "look_a": "A", "decide_a": "A", "dock_a": "A", "hold_a": "A", "load": "A", "leave_a": "A",
                    "approach_b": "B", "look_b": "B", "decide_b": "B", "dock_b": "B", "hold_b": "B", "unload": "B"}
SENSORS = ("none", "oracle", "lidar", "d435_urdf", "d435_20", "lidar+d435_20")
CAMERA_SPEC = {"d435_urdf": CameraSpec(), "d435_20": CameraSpec().with_pitch_deg(20.0)}
deg = math.radians

_ctx = None
TICK_CB = None           # called after every 50 Hz tick with a dict of the trial state (vision_live.py draws from it)


def ctx():
    global _ctx
    if _ctx is None:
        import mujoco
        env = G1Env(SCENE)
        m = env.m
        obst = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("wh_")}
        mocap = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mission_tote")])
        _ctx = dict(env=env, A=StationScene(m), B=StationScene(m, "b_"), obst=obst, mocap=mocap, ff={},
                    gm=GridMap(layout.ROOM, layout.footprints(), res=0.1, inflate=0.8), cams={})
    return _ctx


def payload_ff(kg):
    """The integral term of the pi_avg servo while carrying kg (see mission_experiment.payload_ff), learned in this scene's env."""
    c = ctx()
    env = c["env"]
    if kg not in c["ff"]:
        env.reset(0.0, 0.0, 0.0, tote_kg=kg)
        ctrl = DockController(Goal(0, 0, 0), "pi_avg", Params(), dt=POLICY_DT)
        hist = []
        for k in range(int(round(60.0 / POLICY_DT))):
            env.step(ctrl.step(env.pose))
            if k * POLICY_DT > 55.0:
                hist.append(ctrl.i.copy())
        c["ff"][kg] = tuple(float(v) for v in np.mean(hist, axis=0))
    return c["ff"][kg]


def camera(sensor, seed):
    c = ctx()
    key = (sensor, seed)
    if key not in c["cams"]:
        c["cams"][key] = DepthCamera(c["env"].m, c["env"].d, c["env"].pelvis, CAMERA_SPEC[sensor], seed=seed)
    return c["cams"][key]


# ---------------------------------------------------------------------------------------------- geometry helpers --
def to_rack(P, pose):
    """World points -> the rack frame of a station (x toward the rack, y along it, z up; origin at the dock goal)."""
    x, y, yaw = pose
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return (np.asarray(P) - np.array([x, y, 0.0])) @ R


def rack_to_world(p, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * p[0] - s * p[1], y + s * p[0] + c * p[1], p[2]])


def tote_center(y, recess, level=LEVEL, half=layout.TOTE_HALF):
    """Centre of a tote in the rack frame: its front at XF + recess, resting on the shelf board."""
    return np.array([layout.XF + recess + half[0], y, layout.BEAM_Z[level] + 0.045 + half[2]])


def nlerp(q0, q1, s):
    q1 = q1 if np.dot(q0, q1) >= 0 else -q1
    q = (1 - s) * q0 + s * q1
    return q / np.linalg.norm(q)


class ToteAnimator:
    """The mission tote (a mocap body the lidar and the camera see): on its shelf, sliding to the robot's chest, carried, sliding into a slot."""

    def __init__(self, env, mocap_id, ramp_ticks):
        self.env, self.id, self.n = env, mocap_id, ramp_ticks
        self.mode, self.k0 = "parked", 0
        self.p0 = self.q0 = self.p1 = self.q1 = None
        self.park()

    def park(self):
        self.env.d.mocap_pos[self.id] = (0.0, 0.0, -3.0)

    def carry_pose(self):
        d, e = self.env.d, self.env
        return d.xpos[e.pelvis] + d.xmat[e.pelvis].reshape(3, 3) @ np.asarray(TOTE_POS), d.xquat[e.pelvis].copy()

    def begin_pick(self, k, p_shelf, q_shelf=(1.0, 0.0, 0.0, 0.0)):
        self.mode, self.k0, self.p0, self.q0 = "to_carry", k, np.asarray(p_shelf, float), np.asarray(q_shelf, float)

    def begin_place(self, k, p_slot, q_slot):
        self.mode, self.k0 = "to_slot", k
        self.p0, self.q0 = self.carry_pose()
        self.p1, self.q1 = np.asarray(p_slot, float), np.asarray(q_slot, float)

    def update(self, k):
        d = self.env.d
        if self.mode == "parked":
            return
        if self.mode in ("to_carry", "to_slot"):
            s = min(1.0, (k - self.k0) / max(self.n, 1))
            s = s * s * (3 - 2 * s)
            if self.mode == "to_carry":
                p1, q1 = self.carry_pose()
                lift = 0.0
            else:
                p1, q1, lift = self.p1, self.q1, 0.0
            d.mocap_pos[self.id] = (1 - s) * self.p0 + s * p1 + np.array([0.0, 0.0, 0.04 * math.sin(math.pi * s)])
            d.mocap_quat[self.id] = nlerp(self.q0, q1, s)
            if s >= 1.0:
                self.mode = "carried" if self.mode == "to_carry" else "placed"
        elif self.mode == "carried":
            d.mocap_pos[self.id], d.mocap_quat[self.id] = self.carry_pose()


# ---------------------------------------------------------------------------------------------- the trial ---------
def vision_trial(args):
    """As lio_experiment.lio_trial: if FAST-LIO never answers at the start, run again (up to 3 times)."""
    for attempt in range(3):
        try:
            out = _vision_trial(args)
            out["tries"] = attempt + 1
            return out
        except le.FastLioNoStart:
            continue
    sensor, kg, idx, seed_base, kw = args
    return dict(sensor=sensor, kg=kg, idx=idx, kw=kw, outcome="lio_lost", success=False, correct=False, delivered=False, tries=3, t_total=0.0,
                a_result="not_reached", b_result="not_reached")


def _vision_trial(args):
    """args = (sensor, kg, idx, seed_base, kw).  kw: eps_pos, eps_yaw_deg (alignment error), gate, anchor, ff."""
    import mujoco
    sensor, kg, idx, seed_base, kw = args
    c = ctx()
    env, A, B, gm, fps, obst, mocap = c["env"], c["A"], c["B"], c["gm"], layout.footprints(), c["obst"], c["mocap"]
    rng = np.random.default_rng(seed_base + idx)
    x, y, psi, r0 = le.start_pose(rng)
    eps_rng = np.random.default_rng(seed_base + idx + 4321)
    ang, sgn = eps_rng.uniform(0.0, 2 * math.pi), eps_rng.choice((-1.0, 1.0))
    ep, ey = kw.get("eps_pos", 0.03), kw.get("eps_yaw_deg", 1.0)
    eps = (ep * math.cos(ang), ep * math.sin(ang), sgn * deg(ey))
    ff = payload_ff(kg) if kw.get("ff", True) else None
    refA = teach_reference(env, A, "bare")                                  # (teaching resets the env: before the trial)
    refs = {"A": refA, "B": refA.transformed(make_T(*STATIONS["B"][:2], 0.0, STATIONS["B"][2]))}

    # ---- the scenario: what the order says, and what is really on the shelves
    sr = np.random.default_rng(seed_base + idx + 77)
    s_pick = int(sr.integers(0, 4))
    missing = bool(sr.random() < P_MISSING)
    taken_b = [bool(sr.random() < P_OCCUPIED_B) for _ in range(4)]
    placed = {"A": A.apply("clutter", np.random.default_rng(seed_base + idx + 1), fill=0.55, recess=layout.RECESS, jitter_forced=True,
                           force_on=[] if missing else [(LEVEL, s_pick)], force_off=[(LEVEL, s_pick)] if missing else []),
              "B": B.apply("clutter", np.random.default_rng(seed_base + idx + 2), fill=0.55, recess=layout.RECESS, jitter_forced=True,
                           force_on=[(LEVEL, s) for s in range(4) if taken_b[s]], force_off=[(LEVEL, s) for s in range(4) if not taken_b[s]])}
    truth = {n: {(l, s): (yy, rr) for l, s, yy, rr in placed[n]} for n in "AB"}
    free_b_truth = [s for s in range(4) if (LEVEL, s) not in truth["B"]]

    e = env.reset(x, y, psi, tote_kg=0.0)
    d, m = env.d, env.m
    anim = ToteAnimator(env, mocap, int(round(RAMP_S / POLICY_DT)))
    mujoco.mj_forward(m, d)
    sid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360")
    sid_i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
    T_WP = le.T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
    T_LP = inv(le.T_of(d.site_xmat[sid_l].reshape(3, 3), d.site_xpos[sid_l])) @ T_WP
    T_PI = inv(T_WP) @ le.T_of(d.site_xmat[sid_i].reshape(3, 3), d.site_xpos[sid_i])

    use_lidar = sensor in ("lidar", "lidar+d435_20")
    cams = [camera(sn, seed_base + idx + 31) for sn in ("d435_urdf",) if sensor == "d435_urdf"] + \
           [camera(sn, seed_base + idx + 32) for sn in ("d435_20",) if sensor in ("d435_20", "lidar+d435_20")]
    st = dict(pending=[], latest=None, missing=0, lat=[], err_log=[], pairs=[], active=None, phase="stand", look=None, observer=None, n_look_frames={"A": 0, "B": 0})
    align = StationAlignment(T_PI)
    tp = TrackerParams(deskew="none", predict="hold", hint_gate_pos=kw.get("gate", 0.15))
    loc = {n: StationLocalizer(env, refs[n], LocalizerParams(tracker=tp, use_hint=True), seed=seed_base + idx + (3 if n == "A" else 7)) for n in "AB"}
    link = le.get_link()
    link.start()
    caster = FrameCaster(m, d, seed=seed_base + idx + 9)

    def observe(n, frame):
        """Add this frame's depth rays (the lidar's and the cameras') to the observer, placed with the ICP's pose estimate."""
        T_est = loc[n].tracker.T                                           # lidar -> world at the end of this frame (ICP)
        obs, pose = st["observer"], STATIONS[n]
        if use_lidar:
            Ts = frame.Ts
            rel = np.stack([inv(Ts[-1]) @ T for T in Ts])                  # slice -> end of frame: the IMU-measured motion within the scan
            p_end = np.einsum("nij,nj->ni", rel[frame.sub, :3, :3], frame.pts) + rel[frame.sub, :3, 3]
            Pw = p_end @ T_est[:3, :3].T + T_est[:3, 3]
            Pr = to_rack(Pw, pose)
            keep = (Pr[:, 0] > 0.3) & (Pr[:, 0] < 2.2) & (np.abs(Pr[:, 1]) < 2.2) & (Pr[:, 2] > 0.2) & (Pr[:, 2] < 2.6)
            obs.add(to_rack(T_est[:3, 3][None], pose)[0], Pr[keep])
        for cam in cams:
            fr = cam.capture()                                             # the camera's own frame: true rays, placed with the estimate
            Tp = T_est @ T_LP                                              # pelvis -> world, estimated
            origin = Tp[:3, :3] @ cam.p_pc + Tp[:3, 3]
            obs.add(to_rack(origin[None], pose)[0], to_rack(cam.to_world(fr.pts_cam, Tp), pose))
        st["n_look_frames"][n] += 1

    def on_frame(frame, T_odom, lat):
        if T_odom is None:
            st["missing"] += 1
            return
        T_true = frame.Ts[-1] @ T_LP
        if not align.ready:
            if frame.t_end < T_STAND:
                return
            align.initialize(perturb_planar(T_true, *eps), T_odom)
        pose = planar_pose(align.pelvis(T_odom))
        st["pending"].append((math.ceil(round((frame.t_end + le.LIO_LATENCY_S) / POLICY_DT, 6)), pose))
        if lat is not None:
            st["lat"].append(lat)
        tru = planar_pose(T_true)
        st["err_log"].append((frame.t_end, pose[0] - tru[0], pose[1] - tru[1], wrap(pose[2] - tru[2]), tru[0], tru[1], st["phase"]))
        n = st["active"]
        if n is not None and loc[n].active:
            loc[n].feed(frame)
            last = loc[n].log[-1]
            if last["ok"] and not last["gated"] and loc[n].n_valid >= 3:
                st["pairs"].append((frame.t_end, n, last["est"], pose))
                if st["look"] == n and st["observer"] is not None:
                    observe(n, frame)

    feed = LioFeed(caster, link, on_frame)
    P = MissionParams(kg=kg, ff=ff, t_stand=T_STAND, look=True, ramp_s=RAMP_S, settle_min_s=3.0)
    mission = Mission(STATIONS, gm, layout.pre_dock("B"), P, POLICY_DT)
    n_total = int(T_TOTAL / POLICY_DT)
    poses, meas_hist, truth_xy, true_pelvis_rack = [], [], [], []
    ev_t, locked, handover, collided, kg_now = {}, {"A": False, "B": False}, {}, None, 0.0
    anchor_info, diverged, decision, perceived = None, False, {}, {}
    debug = {}
    out = None

    def decide(name):
        obs = st["observer"].result() if st["observer"] is not None else None
        perceived[name] = None if obs is None else {f"{l}_{s}": o.state for (l, s), o in obs.items()}
        tr = truth[name]
        if name == "A":
            if sensor == "none":
                return ("dock", layout.SLOT_Y[s_pick], "nominal slot")
            if sensor == "oracle":
                return ("dock", tr[(LEVEL, s_pick)][0], "truth") if (LEVEL, s_pick) in tr else ("abort", "tote missing", "truth")
            pr = check_pick(obs, LEVEL, s_pick)
            debug["face_a"] = obs[(LEVEL, s_pick)].face
            st["observer"].face(LEVEL, s_pick)                          # (the observer keeps the points of the face it fitted last)
            fp_ = getattr(st["observer"], "last_face_pts", None)
            if fp_ is not None:
                h_, e_ = np.histogram(fp_[:, 1], bins=np.arange(fp_[:, 1].min() - 0.005, fp_[:, 1].max() + 0.02, 0.02))
                debug["face_y_hist"] = [[round(float(a), 3), int(b)] for a, b in zip(e_[:-1], h_)]
                debug["truth_tote"] = list(truth["A"].get((LEVEL, s_pick), (None, None)))
            return ("dock", pr.y_center, pr.reason) if pr.ok else ("abort", pr.reason, pr.reason)
        if sensor == "none":
            return ("dock", layout.SLOT_Y[NOMINAL_PLACE_SLOT], f"slot {NOMINAL_PLACE_SLOT} (nominal)", NOMINAL_PLACE_SLOT)
        if sensor == "oracle":
            fr = [s for s in range(4) if (LEVEL, s) not in tr]
            return ("dock", layout.SLOT_Y[min(fr, key=lambda k: abs(layout.SLOT_Y[k]))], "truth", min(fr, key=lambda k: abs(layout.SLOT_Y[k]))) if fr else ("abort", "no free slot", "truth")
        ch = choose_place(obs, LEVEL)
        return ("dock", ch.y_target, ch.reason, ch.slot) if ch.slot is not None else ("abort", ch.reason, ch.reason)

    try:
        for k in range(n_total):
            while st["pending"] and st["pending"][0][0] <= e.tick:
                st["latest"] = st["pending"].pop(0)[1]
            g = st["latest"]
            meas = g
            ph = mission.phase
            stn = STATION_OF_PHASE.get(ph)
            st["phase"], st["active"] = ph, None
            st["look"] = stn if ph in ("look_a", "look_b") else None
            if st["look"] and st["observer"] is None:
                st["observer"] = ShelfObserver()
            if g is not None and stn is not None:
                L_ = loc[stn]
                gx, gy, _ = STATIONS[stn]
                dist = math.hypot(g[0] - gx, g[1] - gy)
                if ph == "leave_a" and L_.active and dist > 2.0:
                    L_.active = False
                L_.set_hint(g)
                if not L_.active and ph in ("approach_a", "approach_b", "dock_a", "dock_b") and dist < le.HANDOVER_M:
                    L_.start(g)
                    if st["err_log"]:
                        handover[stn] = list(st["err_log"][-1][1:4]) + [dist]
                st["active"] = stn if L_.active else None
                locked[stn] = locked[stn] or (L_.active and L_.n_valid >= 3)
                if locked[stn] and L_.active:
                    meas = L_.measure()
            out = mission.step(meas)
            if abs(out.kg - kg_now) > 1e-9:
                env.set_tote(out.kg)
                kg_now = out.kg
            pending_events = list(out.events)
            while pending_events:
                ev = pending_events.pop(0)
                ev_t.setdefault(ev, e.t)
                if ev in ("look_done_a", "look_done_b"):
                    name = ev[-1].upper()
                    dec = decide(name)
                    decision[name] = dict(action=dec[0], y_rack=dec[1] if dec[0] == "dock" else None, why=dec[2], slot=dec[3] if len(dec) > 3 else (s_pick if name == "A" else None))
                    st["observer"] = None
                    pending_events += mission.decide(name, dec[1]) if dec[0] == "dock" else mission.abort(dec[1])
                elif ev == "window_done_a":                                  # the picked tote leaves its shelf for the robot's chest
                    yy, rr = truth["A"][(LEVEL, s_pick)] if (LEVEL, s_pick) in truth["A"] else (layout.SLOT_Y[s_pick], 0.05)
                    A.set_tote(LEVEL, s_pick, False)
                    anim.begin_pick(k, rack_to_world(tote_center(yy, rr), STATIONS["A"]))
                elif ev == "loaded":
                    if kw.get("anchor", True) and locked["A"]:
                        pairs = [(p_[2], p_[3]) for p_ in st["pairs"] if p_[1] == "A" and p_[0] > e.t - 3.0]
                        if len(pairs) >= 10:
                            anchor_info = align.reanchor(pairs)
                elif ev == "window_done_b":                                  # the tote goes into the slot the robot docked at
                    w = mission.window["B"]
                    seg = np.array(poses[w[0] - 1:w[1]])
                    meas_seg = np.array(meas_hist[w[0] - 1:w[1]])
                    off_w = (seg[:, :2] - meas_seg[:, :2]).mean(axis=0)       # true minus believed position: the arm reaches where the robot thinks the slot is
                    off_r = to_rack(np.array([[off_w[0] + STATIONS["B"][0], off_w[1] + STATIONS["B"][1], 0.0]]), STATIONS["B"])[0]
                    y_t = decision["B"]["y_rack"] if "B" in decision and decision["B"].get("y_rack") is not None else 0.0
                    placed_rack = tote_center(y_t + off_r[1], 0.05) + np.array([off_r[0], 0.0, 0.0])
                    decision["B"]["placed_rack"] = [float(v) for v in placed_rack]
                    anim.begin_place(k, rack_to_world(placed_rack, STATIONS["B"]), np.array([math.cos(STATIONS["B"][2] / 2), 0.0, 0.0, math.sin(STATIONS["B"][2] / 2)]))
            anim.update(k)
            e.step(out.cmd, on_substep=feed.on_substep)
            poses.append(e.pose)
            meas_hist.append(meas if meas is not None else e.pose)
            if TICK_CB is not None:
                TICK_CB(dict(e=e, k=k, sensor=sensor, meas=meas, g=g, st=st, loc=loc, locked=locked, mission=mission, out=out, align=align,
                             T_LP=T_LP, link=link, A=A, B=B, truth=truth, perceived=perceived, decision=decision, s_pick=s_pick, anim=anim))
            if k % 5 == 0:
                truth_xy.append((round(e.pose[0], 3), round(e.pose[1], 3)))
            if collided is None and d.ncon:
                for i in range(d.ncon):
                    g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
                    if (g1 in obst and m.geom_bodyid[g2] != 0) or (g2 in obst and m.geom_bodyid[g1] != 0):
                        collided = (round(e.t, 1), mission.phase)
                        break
            if e.fell:
                ev_t["fell"] = e.t
                break
            if mission.phase in ("done", "fail", "abort"):
                break
            if e.t > 1.6 and not link.odom:
                raise le.FastLioNoStart()
            if st["missing"] > 80:
                ev_t["lio_lost"] = e.t
                break
            if st["err_log"] and st["err_log"][-1][0] > T_STAND + 1 and math.hypot(st["err_log"][-1][1], st["err_log"][-1][2]) > 2.0:
                diverged = True
                break
    except FastLioLost:
        ev_t["lio_lost"] = e.t
    finally:
        link.stop()

    # ---------------------------------------------------------------------------------------------- the verdict --
    res = dict(sensor=sensor, kg=kg, idx=idx, kw=kw, start_dist=float(r0), t_total=float(e.t), events={k_: round(v, 2) for k_, v in ev_t.items()},
               collided=collided, lio_diverged=diverged, phase=mission.phase, reason=mission.reason, missing=st["missing"])
    res["outcome"] = ("fell" if "fell" in ev_t else "lio_lost" if "lio_lost" in ev_t else "lio_diverged" if diverged else
                      mission.phase if mission.phase in ("done", "abort") else "fail:" + str(mission.reason) if mission.phase == "fail" else "timeout")
    res["scenario"] = dict(s_pick=s_pick, missing=missing, taken_b=taken_b, free_b=free_b_truth)
    res["decision"] = decision
    res["debug"] = debug
    res["perceived"] = {n: v for n, v in perceived.items()}
    res["truth_occupied"] = {n: sorted([l, s] for (l, s) in truth[n]) for n in "AB"}
    res["n_look_frames"] = dict(st["n_look_frames"])
    res["traj"] = truth_xy
    if st["lat"]:
        res["lat_ms"] = [1e3 * float(np.median(st["lat"])), 1e3 * float(np.percentile(st["lat"], 95)), 1e3 * float(np.max(st["lat"]))]
    res["handover"] = {k_: [round(float(v), 4) for v in vals] for k_, vals in handover.items()}
    res["anchor"] = None if anchor_info is None else dict(dx=anchor_info[0], dy=anchor_info[1], dyaw_deg=math.degrees(anchor_info[2]))

    # perception accuracy at each look, over all 16 slots
    for n in "AB":
        pv = perceived.get(n)
        if pv:
            right = wrong = unknown = 0
            for key, state in pv.items():
                l_, s_ = map(int, key.split("_"))
                tr_state = "occupied" if (l_, s_) in truth[n] else "free"
                right += state == tr_state
                wrong += state not in (tr_state, "unknown")
                unknown += state == "unknown"
            res["perception_" + n.lower()] = dict(right=right, wrong=wrong, unknown=unknown,
                                                  chest=[pv[f"{LEVEL}_{s}"] for s in range(4)], chest_truth=["occupied" if (LEVEL, s) in truth[n] else "free" for s in range(4)])

    # judged windows at the decided docks
    goals_true = {}
    if "A" in decision and decision["A"]["action"] == "dock":
        yy = truth["A"][(LEVEL, s_pick)][0] if (LEVEL, s_pick) in truth["A"] else layout.SLOT_Y[s_pick]
        goals_true["A"] = Goal(*rack_to_world(np.array([0.0, yy, 0.0]), STATIONS["A"])[:2], STATIONS["A"][2])
    if "B" in decision and decision["B"]["action"] == "dock":
        goals_true["B"] = Goal(*rack_to_world(np.array([0.0, layout.SLOT_Y[decision["B"]["slot"]], 0.0]), STATIONS["B"])[:2], STATIONS["B"][2])
    for n, goal in goals_true.items():
        w = mission.window.get(n)
        if w is None or len(poses) < w[1]:
            continue
        win = poses[w[0] - 1:w[1]]
        s_ = window_stats(win, goal, history=poses[max(0, w[0] - 41):w[0] - 1])
        res["stats_" + n.lower()] = s_
        res["window_ok_" + n.lower()] = bool(s_["avg_max"] <= TOL_POS and s_["yaw_avg_max"] <= TOL_YAW)
        mo = np.array(meas_hist[w[0] - 1:w[1]]) - np.array(win)
        res["meas_off_" + n.lower()] = float(math.hypot(*mo.mean(axis=0)[:2]))

    # --- did it do the right thing?
    a_dec, b_dec = decision.get("A"), decision.get("B")
    present = (LEVEL, s_pick) in truth["A"]
    res["a_result"] = ("not_reached" if a_dec is None else
                       ("correct_abort" if not present else "wrong_abort") if a_dec["action"] == "abort" else
                       ("picked" if res.get("window_ok_a") else "pick_misaligned") if present else "phantom_pick")
    if b_dec is None:
        res["b_result"] = "not_reached"
    elif b_dec["action"] == "abort":
        res["b_result"] = "correct_abort" if not free_b_truth else "wrong_abort"
    else:
        sl = b_dec["slot"]
        pl = b_dec.get("placed_rack")
        overlap = None
        if pl is not None:
            hx, hy = layout.TOTE_HALF[0], layout.TOTE_HALF[1]
            overlap = False
            for (l_, s_), (yy, rr) in truth["B"].items():
                if l_ == LEVEL and abs(pl[0] - (layout.XF + rr + hx)) < 2 * hx - 0.01 and abs(pl[1] - yy) < 2 * hy - 0.01:
                    overlap = True
            for py in layout.POST_Y:
                if abs(pl[1] - py) < hy + 0.03 - 0.005 and pl[0] - hx < layout.XF + 0.06:
                    overlap = True
        res["placed_overlaps"] = overlap
        res["b_result"] = "wrong_place" if (sl not in free_b_truth or overlap) else ("placed" if res.get("window_ok_b") else "place_misaligned")
    res["delivered"] = bool(res["a_result"] == "picked" and res["b_result"] == "placed")
    right_a = res["a_result"] in ("picked", "correct_abort")
    res["correct"] = bool(right_a and (res["a_result"] == "correct_abort" or res["b_result"] in ("placed", "correct_abort")) and collided is None
                          and res["outcome"] in ("done", "abort"))
    res["success"] = res["delivered"]
    return res


CELLS = [  # (label, short, sensor, kw)
    ("blind (nominal slots)", "blind", "none", {}),
    ("Mid-360 sees", "Mid-360", "lidar", {}),
    ("D435 as mounted (URDF)", "D435\nURDF", "d435_urdf", {}),
    ("D435 pitched 20 deg", "D435\n20 deg", "d435_20", {}),
    ("Mid-360 + D435 20 deg", "Mid-360\n+ D435", "lidar+d435_20", {}),
    ("oracle (true shelf contents)", "oracle", "oracle", {}),
]
DEFAULT_KW = dict(eps_pos=0.03, eps_yaw_deg=1.0, gate=0.15, anchor=True)   # gate 15 cm: the anchored global pose is good to a few cm


def label_of(r):
    for lab, _, sensor, _ in CELLS:
        if sensor == r["sensor"]:
            return lab
    return None


def summ(rows, key):
    n = len(rows)
    k = sum(bool(r.get(key)) for r in rows)
    return k / n, wilson(k, n)


def print_results(rows):
    print(f"\n{'cell':32s} {'n':>3s} {'correct':>8s} {'95% CI':>11s} {'delivered':>10s}  pick: {'ok':>3s} {'abort(right)':>12s} {'abort(wrong)':>12s} {'phantom':>8s} {'misaligned':>10s}   place: {'ok':>3s} {'abort(right)':>12s} {'abort(wrong)':>12s} {'WRONG slot':>10s} {'misal.':>6s}")
    for lab, short, sensor, _ in CELLS:
        rr = [r for r in rows if r["sensor"] == sensor]
        if not rr:
            continue
        c, ci = summ(rr, "correct")
        dl, _ = summ(rr, "delivered")
        a = {k: sum(r["a_result"] == k for r in rr) for k in ("picked", "correct_abort", "wrong_abort", "phantom_pick", "pick_misaligned")}
        b = {k: sum(r["b_result"] == k for r in rr) for k in ("placed", "correct_abort", "wrong_abort", "wrong_place", "place_misaligned")}
        print(f"{lab:32s} {len(rr):3d} {100 * c:7.0f}% [{100 * ci[0]:3.0f},{100 * ci[1]:3.0f}]% {100 * dl:9.0f}%        {a['picked']:3d} {a['correct_abort']:12d} {a['wrong_abort']:12d} {a['phantom_pick']:8d} {a['pick_misaligned']:10d}          {b['placed']:3d} {b['correct_abort']:12d} {b['wrong_abort']:12d} {b['wrong_place']:10d} {b['place_misaligned']:6d}")
    print("\nwhat the sensors made of the shelf at the look (all 16 slots of the rack, per look): right / wrong / unknown [%]; chest-level slots: right / wrong / unknown [%]")
    for lab, short, sensor, _ in CELLS:
        for n in "AB":
            ps = [r["perception_" + n.lower()] for r in rows if r["sensor"] == sensor and ("perception_" + n.lower()) in r]
            if ps:
                tot = 16 * len(ps)
                ch = {k: 0 for k in ("right", "wrong", "unknown")}
                for p_ in ps:
                    for st_, tr_ in zip(p_["chest"], p_["chest_truth"]):
                        ch["unknown" if st_ == "unknown" else "right" if st_ == tr_ else "wrong"] += 1
                tc = 4 * len(ps)
                print(f"{lab:32s} rack {n}: all {100 * sum(p_['right'] for p_ in ps) / tot:5.1f} / {100 * sum(p_['wrong'] for p_ in ps) / tot:4.1f} / {100 * sum(p_['unknown'] for p_ in ps) / tot:5.1f}"
                      f"     chest {100 * ch['right'] / tc:5.1f} / {100 * ch['wrong'] / tc:4.1f} / {100 * ch['unknown'] / tc:5.1f}   ({len(ps)} looks)")
    offs = {n: [100 * r["meas_off_" + n] for r in rows if "meas_off_" + n in r] for n in "ab"}
    print(f"\nthe controller's pose vs the truth in the judged windows (all cells): A median {np.median(offs['a']) if offs['a'] else float('nan'):.2f} cm, B median {np.median(offs['b']) if offs['b'] else float('nan'):.2f} cm")
    for lab, short, sensor, _ in CELLS:
        rr = [r for r in rows if r["sensor"] == sensor]
        e = [100 * math.hypot(r["stats_a"]["avg_max"], 0) for r in rr if "stats_a" in r]
        if e:
            print(f"  {lab:32s} worst gait-averaged distance of the pelvis from the TOTE's centre in the pick window: median {np.median(e):5.2f} cm, p90 {np.percentile(e, 90):5.2f} cm (limit 3)")
    nc = sum(1 for r in rows if r.get("collided"))
    print(f"\nrobot touched an obstacle or wall in {nc} of {len(rows)} trials; FAST-LIO retried in {sum(r.get('tries', 1) > 1 for r in rows)}; fell {sum(r['outcome'] == 'fell' for r in rows)}")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = [c for c in CELLS if any(r["sensor"] == c[2] for r in rows)]
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    xs = np.arange(len(cells))
    w = 0.38
    for j, (key, lab, col) in enumerate((("correct", "did the right thing", "tab:green"), ("delivered", "tote delivered", "tab:blue"))):
        for i, (cl, short, sensor, _) in enumerate(cells):
            rr = [r for r in rows if r["sensor"] == sensor]
            v, ci = summ(rr, key)
            ax[0, 0].bar(i + (j - 0.5) * w, 100 * v, w * 0.92, color=col, label=lab if i == 0 else None,
                         yerr=[[100 * (v - ci[0])], [100 * (ci[1] - v)]], capsize=2)
    ax[0, 0].set_xticks(xs, [c[1] for c in cells], fontsize=8); ax[0, 0].set_ylim(0, 112); ax[0, 0].set_ylabel("trials [%]")
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_title("Right behaviour (pick what is there / say it is missing; place into a free slot / say there is none)", fontsize=9)

    def stacked(a, keys, colors, title, field):
        bottom = np.zeros(len(cells))
        for k, col in zip(keys, colors):
            v = np.array([100 * np.mean([r[field] == k for r in rows if r["sensor"] == c[2]]) for c in cells])
            a.bar(xs, v, 0.6, bottom=bottom, color=col, label=k.replace("_", " "))
            bottom += v
        a.set_xticks(xs, [c[1] for c in cells], fontsize=8); a.set_ylim(0, 100); a.set_ylabel("trials [%]"); a.legend(fontsize=7, loc="upper right"); a.set_title(title)

    stacked(ax[0, 1], ("picked", "correct_abort", "wrong_abort", "phantom_pick", "pick_misaligned"), ("tab:green", "lightgreen", "tab:orange", "tab:red", "gold"),
            "Rack A: what happened to the pick", "a_result")
    stacked(ax[1, 0], ("placed", "correct_abort", "not_reached", "wrong_abort", "wrong_place", "place_misaligned"), ("tab:green", "lightgreen", "lightgray", "tab:orange", "tab:red", "gold"),
            "Rack B: what happened to the place", "b_result")
    bottom = np.zeros(len(cells))
    for kind, col in (("right", "tab:green"), ("unknown", "lightgray"), ("wrong", "tab:red")):
        v = []
        for c in cells:
            cnt = {"right": 0, "unknown": 0, "wrong": 0}
            for r in rows:
                if r["sensor"] != c[2]:
                    continue
                for n in "ab":
                    p_ = r.get("perception_" + n)
                    if p_:
                        for st_, tr_ in zip(p_["chest"], p_["chest_truth"]):
                            cnt["unknown" if st_ == "unknown" else "right" if st_ == tr_ else "wrong"] += 1
            tot = max(sum(cnt.values()), 1)
            v.append(100 * cnt[kind] / tot)
        v = np.array(v)
        ax[1, 1].bar(xs, v, 0.6, bottom=bottom, color=col, label=kind)
        bottom += v
    ax[1, 1].set_xticks(xs, [c[1] for c in cells], fontsize=8); ax[1, 1].set_ylim(0, 100); ax[1, 1].set_ylabel("chest-level slots [%]")
    ax[1, 1].legend(fontsize=7, loc="upper right"); ax[1, 1].set_title("What the sensors made of the chest-level slots at the look (both racks)")
    fig.tight_layout(); fig.savefig(path, dpi=100)
    print("plot saved:", path)


def plot_gallery(rows, path, idx=1):
    """The same trial seen by each sensor: the rack as a 4 x 4 grid (level 3 on top), tinted by what the robot made of each slot at its look;
    the dot says what is really there (filled = a tote, open = empty).  Rack A on the left of each pair, rack B on the right."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cells = [c for c in CELLS if c[2] not in ("none", "oracle") and any(r["sensor"] == c[2] and r["idx"] == idx for r in rows)]
    if not cells:
        return
    fig, axs = plt.subplots(len(cells), 2, figsize=(7.2, 2.6 * len(cells)))
    axs = np.atleast_2d(axs)
    color = {"free": "#7fd17f", "occupied": "#e57373", "unknown": "#d0d0d0"}
    for row, (lab, short, sensor, _) in zip(axs, cells):
        r = next(r for r in rows if r["sensor"] == sensor and r["idx"] == idx)
        for a, n in zip(row, "AB"):
            pv = (r.get("perceived") or {}).get(n)
            a.set_xlim(-0.5, 3.5); a.set_ylim(-0.5, 3.5); a.set_aspect("equal"); a.set_xticks(range(4)); a.set_yticks(range(4))
            a.set_xticklabels([f"{y:+.1f}" for y in layout.SLOT_Y], fontsize=7); a.set_yticklabels([f"L{l}" for l in range(4)], fontsize=7)
            a.set_title(f"{lab.splitlines()[0]} - rack {n}" + ("" if pv else " (not reached)"), fontsize=8)
            if not pv:
                continue
            occ = {tuple(x) for x in r["truth_occupied"][n]}
            for key, st_ in pv.items():
                l, sl = map(int, key.split("_"))
                a.add_patch(Rectangle((sl - 0.45, l - 0.45), 0.9, 0.9, fc=color[st_], ec="k", lw=0.6))
                a.plot(sl, l, "o", ms=9, mfc="k" if (l, sl) in occ else "none", mec="k", mew=1.2)
            if n == "A":
                a.add_patch(Rectangle((r["scenario"]["s_pick"] - 0.5, LEVEL - 0.5), 1, 1, fc="none", ec="blue", lw=2.5))
            elif (r.get("decision") or {}).get("B", {}).get("slot") is not None:
                a.add_patch(Rectangle((r["decision"]["B"]["slot"] - 0.5, LEVEL - 0.5), 1, 1, fc="none", ec="blue", lw=2.5))
    fig.suptitle(f"Trial {idx}: green = judged free, red = judged occupied, grey = cannot tell\ndot: filled = a tote is really there, open = empty; blue frame = the slot it picks / places into", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    print("plot saved:", path)


def run(n, out, workers, seed=EVAL_SEED, cells=None, kg=3.0):
    cells = CELLS if cells is None else cells
    tasks = [(sensor, kg, i, seed, dict(DEFAULT_KW, **kw)) for (_, _, sensor, kw) in cells for i in range(n)]
    print(f"{len(tasks)} trials, {workers} workers (seeds {seed}+), started {time.strftime('%H:%M:%S')}", flush=True)
    for f in Path("/dev/shm").glob("fastrtps_*"):
        f.unlink(missing_ok=True)
    counter = mp.Value("i", 0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=le.worker_init, initargs=(counter,)) as ex:
        futs = {ex.submit(vision_trial, t): i for i, t in enumerate(tasks)}
        rows = [None] * len(tasks)
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = rows[futs[fut]] = fut.result()
            el = time.time() - t0
            print(f"[{n_done:3d}/{len(tasks)}] {el:5.0f}s (ETA {el / n_done * (len(tasks) - n_done) / 60:3.0f} min)  {(label_of(r) or r['sensor'])[:30]:30s} #{r['idx']:2d}  "
                  f"{r['outcome']:14s} pick {r.get('a_result', '-'):15s} place {r.get('b_result', '-'):16s} {'CORRECT' if r['correct'] else '       '}  t {r.get('t_total', 0):5.0f}s  tries {r.get('tries', 1)}", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    for f in Path("/dev/shm").glob("fastrtps_*"):
        f.unlink(missing_ok=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(out + "_b.json", "w"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None, help="prefix; writes <out>_b.json")
    ap.add_argument("--load", default=None)
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--only", default=None, help="comma separated cell indices (see CELLS)")
    args = ap.parse_args()
    if args.load:
        rows = [r for f in args.load.split(",") for r in json.load(open(f))]
        for r in rows:
            r.setdefault("a_result", "not_reached")
            r.setdefault("b_result", "not_reached")
            r.setdefault("delivered", False)
    else:
        cells = [CELLS[int(i)] for i in args.only.split(",")] if args.only else None
        rows = run(args.n, args.out, args.workers, seed=args.seed, cells=cells)
        for r in rows:
            r.setdefault("a_result", "not_reached")
            r.setdefault("b_result", "not_reached")
            r.setdefault("delivered", False)
    never = [r for r in rows if r["outcome"] == "lio_lost"]                      # FAST-LIO did not start in 3 tries: says nothing about vision
    rows = [r for r in rows if r["outcome"] != "lio_lost"]
    if never:
        print(f"({len(never)} trial(s) left out: FAST-LIO never started: {[(r['sensor'], r['idx']) for r in never]})")
    print_results(rows)
    if args.out:
        plot_results(rows, args.out + "_b.png")
        plot_gallery(rows, args.out + "_gallery.png")


if __name__ == "__main__":
    main()
