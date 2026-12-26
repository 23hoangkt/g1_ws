#!/usr/bin/env python3
"""Step 4: the tote run as a mission.  Dock at A, pick the tote, walk to B through the warehouse, dock, place it.

Same sensing as Step 3: FAST-LIO (real, in lockstep over ROS 2) is the global pose, aligned to the building once at the end
of the 3 s stand from an estimate with error eps; the station-relative ICP (Step 2) takes over inside HANDOVER_M of a station.
New here:
  * a second station B 14 m away, reached by an A* path around two machines and a pure-pursuit follower (mission_domain.py);
  * the payload changes while docked: 3 kg appears at A (picked) and disappears at B (placed), over 1 s;
  * re-anchoring: after the dock at A the ICP knows the pelvis pose to ~0.3 cm / 0.03 deg, so the odometry frame is re-pinned
    to it.  Without that, the 1 deg of initial heading error becomes 24 cm at B (distance from the alignment point x heading error).

Cells (all carry 3 kg between A and B):
  oracle                 true pose (the dynamics alone: payload steps, walking with the tote)
  lio                    FAST-LIO only
  lio_icp                FAST-LIO + ICP at both stations, alignment error eps, optionally re-anchored at A

Protocol as Steps 1-3 at each station: arrival declared when the MEASURED gait-averaged error is <= 1 cm / 1 deg for 1 s; the
5 s after it are judged on the TRUE pelvis pose (<= 3 cm / 3 deg gait-averaged).  The payload changes AFTER the judged window
(the manipulation); the transient of the change is reported separately (peak excursion, lunge toward the rack, settling time).

Usage (ROS sourced):
  venv/bin/python sim/mission_experiment.py --n 20 --workers 10 --out sim/results/mission > sim/results/mission_run.log 2>&1
  venv/bin/python sim/mission_experiment.py --load sim/results/mission_b.json --out sim/results/mission     # re-print / re-plot
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # one BLAS thread per worker process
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
from dock_domain import DockController, Goal, Params, body_error, wrap, window_stats
from dock_env import G1Env, POLICY_DT, TOTE_HALF, TOTE_POS
from dock_experiment import EVAL_SEED, TOL_POS, TOL_YAW, wilson
from fastlio_bridge import FastLioLost, LioFeed
from icp_domain import TrackerParams, inv, make_T, perturb_planar, planar_pose
from lidar_model import FrameCaster
from lio_domain import StationAlignment
from mission_domain import GridMap, Mission, MissionParams, footprint_distance, path_length
from station import BEAM_FRONT, XF, StationScene
from station_sensor import LocalizerParams, StationLocalizer, teach_reference

SCENE = "scene_mission.xml"
STATIONS = layout.STATIONS
T_STAND, T_TOTAL = 3.0, 340.0
PICK_SLOT, PLACE_SLOT = (1, 2), (1, 1)           # the shelf slot the tote leaves at A / arrives in at B (level, slot)
TOTE_CLEARANCE = XF + BEAM_FRONT - (TOTE_POS[0] + TOTE_HALF[0])     # tote front to the rack's front beams at the dock pose [m]
STATION_OF_PHASE = {"dock_a": "A", "hold_a": "A", "load": "A", "leave_a": "A", "dock_b": "B", "hold_b": "B", "unload": "B"}
deg = math.radians

_ctx = None
TICK_CB = None           # called after every 50 Hz tick with a dict of the trial state (mission_live.py draws from it)


def ctx():
    global _ctx
    if _ctx is None:
        env = G1Env(SCENE)
        m = env.m
        import mujoco
        obst = {g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("wh_")}
        _ctx = dict(env=env, A=StationScene(m), B=StationScene(m, "b_"), obst=obst,
                    gm=GridMap(layout.ROOM, layout.footprints(), res=0.1, inflate=0.8), fps=layout.footprints(), ff={})
    return _ctx


def payload_ff(env, kg):
    """The integral term of the pi_avg servo while the robot carries kg (body frame x, y, yaw), learned once on the true pose:
    what the preload must be so that picking the tote does not make the policy lunge.  ~1 s of wall time."""
    c = ctx()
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


def ref_for(env, name):
    """The taught reference of a station in the world frame (rack B is rack A rigidly moved)."""
    c = ctx()
    refA = teach_reference(env, c["A"], "bare")
    if name == "A":
        return refA
    x, y, yaw = STATIONS["B"]
    return refA.transformed(make_T(x, y, 0.0, yaw))


def min_obstacle_distance(fps, poses):
    return float(min(min(footprint_distance(fp, p[0], p[1]) for fp in fps) for p in poses)) if len(poses) else float("nan")


def mission_trial(args):
    """As lio_experiment.lio_trial: if FAST-LIO never answers at the start, the trial is run again (up to 3 times)."""
    for attempt in range(3):
        try:
            out = _mission_trial(args)
            out["tries"] = attempt + 1
            return out
        except le.FastLioNoStart:
            continue
    kind, kg, idx, seed_base, kw = args
    return dict(kind=kind, kg=kg, idx=idx, kw=kw, outcome="lio_lost", success=False, success_a=False, success_b=False, tries=3)


def _mission_trial(args):
    """args = (kind, kg, idx, seed_base, kw).  kind: oracle | lio | lio_icp.  kw: eps_pos [m], eps_yaw_deg (alignment error),
    gate [m] (ICP vs FAST-LIO consistency), anchor (re-pin the odometry frame at A), ff (payload feed-forward, default True)."""
    import mujoco
    kind, kg, idx, seed_base, kw = args
    c = ctx()
    env, A, B, gm, fps, obst = c["env"], c["A"], c["B"], c["gm"], c["fps"], c["obst"]
    rng = np.random.default_rng(seed_base + idx)
    x, y, psi, r0 = le.start_pose(rng)
    eps_rng = np.random.default_rng(seed_base + idx + 4321)
    ang, sgn = eps_rng.uniform(0.0, 2 * math.pi), eps_rng.choice((-1.0, 1.0))
    ep, ey = kw.get("eps_pos", 0.0), kw.get("eps_yaw_deg", 0.0)
    eps = (ep * math.cos(ang), ep * math.sin(ang), sgn * deg(ey))
    use_icp, use_lio = kind == "lio_icp", kind in ("lio", "lio_icp")
    ff = payload_ff(env, kg) if kw.get("ff", True) else None
    refs = {n: ref_for(env, n) for n in "AB"} if use_icp else {}        # (teaching resets the env: before the trial)
    A.apply("clutter", np.random.default_rng(seed_base + idx + 1), force_on=[PICK_SLOT])      # the tote to pick is on the shelf
    B.apply("clutter", np.random.default_rng(seed_base + idx + 2), force_off=[PLACE_SLOT])    # its place is free
    e = env.reset(x, y, psi, tote_kg=0.0)
    d, m = env.d, env.m
    mujoco.mj_forward(m, d)
    sid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360")
    sid_i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
    T_WP = le.T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
    T_LP = inv(le.T_of(d.site_xmat[sid_l].reshape(3, 3), d.site_xpos[sid_l])) @ T_WP             # lidar -> pelvis (rigid)
    T_PI = inv(T_WP) @ le.T_of(d.site_xmat[sid_i].reshape(3, 3), d.site_xpos[sid_i])             # pelvis -> IMU (rigid)

    st = dict(pending=[], latest=None, missing=0, lat=[], err_log=[], pairs=[], active=None, phase="stand")
    align = StationAlignment(T_PI)
    loc, link, feed = {}, None, None
    if use_icp:
        tp = TrackerParams(deskew="none", predict="hold", hint_gate_pos=kw.get("gate", 0.30))
        for n in "AB":
            loc[n] = StationLocalizer(env, refs[n], LocalizerParams(tracker=tp, use_hint=True), seed=seed_base + idx + (3 if n == "A" else 7))
    if use_lio:
        link = le.get_link()
        link.start()
        caster = FrameCaster(m, d, seed=seed_base + idx + 9)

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
                if last["ok"] and not last["gated"] and loc[n].n_valid >= 3:      # the pair the re-anchoring will use
                    st["pairs"].append((frame.t_end, n, last["est"], pose))

        feed = LioFeed(caster, link, on_frame)

    P = MissionParams(kg=kg, ff=ff, t_stand=T_STAND)
    mission = Mission(STATIONS, gm, layout.pre_dock("B"), P, POLICY_DT)
    n_total = int(T_TOTAL / POLICY_DT)
    poses, meas_hist, truth_xy = [], [], []
    ev_t, locked, handover, collided, kg_now = {}, {"A": False, "B": False}, {}, None, 0.0
    anchor_info, k_loaded, diverged = None, None, False
    out = None
    try:
        for k in range(n_total):
            while st["pending"] and st["pending"][0][0] <= e.tick:
                st["latest"] = st["pending"].pop(0)[1]
            g = e.pose if kind == "oracle" else st["latest"]                 # the global pose
            meas = g
            ph = mission.phase
            stn = STATION_OF_PHASE.get(ph)
            st["phase"] = ph
            st["active"] = None
            if use_icp and g is not None and stn is not None:
                L = loc[stn]
                gx, gy, _ = STATIONS[stn]
                dist = math.hypot(g[0] - gx, g[1] - gy)
                if ph == "leave_a" and L.active and dist > 2.0:
                    L.active = False                                           # far enough: the rack is out of the ICP's range
                L.set_hint(g)
                if not L.active and ph in ("dock_a", "dock_b") and dist < le.HANDOVER_M:
                    L.start(g)                                                 # hand-over from the global pose
                    if st["err_log"]:
                        handover[stn] = list(st["err_log"][-1][1:4]) + [dist]
                st["active"] = stn if L.active else None
                locked[stn] = locked[stn] or (L.active and L.n_valid >= 3)
                if locked[stn] and L.active:
                    meas = L.measure()
            out = mission.step(meas)
            if abs(out.kg - kg_now) > 1e-9:
                env.set_tote(out.kg)
                kg_now = out.kg
            for ev in out.events:
                ev_t.setdefault(ev, e.t)
                if ev == "loaded":
                    k_loaded = k
                    A.set_tote(*PICK_SLOT, False)                              # the tote leaves the shelf
                    if kw.get("anchor") and use_icp and locked["A"]:
                        pairs = [(p[2], p[3]) for p in st["pairs"] if p[1] == "A" and p[0] > e.t - 3.0]
                        if len(pairs) >= 10:
                            anchor_info = align.reanchor(pairs)
                elif ev == "unloaded":
                    B.set_tote(*PLACE_SLOT, True)                              # and is on the shelf at B
            if use_lio:
                e.step(out.cmd, on_substep=feed.on_substep)
            else:
                e.step(out.cmd)
            poses.append(e.pose)
            meas_hist.append(meas if meas is not None else e.pose)
            if TICK_CB is not None:
                TICK_CB(dict(e=e, k=k, kind=kind, meas=meas, g=g, st=st, loc=loc, locked=locked, mission=mission, out=out, align=align,
                             T_LP=T_LP, link=link, A=A, B=B))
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
            if out.phase in ("done", "fail"):
                break
            if use_lio and e.t > 1.6 and not link.odom:
                raise le.FastLioNoStart()
            if use_lio and st["missing"] > 80:
                ev_t["lio_lost"] = e.t
                break
            if use_lio and st["err_log"] and st["err_log"][-1][0] > T_STAND + 1 and \
                    math.hypot(st["err_log"][-1][1], st["err_log"][-1][2]) > 2.0:
                diverged = True                                              # FAST-LIO has run away: nothing left to learn
                break
    except FastLioLost:
        ev_t["lio_lost"] = e.t
    finally:
        if link is not None:
            link.stop()

    # ---------------------------------------------------------------------------------------------- results
    res = dict(kind=kind, kg=kg, idx=idx, kw=kw, start_dist=float(r0), start=[float(x), float(y), float(psi)], t_total=float(e.t),
               events={k_: round(v, 2) for k_, v in ev_t.items()}, missing=st["missing"], collided=collided, lio_diverged=diverged,
               phase=mission.phase, reason=mission.reason, success_a=False, success_b=False, success=False)
    res["outcome"] = ("fell" if "fell" in ev_t else "lio_lost" if "lio_lost" in ev_t else "lio_diverged" if diverged else
                      "done" if mission.phase == "done" else "fail:" + str(mission.reason) if mission.phase == "fail" else "timeout")
    if st["lat"]:
        res["lat_ms"] = [1e3 * float(np.median(st["lat"])), 1e3 * float(np.percentile(st["lat"], 95)), 1e3 * float(np.max(st["lat"]))]
    P_ = np.array(poses)
    res["traj"] = truth_xy
    for name in "AB":
        w = mission.window.get(name)
        if w is None or len(poses) < w[1]:
            continue
        goal = Goal(*STATIONS[name])
        win = poses[w[0] - 1:w[1]]
        s = window_stats(win, goal, history=poses[max(0, w[0] - 41):w[0] - 1])
        ok = bool(s["avg_max"] <= TOL_POS and s["yaw_avg_max"] <= TOL_YAW)
        res["success_" + name.lower()] = ok
        res["stats_" + name.lower()] = s
        mo = np.array(meas_hist[w[0] - 1:w[1]]) - np.array(win)
        mo[:, 2] = [wrap(v) for v in mo[:, 2]]
        res["meas_off_" + name.lower()] = float(math.hypot(*mo.mean(axis=0)[:2]))
        res["meas_off_yaw_" + name.lower()] = float(abs(mo.mean(axis=0)[2]))
        if "arrived_" + name.lower() in ev_t:
            res["t_dock_" + name.lower()] = ev_t["arrived_" + name.lower()] - ev_t["dock_" + name.lower()]
    # the payload transients: peak excursion from the dock pose and the lunge toward the rack while the payload changes
    for name, ph_pair in (("a", ("load", "leave_a")), ("b", ("unload", "done"))):
        t0, t1 = ev_t.get("window_done_" + name), ev_t.get("loaded" if name == "a" else "unloaded")
        if t0 is None or t1 is None:
            continue
        seg = poses[int(t0 / POLICY_DT):int(t1 / POLICY_DT) + 1]
        goal = Goal(*STATIONS[name.upper()])
        errs = np.array([body_error(goal, p) for p in seg])
        res["transient_" + name] = dict(peak_cm=float(100 * np.hypot(errs[:, 0], errs[:, 1]).max()), lunge_cm=float(100 * max(0.0, (-errs[:, 0]).max())),
                                        settle_s=float(t1 - t0), tote_hits_rack=bool(100 * max(0.0, (-errs[:, 0]).max()) > 100 * TOTE_CLEARANCE))
    if "left_a" in ev_t:
        t0, t1 = ev_t["left_a"], ev_t.get("dock_b", e.t)                   # the walk, up to the start of the final approach
        seg = P_[int(t0 / POLICY_DT):int(t1 / POLICY_DT) + 1]
        res["travel"] = dict(t=float(t1 - t0), length=float(np.sum(np.hypot(*np.diff(seg[:, :2], axis=0).T))) if len(seg) > 1 else 0.0,
                             min_obstacle_m=min_obstacle_distance(layout.footprints(with_racks=False), seg[:, :2][::5]))
    if mission.path is not None:
        res["plan"] = [[round(float(a), 3), round(float(b), 3)] for a, b in mission.path]
    if st["err_log"]:
        el = st["err_log"]
        res["lio_err"] = [[round(v[0], 1), round(100 * v[1], 1), round(100 * v[2], 1), round(math.degrees(v[3]), 2)] for v in el[::5]]
        res["lio_phase"] = [v[6] for v in el[::5]]
        res["lio_err_end"] = [float(el[-1][1]), float(el[-1][2]), float(el[-1][3])]
        res["lio_err_max_cm"] = float(100 * max(math.hypot(v[1], v[2]) for v in el))
        for ph in ("travel", "dock_b"):
            sel = [math.hypot(v[1], v[2]) for v in el if v[6] == ph]
            if sel:
                res["lio_err_" + ph + "_cm"] = [float(100 * np.median(sel)), float(100 * max(sel))]
    res["handover"] = {k_: [round(float(v), 4) for v in vals] for k_, vals in handover.items()}
    res["anchor"] = None if anchor_info is None else dict(dx=anchor_info[0], dy=anchor_info[1], dyaw_deg=math.degrees(anchor_info[2]),
                                                           spread_rot_deg=math.degrees(anchor_info[3][0]), spread_t_cm=100 * anchor_info[3][1])
    for n_, L in loc.items():
        if getattr(L, "log", None):
            res["icp_ok_" + n_.lower()] = float(np.mean([f["ok"] for f in L.log]))
            res["icp_gated_" + n_.lower()] = float(np.mean([f["gated"] for f in L.log]))
    res["locked"] = {n_: bool(v) for n_, v in locked.items()}
    res["success"] = bool(res["success_a"] and res["success_b"] and res["outcome"] == "done" and collided is None)
    return res


CELLS = [  # (label, short, kind, kw)
    ("oracle pose", "oracle", "oracle", {}),
    ("oracle pose, no payload feed-forward", "oracle\nno ff", "oracle", dict(ff=False)),
    ("FAST-LIO alone, error 3 cm / 1 deg", "LIO\n3cm 1deg", "lio", dict(eps_pos=0.03, eps_yaw_deg=1.0)),
    ("FAST-LIO + ICP, error 3 cm / 1 deg", "LIO+ICP\n3cm 1deg", "lio_icp", dict(eps_pos=0.03, eps_yaw_deg=1.0, gate=0.30)),
    ("FAST-LIO + ICP + re-anchor, error 3 cm / 1 deg", "LIO+ICP\n+anchor\n3cm 1deg", "lio_icp", dict(eps_pos=0.03, eps_yaw_deg=1.0, gate=0.30, anchor=True)),
    ("FAST-LIO + ICP, error 5 cm / 2 deg", "LIO+ICP\n5cm 2deg", "lio_icp", dict(eps_pos=0.05, eps_yaw_deg=2.0, gate=0.30)),
    ("FAST-LIO + ICP + re-anchor, error 5 cm / 2 deg", "LIO+ICP\n+anchor\n5cm 2deg", "lio_icp", dict(eps_pos=0.05, eps_yaw_deg=2.0, gate=0.30, anchor=True)),
]


def label_of(r):
    for lab, _, kind, kw in CELLS:
        if (kind, kw) == (r["kind"], r["kw"]):
            return lab
    return None


def summ(rows):
    n = len(rows)
    out = dict(n=n)
    for key in ("success_a", "success_b", "success"):
        k = sum(bool(r.get(key)) for r in rows)
        out[key], out[key + "_ci"] = k / n, wilson(k, n)
    out["fell"] = sum(r["outcome"] == "fell" for r in rows) / n
    out["done"] = sum(r["outcome"] == "done" for r in rows) / n
    return out


def print_results(rows):
    print(f"\n{'cell':50s} {'n':>3s} {'dock A':>7s} {'dock B':>7s} {'mission':>8s} {'95% CI (mission)':>17s} {'done':>5s} {'fell':>5s}  failure causes")
    for lab, short, kind, kw in CELLS:
        rr = [r for r in rows if label_of(r) == lab]
        if not rr:
            continue
        s = summ(rr)
        causes = {}
        for r in rr:
            if r["success"]:
                continue
            c = r["outcome"] if r["outcome"] != "done" else ("collision" if r.get("collided") else "dock A" if not r["success_a"] else "dock B")
            causes[c] = causes.get(c, 0) + 1
        print(f"{lab:50s} {s['n']:3d} {100 * s['success_a']:6.0f}% {100 * s['success_b']:6.0f}% {100 * s['success']:7.0f}% "
              f"[{100 * s['success_ci'][0]:3.0f},{100 * s['success_ci'][1]:3.0f}]% {100 * s['done']:4.0f}% {100 * s['fell']:4.0f}%  " +
              "  ".join(f"{k} {v}" for k, v in causes.items()))
    print("\nwhat the controller lived with at each station (arrived trials): |mean(pose seen - true)| over the judged window, median / p90 [cm]")
    for lab, short, kind, kw in CELLS:
        rr = [r for r in rows if label_of(r) == lab]
        o = {n: [100 * r["meas_off_" + n] for r in rr if "meas_off_" + n in r] for n in "ab"}
        if kind != "oracle" and rr:
            print(f"{lab:50s} A {np.median(o['a']) if o['a'] else float('nan'):6.2f} / {np.percentile(o['a'], 90) if o['a'] else float('nan'):6.2f}"
                  f"    B {np.median(o['b']) if o['b'] else float('nan'):6.2f} / {np.percentile(o['b'], 90) if o['b'] else float('nan'):6.2f}")
    print("\nFAST-LIO global pose error when the ICP is handed over (1.5 m from the station): |position| median / p90 / max [cm], yaw median [deg]")
    for lab, short, kind, kw in CELLS:
        if kind not in ("lio", "lio_icp"):
            continue
        for n in "AB":
            hv = [r["handover"][n] for r in rows if label_of(r) == lab and n in r.get("handover", {})]
            if hv:
                p = np.array([100 * math.hypot(h[0], h[1]) for h in hv])
                print(f"{lab:50s} {n}: {np.median(p):6.1f} / {np.percentile(p, 90):6.1f} / {p.max():6.1f}   yaw {np.median([abs(math.degrees(h[2])) for h in hv]):5.2f}   (n={len(hv)})")
    print("\npayload transients (after the judged window): peak excursion / lunge toward the rack / time to settle, median [cm, cm, s]; tote would hit the rack in n trials "
          f"(clearance {100 * TOTE_CLEARANCE:.0f} cm)")
    for lab, short, kind, kw in CELLS:
        rr = [r for r in rows if label_of(r) == lab]
        for n in "ab":
            tr = [r["transient_" + n] for r in rr if "transient_" + n in r]
            if tr:
                print(f"{lab:50s} {n.upper()}: peak {np.median([t['peak_cm'] for t in tr]):5.1f}  lunge {np.median([t['lunge_cm'] for t in tr]):5.1f}  "
                      f"settle {np.median([t['settle_s'] for t in tr]):5.1f}   hits {sum(t['tote_hits_rack'] for t in tr)}/{len(tr)}")
    tv = [r["travel"] for r in rows if "travel" in r]
    if tv:
        print(f"\ntravel A -> pre-dock B: median {np.median([t['t'] for t in tv]):.1f} s, path {np.median([t['length'] for t in tv]):.1f} m, "
              f"closest approach to an obstacle (pelvis centre to surface) median {np.median([t['min_obstacle_m'] for t in tv]):.2f} m, min {np.min([t['min_obstacle_m'] for t in tv]):.2f} m")
    nc = sum(1 for r in rows if r.get("collided"))
    print(f"robot touched an obstacle or wall in {nc} of {len(rows)} trials")
    lat = np.array([r["lat_ms"] for r in rows if "lat_ms" in r])
    if len(lat):
        print(f"FAST-LIO answer latency (wall clock, workers in parallel): per-trial median {np.median(lat[:, 0]):.0f} ms, p95 {np.median(lat[:, 1]):.0f} ms, max {lat[:, 2].max():.0f} ms")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon
    cells = [c for c in CELLS if any(label_of(r) == c[0] for r in rows)]
    fig = plt.figure(figsize=(22, 12))
    ax0 = fig.add_subplot(2, 3, 1)
    w = 0.27
    cols = {"success_a": "tab:blue", "success_b": "tab:orange", "success": "tab:green"}
    for j, key in enumerate(("success_a", "success_b", "success")):
        for i, (lab, short, kind, kw) in enumerate(cells):
            rr = [r for r in rows if label_of(r) == lab]
            if not rr:
                continue
            s = summ(rr)
            ax0.bar(i + (j - 1) * w, 100 * s[key], w * 0.92, color=cols[key], label={"success_a": "dock A", "success_b": "dock B", "success": "whole mission"}[key] if i == 0 else None,
                    yerr=[[100 * (s[key] - s[key + "_ci"][0])], [100 * (s[key + "_ci"][1] - s[key])]], capsize=2)
    ax0.set_xticks(range(len(cells)), [c[1] for c in cells], fontsize=7); ax0.set_ylim(0, 112); ax0.axhline(90, color="k", ls=":", lw=1)
    ax0.set_ylabel("success [%]"); ax0.legend(fontsize=8, loc="lower left"); ax0.set_title("Success per station and for the whole run (95% Wilson CI)")
    ax1 = fig.add_subplot(2, 3, 2)
    data, labs = [], []
    for lab, short, kind, kw in cells:
        if kind in ("lio", "lio_icp"):
            for n in "AB":
                hv = [100 * math.hypot(r["handover"][n][0], r["handover"][n][1]) for r in rows if label_of(r) == lab and n in r.get("handover", {})]
                if hv:
                    data.append(hv); labs.append(f"{short}\n@{n}")
    ax1.boxplot(data, labels=labs, showfliers=True); ax1.axhline(15, color="k", ls=":", lw=1); ax1.axhline(30, color="r", ls=":", lw=1)
    ax1.set_ylabel("global pose error at 1.5 m from the station [cm]"); ax1.tick_params(axis="x", labelsize=6)
    ax1.set_title("What the ICP is handed (dotted: gate 15 cm / red: gate 30 cm; capture limit ~15-20 cm)")
    ax2 = fig.add_subplot(2, 3, 3)
    for ci, (lab, short, kind, kw) in enumerate(cells):
        if kind not in ("lio", "lio_icp"):
            continue
        for j, r in enumerate([r for r in rows if label_of(r) == lab and r.get("lio_err")][:6]):
            le_ = np.array(r["lio_err"])
            ax2.plot(le_[:, 0], np.hypot(le_[:, 1], le_[:, 2]), lw=0.7, color=plt.cm.tab10(ci % 10), label=short.replace("\n", " ") if j == 0 else None)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("|global pose error| [cm]"); ax2.set_yscale("log"); ax2.legend(fontsize=6)
    ax2.set_title("FAST-LIO global error over the mission (6 trials per cell)")
    ax3 = fig.add_subplot(2, 3, (4, 5))
    R = layout.ROOM
    ax3.plot([R["x0"], R["x1"], R["x1"], R["x0"], R["x0"]], [R["y0"], R["y0"], R["y1"], R["y1"], R["y0"]], "k-", lw=2)
    for fp in layout.footprints():
        if fp[0] == "cyl":
            ax3.add_patch(Circle((fp[1], fp[2]), fp[3], fc="0.6", ec="k"))
        else:
            _, cx, cy, hx, hy, yaw = fp
            c_, s_ = math.cos(yaw), math.sin(yaw)
            ax3.add_patch(Polygon([(cx + c_ * a - s_ * b, cy + s_ * a + c_ * b) for a, b in [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]],
                                  fc="tab:blue" if hx < 0.3 else "0.7", ec="k"))
    sel = [r for r in rows if r.get("traj")]
    for r in sel[:60]:
        t = np.array(r["traj"])
        ax3.plot(t[:, 0], t[:, 1], lw=0.5, alpha=0.5, color="tab:green" if r.get("success") else "tab:red")
    p0 = [r for r in rows if r.get("plan")]
    if p0:
        pl = np.array(p0[0]["plan"]); ax3.plot(pl[:, 0], pl[:, 1], "k--", lw=1.5, label="plan")
    for n, (x, y, yaw) in layout.STATIONS.items():
        ax3.plot(x, y, "ro"); ax3.text(x, y + 0.4, n, color="r", weight="bold", ha="center")
    ax3.set_aspect("equal"); ax3.set_title("True paths (green = mission succeeded, red = failed), up to 60 trials"); ax3.legend(fontsize=7)
    ax4 = fig.add_subplot(2, 3, 6)
    data, labs = [], []
    for lab, short, kind, kw in cells:
        for n in "ab":
            tr = [r["transient_" + n]["lunge_cm"] for r in rows if label_of(r) == lab and "transient_" + n in r]
            if tr:
                data.append(tr); labs.append(f"{short.splitlines()[0]}\n{n.upper()}")
    ax4.boxplot(data, labels=labs, showfliers=True); ax4.axhline(100 * TOTE_CLEARANCE, color="r", ls=":", lw=1.5)
    ax4.set_ylabel("lunge toward the rack when the payload changes [cm]"); ax4.tick_params(axis="x", labelsize=6)
    ax4.set_title(f"Payload step (red = tote-to-rack clearance {100 * TOTE_CLEARANCE:.0f} cm)")
    fig.tight_layout(); fig.savefig(path, dpi=100)
    print("plot saved:", path)


PHASE_COLORS = {"stand": "0.9", "dock_a": "#cfe2f3", "hold_a": "#9fc5e8", "load": "#6fa8dc", "leave_a": "#fce5cd", "travel": "#d9ead3",
                "dock_b": "#cfe2f3", "hold_b": "#9fc5e8", "unload": "#6fa8dc", "done": "0.95"}


def plot_timeline(rows, path):
    """One trial per cell of the FAST-LIO + ICP family: the global pose error over the mission, phases shaded.  The error is
    the heading error of the alignment times the distance from where it was pinned, plus drift; the re-anchoring at A resets it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = [c for c in CELLS if c[2] in ("lio", "lio_icp") and any(label_of(r) == c[0] and r.get("lio_err") for r in rows)]
    if not cells:
        return
    fig, axs = plt.subplots(len(cells), 1, figsize=(13, 2.6 * len(cells)), sharex=True)
    axs = np.atleast_1d(axs)
    for ax, (lab, short, kind, kw) in zip(axs, cells):
        r = next(r for r in rows if label_of(r) == lab and r.get("lio_err") and r["success"] is not None and r.get("idx") == min(q["idx"] for q in rows if label_of(q) == lab and q.get("lio_err")))
        le_, ph = np.array(r["lio_err"]), r["lio_phase"]
        t0 = 0
        for i in range(1, len(ph) + 1):
            if i == len(ph) or ph[i] != ph[t0]:
                ax.axvspan(le_[t0, 0], le_[min(i, len(ph) - 1), 0], color=PHASE_COLORS.get(ph[t0], "0.95"), lw=0)
                if le_[min(i, len(ph) - 1), 0] - le_[t0, 0] > 6:
                    ax.text((le_[t0, 0] + le_[min(i, len(ph) - 1), 0]) / 2, 0.97, ph[t0], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
                t0 = i
        ax.plot(le_[:, 0], np.hypot(le_[:, 1], le_[:, 2]), "k-", lw=1.2, label="|position error|")
        ax.plot(le_[:, 0], np.abs(le_[:, 3]), "r-", lw=0.9, label="|yaw error| [deg]")
        ax.axhline(15, color="b", ls=":", lw=1)
        if r.get("anchor"):
            ta = r["events"].get("loaded")
            ax.axvline(ta, color="g", lw=2); ax.text(ta, 0.55, " re-anchored at A", color="g", transform=ax.get_xaxis_transform(), fontsize=8)
        ax.set_ylabel("cm / deg"); ax.set_title(f"{lab}  (trial {r['idx']}: dock A {'ok' if r['success_a'] else 'FAIL'}, dock B {'ok' if r['success_b'] else 'FAIL'})", fontsize=9)
        ax.set_ylim(0, max(25, np.hypot(le_[:, 1], le_[:, 2]).max() * 1.1)); ax.legend(fontsize=7, loc="upper left")
    axs[-1].set_xlabel("time [s]")
    fig.suptitle("FAST-LIO global pose error over the tote run (blue dotted = the ICP's capture limit, ~15 cm)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=100)
    print("plot saved:", path)


def run(n, out, workers, seed=EVAL_SEED, cells=None, kg=3.0):
    cells = CELLS if cells is None else cells
    tasks = [(kind, kg, i, seed, kw) for (_, _, kind, kw) in cells for i in range(n)]
    tasks.sort(key=lambda t: 0 if t[0] in ("lio", "lio_icp") else 1)          # slow cells first
    print(f"{len(tasks)} trials, {workers} workers (seeds {seed}+), started {time.strftime('%H:%M:%S')}", flush=True)
    for f in Path("/dev/shm").glob("fastrtps_*"):
        f.unlink(missing_ok=True)
    counter = mp.Value("i", 0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=le.worker_init, initargs=(counter,)) as ex:
        futs = {ex.submit(mission_trial, t): i for i, t in enumerate(tasks)}
        rows = [None] * len(tasks)
        for n_done, fut in enumerate(as_completed(futs), 1):
            r = rows[futs[fut]] = fut.result()
            el = time.time() - t0
            print(f"[{n_done:3d}/{len(tasks)}] {el:5.0f}s (ETA {el / n_done * (len(tasks) - n_done) / 60:3.0f} min)  "
                  f"{(label_of(r) or r['kind'])[:48]:48s} #{r['idx']:2d}  {r['outcome']:22s} A {'OK' if r.get('success_a') else '--'}  B {'OK' if r.get('success_b') else '--'}  "
                  f"{'MISSION OK' if r['success'] else '          '}  t {r.get('t_total', 0):5.0f}s  tries {r.get('tries', 1)}", flush=True)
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
    ap.add_argument("--out", default=None, help="prefix; writes <out>_b.json and <out>_b.png")
    ap.add_argument("--load", default=None, help="json(s), comma separated, to re-print / re-plot without simulating")
    ap.add_argument("--seed", type=int, default=EVAL_SEED)
    ap.add_argument("--only", default=None, help="comma separated cell indices to run (see CELLS)")
    args = ap.parse_args()
    if args.load:
        rows = [r for f in args.load.split(",") for r in json.load(open(f))]
    else:
        cells = [CELLS[int(i)] for i in args.only.split(",")] if args.only else None
        rows = run(args.n, args.out, args.workers, seed=args.seed, cells=cells)
    print_results(rows)
    if args.out:
        plot_results(rows, args.out + "_b.png")
        plot_timeline(rows, args.out + "_timeline.png")


if __name__ == "__main__":
    main()
