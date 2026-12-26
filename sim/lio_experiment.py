#!/usr/bin/env python3
"""Step 3: real FAST-LIO as the global pose of the docking loop, in a warehouse.

Every trial starts with the robot standing (marching in place) for T_STAND seconds so FAST-LIO can initialize, then
approaches the rack from 3-6 m (aisle side, within FAN_HALF_DEG) and docks.  Cells:

  oracle           the true pose (reference)
  synthetic + ICP  the Step 2 design: a synthetic global pose (10 Hz, 0.1 s old, 1 cm noise, constant 3 cm offset)
  lio              FAST-LIO's pose, aligned to the station frame once at the end of the stand from an estimate of the
                   robot's pose with error eps (what a map-based localizer would give); the controller docks on it
  lio + ICP        the same, plus the station-relative ICP of Step 2 (hand-over at 1.5 m, gate on the FAST-LIO pose)

FAST-LIO runs unmodified as its own process, fed by the simulator in lockstep over ROS 2 (fastlio_bridge.py); the pose
reaches the controller LIO_LATENCY_S after the end of the scan.  Protocol as Step 1/2: arrival declared when the
MEASURED gait-averaged error is <= 1 cm / 1 deg for 1 s, outcome judged on the TRUE pelvis pose (<= 3 cm / 3 deg
gait-averaged for the next 5 s).

Usage (ROS sourced):
  venv/bin/python sim/lio_experiment.py --n 30 --out sim/results/lio
  venv/bin/python sim/lio_experiment.py --load sim/results/lio_b.json --out sim/results/lio     # re-print / re-plot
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

from dock_domain import ArrivalDetector, DockController, Goal, Params, PoseSensor, SensorSpec, wrap, window_stats
from dock_env import G1Env, POLICY_DT
from dock_experiment import EVAL_SEED, TOL_POS, TOL_YAW, wilson
from fastlio_bridge import FastLioLink, FastLioLost, LioFeed
from gen_model import FAN_HALF_DEG
from icp_domain import TrackerParams, inv, perturb_planar, planar_pose
from lidar_model import FrameCaster
from lio_domain import StationAlignment
from station import StationScene
from station_sensor import LocalizerParams, StationLocalizer, teach_reference

GOAL = Goal(0.0, 0.0, 0.0)
WAREHOUSE = "scene_warehouse.xml"
T_STAND, T_MAX, T_EVAL = 3.0, 60.0, 5.0
HANDOVER_M = 1.5
LIO_LATENCY_S = 0.03                             # scan end -> pose at the controller (FAST-LIO answers in ~10 ms here)
COARSE_SIGMA, COARSE_BIAS = 0.01, 0.03           # the synthetic global pose of Step 2
deg = math.radians

_ctx = None
_link = None
_link_id = None
LINK_KW = {}         # FastLioLink overrides (the live view: a config with the publishers on, clean_ports=False)
LINK_DOMAIN = None   # ROS domain override (the live view must not share one with a batch worker)
TICK_CB = None       # called after every 50 Hz tick with a dict of the trial state (lio_live.py draws from it)


def ctx():
    global _ctx
    if _ctx is None:
        env = G1Env(WAREHOUSE)
        _ctx = (env, StationScene(env.m))
    return _ctx


def worker_init(counter):
    global _link_id
    with counter.get_lock():
        _link_id = 30 + counter.value
        counter.value += 1


def get_link():
    global _link
    if _link is None:
        did = LINK_DOMAIN if LINK_DOMAIN is not None else (_link_id if _link_id is not None else 30)
        _link = FastLioLink(did, log_path=f"/tmp/fastlio_worker_{did}.log", **LINK_KW)
    return _link


def start_pose(rng):
    r = rng.uniform(3, 6)
    phi = rng.uniform(math.pi - deg(FAN_HALF_DEG), math.pi + deg(FAN_HALF_DEG))
    return r * math.cos(phi), r * math.sin(phi), rng.uniform(-math.pi, math.pi), r


def T_of(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class FastLioNoStart(RuntimeError):
    pass


def lio_trial(args):
    """One trial; if FAST-LIO never answers at the start (seen once, a transient loss of the DDS data path; cause not
    found), the trial is run again from scratch, up to 3 times, and the number of tries is recorded."""
    for attempt in range(3):
        try:
            out = _lio_trial(args)
            out["tries"] = attempt + 1
            return out
        except FastLioNoStart:
            continue
    out = dict(kind=args[0], mode=args[1], kg=args[2], idx=args[3], variant=args[4], kw=args[6], outcome="lio_lost", success=False,
               t_arr=None, missing=-1, tries=3, start_dist=float("nan"))
    return out


def _lio_trial(args):
    """args = (kind, mode, kg, idx, variant, seed_base, kw, arrive).  kind: oracle | synthetic_icp | lio | lio_icp.
    kw: eps_pos [m], eps_yaw_deg (alignment error), gate [m]."""
    kind, mode, kg, idx, variant, seed_base, kw, arrive = args
    import mujoco
    env, scene = ctx()
    rng = np.random.default_rng(seed_base + idx)
    x, y, psi, r = start_pose(rng)
    eps_rng = np.random.default_rng(seed_base + idx + 4321)
    ang, sgn = eps_rng.uniform(0.0, 2 * math.pi), eps_rng.choice((-1.0, 1.0))
    eps = (kw.get("eps_pos", 0.0) * math.cos(ang), kw.get("eps_pos", 0.0) * math.sin(ang), sgn * deg(kw.get("eps_yaw_deg", 0.0)))
    use_icp = kind in ("synthetic_icp", "lio_icp")
    ref = teach_reference(env, scene, "bare") if use_icp else None       # (resets the env: do it before the trial)
    scene.apply(variant, np.random.default_rng(seed_base + idx + 1))
    e = env.reset(x, y, psi, tote_kg=kg)

    d, m = env.d, env.m
    mujoco.mj_forward(m, d)
    sid_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360")
    sid_i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
    T_WP = T_of(d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis])
    T_LP = inv(T_of(d.site_xmat[sid_l].reshape(3, 3), d.site_xpos[sid_l])) @ T_WP            # lidar -> pelvis (rigid)
    T_PI = inv(T_WP) @ T_of(d.site_xmat[sid_i].reshape(3, 3), d.site_xpos[sid_i])            # pelvis -> IMU (rigid)

    st = dict(pending=[], latest=None, missing=0, lat=[], handover=None, err_log=[])
    align = StationAlignment(T_PI)
    loc = coarse = link = feed = None
    gate = kw.get("gate", 0.15)
    if use_icp:
        tp = TrackerParams(deskew="none", predict="hold", hint_gate_pos=gate)
        loc = StationLocalizer(env, ref, LocalizerParams(tracker=tp, use_hint=True), seed=seed_base + idx + 3)
    if kind == "synthetic_icp":
        coarse = PoseSensor(SensorSpec(rate_hz=10.0, latency_s=0.1, sigma_pos=COARSE_SIGMA, sigma_yaw=deg(0.5),
                                       bias_pos=COARSE_BIAS, bias_yaw=deg(1.0)), seed=seed_base + idx + 5555, dt=POLICY_DT)
    if kind in ("lio", "lio_icp"):
        link = get_link()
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
                align.initialize(perturb_planar(T_true, *eps), T_odom)      # the localizer's estimate of where the robot is
            pose = planar_pose(align.pelvis(T_odom))
            st["pending"].append((math.ceil(round((frame.t_end + LIO_LATENCY_S) / POLICY_DT, 6)), pose))
            if lat is not None:
                st["lat"].append(lat)
            tru = planar_pose(T_true)
            st["err_log"].append((frame.t_end, pose[0] - tru[0], pose[1] - tru[1], wrap(pose[2] - tru[2]), tru[0], tru[1]))
            if loc is not None:
                loc.feed(frame)

        feed = LioFeed(caster, link, on_frame)

    ctrl = DockController(GOAL, mode, Params(), dt=POLICY_DT)
    det = ArrivalDetector(GOAL, *arrive)
    n_stand, n_max, n_eval = int(round(T_STAND / POLICY_DT)), int(T_MAX / POLICY_DT), int(T_EVAL / POLICY_DT)
    poses, meas_hist, k_arr, outcome, locked, k0 = [], [], None, "timeout", False, None
    try:
        for k in range(n_stand + n_max + n_eval):
            while st["pending"] and st["pending"][0][0] <= e.tick:
                st["latest"] = st["pending"].pop(0)[1]
            meas = None
            if kind == "oracle":
                meas = e.pose
            elif kind == "synthetic_icp":
                cm = coarse.measure(e.pose)
                loc.set_hint(cm)
                if not loc.active and e.t >= T_STAND and math.hypot(cm[0] - GOAL.x, cm[1] - GOAL.y) < HANDOVER_M:
                    loc.start(cm)
                locked = locked or (loc.active and loc.n_valid >= 3)
                meas = loc.measure() if locked else cm
            else:
                meas = st["latest"]
                if meas is not None and st["handover"] is None and math.hypot(meas[0] - GOAL.x, meas[1] - GOAL.y) < HANDOVER_M:
                    st["handover"] = st["err_log"][-1][1:4] if st["err_log"] else None
                if use_icp and meas is not None:
                    loc.set_hint(meas)
                    if not loc.active and e.t >= T_STAND and math.hypot(meas[0] - GOAL.x, meas[1] - GOAL.y) < HANDOVER_M:
                        loc.start(meas)
                    locked = locked or (loc.active and loc.n_valid >= 3)
                    if locked:
                        meas = loc.measure()
            approaching = e.t >= T_STAND and meas is not None
            cmd = ctrl.step(meas) if approaching else (0.0, 0.0, 0.0)
            if approaching and k0 is None:
                k0 = k
            if kind == "synthetic_icp":
                e.step(cmd, on_substep=loc.on_substep)
            elif feed is not None:
                e.step(cmd, on_substep=feed.on_substep)
            else:
                e.step(cmd)
            poses.append(e.pose)
            meas_hist.append(meas if meas is not None else e.pose)
            if TICK_CB is not None:
                TICK_CB(dict(e=e, k=k, kind=kind, meas=meas, st=st, loc=loc, locked=locked, approaching=approaching,
                             align=align, T_LP=T_LP, link=link, arrived=k_arr is not None))
            if e.fell:
                outcome = "fell"
                break
            if approaching and k_arr is None and det.update(meas):
                k_arr = k
            elif k_arr is not None and k >= k_arr + n_eval:
                outcome = "judged"
                break
            if k0 is not None and k_arr is None and k - k0 >= n_max:
                break
            if link is not None and e.t > 1.6 and not link.odom:
                raise FastLioNoStart()
            if st["missing"] > 80:
                outcome = "lio_lost"
                break
    except FastLioLost:
        outcome = "lio_lost"
    finally:
        if link is not None:
            link.stop()

    out = dict(kind=kind, mode=mode, kg=kg, idx=idx, variant=variant, kw=kw, outcome=outcome, start_dist=float(r), t_arr=None,
               success=False, missing=st["missing"])
    if st["lat"]:
        out["lat_ms"] = [1e3 * float(np.median(st["lat"])), 1e3 * float(np.percentile(st["lat"], 95)), 1e3 * float(np.max(st["lat"]))]
    if st["err_log"]:
        el = np.array(st["err_log"])
        out["lio_err_handover"] = list(st["handover"]) if st["handover"] is not None else None
        out["lio_err_max_cm"] = float(100 * np.max(np.hypot(el[:, 1], el[:, 2])))
        out["lio_err_end"] = el[-1, 1:4].tolist()
    if loc is not None and getattr(loc, "log", None):
        out["icp_ok"] = float(np.mean([f["ok"] for f in loc.log]))
        out["icp_gated"] = float(np.mean([f["gated"] for f in loc.log]))
        out["locked"] = bool(locked)
    if outcome == "judged":
        win = poses[k_arr + 1:k_arr + 1 + n_eval]
        s = window_stats(win, GOAL, history=poses[max(0, k_arr - 39):k_arr + 1])
        out.update(s)
        out["t_arr"] = (k_arr + 1 - n_stand) * POLICY_DT
        out["success"] = bool(s["avg_max"] <= TOL_POS and s["yaw_avg_max"] <= TOL_YAW)
        m_ = np.array(meas_hist[k_arr + 1:k_arr + 1 + n_eval]) - np.array(win)
        m_[:, 2] = [wrap(v) for v in m_[:, 2]]
        mean = m_.mean(axis=0)
        out["meas_off"] = np.abs(mean).tolist()
        out["meas_off_xy"] = float(math.hypot(mean[0], mean[1]))
    return out


CELLS = [  # (label, short, kind, variant, kw)
    ("oracle pose", "oracle", "oracle", "clutter", {}),
    ("synthetic global pose + ICP", "synthetic\n+ ICP", "synthetic_icp", "clutter", {}),
    ("FAST-LIO, perfect alignment", "LIO\neps 0", "lio", "clutter", dict(eps_pos=0.0, eps_yaw_deg=0.0)),
    ("FAST-LIO, alignment error 1 cm / 0.3 deg", "LIO\neps 1cm 0.3deg", "lio", "clutter", dict(eps_pos=0.01, eps_yaw_deg=0.3)),
    ("FAST-LIO, alignment error 3 cm / 1 deg", "LIO\neps 3cm 1deg", "lio", "clutter", dict(eps_pos=0.03, eps_yaw_deg=1.0)),
    ("FAST-LIO + ICP, error 3 cm / 1 deg", "LIO+ICP\neps 3cm 1deg", "lio_icp", "clutter", dict(eps_pos=0.03, eps_yaw_deg=1.0, gate=0.15)),
    ("FAST-LIO + ICP, error 8 cm / 3 deg, gate 15 cm", "LIO+ICP\neps 8cm 3deg\ngate 15", "lio_icp", "clutter", dict(eps_pos=0.08, eps_yaw_deg=3.0, gate=0.15)),
    ("FAST-LIO + ICP, error 8 cm / 3 deg, gate 30 cm", "LIO+ICP\neps 8cm 3deg\ngate 30", "lio_icp", "clutter", dict(eps_pos=0.08, eps_yaw_deg=3.0, gate=0.30)),
    ("FAST-LIO + ICP, error 3 cm / 1 deg, gate 30 cm", "LIO+ICP\neps 3cm 1deg\ngate 30", "lio_icp", "clutter", dict(eps_pos=0.03, eps_yaw_deg=1.0, gate=0.30)),
]


def label_of(r):
    for lab, _, kind, v, kw in CELLS:
        if (kind, v, kw) == (r["kind"], r["variant"], r["kw"]):
            return lab
    return None


def summ(rows):
    n = len(rows)
    judged = [r for r in rows if r["outcome"] == "judged"]
    succ = sum(r["success"] for r in rows)
    return dict(n=n, success=succ / n, ci=wilson(succ, n), arrived=len(judged) / n,
                fell=sum(r["outcome"] == "fell" for r in rows) / n, lost=sum(r["outcome"] == "lio_lost" for r in rows) / n,
                t_med=float(np.median([r["t_arr"] for r in judged])) if judged else float("nan"))


def print_results(rows):
    print(f"\n{'cell':50s} {'tote':>5s} {'success':>8s} {'95% CI':>11s} {'arrived':>8s} {'lost':>5s} {'t_arr med':>9s} {'offset seen-true med/p90 [cm]':>30s}  failure causes")
    for lab, _, kind, v, kw in CELLS:
        for kg in sorted({r["kg"] for r in rows}):
            rr = [r for r in rows if label_of(r) == lab and r["kg"] == kg]
            if not rr:
                continue
            s = summ(rr)
            offs = [100 * r["meas_off_xy"] for r in rr if "meas_off_xy" in r]
            causes = dict(position=0, yaw=0, unconfirmed=0, fell=0, lost=0)
            for r in rr:
                if r["outcome"] == "timeout":
                    causes["unconfirmed"] += 1
                elif r["outcome"] == "fell":
                    causes["fell"] += 1
                elif r["outcome"] == "lio_lost":
                    causes["lost"] += 1
                elif not r["success"]:
                    causes["position" if r["avg_max"] > TOL_POS else "yaw"] += 1
            print(f"{lab:50s} {kg:4.0f}kg {100 * s['success']:7.0f}% [{100 * s['ci'][0]:3.0f},{100 * s['ci'][1]:3.0f}]% {100 * s['arrived']:7.0f}% "
                  f"{100 * s['lost']:4.0f}% {s['t_med']:9.1f} {np.median(offs) if offs else float('nan'):17.2f} /{np.percentile(offs, 90) if offs else float('nan'):7.2f}"
                  f"   " + "  ".join(f"{k} {n_}" for k, n_ in causes.items() if n_))
        print()
    # FAST-LIO's own error when the ICP would take over (the hand-over), per alignment error
    print("FAST-LIO pose error at the hand-over distance (1.5 m from the goal), including the alignment error:")
    print(f"{'cell':50s} {'|position| median / p90 / max [cm]':>38s} {'yaw median / p90 [deg]':>24s}   worst error during the approach [cm] median / max")
    for lab, _, kind, v, kw in CELLS:
        if kind not in ("lio", "lio_icp"):
            continue
        rr = [r for r in rows if label_of(r) == lab and r.get("lio_err_handover")]
        if not rr:
            continue
        p = np.array([100 * math.hypot(r["lio_err_handover"][0], r["lio_err_handover"][1]) for r in rr])
        yw = np.array([abs(math.degrees(r["lio_err_handover"][2])) for r in rr])
        mx = np.array([r["lio_err_max_cm"] for r in rr])
        print(f"{lab:50s} {np.median(p):12.1f} / {np.percentile(p, 90):5.1f} / {p.max():5.1f} {np.median(yw):13.2f} / {np.percentile(yw, 90):5.2f}   {np.median(mx):12.1f} / {mx.max():5.1f}")
    lat = np.array([r["lat_ms"] for r in rows if "lat_ms" in r])
    if len(lat):
        print(f"\nFAST-LIO answer latency (publish -> odometry, wall clock, workers in parallel): per-trial median {np.median(lat[:, 0]):.0f} ms, "
              f"p95 {np.median(lat[:, 1]):.0f} ms, max {lat[:, 2].max():.0f} ms; frames never answered per trial: median "
              f"{np.median([r['missing'] for r in rows if 'lat_ms' in r]):.0f}")


def plot_results(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kgs = sorted({r["kg"] for r in rows})
    cells = [c for c in CELLS if any(label_of(r) == c[0] for r in rows)]
    fig, ax = plt.subplots(1, 3, figsize=(21, 6))
    w = 0.9 / len(cells)
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for j, (lab, short, kind, v, kw) in enumerate(cells):
        for i, kg in enumerate(kgs):
            rr = [r for r in rows if label_of(r) == lab and r["kg"] == kg]
            if not rr:
                continue
            s = summ(rr)
            ax[0].bar(i + (j - (len(cells) - 1) / 2) * w, 100 * s["success"], w * 0.92, color=cols[j], label=lab if i == 0 else None,
                      yerr=[[100 * (s["success"] - s["ci"][0])], [100 * (s["ci"][1] - s["success"])]], capsize=1.5)
    ax[0].set_xticks(range(len(kgs)), [f"{k:.0f} kg tote" for k in kgs]); ax[0].set_ylim(0, 160); ax[0].set_ylabel("success [%]")
    ax[0].axhline(90, color="k", ls=":", lw=1); ax[0].legend(fontsize=6.5, loc="upper center", ncol=2)
    ax[0].set_title("Docking success, FAST-LIO in the loop (pi_avg)")
    data, labs = [], []
    for lab, short, kind, v, kw in cells:
        if kind not in ("lio", "lio_icp"):
            continue
        e = [100 * math.hypot(r["lio_err_handover"][0], r["lio_err_handover"][1]) for r in rows if label_of(r) == lab and r.get("lio_err_handover")]
        data.append(e or [np.nan]); labs.append(short)
    ax[1].boxplot(data, labels=labs, showfliers=True); ax[1].axhline(15, color="k", ls=":", lw=1)
    ax[1].set_ylabel("FAST-LIO position error at 1.5 m from the goal [cm]"); ax[1].set_title("The global pose the ICP is handed (dotted = 15 cm gate)")
    ax[1].tick_params(axis="x", labelsize=6.5)
    data, labs = [], []
    for lab, short, kind, v, kw in cells:
        if kind == "oracle":
            continue
        o = [100 * r["meas_off_xy"] for r in rows if label_of(r) == lab and "meas_off_xy" in r]
        data.append(o or [np.nan]); labs.append(short)
    ax[2].boxplot(data, labels=labs, showfliers=True); ax[2].axhline(2, color="k", ls=":", lw=1); ax[2].set_yscale("log")
    ax[2].set_ylabel("|mean(pose seen - true)|, 5 s window [cm]"); ax[2].set_title("Offset the controller lived with (arrived trials)")
    ax[2].tick_params(axis="x", labelsize=6.5)
    fig.tight_layout(); fig.savefig(path, dpi=110)
    print("plot saved:", path)


def run(n, out, workers, kgs=(0.0, 3.0), seed=EVAL_SEED, cells=None):
    cells = CELLS if cells is None else cells
    arrive = (0.01, deg(1))
    tasks = [(kind, "pi_avg", kg, i, v, seed, kw, arrive) for (_, _, kind, v, kw) in cells for kg in kgs for i in range(n)]
    # slow cells first, so the pool does not end with a few long trials
    tasks.sort(key=lambda t: 0 if t[0] in ("lio", "lio_icp") else 1)
    print(f"{len(tasks)} trials, {workers} workers (seeds {seed}+)", flush=True)
    for f in Path("/dev/shm").glob("fastrtps_*"):          # segments left by killed FAST-LIO processes (no ROS process of ours is running)
        f.unlink(missing_ok=True)
    counter = mp.Value("i", 0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init, initargs=(counter,)) as ex:
        futs = {ex.submit(lio_trial, t): i for i, t in enumerate(tasks)}
        rows = [None] * len(tasks)
        for n_done, fut in enumerate(as_completed(futs), 1):          # one line per finished trial: progress is visible
            r = rows[futs[fut]] = fut.result()
            el = time.time() - t0
            print(f"[{n_done:3d}/{len(tasks)}] {el:5.0f}s (ETA {el / n_done * (len(tasks) - n_done) / 60:3.0f} min)  "
                  f"{(label_of(r) or r['kind'])[:46]:46s} {r['kg']:.0f}kg #{r['idx']:2d}  {r['outcome']:8s} "
                  f"{'OK' if r['success'] else '--'}  tries {r.get('tries', 1)}", flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    for f in Path("/dev/shm").glob("fastrtps_*"):
        f.unlink(missing_ok=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(out + "_b.json", "w"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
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


if __name__ == "__main__":
    main()
