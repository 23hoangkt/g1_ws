#!/usr/bin/env python3
"""Step 2: station-relative localization by ICP into a pallet rack, then docking with it in the loop.

Part A (open loop): the robot holds at the dock pose with the true-pose controller while the lidar localizer runs
  on its own; we compare what it reports with the truth.  Per rack variant (plain / bare / clutter) and deskew
  mode; range bias with a CAD-like vs a taught reference; capture range of the initial pose.
Part B (closed loop): the docking controller of Step 0/1 receives a pose chosen like a real stack would: the global
  localizer (modelled as a 10 Hz pose with a constant 3 cm offset to the station) until the robot is within 1.5 m
  of the goal, then the ICP pose.  Same protocol as Step 1: arrival declared when the MEASURED gait-averaged error
  is <= 1 cm / 1 deg for 1 s, outcome judged on the TRUE pelvis pose (<= 3 cm / 3 deg gait-averaged for the next
  5 s).  Starts are 3-6 m in front of the rack (aisle side); every cell sees the same starts, rack layouts and
  noise seeds.  Cells compare a naive tracker (constant-velocity start) with the fixed one (start from the last
  pose, unseen directions and a sanity gate taken from the global pose).

Usage:
  venv/bin/python sim/station_experiment.py --part a --n 20 --out sim/results/station          # -> station_a.json/png
  venv/bin/python sim/station_experiment.py --part b --n 40 --out sim/results/station          # all cells -> station_b.json
  venv/bin/python sim/station_experiment.py --part b --n 40 --only-new --out sim/results/station   # fixed-tracker cells -> station_b_new.json
  venv/bin/python sim/station_experiment.py --part b --load a.json,b.json --out sim/results/station # re-print / re-plot
  venv/bin/python sim/station_experiment.py --part view --out sim/results/station              # station_view.png
(the first Part B run, with the naive tracker, is kept as station_b_naive.json; Part A re-run with the final tracker)
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):      # one BLAS thread per worker process
    os.environ[_v] = "1"

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from dock_domain import ArrivalDetector, DockController, Goal, Params, PoseSensor, SensorSpec, wrap, window_stats
from dock_env import G1Env, POLICY_DT
from dock_experiment import EVAL_SEED, TOL_POS, TOL_YAW, wilson
from icp_domain import TrackerParams
from lidar_model import PTS_PER_FRAME, PTS_PER_STEP, STEPS_PER_FRAME, LidarSim
from station import StationScene
from station_sensor import LocalizerParams, StationLocalizer, teach_reference

GOAL = Goal(0.0, 0.0, 0.0)
T_MAX, T_EVAL = 60.0, 5.0
HANDOVER_M = 1.5                                # m from the goal (by the coarse pose): ICP takes over
COARSE_SIGMA, COARSE_BIAS = 0.01, 0.03          # global localizer: 1 cm noise per update, 3 cm constant offset to the station
VARIANTS = ("plain", "bare", "clutter")
DESKEWS = ("none", "cv", "oracle")
HOLD_S, SKIP_S = 12.0, 4.0                      # Part A: hold time and the settling time that is ignored
deg = math.radians

_ctx = None


def ctx():
    global _ctx
    if _ctx is None:
        env = G1Env("scene_station.xml")
        _ctx = (env, StationScene(env.m))
    return _ctx


def converged(r):
    """The error averaged over the last second is within 2 cm / 2 deg.  (A per-frame test would also count the
    pose-time lag and the jitter of a robot that is marching in place, and cap every cell near 60 %.)"""
    b = r["bias"]
    return math.hypot(b[0], b[1]) <= 0.02 and abs(b[2]) <= deg(2)


def teach_variant(v):
    return "bare" if v == "clutter" else v      # the clutter is exactly what the taught reference does not contain


# ============================================================ Part A ================================================
def open_loop_trial(args):
    """args = (variant, deskew, seed, kw); kw: bias, teach_bias [m], offset (dx, dy, dyaw) or None, hold_s."""
    variant, deskew, seed, kw = args
    env, scene = ctx()
    ref = teach_reference(env, scene, teach_variant(variant), kw.get("teach_bias", 0.0))
    rng = np.random.default_rng(seed)
    scene.apply(variant, rng)
    env.reset(rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(-0.02, 0.02))
    loc = StationLocalizer(env, ref, LocalizerParams(tracker=TrackerParams(deskew=deskew), range_bias=kw.get("bias", 0.0)),
                           seed=seed)
    off = kw.get("offset")
    loc.begin(offset=None if off is None else tuple(off))
    ctrl = DockController(GOAL, "pi_avg", dt=POLICY_DT)
    hold = kw.get("hold_s", HOLD_S)
    for _ in range(int(round(hold / POLICY_DT))):
        env.step(ctrl.step(env.pose), on_substep=loc.on_substep)
    L = [r for r in loc.log if r["t"] >= (hold - 8.0 if hold >= 12 else hold - 1.0)]
    err = np.array([[r["est"][0] - r["true"][0], r["est"][1] - r["true"][1], wrap(r["est"][2] - r["true"][2])] for r in L])
    bias = err.mean(axis=0).tolist()
    return dict(variant=variant, deskew=deskew, seed=seed, kw=kw, bias=bias,
                jitter=err.std(axis=0).tolist(), conv=converged(dict(bias=bias)), ok_frac=float(np.mean([r["ok"] for r in L])),
                n_match=float(np.mean([r["n_match"] for r in L])),
                crb=np.nanmedian([r["sigma"] for r in L], axis=0).tolist(), iters=float(np.mean([r["iters"] for r in loc.log])))


def part_a_tasks(n):
    tasks = []
    for v in VARIANTS:                                                   # A1: rack variant x deskew
        for d in DESKEWS:
            tasks += [(v, d, 1000 + i, dict(tag="A1")) for i in range(n)]
    for b in (0.0, 0.01, 0.02, 0.03):                                    # A2: range bias, CAD-like vs taught reference
        for ref_kind in ("cad", "taught"):
            tasks += [("clutter", "none", 1000 + i, dict(tag="A2", bias=b, teach_bias=(0.0 if ref_kind == "cad" else b),
                                                         ref=ref_kind)) for i in range(n)]
    for v in ("bare", "clutter"):                                        # A3: capture range of the coarse initial pose
        for axis, vals in (("lateral", (0, 4, 8, 12, 16, 24)), ("depth", (0, 4, 8, 12, 16, 24)), ("yaw", (0, 5, 10, 15, 20, 30))):
            for val in vals:
                for i in range(max(8, n // 2)):
                    sgn = 1.0 if i % 2 == 0 else -1.0
                    off = {"lateral": (0.0, sgn * val / 100, 0.0), "depth": (sgn * val / 100, 0.0, 0.0),
                           "yaw": (0.0, 0.0, sgn * deg(val))}[axis]
                    tasks.append((v, "none", 2000 + i, dict(tag="A3", axis=axis, val=val, offset=off, hold_s=6.0)))
    return tasks


def sel(rows, **kv):
    out = []
    for r in rows:
        k = dict(variant=r["variant"], deskew=r["deskew"], **r["kw"])
        if all(k.get(a) == b for a, b in kv.items()):
            out.append(r)
    return out


def a_stats(rows):
    b = np.abs(np.array([r["bias"] for r in rows]))
    j = np.array([r["jitter"] for r in rows])
    return dict(n=len(rows), bias_mean=b.mean(axis=0), bias_p90=np.percentile(b, 90, axis=0), jitter=j.mean(axis=0),
                conv=float(np.mean([converged(r) for r in rows])), ok=float(np.mean([r["ok_frac"] for r in rows])),
                n_match=float(np.mean([r["n_match"] for r in rows])), crb=np.nanmean(np.array([r["crb"] for r in rows]), axis=0))


def print_part_a(rows):
    print("\n== A1: rack variant x deskew (hold at the dock pose, 8 s window; |gait-averaged error| per trial) ==")
    print(f"{'variant':8s} {'deskew':7s} | bias mean / p90 [mm]: {'x':>12s} {'y':>12s} {'yaw [deg]':>12s} | jitter std [mm]: {'x':>5s} {'y':>5s} {'yaw[deg]':>8s} | "
          f"{'tracked':>7s} {'matches':>7s} | predicted 1-sigma (geometry+range noise) x / y [mm], yaw [deg]")
    for v in VARIANTS:
        for d in DESKEWS:
            s = a_stats(sel(rows, tag="A1", variant=v, deskew=d))
            print(f"{v:8s} {d:7s} |                       {1e3 * s['bias_mean'][0]:5.1f}/{1e3 * s['bias_p90'][0]:5.1f} {1e3 * s['bias_mean'][1]:5.1f}/{1e3 * s['bias_p90'][1]:5.1f} "
                  f"{math.degrees(s['bias_mean'][2]):5.2f}/{math.degrees(s['bias_p90'][2]):5.2f} |                 {1e3 * s['jitter'][0]:5.1f} {1e3 * s['jitter'][1]:5.1f} {math.degrees(s['jitter'][2]):8.2f} | "
                  f"{100 * s['ok']:6.0f}% {s['n_match']:7.0f} | " + f"{1e3 * s['crb'][0]:5.1f} / {1e3 * s['crb'][1]:5.1f}, {math.degrees(s['crb'][2]):.2f}")
    print("\n== A2: constant range error of the live sensor (clutter rack, no deskew): signed mean error in x (depth) [mm] ==")
    print(f"{'range bias':>10s} | {'CAD-like ref (no bias)':>24s} | {'taught ref (same bias)':>24s}")
    for b in (0.0, 0.01, 0.02, 0.03):
        cells = []
        for ref_kind in ("cad", "taught"):
            rr = sel(rows, tag="A2", bias=b, ref=ref_kind)
            e = np.array([r["bias"] for r in rr])
            cells.append(f"x {1e3 * e[:, 0].mean():6.1f}  y {1e3 * e[:, 1].mean():6.1f} (p90|y| {1e3 * np.percentile(np.abs(e[:, 1]), 90):4.1f})")
        print(f"{1e3 * b:8.0f} mm | {cells[0]:>24s} | {cells[1]:>24s}")
    print("\n== A3: capture range: % of trials that converge to <= 2 cm / 2 deg and stay (6 s hold) from a fixed initial offset ==")
    for axis, unit in (("lateral", "cm"), ("depth", "cm"), ("yaw", "deg")):
        for v in ("bare", "clutter"):
            vals = sorted({r["kw"]["val"] for r in rows if r["kw"].get("tag") == "A3" and r["kw"]["axis"] == axis})
            line = f"{axis:8s} {v:8s} |"
            for val in vals:
                rr = sel(rows, tag="A3", variant=v, axis=axis, val=val)
                line += f" {val:>3g}{unit}: {100 * np.mean([converged(r) for r in rr]):4.0f}% "
            print(line)


def run_part_a(n, out, workers=11):
    tasks = part_a_tasks(n)
    print(f"Part A: {len(tasks)} trials", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(open_loop_trial, tasks, chunksize=2))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(out + "_a.json", "w"))
    return rows


# ============================================================ Part B ================================================
def start_pose(rng):
    r, phi, psi = rng.uniform(3, 6), rng.uniform(math.pi - deg(60), math.pi + deg(60)), rng.uniform(-math.pi, math.pi)
    return r * math.cos(phi), r * math.sin(phi), psi, r


def closed_loop_trial(args):
    """args = (kind, mode, kg, idx, variant, seed_base, loc_kw, arrive).  kind: oracle | synthetic | icp."""
    kind, mode, kg, idx, variant, seed_base, loc_kw, arrive = args
    env, scene = ctx()
    rng = np.random.default_rng(seed_base + idx)
    x, y, psi, r = start_pose(rng)
    scene.apply(variant, np.random.default_rng(seed_base + idx + 1))
    e = env.reset(x, y, psi, tote_kg=kg)
    loc = sens = coarse = None
    locked = False
    if kind == "icp":
        ref = teach_reference(env, scene, teach_variant(variant), loc_kw.get("teach_bias", 0.0))
        scene.apply(variant, np.random.default_rng(seed_base + idx + 1))        # the teach run changed the scene state
        e = env.reset(x, y, psi, tote_kg=kg)
        tp = TrackerParams(deskew=loc_kw.get("deskew", "none"), predict=loc_kw.get("predict", "cv"))   # "cv" = the first (naive) run
        loc = StationLocalizer(env, ref, LocalizerParams(tracker=tp, range_bias=loc_kw.get("bias", 0.0),
                                                         use_hint=bool(loc_kw.get("hint", False))), seed=seed_base + idx + 3)
        # far from the rack the global localizer (map-based SLAM) drives; it carries a constant offset to the station
        coarse = PoseSensor(SensorSpec(rate_hz=10.0, latency_s=0.1, sigma_pos=COARSE_SIGMA, sigma_yaw=deg(0.5),
                                       bias_pos=COARSE_BIAS, bias_yaw=deg(1.0)), seed=seed_base + idx + 5555, dt=POLICY_DT)
    elif kind == "synthetic":
        sens = PoseSensor(SensorSpec(rate_hz=10.0, latency_s=0.1), seed=seed_base + idx + 7777, dt=POLICY_DT)
    ctrl = DockController(GOAL, mode, Params(), dt=POLICY_DT)
    det = ArrivalDetector(GOAL, *arrive)
    n_max, n_eval = int(T_MAX / POLICY_DT), int(T_EVAL / POLICY_DT)
    poses, meas_hist, k_arr, outcome = [], [], None, "timeout"
    for k in range(n_max + n_eval):
        if loc:
            cm = coarse.measure(e.pose)
            loc.set_hint(cm)
            if not loc.active and math.hypot(cm[0] - GOAL.x, cm[1] - GOAL.y) < HANDOVER_M:
                loc.start(cm)                                    # close enough to see the rack: hand over to ICP
            locked = locked or (loc.active and loc.n_valid >= 3)  # once locked on, stay on ICP (it holds its last fix)
            meas = loc.measure() if locked else cm
        else:
            meas = sens.measure(e.pose) if sens else e.pose
        cmd = ctrl.step(meas)
        e.step(cmd, on_substep=loc.on_substep if loc else None)
        poses.append(e.pose)
        meas_hist.append(meas)
        if e.fell:
            outcome = "fell"
            break
        if k_arr is None:
            if det.update(meas):
                k_arr = k
        elif k >= k_arr + n_eval:
            outcome = "judged"
            break
        if k_arr is None and k >= n_max:
            break
    out = dict(kind=kind, mode=mode, kg=kg, idx=idx, variant=variant, outcome=outcome, start_dist=float(r), t_arr=None,
               success=False, loc_kw=loc_kw)
    if loc:
        out["icp_ok"] = float(np.mean([f["ok"] for f in loc.log])) if loc.log else 0.0
        out["locked"] = bool(locked)
    if outcome == "judged":
        win = poses[k_arr + 1:k_arr + 1 + n_eval]
        s = window_stats(win, GOAL, history=poses[max(0, k_arr - 39):k_arr + 1])
        out.update(s)
        out["t_arr"] = (k_arr + 1) * POLICY_DT
        out["success"] = bool(s["avg_max"] <= TOL_POS and s["yaw_avg_max"] <= TOL_YAW)
        # offset of what the controller saw relative to the truth, averaged over the judged window (the Step 1 "bias")
        m = np.array(meas_hist[k_arr + 1:k_arr + 1 + n_eval]) - np.array(win)
        m[:, 2] = [wrap(v) for v in m[:, 2]]
        out["meas_off"] = np.abs(m.mean(axis=0)).tolist()
        out["meas_off_xy"] = float(np.hypot(m.mean(axis=0)[0], m.mean(axis=0)[1]))
    return out


NAIVE = dict(predict="cv", hint=False)       # the first run: start each fix from a constant-velocity extrapolation
FIXED = dict(predict="hold", hint=True)      # start from the last pose; unseen directions and a sanity gate from the global pose
B_CELLS = [  # (label, short label, kind, variant, loc_kw)
    ("oracle pose", "oracle", "oracle", "bare", {}),
    ("synthetic 10 Hz, 0.1 s", "synthetic", "synthetic", "bare", {}),
    ("ICP bare rack, naive tracker", "bare\nnaive", "icp", "bare", NAIVE),
    ("ICP cluttered rack, naive tracker", "clutter\nnaive", "icp", "clutter", NAIVE),
    ("ICP bare rack, hold + global gate", "bare\nfixed", "icp", "bare", FIXED),
    ("ICP cluttered rack, hold, no gate", "clutter\nhold only", "icp", "clutter", dict(predict="hold", hint=False)),
    ("ICP cluttered rack, hold + global gate", "clutter\nfixed", "icp", "clutter", FIXED),
    ("ICP plain flat face, hold + global gate", "flat face\nfixed", "icp", "plain", FIXED),
    ("ICP cluttered, +2 cm range error, CAD-like ref", "+2 cm, CAD ref\nfixed", "icp", "clutter", dict(FIXED, bias=0.02, teach_bias=0.0)),
    ("ICP cluttered, +2 cm range error, taught ref", "+2 cm, taught ref\nfixed", "icp", "clutter", dict(FIXED, bias=0.02, teach_bias=0.02)),
]
# The plain flat face is run closed-loop only WITH the global pose: a flat face cannot see the robot move sideways, so
# without fusion the lateral estimate cannot follow the robot and the loop runs away (that says nothing about ICP).


def norm_kw(kw):
    return {"predict": "cv", "hint": False, **kw}          # rows of the first run have no predict/hint keys


def part_b_tasks(n, modes=("pi_avg",), kgs=(0.0, 3.0), arrive=(0.01, deg(1)), cells=None, seed=EVAL_SEED):
    cells = B_CELLS if cells is None else cells
    return [(kind, m, kg, i, v, seed, kw, arrive) for (_, _, kind, v, kw) in cells for kg in kgs for m in modes for i in range(n)]


def summ(rows):
    """Success rate with a Wilson interval, arrival and fall rates, median time to arrive."""
    n = len(rows)
    judged = [r for r in rows if r["outcome"] == "judged"]
    succ = sum(r["success"] for r in rows)
    return dict(n=n, success=succ / n, ci=wilson(succ, n), arrived=len(judged) / n,
                fell=sum(r["outcome"] == "fell" for r in rows) / n,
                t_med=float(np.median([r["t_arr"] for r in judged])) if judged else float("nan"))


def label_of(r):
    for lab, _, kind, v, kw in B_CELLS:
        if (kind, v, norm_kw(kw)) == (r["kind"], r["variant"], norm_kw(r["loc_kw"])):
            return lab
    return None


def print_part_b(rows):
    print(f"\n{'sensor':48s} {'mode':7s} {'tote':>5s} {'success':>8s} {'95% CI':>11s} {'arrived':>8s} {'fell':>5s} {'t_arr med [s]':>13s} "
          f"{'offset seen-vs-true xy: med / p90 [cm]':>40s}  failure causes")
    for lab, _, kind, v, kw in B_CELLS:
        for mode in sorted({r["mode"] for r in rows}):
            for kg in sorted({r["kg"] for r in rows}):
                rr = [r for r in rows if label_of(r) == lab and r["mode"] == mode and r["kg"] == kg]
                if not rr:
                    continue
                s = summ(rr)
                offs = [100 * r["meas_off_xy"] for r in rr if "meas_off_xy" in r]
                causes = dict(position=0, yaw=0, unconfirmed=0, fell=0)
                for r in rr:
                    if r["outcome"] == "timeout":
                        causes["unconfirmed"] += 1
                    elif r["outcome"] == "fell":
                        causes["fell"] += 1
                    elif not r["success"]:
                        causes["position" if r["avg_max"] > TOL_POS else "yaw"] += 1
                print(f"{lab:48s} {mode:7s} {kg:4.0f}kg {100 * s['success']:7.0f}% [{100 * s['ci'][0]:3.0f},{100 * s['ci'][1]:3.0f}]% {100 * s['arrived']:7.0f}% "
                      f"{100 * s['fell']:4.0f}% {s['t_med']:13.1f} {np.median(offs) if offs else float('nan'):17.2f} /{np.percentile(offs, 90) if offs else float('nan'):6.2f}"
                      f"          " + "  ".join(f"{k} {v_}" for k, v_ in causes.items() if v_))
        print()


def run_part_b(n, out, workers=11, modes=("pi_avg",), only_new=False, seed=EVAL_SEED):
    cells = [c for c in B_CELLS if c[4].get("predict") == "hold"] if only_new else None
    tasks = part_b_tasks(n, modes, cells=cells, seed=seed)
    print(f"Part B: {len(tasks)} trials (seeds {seed}+)", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(closed_loop_trial, tasks, chunksize=1))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(out + ("_b_new.json" if only_new else "_b.json"), "w"))
    return rows


# ============================================================ plots ================================================
def plot_a(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(none="#4477aa", cv="#ee6677", oracle="#228833")
    fig, ax = plt.subplots(2, 3, figsize=(18, 9))
    for k, (name, scale, unit, budget) in enumerate((("x (depth, along the rack normal)", 1e3, "mm", 20), ("y (lateral)", 1e3, "mm", 20),
                                                    ("yaw", 1.0, "deg", 2))):
        a = ax[0, k]
        for j, d in enumerate(DESKEWS):
            for i, v in enumerate(VARIANTS):
                s = a_stats(sel(rows, tag="A1", variant=v, deskew=d))
                mean = s["bias_mean"][k] * scale if k < 2 else math.degrees(s["bias_mean"][k])
                p90 = s["bias_p90"][k] * scale if k < 2 else math.degrees(s["bias_p90"][k])
                a.bar(i + (j - 1) * 0.27, mean, 0.25, color=col[d], label=f"deskew {d}" if i == 0 else None)
                a.plot([i + (j - 1) * 0.27], [p90], "k_", ms=10)
        a.axhline(budget, color="k", ls=":", lw=1); a.set_yscale("log"); a.set_xticks(range(3), VARIANTS)
        a.set_ylim(0.1, 800) if k < 2 else a.set_ylim(0.005, 4)
        a.set_ylabel(f"|gait-averaged error| [{unit}], bar = mean, tick = p90"); a.set_title(f"A1  {name}")
        if k == 0:
            a.legend(fontsize=8, loc="upper left")
    a = ax[1, 0]
    for ref_kind, c, mk in (("cad", "#cc3311", "o"), ("taught", "#228833", "s")):
        bs = [0.0, 0.01, 0.02, 0.03]
        ys = [1e3 * np.mean([r["bias"][0] for r in sel(rows, tag="A2", bias=b, ref=ref_kind)]) for b in bs]
        a.plot([1e3 * b for b in bs], ys, c=c, marker=mk, label={"cad": "CAD-like reference (no range error)", "taught": "taught with the same sensor"}[ref_kind])
    a.axhline(0, color="k", lw=0.5); a.axhline(-20, color="k", ls=":", lw=1); a.axhline(20, color="k", ls=":", lw=1)
    a.set_xlabel("constant range error of the live sensor [mm]"); a.set_ylabel("mean depth error [mm]"); a.set_title("A2  range error vs reference type"); a.legend(fontsize=8)
    for k, (axis, unit) in enumerate((("lateral", "cm"), ("depth", "cm"), ("yaw", "deg"))):
        pass
    a = ax[1, 1]
    for v, c in (("bare", "#4477aa"), ("clutter", "#ee6677")):
        for axis, ls in (("lateral", "-"), ("depth", "--")):
            vals = sorted({r["kw"]["val"] for r in rows if r["kw"].get("tag") == "A3" and r["kw"]["axis"] == axis})
            a.plot(vals, [100 * np.mean([converged(r) for r in sel(rows, tag="A3", variant=v, axis=axis, val=x)]) for x in vals], c=c, ls=ls, marker="o", ms=4, label=f"{v}, {axis}")
    a.set_xlabel("initial position error [cm]"); a.set_ylabel("converged to <= 2 cm / 2 deg [%]"); a.set_title("A3  capture range (position)"); a.legend(fontsize=8); a.set_ylim(-3, 105)
    a = ax[1, 2]
    for v, c in (("bare", "#4477aa"), ("clutter", "#ee6677")):
        vals = sorted({r["kw"]["val"] for r in rows if r["kw"].get("tag") == "A3" and r["kw"]["axis"] == "yaw"})
        a.plot(vals, [100 * np.mean([converged(r) for r in sel(rows, tag="A3", variant=v, axis="yaw", val=x)]) for x in vals], c=c, marker="o", ms=4, label=v)
    a.set_xlabel("initial yaw error [deg]"); a.set_ylabel("converged [%]"); a.set_title("A3  capture range (yaw)"); a.legend(fontsize=8); a.set_ylim(-3, 105)
    fig.suptitle("Station-relative ICP at the dock pose (robot marching in place, true-pose controller holding it); dotted = Step 1 budget (2 cm / 2 deg)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=110)
    print("plot saved:", path)


def plot_b(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kgs = sorted({r["kg"] for r in rows})
    fig, ax = plt.subplots(1, 3, figsize=(21, 6))
    cells = [c for c in B_CELLS if any(label_of(r) == c[0] for r in rows)]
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
    ax[0].set_xticks(range(len(kgs)), [f"{k:.0f} kg tote" for k in kgs]); ax[0].set_ylim(0, 150); ax[0].set_ylabel("success [%]")
    ax[0].axhline(90, color="k", ls=":", lw=1); ax[0].legend(fontsize=6.5, loc="upper center", ncol=2)
    ax[0].set_title("Docking success with the pose source in the loop (pi_avg)")
    data, labs = [], []
    for lab, short, kind, v, kw in cells:
        if kind != "icp":
            continue
        for kg in kgs:
            offs = [100 * r["meas_off_xy"] for r in rows if label_of(r) == lab and r["kg"] == kg and "meas_off_xy" in r]
            data.append(offs or [np.nan]); labs.append(f"{short}\n{kg:.0f} kg")
    ax[1].boxplot(data, labels=labs, showfliers=True); ax[1].axhline(2, color="k", ls=":", lw=1)
    ax[1].set_yscale("log"); ax[1].set_ylabel("|mean(pose seen - true pose)|, 5 s window [cm]")
    ax[1].set_title("Offset between what the controller saw and the truth (arrived trials)"); ax[1].tick_params(axis="x", labelsize=6, rotation=90)
    data, labs = [], []
    for lab, short, kind, v, kw in cells:
        t = [r["t_arr"] for r in rows if label_of(r) == lab and r["t_arr"] is not None]
        data.append(t or [np.nan]); labs.append(short)
    ax[2].boxplot(data, labels=labs, showfliers=True); ax[2].set_ylabel("time to declare arrival [s]"); ax[2].set_title("Time to dock")
    ax[2].tick_params(axis="x", labelsize=6, rotation=90)
    fig.tight_layout(); fig.savefig(path, dpi=110)
    print("plot saved:", path)


def plot_view(path, hold_s=8.0):
    """What the head lidar sees at the dock pose: the robot marches in place for hold_s seconds, every ray is placed in
    the world with its own true sensor pose.  Top view (x forward) and front view (y right, z up)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    env, scene = ctx()
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for c, variant in enumerate(VARIANTS):
        scene.apply(variant, np.random.default_rng(3))
        env.reset(0.0, 0.0, 0.0)
        lidar = LidarSim(env.m, env.d, seed=1)
        ctrl = DockController(GOAL, "pi_avg", dt=POLICY_DT)
        n, chunks = [0], []

        def hook(i):
            n[0] += 1
            s, fr = (n[0] - 1) % STEPS_PER_FRAME, (n[0] - 1) // STEPS_PER_FRAME
            R, p, pts = lidar.cast(fr * PTS_PER_FRAME + s * PTS_PER_STEP + np.arange(PTS_PER_STEP))
            if n[0] * 0.0025 > 3.0:
                chunks.append(pts @ R.T + p)

        for _ in range(int(hold_s / POLICY_DT)):
            env.step(ctrl.step(env.pose), on_substep=hook)
        P = np.concatenate(chunks)
        P = P[(P[:, 0] < 1.6) & (np.abs(P[:, 1]) < 1.8)]
        ax[0, c].scatter(P[:, 0], P[:, 1], s=0.2, alpha=0.25)
        ax[0, c].set_xlim(-0.2, 1.4); ax[0, c].set_ylim(-1.8, 1.8); ax[0, c].set_aspect("equal")
        ax[0, c].set_xlabel("x forward [m]"); ax[0, c].set_ylabel("y [m]"); ax[0, c].set_title(f"{variant}: top view")
        ax[0, c].plot([0], [0], "r^", ms=9)
        ax[1, c].scatter(P[:, 1], P[:, 2], s=0.2, alpha=0.25)
        ax[1, c].set_xlim(-1.8, 1.8); ax[1, c].set_ylim(0.0, 2.3); ax[1, c].set_aspect("equal")
        ax[1, c].axhline(1.21, color="r", lw=0.8, ls="--"); ax[1, c].text(-1.75, 1.24, "lidar height 1.21 m", color="r", fontsize=8)
        ax[1, c].set_xlabel("y [m]"); ax[1, c].set_ylabel("z [m]"); ax[1, c].set_title(f"{variant}: front view (nothing below ~1.0 m is seen)")
    fig.suptitle("What the head Mid-360 sees 0.55 m from the rack face while the G1 marches in place (8 s, 3-8 s kept)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=100)
    print("plot saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("a", "b", "view"), required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=None, help="prefix; writes <out>_<part>.json and .png")
    ap.add_argument("--load", default=None, help="json to re-print / re-plot without simulating")
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--modes", default="pi_avg")
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="part b: seed base (starts, rack layouts, noise); the tracker was designed on the default")
    ap.add_argument("--only-new", action="store_true", help="part b: run only the cells of the fixed tracker (hold prediction)")
    args = ap.parse_args()
    if args.part == "view":
        plot_view((args.out or "station") + "_view.png")
        return
    if args.part == "a":
        rows = json.load(open(args.load)) if args.load else run_part_a(args.n, args.out, args.workers)
        print_part_a(rows)
        if args.out:
            plot_a(rows, args.out + "_a.png")
    else:
        rows = ([r for f in args.load.split(",") for r in json.load(open(f))] if args.load
                else run_part_b(args.n, args.out, args.workers, tuple(args.modes.split(",")), args.only_new, args.seed))
        print_part_b(rows)
        if args.out:
            plot_b(rows, args.out + "_b.png")


if __name__ == "__main__":
    main()
