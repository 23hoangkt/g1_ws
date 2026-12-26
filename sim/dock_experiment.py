#!/usr/bin/env python3
"""Monte Carlo: how precisely can the G1 policy dock at a station when the controller knows its true pose?

Each trial starts 3-6 m from the goal with a random bearing and heading, optionally carrying a tote,
and runs a DockController (dock_domain.py) through the G1Env adapter (dock_env.py).

'Arrived' = the gait-averaged pose stays within 3 cm / 3 deg for 1 s (mode "stop": the controller's own
goal checker fires).  The trial is then judged on the next 5 s, the time a hand would need to work:
  success       = the gait-averaged error stays within 3 cm / 3 deg for the whole 5 s
  success_inst  = the instantaneous error (not averaged over a gait period) stays within 5 cm / 5 deg
                  (what a hand would see at any single instant; looser thresholds, but no averaging)

Every strategy and payload sees the same start poses (paired comparison).  Parameter tuning uses
different seeds from the evaluation.

Usage:
  venv/bin/python sim/dock_experiment.py --tune                  # small grid on tuning seeds
  venv/bin/python sim/dock_experiment.py --n 100 --out sim/results/dock_oracle
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dataclasses import replace

import numpy as np

from dock_domain import ArrivalDetector, DockController, Goal, Params, PoseSensor, SensorSpec, window_stats
from dock_env import G1Env, POLICY_DT

GOAL = Goal(0.0, 0.0, 0.0)
TOL_POS, TOL_YAW = 0.03, math.radians(3)
TOL_POS_INST, TOL_YAW_INST = 0.05, math.radians(5)
T_MAX, T_EVAL = 60.0, 5.0
EVAL_SEED, TUNE_SEED = 10_000, 50_000

_env = None


def env():
    global _env
    if _env is None:
        _env = G1Env()
    return _env


def run_trial(args):
    """args = (mode, kg, idx, params_dict, seed_base, sensor, arrive).  sensor = dict of SensorSpec fields, or None
    for a perfect sensor.  arrive = (pos_m, yaw_rad) margin for declaring arrival, or None to declare it at the success
    tolerance (the Step 0 protocol; it declares while the error is still converging).  The controller sees only the
    sensor's pose; 'arrived' is declared from that measured pose (as the real robot would), and the outcome is judged
    on the TRUE pelvis pose against the success tolerance."""
    mode, kg, idx, pdict, seed_base, sensor, arrive = args
    rng = np.random.default_rng(seed_base + idx)
    r, phi, psi = rng.uniform(3, 6), rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)
    e = env().reset(r * math.cos(phi), r * math.sin(phi), psi, tote_kg=kg)
    spec = SensorSpec(**(sensor or {}))
    if spec.mount == "head_2d":
        spec = replace(spec, lever_xy=e.imu_lever)
    sens = PoseSensor(spec, seed=seed_base + idx + 7777, dt=POLICY_DT)
    ctrl = DockController(GOAL, mode, Params(**pdict) if pdict else None, dt=POLICY_DT)
    det = ArrivalDetector(GOAL, *(arrive or (TOL_POS, TOL_YAW)))
    n_max, n_eval = int(T_MAX / POLICY_DT), int(T_EVAL / POLICY_DT)
    poses, k_arr, outcome = [], None, "timeout"
    for k in range(n_max + n_eval):
        meas = sens.measure(e.pose, e.imu_pose if spec.mount == "head_2d" else None)
        cmd = ctrl.step(meas)
        e.step(cmd)
        poses.append(e.pose)                          # true pelvis pose, for judging
        if e.fell:
            outcome = "fell"
            break
        if k_arr is None:
            if (ctrl.frozen if mode == "stop" else det.update(meas)):
                k_arr = k
        elif k >= k_arr + n_eval:
            outcome = "judged"
            break
        if k_arr is None and k >= n_max:
            break
    out = dict(mode=mode, kg=kg, idx=idx, outcome=outcome, start_dist=float(r), t_arr=None, success=False,
               success_inst=False, sensor=sensor, arrive=arrive)
    if outcome == "judged":
        win = poses[k_arr + 1:k_arr + 1 + n_eval]
        s = window_stats(win, GOAL, history=poses[max(0, k_arr - 39):k_arr + 1])
        out.update(s)
        out["t_arr"] = (k_arr + 1) * POLICY_DT
        out["success"] = bool(s["avg_max"] <= TOL_POS and s["yaw_avg_max"] <= TOL_YAW)
        out["success_inst"] = bool(s["inst_max"] <= TOL_POS_INST and s["yaw_inst_max"] <= TOL_YAW_INST)
    if idx < 3:                                       # keep a few traces for plotting (10 Hz)
        ma = ArrivalDetector(GOAL, 1, 1)              # reuse its moving average for the gait-averaged trace
        inst, avg = [], []
        from dock_domain import body_error
        for p in poses:
            inst.append(math.hypot(*body_error(GOAL, p)[:2]))
            avg.append(math.hypot(*body_error(GOAL, ma.avg.update(p))[:2]))
        out["trace"] = dict(t=(np.arange(len(poses)) * POLICY_DT)[::5].tolist(), inst=np.array(inst)[::5].tolist(),
                            avg=np.array(avg)[::5].tolist(), t_arr=out["t_arr"])
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(rows):
    n = len(rows)
    judged = [r for r in rows if r["outcome"] == "judged"]
    succ = sum(r["success"] for r in rows)
    lo, hi = wilson(succ, n)
    return dict(n=n, success=succ / n, ci=(lo, hi), success_inst=sum(r["success_inst"] for r in rows) / n,
                arrived=len(judged) / n, fell=sum(r["outcome"] == "fell" for r in rows) / n,
                t_med=float(np.median([r["t_arr"] for r in judged])) if judged else float("nan"),
                t_p90=float(np.percentile([r["t_arr"] for r in judged], 90)) if judged else float("nan"),
                avg_med=float(np.median([r["avg_max"] for r in judged])) * 100 if judged else float("nan"),
                avg_p95=float(np.percentile([r["avg_max"] for r in judged], 95)) * 100 if judged else float("nan"),
                inst_p95=float(np.percentile([r["inst_max"] for r in judged], 95)) * 100 if judged else float("nan"))


def print_table(results, modes, kgs):
    print(f"{'strategy':8s} {'tote':>5s} {'success':>9s} {'95% CI':>13s} {'inst<=5cm':>10s} {'arrived':>8s} {'fell':>5s} "
          f"{'t_arr med/p90 [s]':>18s} {'hold err (gait-avg max) med/p95 [cm]':>38s} {'inst max p95 [cm]':>18s}")
    for kg in kgs:
        for mode in modes:
            rows = [r for r in results if r["mode"] == mode and r["kg"] == kg]
            s = summarize(rows)
            print(f"{mode:8s} {kg:4.0f}kg {100 * s['success']:8.0f}% [{100 * s['ci'][0]:3.0f},{100 * s['ci'][1]:3.0f}]% "
                  f"{100 * s['success_inst']:9.0f}% {100 * s['arrived']:7.0f}% {100 * s['fell']:4.0f}% "
                  f"{s['t_med']:9.1f} /{s['t_p90']:6.1f} {s['avg_med']:20.1f} /{s['avg_p95']:7.1f} {s['inst_p95']:18.1f}")
        print()


def plot(results, modes, kgs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(stop="#999999", p="#4477aa", pi="#ee6677", pi_avg="#228833")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    w = 0.8 / len(modes)
    for j, mode in enumerate(modes):
        for i, kg in enumerate(kgs):
            s = summarize([r for r in results if r["mode"] == mode and r["kg"] == kg])
            x = i + (j - (len(modes) - 1) / 2) * w
            ax[0, 0].bar(x, 100 * s["success"], w * 0.9, color=colors[mode], label=mode if i == 0 else None,
                         yerr=[[100 * (s["success"] - s["ci"][0])], [100 * (s["ci"][1] - s["success"])]], capsize=2)
    ax[0, 0].set_xticks(range(len(kgs)), [f"{k:.0f} kg tote" for k in kgs])
    ax[0, 0].set_ylabel("success [%]"); ax[0, 0].set_ylim(0, 105); ax[0, 0].legend(title="strategy")
    ax[0, 0].set_title(f"Held within {TOL_POS * 100:.0f} cm / {math.degrees(TOL_YAW):.0f} deg for {T_EVAL:.0f} s (gait-averaged)")
    kg0 = kgs[0]
    data = [[100 * r["avg_max"] for r in results if r["mode"] == m and r["kg"] == kg0 and r["outcome"] == "judged"] or [np.nan]
            for m in modes]
    ax[0, 1].boxplot(data, labels=modes, showfliers=True)
    ax[0, 1].axhline(TOL_POS * 100, color="k", ls="--", lw=1)
    ax[0, 1].set_yscale("log"); ax[0, 1].set_ylabel("worst gait-averaged error in the 5 s window [cm]")
    ax[0, 1].set_title(f"Hold error, {kg0:.0f} kg (dashed = {TOL_POS * 100:.0f} cm)")
    for a, kg in ((ax[1, 0], kgs[0]), (ax[1, 1], kgs[-1])):
        for mode in modes:
            tr = next((r["trace"] for r in results if r["mode"] == mode and r["kg"] == kg and r["idx"] == 0), None)
            if tr is None:
                continue
            a.plot(tr["t"], np.array(tr["avg"]) * 100, color=colors[mode], lw=1.3, label=mode)
            if tr["t_arr"]:
                a.axvline(tr["t_arr"], color=colors[mode], ls=":", lw=1)
        a.axhline(TOL_POS * 100, color="k", ls="--", lw=1)
        a.set_yscale("log"); a.set_ylim(0.3, 600); a.set_xlabel("time [s]"); a.set_ylabel("gait-averaged position error [cm]")
        a.set_title(f"Example run (same start), {kg:.0f} kg; dotted = arrival, then 5 s judged"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120)
    print("plot saved:", path)


def tune(n):
    grid = [dict(kp=kp, ki=ki) for kp in (0.5, 0.8, 1.2) for ki in (0.05, 0.15, 0.3)]
    tasks = [("pi", kg, i, g, TUNE_SEED, None, None) for g in grid for kg in (0.0, 3.0) for i in range(n)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(run_trial, tasks, chunksize=4))
    print(f"tuning grid, mode pi, {n} trials per cell (tuning seeds, not the evaluation seeds)")
    print(f"{'kp':>5s} {'ki':>5s} | {'0 kg success':>13s} {'t_arr':>6s} | {'3 kg success':>13s} {'t_arr':>6s}")
    for g in grid:
        line = f"{g['kp']:5.2f} {g['ki']:5.2f} |"
        for kg in (0.0, 3.0):
            idxs = [i for i, t in enumerate(tasks) if t[3] == g and t[1] == kg]
            s = summarize([res[i] for i in idxs])
            line += f" {100 * s['success']:12.0f}% {s['t_med']:6.1f} |"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--modes", default="stop,p,pi,pi_avg")
    ap.add_argument("--kgs", default="0,2,3")
    ap.add_argument("--out", default=None, help="prefix for <out>.json and <out>.png")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--arrive-cm", type=float, default=None, help="declare arrival at this measured error [cm] (and the same number of deg); default = success tolerance")
    ap.add_argument("--tune-seeds", action="store_true", help="use the tuning seeds instead of the evaluation seeds")
    ap.add_argument("--load", default=None, help="re-summarize / re-plot a saved <prefix>.json without simulating")
    ap.add_argument("--sensor", default=None, help='JSON dict of SensorSpec fields, e.g. \'{"rate_hz":10,"latency_s":0.1}\'')
    ap.add_argument("--params", default=None, help='JSON dict overriding Params, e.g. \'{"kp":1.2,"ki":0.15}\'')
    args = ap.parse_args()
    if args.tune:
        tune(min(args.n, 24))
        return
    modes, kgs = args.modes.split(","), [float(k) for k in args.kgs.split(",")]
    if args.load:
        results = json.load(open(args.load))
        print_table(results, modes, kgs)
        if args.out:
            plot(results, modes, kgs, args.out + ".png")
        return
    pdict = json.loads(args.params) if args.params else None
    sensor = json.loads(args.sensor) if args.sensor else None
    arrive = (args.arrive_cm / 100, math.radians(args.arrive_cm)) if args.arrive_cm is not None else None
    seed = TUNE_SEED if args.tune_seeds else EVAL_SEED
    tasks = [(m, kg, i, pdict, seed, sensor, arrive) for kg in kgs for m in modes for i in range(args.n)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_trial, tasks, chunksize=4))
    print(f"{len(tasks)} trials in {time.time() - t0:.0f} s\n")
    print_table(results, modes, kgs)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.out + ".json", "w"))
        plot(results, modes, kgs, args.out + ".png")


if __name__ == "__main__":
    main()
