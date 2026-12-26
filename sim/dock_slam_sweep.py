#!/usr/bin/env python3
"""Step 1: how accurate must the SLAM pose be for docking?

One-factor-at-a-time sweeps around a nominal LIO-like sensor (10 Hz updates, 0.1 s old, no noise, no bias).
The controller sees only the sensor's pose and declares arrival from it once the gait-averaged MEASURED error is
within a margin (default 1 cm / 1 deg) for 1 s; success is judged on the TRUE pelvis pose: gait-averaged error
within 3 cm / 3 deg for the following 5 s.  (Declaring arrival right at 3 cm / 3 deg, as the first version of this
sweep did, catches the error while it is still converging and mostly measures that margin.)
Same start poses as Step 0 (seeds 10000+idx) and common random numbers across cells.

Usage:
  venv/bin/python sim/dock_slam_sweep.py --n 60 --out sim/results/dock_slam
  venv/bin/python sim/dock_slam_sweep.py --load sim/results/dock_slam.json --out sim/results/dock_slam   # re-plot
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dock_experiment import EVAL_SEED, TOL_POS, TOL_YAW, run_trial, summarize, wilson

NOMINAL = dict(rate_hz=10.0, latency_s=0.1)
deg = math.radians
KGS = (0.0, 3.0)

# numeric sweeps: name -> (axis label, x values, x -> SensorSpec overrides, controllers to run)
SWEEPS = {
    "noise": ("position noise per update and axis [cm]", [0, 0.5, 1, 2, 3, 5], lambda x: dict(sigma_pos=x / 100), ("pi_avg",)),
    "yaw_noise": ("yaw noise per update [deg]", [0, 0.25, 0.5, 1, 2], lambda x: dict(sigma_yaw=deg(x)), ("pi_avg",)),
    "bias": ("constant localization offset [cm]", [0, 0.5, 1, 2, 3, 5], lambda x: dict(bias_pos=x / 100), ("pi_avg",)),
    "yaw_bias": ("constant yaw offset [deg]", [0, 0.5, 1, 2, 3, 5], lambda x: dict(bias_yaw=deg(x)), ("pi_avg",)),
    "latency": ("pose age [s]", [0, 0.1, 0.2, 0.3, 0.5, 0.8], lambda x: dict(latency_s=x), ("pi", "pi_avg")),
    "rate": ("pose update rate [Hz] (age 0.1 s)", [50, 10, 5, 2, 1], lambda x: dict(rate_hz=float(x)), ("pi", "pi_avg")),
}
# categorical comparisons: name -> [(label, overrides)], controllers
CATS = {
    "mount": ([("pelvis\n(exact)", {}), ("head, static\nplanar offset", dict(mount="head_2d"))], ("pi", "pi_avg")),
    "composite": ([("ideal\n50 Hz, 0 s", dict(rate_hz=50.0, latency_s=0.0)), ("nominal LIO\n10 Hz, 0.1 s", {}),
                   ("realistic\n+0.15 s, 0.5 cm, 0.2 deg,\n1 cm / 0.3 deg offset",
                    dict(latency_s=0.15, sigma_pos=0.005, sigma_yaw=deg(0.2), bias_pos=0.01, bias_yaw=deg(0.3)))],
                  ("pi", "pi_avg")),
}


def spec_of(over):
    return {**NOMINAL, **over}


def key(mode, kg, spec):
    return f"{mode}|{kg}|{json.dumps(spec, sort_keys=True)}"


def all_cells():
    cells = {}
    for _, (_, xs, f, modes) in SWEEPS.items():
        for x in xs:
            for m in modes:
                for kg in KGS:
                    cells[key(m, kg, spec_of(f(x)))] = (m, kg, spec_of(f(x)))
    for _, (items, modes) in CATS.items():
        for _, over in items:
            for m in modes:
                for kg in KGS:
                    cells[key(m, kg, spec_of(over))] = (m, kg, spec_of(over))
    return cells


def success_of(results, mode, kg, spec):
    rows = [r for r in results if key(r["mode"], r["kg"], r["sensor"]) == key(mode, kg, spec)]
    return summarize(rows), rows


def print_report(results):
    for name, (label, xs, f, modes) in SWEEPS.items():
        print(f"\n== {name}: {label} ==   (success %, * = some trials never confirmed arrival)")
        print("   " + " " * 12 + "".join(f"{x:>8g}" for x in xs))
        for m in modes:
            for kg in KGS:
                line = f"   {m:7s}{kg:3.0f}kg "
                for x in xs:
                    s, _ = success_of(results, m, kg, spec_of(f(x)))
                    line += f"{100 * s['success']:7.0f}{'*' if s['arrived'] < 0.995 else ' '}"
                print(line)
    for name, (items, modes) in CATS.items():
        print(f"\n== {name} ==   (success %, median time to dock in brackets)")
        for label, over in items:
            line = f"   {label.replace(chr(10), ' '):62s}"
            for m in modes:
                for kg in KGS:
                    s, _ = success_of(results, m, kg, spec_of(over))
                    line += f" {m} {kg:.0f}kg {100 * s['success']:4.0f}% ({s['t_med']:3.0f}s)"
            print(line)
    print("\n== why trials fail, for cells below 90 % (position = gait-averaged error > 3 cm; yaw = > 3 deg; "
          "unconfirmed = arrival never declared; fell) ==")
    todo = [(f"{name} = {x:g}", "pi_avg", kg, spec_of(f(x))) for name, (_, xs, f, _) in SWEEPS.items() for x in xs for kg in KGS]
    todo += [(f"{name}: {lab.replace(chr(10), ' ')}", m, kg, spec_of(over)) for name, (items, modes) in CATS.items()
             for lab, over in items for m in modes for kg in KGS]
    for lab, m, kg, spec in todo:
        s, rows = success_of(results, m, kg, spec)
        if s["success"] >= 0.9:
            continue
        c = dict(position=0, yaw=0, both=0, unconfirmed=0, fell=0)
        for r in rows:
            if r["outcome"] == "timeout":
                c["unconfirmed"] += 1
            elif r["outcome"] == "fell":
                c["fell"] += 1
            elif not r["success"]:
                p, w = r["avg_max"] > TOL_POS, r["yaw_avg_max"] > TOL_YAW
                c["both" if p and w else "position" if p else "yaw" if w else "position"] += 1
        print(f"   {lab:58s} {m:7s}{kg:3.0f}kg  success {100 * s['success']:3.0f}%  " + "  ".join(f"{k} {v}" for k, v in c.items() if v))
    print("\n== largest tested value that still keeps >= 90 % success (pi_avg) ==")
    for name, (label, xs, f, modes) in SWEEPS.items():
        out = []
        for kg in KGS:
            ok = [x for x in xs if success_of(results, "pi_avg", kg, spec_of(f(x)))[0]["success"] >= 0.9]
            nxt = [x for x in xs if x not in ok]
            out.append(f"{kg:.0f} kg: " + (f"up to {max(ok):g}" if ok else "none") + (f" (fails at {min(nxt, key=abs) if nxt else '-'})" if nxt else " (all pass)"))
        print(f"   {name:10s} {label:46s} " + "   ".join(out))


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {0.0: "#4477aa", 3.0: "#cc3311"}
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    for a, (name, (label, xs, f, modes)) in zip(axes.flat, SWEEPS.items()):
        for m in modes:
            for kg in KGS:
                ss = [success_of(results, m, kg, spec_of(f(x)))[0] for x in xs]
                y = np.array([100 * s["success"] for s in ss])
                lo = np.array([100 * s["ci"][0] for s in ss]); hi = np.array([100 * s["ci"][1] for s in ss])
                a.errorbar(range(len(xs)), y, yerr=[y - lo, hi - y] if m == "pi_avg" else None, color=col[kg],
                           ls="-" if m == "pi_avg" else "--", marker="o", ms=4, capsize=2,
                           label=f"{m}, {kg:.0f} kg")
        a.axhline(90, color="k", ls=":", lw=1)
        a.set_xticks(range(len(xs)), [f"{x:g}" for x in xs]); a.set_ylim(-3, 105)
        a.set_xlabel(label); a.set_ylabel("success [%]"); a.set_title(name)
    axes.flat[0].legend(fontsize=8, loc="lower left")
    for a, (name, (items, modes)) in zip(list(axes.flat)[len(SWEEPS):], CATS.items()):
        w = 0.8 / (len(modes) * len(KGS))
        for j, (m, kg) in enumerate([(m, kg) for m in modes for kg in KGS]):
            ys = [100 * success_of(results, m, kg, spec_of(over))[0]["success"] for _, over in items]
            a.bar(np.arange(len(items)) + (j - (len(modes) * len(KGS) - 1) / 2) * w, ys, w * 0.92, color=col[kg],
                  hatch="//" if m == "pi" else None, edgecolor="white", label=f"{m}, {kg:.0f} kg")
        a.set_xticks(range(len(items)), [lab for lab, _ in items], fontsize=8); a.set_ylim(0, 105)
        a.axhline(90, color="k", ls=":", lw=1); a.set_ylabel("success [%]"); a.set_title(name)
        a.set_ylim(0, 135); a.legend(fontsize=7, loc="upper center", ncol=2)
    fig.suptitle("Docking success vs. quality of the pose the controller receives (judged on the true pelvis pose; "
                 "dotted = 90 %; solid = pi_avg, dashed = pi)", fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=115)
    print("plot saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default=None, help="prefix for <out>.json and <out>.png")
    ap.add_argument("--load", default=None)
    ap.add_argument("--arrive-cm", type=float, default=1.0, help="declare arrival when measured error <= this [cm]")
    ap.add_argument("--arrive-deg", type=float, default=1.0, help="... and yaw error <= this [deg]")
    args = ap.parse_args()
    if args.load:
        results = json.load(open(args.load))
    else:
        cells = all_cells()
        arrive = (args.arrive_cm / 100, deg(args.arrive_deg))
        tasks = [(m, kg, i, None, EVAL_SEED, spec, arrive) for (m, kg, spec) in cells.values() for i in range(args.n)]
        print(f"{len(cells)} unique cells x {args.n} trials = {len(tasks)} trials; arrival declared at {args.arrive_cm:g} cm / {args.arrive_deg:g} deg (measured)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=11) as ex:
            results = list(ex.map(run_trial, tasks, chunksize=4))
        for r in results:
            r.pop("trace", None)
        print(f"done in {time.time() - t0:.0f} s", flush=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            json.dump(results, open(args.out + ".json", "w"))
    print_report(results)
    if args.out:
        plot(results, args.out + ".png")


if __name__ == "__main__":
    main()
