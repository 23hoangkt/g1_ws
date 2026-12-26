#!/usr/bin/env python3
"""Checkpoint 1 of the manipulation step: does the 12-action walking policy (trained on the 12-DoF body with a fused upper body)
still stand, walk and dock when it drives the 23-DoF rev_1_0 body whose waist and arms are PD-held?

  probe : stand / walk / carry, 12-DoF vs 23-DoF: lean, drift, speed, how far the held joints move.
  dock  : the Step 0/1 docking Monte Carlo (pi_avg, perfect pose, arrival declared at 1 cm / 1 deg measured, judged on the true pose
          at 3 cm / 3 deg for 5 s), same start poses for both bodies.

Usage: ../venv/bin/python arms_check.py --part probe
       ../venv/bin/python arms_check.py --part dock --n 40 --workers 8 --out results/arms_dock > results/arms_dock.log 2>&1
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import dock_experiment as de
from dock_env import G1Env, POLICY_DT

BODIES = {"12-DoF": "scene_dock.xml", "23-DoF": "scene_arms_dock.xml"}
_envs = {}
CARRY_PARAMS = dict(i_max=0.45, vlim0=0.40)          # the physical tote needs a counter-drift of ~0.28 m/s: the default bounds (integral 0.25 m/s, speed limit at the goal 0.2 m/s) saturate and leave a 4 cm offset


def env_for(body):
    if body not in _envs:
        _envs[body] = G1Env(BODIES[body])
    return _envs[body]


def pitch_deg(d):
    R = d.xmat[1].reshape(3, 3)                      # body 1 = pelvis in these models
    return math.degrees(math.asin(-R[2, 0]))


def probe_one(body, kg, cmd, secs):
    e = env_for(body).reset(0.0, 0.0, 0.0, tote_kg=kg)
    p0 = e.pose
    pitches, held = [], []
    turned, yaw_prev = 0.0, p0[2]                     # unwrapped: 10 s at 0.5 rad/s is more than 180 deg
    for _ in range(int(secs / POLICY_DT)):
        e.step(cmd)
        turned += (e.pose[2] - yaw_prev + math.pi) % (2 * math.pi) - math.pi
        yaw_prev = e.pose[2]
        if e.fell:
            return dict(fell=True)
        pitches.append(pitch_deg(e.d))
        if len(e.hold_qadr):
            held.append(np.abs(e.d.qpos[e.hold_qadr] - e.hold_target))
    p1 = e.pose
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    out = dict(fell=False, pitch=float(np.mean(pitches[len(pitches) // 2:])), pitch_sd=float(np.std(pitches[len(pitches) // 2:])),
               dist=math.hypot(dx, dy), speed=math.hypot(dx, dy) / secs, dyaw=math.degrees(turned), z=float(e.d.qpos[2]))
    if held:
        H = np.array(held)
        out["held_max_deg"] = float(np.degrees(H.max()))
        out["held_worst"] = e.hold_names[int(H.max(axis=0).argmax())]
    return out


def part_probe():
    for kg in (0.0, 3.0):
        for name, cmd, secs in (("stand 20 s", (0, 0, 0), 20.0), ("walk 0.4 m/s 10 s", (0.4, 0, 0), 10.0), ("turn 0.5 rad/s 10 s", (0, 0, 0.5), 10.0)):
            for body in BODIES:
                r = probe_one(body, kg, cmd, secs)
                if r["fell"]:
                    print(f"{kg:.0f} kg  {name:20s} {body}: FELL")
                    continue
                extra = f"  held joints moved up to {r['held_max_deg']:.1f} deg ({r['held_worst']})" if "held_max_deg" in r else ""
                print(f"{kg:.0f} kg  {name:20s} {body}: lean {r['pitch']:+5.2f} deg (sd {r['pitch_sd']:.2f})  moved {r['dist']:.3f} m = {r['speed']:.3f} m/s  "
                      f"dyaw {r['dyaw']:+6.1f} deg  z {r['z']:.3f}{extra}", flush=True)


def dock_trial(args):
    body, kg, idx = args
    de._env = env_for(body)
    r = de.run_trial(("pi_avg", kg, idx, None, de.EVAL_SEED, None, (0.01, math.radians(1))))
    r["body"] = body
    r.pop("trace", None)
    return r


class FFController(de.DockController):
    """pi_avg whose integral term starts at FF (the preload that carrying the tote needs), or at 0."""
    FF = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if FFController.FF is not None:
            self.i[:] = FFController.FF


def carry_env():
    if "carry" not in _envs:
        from arm_reach import CarryEnv
        _envs["carry"] = CarryEnv()
    return _envs["carry"]


def learn_ff(secs=60.0):
    """Integral term of pi_avg while it holds the pose with the physical tote in the hands (like mission_experiment.payload_ff)."""
    from dock_domain import Goal, Params
    e = carry_env().reset(0.0, 0.0, 0.0, tote_kg=3.0)
    ctrl = de.DockController(Goal(0, 0, 0), "pi_avg", Params(**CARRY_PARAMS), dt=POLICY_DT)
    hist = []
    for k in range(int(secs / POLICY_DT)):
        e.step(ctrl.step(e.pose))
        if e.fell:
            raise RuntimeError("fell while learning the payload preload")
        if k * POLICY_DT > secs - 5.0:
            hist.append(ctrl.i.copy())
    return np.mean(hist, axis=0)


def carry_trial(args):
    mode, idx, ff = args
    de._env = carry_env()
    de.DockController = FFController
    FFController.FF = ff if mode == "learned ff" else (np.array([-1.08, 0.03, -0.21]) if mode == "Step-4 ff" else None)
    r = de.run_trial(("pi_avg", 3.0, idx, dict(CARRY_PARAMS), de.EVAL_SEED, None, (0.01, math.radians(1))))
    r["mode"] = mode
    r.pop("trace", None)
    return r


def part_carry(n, workers, out):
    t0 = time.time()
    ff = learn_ff()
    print(f"learned preload with the physical tote (x, y, yaw): {np.round(ff, 3)}  [{time.time() - t0:.0f} s]  (Step 4, tote added to the pelvis: -1.08 0.03 -0.21)", flush=True)
    modes = ("no ff", "Step-4 ff", "learned ff")
    jobs = [(mo, i, ff) for i in range(n) for mo in modes]
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(carry_trial, jobs, chunksize=1), 1):
            rows.append(r)
            if k % 6 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} trials  {el:.0f} s  ETA {el / k * (len(jobs) - k):.0f} s", flush=True)
    print(f"\n3 kg physical tote in the hands, pi_avg, perfect pose, start 3-6 m, same starts for every row")
    print(f"{'preload':12s} {'n':>3s}  fell timeout  success(3 cm/3 deg, 5 s)   t_arrive median   worst avg err [cm]  worst yaw [deg]")
    for mo in modes:
        R = [r for r in rows if r["mode"] == mo]
        J = [r for r in R if r["outcome"] == "judged"]
        ok = sum(r["success"] for r in R)
        print(f"{mo:12s} {len(R):3d}  {sum(r['outcome'] == 'fell' for r in R):4d} {sum(r['outcome'] == 'timeout' for r in R):7d}  {ok:3d}/{len(R):<3d} = {100 * ok / len(R):4.0f}%"
              f"             {np.median([r['t_arr'] for r in J]) if J else float('nan'):6.1f} s          {max((r['avg_max'] for r in J), default=float('nan')) * 100:6.2f}"
              f"              {max((math.degrees(r['yaw_avg_max']) for r in J), default=float('nan')):6.2f}")
    if out:
        json.dump(dict(ff=ff.tolist(), rows=rows), open(out + ".json", "w"))


def part_dock(n, workers, out):
    jobs = [(b, kg, i) for i in range(n) for kg in (0.0, 3.0) for b in BODIES]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, r in enumerate(ex.map(dock_trial, jobs, chunksize=1), 1):
            rows.append(r)
            if k % 8 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} trials  {el:.0f} s  ETA {el / k * (len(jobs) - k):.0f} s", flush=True)
    print(f"\n{'body':8s} {'kg':>3s} {'n':>3s}  fell  timeout  success(3 cm/3 deg, 5 s)   inst(5 cm/5 deg)   t_arrive median   worst avg err [cm]  worst yaw [deg]")
    for kg in (0.0, 3.0):
        for b in BODIES:
            R = [r for r in rows if r["body"] == b and r["kg"] == kg]
            judged = [r for r in R if r["outcome"] == "judged"]
            ok = sum(r["success"] for r in R)
            ins = sum(r["success_inst"] for r in R)
            ta = np.median([r["t_arr"] for r in judged]) if judged else float("nan")
            wa = max((r["avg_max"] for r in judged), default=float("nan")) * 100
            wy = max((math.degrees(r["yaw_avg_max"]) for r in judged), default=float("nan"))
            print(f"{b:8s} {kg:3.0f} {len(R):3d}  {sum(r['outcome'] == 'fell' for r in R):4d}  {sum(r['outcome'] == 'timeout' for r in R):7d}  "
                  f"{ok:3d}/{len(R):<3d} = {100 * ok / len(R):4.0f}%             {ins:3d}/{len(R):<3d}            {ta:6.1f} s          {wa:6.2f}              {wy:6.2f}")
    if out:
        json.dump(rows, open(out + ".json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("probe", "dock", "carry"), required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"probe": lambda: part_probe(), "dock": lambda: part_dock(a.n, a.workers, a.out), "carry": lambda: part_carry(a.n, a.workers, a.out)}[a.part]()


if __name__ == "__main__":
    main()
