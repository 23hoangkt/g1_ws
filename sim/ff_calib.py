#!/usr/bin/env python3
"""Calibrate the policy's response while it carries the 3 kg tote in the hands at different arm poses.

For each tote pose (x, z) in the pelvis frame: weld the tote there (IK), stand 4 s, then command vx in a set of values for 3 s each and measure the mean
forward velocity (and the lean).  Result per pose: lean at cmd 0, drift at cmd 0, the command c0 that gives zero velocity, and the gain dv/dcmd.
Usage:  ../venv/bin/python ff_calib.py --out results/ff_calib
"""
import argparse
import json
import math

import numpy as np

import arm_reach as A
from dock_env import POLICY_DT

CMDS = (-0.7, -0.5, -0.3, -0.1, 0.1)


def measure(x, z, gain0=1.25):
    """Find the command c0 that holds the robot still (|v| < 0.03 m/s) at this tote pose by secant-like iteration from a model guess; also the lean there."""
    env = A.CarryEnv(tote_rel=(x, 0.0, z))
    env.reset(0.0, 0.0, 0.0, tote_kg=3.0)
    c = float(np.clip(0.822 - 2.843 * x - 1.280 * z + 0.08, -0.7, 0.3))
    hist = []
    for it in range(8):
        vs, ls = [], []
        for k in range(int(4.0 / POLICY_DT)):
            env.step((c, 0.0, 0.0))
            if env.fell:
                return dict(x=x, z=z, fell=True, c_last=c, iters=hist)
            if k >= int(2.0 / POLICY_DT):
                vs.append(env.body_velocity[0])
                R = env.d.xmat[env.pelvis].reshape(3, 3)
                ls.append(math.degrees(math.asin(-R[2, 0])))
        v = float(np.mean(vs))
        hist.append((c, v, float(np.mean(ls))))
        if abs(v) < 0.03:
            break
        c = float(np.clip(c - v / gain0, -0.8, 0.4))
    return dict(x=x, z=z, fell=False, c0=hist[-1][0], v=hist[-1][1], lean=hist[-1][2], converged=abs(hist[-1][1]) < 0.03, iters=hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for x in (0.28, 0.31, 0.35):
        for z in (0.20, 0.28, 0.34, 0.40):
            r = measure(x, z)
            rows.append(r)
            if r["fell"]:
                print(f"x {x:.2f} z {z:.2f}: FELL (last command {r['c_last']:+.2f}, {len(r['iters'])} iterations)", flush=True)
            else:
                print(f"x {x:.2f} z {z:.2f}: c0 {r['c0']:+.3f}  lean {r['lean']:5.1f} deg  residual v {r['v']:+.3f}  {'ok' if r['converged'] else 'NOT converged'}  ({len(r['iters'])} its)", flush=True)
    good = [r for r in rows if not r["fell"] and r["converged"]]
    if a.out:
        json.dump(rows, open(a.out + ".json", "w"))
    if len(good) >= 4:
        X = np.array([[1, r["x"], r["z"]] for r in good]); y = np.array([r["c0"] for r in good])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        print("\nc0 ~ %.3f + %.3f x + %.3f z   residual sd %.3f m/s  (%d poses)" % (*coef, np.std(y - X @ coef), len(good)))
        L = np.array([[1, r["lean"]] for r in good])
        c2, *_ = np.linalg.lstsq(L, y, rcond=None)
        print("c0 ~ %.3f + %.4f lean   residual sd %.3f m/s" % (*c2, np.std(y - L @ c2)))


if __name__ == "__main__":
    main()
