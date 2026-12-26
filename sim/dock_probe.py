#!/usr/bin/env python3
"""How does the pre-trained G1 policy behave at zero / small / stopping commands?  (oracle state, no SLAM)

  A. hold   : cmd = 0 for 20 s, with different payloads  -> does it stand still or drift / march?
  B. track  : constant command, 14 s                       -> achieved velocity vs commanded (dead zone, gain)
  C. stop   : walk, then cmd = 0                           -> braking distance, settle time, residual drift

Usage: venv/bin/python sim/dock_probe.py        (about a minute on 8 processes)
"""
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from dock_env import G1Env, POLICY_DT, TOTE_POS

_env = None


def env():
    global _env
    if _env is None:
        _env = G1Env()
    return _env


def pitch_deg(d):
    q = d.qpos[3:7]
    return math.degrees(math.asin(float(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1))))


def rollout(cmd_fn, seconds, tote_kg=0.0, tote_pos=TOTE_POS):
    """-> rows (t, x, y, yaw, vx, vy, wz, left_hip_pitch, pelvis_pitch_deg), fell"""
    e = env()
    e.reset(0.0, 0.0, 0.0, tote_kg, tote_pos)
    rows = []
    for _ in range(int(seconds / POLICY_DT)):
        e.step(cmd_fn(e.t))
        x, y, yaw = e.pose
        vx, vy, wz = e.body_velocity
        rows.append((e.t, x, y, yaw, vx, vy, wz, e.joints[0], pitch_deg(e.d)))
        if e.fell:
            break
    return np.array(rows), e.fell


def hold_case(args):
    label, kg, pos = args
    r, fell = rollout(lambda t: (0.0, 0.0, 0.0), 20.0, kg, pos)
    w = r[:, 0] >= 6.0
    return dict(label=label, fell=fell, v=r[w, 4:7].mean(0), hip_pp=math.degrees(np.ptp(r[w, 7])),
                lean=r[w, 8].mean(), disp=np.hypot(r[-1, 1], r[-1, 2]), t_end=r[-1, 0])


def track_case(args):
    axis, val, kg = args
    cmd = [0.0, 0.0, 0.0]
    cmd[axis] = val
    r, fell = rollout(lambda t: cmd, 14.0, kg)
    w = r[:, 0] >= 6.0
    return dict(axis=axis, val=val, kg=kg, fell=fell, v=r[w, 4:7].mean(0), t_end=r[-1, 0])


def stop_case(args):
    v, kg = args
    t_stop = 6.0
    r, fell = rollout(lambda t: (v, 0.0, 0.0) if t < t_stop else (0.0, 0.0, 0.0), 16.0, kg)
    i0 = int(np.searchsorted(r[:, 0], t_stop))
    h = np.array([math.cos(r[i0, 3]), math.sin(r[i0, 3])])
    along = (r[i0:, 1:3] - r[i0, 1:3]) @ h                 # distance along the heading after the cut
    lat = (r[i0:, 1:3] - r[i0, 1:3]) @ np.array([-h[1], h[0]])
    t_rel = r[i0:, 0] - r[i0, 0]
    speed = np.convolve(np.hypot(r[:, 4], r[:, 5]), np.ones(40) / 40, "same")[i0:]
    settled = np.nonzero(speed < 0.03)[0]
    last = t_rel > t_rel[-1] - 4.0
    return dict(v=v, kg=kg, fell=fell, brake2s=along[np.searchsorted(t_rel, 2.0)] if t_rel[-1] >= 2 else np.nan,
                total=along[-1], lat=lat[-1], t_settle=t_rel[settled[0]] if len(settled) else np.nan,
                resid=np.hypot(*(np.polyfit(t_rel[last], r[i0:, 1:3][last] - r[i0, 1:3], 1)[0])) * 100)


def main():
    with ProcessPoolExecutor(max_workers=8) as ex:
        # ---- A: hold ----
        hold = [("no tote", 0.0, TOTE_POS), ("1 kg tote, 25 cm ahead", 1.0, TOTE_POS), ("2 kg tote, 25 cm ahead", 2.0, TOTE_POS),
                ("3 kg tote, 25 cm ahead", 3.0, TOTE_POS), ("3 kg tote, 12 cm ahead", 3.0, (0.12, 0.0, 0.15)),
                ("3 kg at pelvis COM (as in training)", 3.0, (0.0145, 0.0, 0.144))]
        print("A. HOLD: cmd = 0 for 20 s (stats over t = 6..20 s; body-frame drift velocity)")
        print(f"   {'case':38s} {'drift vx,vy [cm/s]':>20s} {'yaw [deg/s]':>12s} {'moved [m]':>10s} {'hip p-p [deg]':>14s} {'lean [deg]':>10s}")
        for o in ex.map(hold_case, hold):
            print(f"   {o['label']:38s} {o['v'][0] * 100:9.1f},{o['v'][1] * 100:8.1f} {math.degrees(o['v'][2]):12.2f} "
                  f"{o['disp']:10.2f} {o['hip_pp']:14.1f} {o['lean']:10.1f}" + ("   FELL" if o['fell'] else ""))

        # ---- B: tracking ----
        cases = [(0, v, kg) for kg in (0.0, 3.0) for v in (-0.4, -0.2, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)]
        cases += [(1, v, 0.0) for v in (-0.3, -0.2, 0.1, 0.2, 0.3)]
        cases += [(2, v, 0.0) for v in (-0.8, -0.4, -0.2, 0.2, 0.4, 0.8)]
        print("\nB. TRACKING: constant command for 14 s (mean body velocity over t = 6..14 s)")
        print(f"   {'axis':>4s} {'cmd':>6s} {'tote':>5s} {'achieved vx':>12s} {'vy':>8s} {'wz[deg/s]':>10s}")
        for o in ex.map(track_case, cases):
            name = "vx vy wz".split()[o["axis"]]
            vx, vy, wz = o["v"]
            print(f"   {name:>4s} {o['val']:6.2f} {o['kg']:4.0f}kg {vx:12.3f} {vy:8.3f} {math.degrees(wz):10.1f}" + ("   FELL" if o['fell'] else ""))

        # ---- C: stopping ----
        cases = [(v, kg) for kg in (0.0, 3.0) for v in (0.2, 0.3, 0.4, 0.5)]
        print("\nC. STOP: walk 6 s at v, then cmd = 0 (distances along the heading, measured from the cut)")
        print(f"   {'v':>5s} {'tote':>5s} {'in 2 s [cm]':>12s} {'after 10 s [cm]':>16s} {'lateral [cm]':>13s} {'settle <3cm/s [s]':>18s} {'residual drift [cm/s]':>22s}")
        for o in ex.map(stop_case, cases):
            print(f"   {o['v']:5.2f} {o['kg']:4.0f}kg {o['brake2s'] * 100:12.1f} {o['total'] * 100:16.1f} {o['lat'] * 100:13.1f} "
                  f"{o['t_settle']:18.1f} {o['resid']:22.1f}" + ("   FELL" if o['fell'] else ""))


if __name__ == "__main__":
    main()
