#!/usr/bin/env python3
"""Step 5 study: what can the robot's sensors see of the shelf, from where, and in which carrying posture?

For random shelf contents (each slot holds a tote with probability 0.55, scattered 5 cm sideways and 0-12 cm back) the robot stands at a
standoff from the rack (0.53 m = the dock pose, 1.0 m, 1.5 m), hands free or carrying the 3 kg tote at the chest or at the hip, and each
sensor casts its rays: the head Mid-360 (one 0.1 s frame), the D435 where the URDF mounts it (47.6 deg down), and a hypothetical D435
pitched 20 deg down.  shelf_perception.ShelfObserver says per slot occupied / free / unknown; the table is the accuracy and the share of
slots it could not tell, per shelf level.  The robot is standing, the pose is the true one: this is the geometry (field of view, blind cone,
occlusion by the carried tote) and the sensor noise, nothing else.

Usage:  venv/bin/python sim/vision_study.py --n 24 --out sim/results/vision_study
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import math
import time

import numpy as np
import mujoco

import layout as L
from depth_camera import CameraSpec, DepthCamera
from dock_domain import DockController, Goal, Params
from dock_env import G1Env, POLICY_DT, TOTE_POS
from lidar_model import PTS_PER_FRAME, PTS_PER_STEP, STEPS_PER_FRAME, LidarSim
from shelf_perception import LEVELS, SLOTS, ShelfObserver
from station import StationScene

SCENE = "scene_vision.xml"
CARRY_CHEST = TOTE_POS                       # (0.25, 0, 0.25): the validated payload position of Steps 3-4
CARRY_LOW = (0.25, 0.0, 0.10)                # the tote at the hip: its top is 0.2 m above the pelvis, below the camera's view of the shelf
POSTURES = {"hands free": (0.0, None), "tote at the chest": (3.0, CARRY_CHEST), "tote at the hip": (3.0, CARRY_LOW)}
STANDOFFS = (0.53, 1.0, 1.5)                 # pelvis to the beams' front plane
SENSORS = ("Mid-360", "D435 (URDF mount)", "D435 pitched 20 deg", "Mid-360 + D435")
FILL = 0.55
LIDAR_FRAMES = 10                           # the look lasts 1 s: ten Mid-360 frames


def hold_posture(env, mocap_id, kg, tote_pos, x, secs=40.0):
    """Stand at pelvis x (facing the rack) with the payload on, until the lean and drift have settled."""
    env.reset(x, 0.0, 0.0, tote_kg=kg, tote_pos=tote_pos or TOTE_POS)
    d = env.d
    ctrl = DockController(Goal(x, 0.0, 0.0), "pi_avg", Params(), dt=POLICY_DT)
    for _ in range(int(secs / POLICY_DT)):
        carry(env, mocap_id, tote_pos)
        env.step(ctrl.step(env.pose))
        if env.fell:
            raise RuntimeError("fell while holding the posture")
    carry(env, mocap_id, tote_pos)
    mujoco.mj_forward(env.m, d)
    return env.pose


def carry(env, mocap_id, tote_pos):
    d = env.d
    if tote_pos is None:
        d.mocap_pos[mocap_id] = (0.0, 0.0, -3.0)
    else:
        d.mocap_pos[mocap_id] = d.xpos[env.pelvis] + d.xmat[env.pelvis].reshape(3, 3) @ np.asarray(tote_pos)
        d.mocap_quat[mocap_id] = d.xquat[env.pelvis]


def lidar_frame(lidar, frame_idx):
    """One 0.1 s Mid-360 frame of the standing robot: (origin, world points)."""
    pts, origin = [], None
    for s in range(STEPS_PER_FRAME):
        R, p, q = lidar.cast(frame_idx * PTS_PER_FRAME + s * PTS_PER_STEP + np.arange(PTS_PER_STEP))
        pts.append(q @ R.T + p)
        origin = p
    return origin, np.concatenate(pts)


def face_errors(obs, placed, level=1):
    """(ey, ex, ok) of the located tote faces of a level: lateral centre error and depth-of-face error [m], and whether the face width was trusted."""
    truth = {(l, s): (y, r) for l, s, y, r in placed}
    out = []
    for (l, s), o in obs.items():
        if l == level and o.state == "occupied" and o.face is not None and (l, s) in truth:
            y, r = truth[(l, s)]
            out.append((o.face["y_center"] - y, o.face["x_front"] - (L.XF + r), o.face["ok"]))
    return out


def judge(obs, placed):
    """Compare the observer's states with the truth (occupied / free) per level: counts of right, wrong, unknown."""
    occupied = {(l, s) for l, s, *_ in placed}
    out = np.zeros((LEVELS, 3), dtype=int)               # right, wrong, unknown
    for (l, s), o in obs.items():
        truth = "occupied" if (l, s) in occupied else "free"
        out[l, 2 if o.state == "unknown" else (0 if o.state == truth else 1)] += 1
    return out


def run(n, seed=0):
    env = G1Env(SCENE)
    m, d = env.m, env.d
    A = StationScene(m)
    lidar = LidarSim(m, d, seed=seed)
    cams = {"D435 (URDF mount)": DepthCamera(m, d, env.pelvis, CameraSpec(), seed=seed + 1),
            "D435 pitched 20 deg": DepthCamera(m, d, env.pelvis, CameraSpec().with_pitch_deg(20.0), seed=seed + 2)}
    mocap_id = int(m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "mission_tote")])
    rows = []
    for pname, (kg, tpos) in POSTURES.items():
        for dist in STANDOFFS:
            x = L.XF + L.BEAM_FRONT - dist
            pose = hold_posture(env, mocap_id, kg, tpos, x)
            R = d.xmat[env.pelvis].reshape(3, 3)
            pitch = math.degrees(math.asin(-R[2, 0]))
            counts = {s: np.zeros((LEVELS, 3), dtype=int) for s in SENSORS}
            faces = {s: [] for s in SENSORS}
            for i in range(n):
                rng = np.random.default_rng(seed * 1000 + i)
                placed = A.apply("clutter", rng, fill=FILL, recess=L.RECESS)
                mujoco.mj_forward(m, d)
                obs = {sn: ShelfObserver() for sn in SENSORS}
                for k in range(LIDAR_FRAMES):                                   # one second of the standing robot
                    o, P = lidar_frame(lidar, i * LIDAR_FRAMES + k)
                    obs["Mid-360"].add(o, P)
                    obs["Mid-360 + D435"].add(o, P)
                for cname, cam in cams.items():
                    fr = cam.capture()
                    T_wp = np.eye(4)
                    T_wp[:3, :3], T_wp[:3, 3] = d.xmat[env.pelvis].reshape(3, 3), d.xpos[env.pelvis]
                    W = cam.to_world(fr.pts_cam, T_wp)
                    obs[cname].add(fr.T_wc[:3, 3], W)
                    if cname == "D435 (URDF mount)":
                        obs["Mid-360 + D435"].add(fr.T_wc[:3, 3], W)
                for sn in SENSORS:
                    res = obs[sn].result()
                    counts[sn] += judge(res, placed)
                    faces[sn] += face_errors(res, placed)
            rows.append(dict(posture=pname, standoff=dist, pelvis_pitch_deg=pitch, pose=list(pose), counts={sn: c.tolist() for sn, c in counts.items()}, faces=faces))
            print(f"  {pname:18s} standoff {dist:4.2f} m  pelvis pitch {pitch:+5.1f} deg  done", flush=True)
    return rows


def print_table(rows, n):
    print(f"\nper shelf level (0 = hip height z 0.5-0.75 m, 1 = chest z 1.0-1.2, 2 = z 1.5-1.7, 3 = z 2.0-2.2): right% / unknown% of {4 * n} slot judgements")
    print(f"{'posture':18s} {'standoff':>8s}  {'sensor':22s} " + " ".join(f"{'level ' + str(l):>13s}" for l in range(LEVELS)))
    for r in rows:
        for sn in SENSORS:
            c = np.array(r["counts"][sn])
            tot = c.sum(axis=1)
            cells = " ".join(f"{100 * c[l, 0] / tot[l]:5.0f}/{100 * c[l, 2] / tot[l]:3.0f}{'!' if c[l, 1] else ' '}   " for l in range(LEVELS))
            print(f"{r['posture']:18s} {r['standoff']:7.2f}m  {sn:22s} {cells}")
        print()
    print("'!' marks a level where some slot was judged wrongly (occupied <-> free), not merely unknown.")
    print("\nwhere is the tote?  level-1 totes that were located: share with a trusted face (width within 6 cm of 40 cm) | lateral-centre error median / p90 / max [cm] | face-depth error median / max [cm]")
    for r in rows:
        for sn in SENSORS:
            f = r["faces"][sn]
            if len(f) >= 3:
                ey, ex = np.abs([a[0] for a in f]) * 100, np.abs([a[1] for a in f]) * 100
                ok = np.array([a[2] for a in f])
                good = ey[ok] if ok.any() else np.array([np.nan])
                print(f"{r['posture']:18s} {r['standoff']:5.2f} m  {sn:22s} n={len(f):3d}  trusted {100 * ok.mean():4.0f}%   |dy| trusted: {np.median(good):5.2f} / {np.percentile(good, 90):5.2f} / {np.max(good):5.2f}   all: {np.median(ey):5.2f} / {np.percentile(ey, 90):5.2f}   |dx| {np.median(ex):4.2f} / {ex.max():4.2f}")


def plot(rows, n, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, mats, unk = [], [], []
    for r in rows:
        for sn in SENSORS:
            c = np.array(r["counts"][sn])
            tot = c.sum(axis=1)
            labels.append(f"{r['posture']}, {r['standoff']:.2f} m  |  {sn}")
            mats.append(100 * c[:, 0] / tot)
            unk.append(100 * c[:, 2] / tot)
    M, U = np.array(mats), np.array(unk)
    fig, ax = plt.subplots(figsize=(8.5, 0.27 * len(labels) + 1.5))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
    ax.set_xticks(range(LEVELS), [f"level {l}\n(z {L.BEAM_Z[l] + 0.045:.2f}-{L.BEAM_Z[l] + 0.245:.2f})" for l in range(LEVELS)], fontsize=8)
    for i in range(len(labels)):
        for j in range(LEVELS):
            ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center", fontsize=6.5, color="k")
    for k in range(1, len(rows)):
        ax.axhline(k * len(SENSORS) - 0.5, color="k", lw=1.2)
    fig.colorbar(im, ax=ax, label="slots judged correctly [%] (the rest: unknown, or wrong)", fraction=0.04)
    ax.set_title(f"Can the robot tell a full shelf slot from an empty one?  ({n} random shelves x 4 slots per level)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("plot saved:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default=None, help="prefix; writes <out>.json and <out>.png")
    ap.add_argument("--load", default=None)
    args = ap.parse_args()
    t0 = time.time()
    rows = json.load(open(args.load)) if args.load else run(args.n)
    print(f"({time.time() - t0:.0f} s)")
    print_table(rows, args.n)
    if args.out:
        json.dump(rows, open(args.out + ".json", "w"))
        plot(rows, args.n, args.out + ".png")


if __name__ == "__main__":
    main()
