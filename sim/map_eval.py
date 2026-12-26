#!/usr/bin/env python3
"""Plot the FAST-LIO map and measure how far it is from the true scene geometry.

The scene is analytic (boxes, cylinders, floor), so every map point can be scored by its
distance to the nearest true surface.  FAST-LIO's frame is its initial IMU frame, so the
map is first moved into the MuJoCo world with the rigid transform that best aligns the
estimated trajectory to ground truth.  That transform has its own error (a few cm), so the
numbers below are an upper bound on the map error, not a pure mapping error.

Usage: map_eval.py map.pcd est.tum gt.tum scene.xml --plot out.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ate import load, associate, umeyama  # noqa: E402

PCL_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
             ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def read_pcd_xyz(path):
    with open(path, "rb") as f:
        raw = f.read()
    end = raw.index(b"DATA binary") + len(b"DATA binary\n")
    hdr = {}
    for line in raw[:end].decode().splitlines():
        k, *v = line.split()
        hdr[k] = v
    names, sizes, types, counts = hdr["FIELDS"], hdr["SIZE"], hdr["TYPE"], hdr["COUNT"]
    dt = [(n, PCL_TYPES[(t, int(s))]) if int(c) == 1 else (n, PCL_TYPES[(t, int(s))], (int(c),))
          for n, s, t, c in zip(names, sizes, types, counts)]
    n_pts = int(hdr["POINTS"][0])
    arr = np.frombuffer(raw, dtype=np.dtype(dt), count=n_pts, offset=end)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def distance_to_scene(model_path, pts):
    """Unsigned distance from each point to the nearest static box / cylinder / plane geom."""
    m = mujoco.MjModel.from_xml_path(model_path)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    best = np.full(len(pts), np.inf)
    used = []
    for g in range(m.ngeom):
        gt = int(m.geom_type[g])  # compare as ints: numpy ints never equal the pybind enums
        if gt not in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER),
                      int(mujoco.mjtGeom.mjGEOM_PLANE)):
            continue  # robot meshes are not part of the static map
        if m.geom_bodyid[g] != 0:
            continue
        R, pos, size = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        q = (pts - pos) @ R  # == R^T (p - pos) for each row
        if gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            e = np.abs(q) - size
            sd = np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(axis=1), 0)
        elif gt == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            e = np.stack([np.hypot(q[:, 0], q[:, 1]) - size[0], np.abs(q[:, 2]) - size[1]], axis=1)
            sd = np.linalg.norm(np.maximum(e, 0), axis=1) + np.minimum(e.max(axis=1), 0)
        else:
            sd = q[:, 2]
        best = np.minimum(best, np.abs(sd))
        used.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g))
    return best, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pcd")
    ap.add_argument("est")
    ap.add_argument("gt")
    ap.add_argument("scene")
    ap.add_argument("--plot")
    ap.add_argument("--max-points", type=int, default=400_000)
    args = ap.parse_args()

    xyz = read_pcd_xyz(args.pcd)
    t_g, p_g, _ = load(args.gt)
    t_e, p_e, _ = load(args.est)
    ig, ie = associate(t_g, t_e)
    R, t = umeyama(p_e[ie], p_g[ig])
    world = xyz @ R.T + t
    p_est_w = p_e @ R.T + t

    rng = np.random.default_rng(0)
    if len(world) > args.max_points:
        world = world[rng.choice(len(world), args.max_points, replace=False)]
    dist, used = distance_to_scene(args.scene, world)

    print(f"map points scored : {len(world)}  (scene primitives: {len(used)})")
    print(f"distance to true surface: median {np.median(dist) * 100:.1f} cm  mean {dist.mean() * 100:.1f} cm  "
          f"RMSE {np.sqrt(np.mean(dist ** 2)) * 100:.1f} cm  p95 {np.percentile(dist, 95) * 100:.1f} cm  "
          f"max {dist.max() * 100:.0f} cm")
    for tol in (0.03, 0.05, 0.10):
        print(f"  within {tol * 100:>3.0f} cm of a true surface: {100 * np.mean(dist < tol):.1f} %")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
        sub = rng.choice(len(world), min(len(world), 150_000), replace=False)
        sub = sub[np.argsort(-world[sub, 2])]  # draw high points (ceiling) first so obstacles stay visible on top
        sc = ax[0].scatter(world[sub, 0], world[sub, 1], c=world[sub, 2], s=0.4, cmap="viridis", vmin=0, vmax=3)
        ax[0].plot(p_est_w[:, 0], p_est_w[:, 1], "r-", lw=1.2, label="FAST-LIO2 trajectory")
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
        ax[0].set_title("Map (top view, colour = height)"); ax[0].legend(loc="upper right")
        fig.colorbar(sc, ax=ax[0], label="z [m]", fraction=0.04)
        ax[1].hist(dist * 100, bins=np.linspace(0, 20, 81), color="#4477aa")
        ax[1].axvline(np.median(dist) * 100, color="k", ls="--", label=f"median {np.median(dist) * 100:.1f} cm")
        ax[1].set_xlabel("distance to true surface [cm]"); ax[1].set_ylabel("map points")
        ax[1].set_title("Map error vs true geometry"); ax[1].legend()
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print("plot saved:", args.plot)


if __name__ == "__main__":
    main()
