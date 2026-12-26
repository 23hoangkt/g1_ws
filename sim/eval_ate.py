#!/usr/bin/env python3
"""ATE / RPE between a ground-truth TUM file and an estimated TUM file.

FAST-LIO's world frame is its initial IMU frame, ground truth is in the MuJoCo
world, so the estimate is first aligned with a rigid SE(3) fit (Umeyama, no scale).
Usage: eval_ate.py gt.tum est.tum [--plot out.png]
"""
import argparse

import numpy as np


def load(path):
    a = np.loadtxt(path)
    return a[:, 0], a[:, 1:4], a[:, 4:8]


def associate(t_gt, t_est, tol=0.02):
    idx = np.searchsorted(t_gt, t_est)
    idx = np.clip(idx, 1, len(t_gt) - 1)
    left, right = t_gt[idx - 1], t_gt[idx]
    idx = np.where(np.abs(t_est - left) < np.abs(t_est - right), idx - 1, idx)
    ok = np.abs(t_gt[idx] - t_est) < tol
    return idx[ok], np.nonzero(ok)[0]


def umeyama(src, dst):
    """Rigid transform R,t minimising |R*src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    H = (src - mu_s).T @ (dst - mu_d) / len(src)
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1
    R = Vt.T @ S @ U.T
    return R, mu_d - R @ mu_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt")
    ap.add_argument("est")
    ap.add_argument("--plot")
    ap.add_argument("--delta", type=float, default=1.0, help="RPE segment length [s]")
    args = ap.parse_args()

    t_g, p_g, _ = load(args.gt)
    t_e, p_e, _ = load(args.est)
    ig, ie = associate(t_g, t_e)
    P_g, P_e, T = p_g[ig], p_e[ie], t_e[ie]
    R, t = umeyama(P_e, P_g)
    P_a = (R @ P_e.T).T + t
    err = np.linalg.norm(P_a - P_g, axis=1)

    length = np.sum(np.linalg.norm(np.diff(P_g, axis=0), axis=1))
    print(f"matched poses : {len(P_g)} / {len(p_e)} estimated, {len(p_g)} GT")
    print(f"duration      : {T[-1] - T[0]:.1f} s   GT path length: {length:.1f} m")
    print(f"ATE RMSE      : {np.sqrt(np.mean(err ** 2)):.3f} m   mean {err.mean():.3f}  max {err.max():.3f}")
    print(f"final drift   : {err[-1]:.3f} m  ({100 * err[-1] / length:.2f} % of path)")

    # RPE (translation) over fixed time segments, after alignment
    step = int(round(args.delta / np.median(np.diff(T))))
    if step < len(P_g):
        d_est = P_a[step:] - P_a[:-step]
        d_gt = P_g[step:] - P_g[:-step]
        rpe = np.linalg.norm(d_est - d_gt, axis=1)
        print(f"RPE ({args.delta:.0f}s)     : RMSE {np.sqrt(np.mean(rpe ** 2)):.3f} m  max {rpe.max():.3f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(P_g[:, 0], P_g[:, 1], "k-", label="ground truth")
        ax[0].plot(P_a[:, 0], P_a[:, 1], "r-", lw=1, label="FAST-LIO2 (aligned)")
        ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
        ax[0].legend(); ax[0].set_title("Trajectory (top view)")
        ax[1].plot(T - T[0], err)
        ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("ATE [m]"); ax[1].set_title("Position error vs time")
        ax[1].grid(True)
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print("plot saved:", args.plot)


if __name__ == "__main__":
    main()
