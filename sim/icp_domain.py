#!/usr/bin/env python3
"""Station-relative localization from lidar scans, pure numpy/scipy (no mujoco, no rclpy).

A scan is registered against a *reference*: a point cloud of the station with normals, taught once from the dock
pose.  Point-to-plane ICP, coarse to fine, with robust weights and a weak prior.  Directions the scan cannot observe
(sliding along a flat face) are detected from the information matrix and are not updated: they keep the reference
pose, which is the global localizer's pose when there is one.  `StationTracker` wraps it with the accept/reject
logic: a fix that disagrees with the global pose by more than a gate is rejected and the tracker restarts from the
global pose (a periodic rack otherwise lets the fit slide onto the next bay).

Conventions: T is a 4x4 transform sensor -> world (the world is the station frame).  A perturbation is a twist
(omega, v) applied on the right, in the sensor frame: T <- T exp(delta).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot


# ---------------------------------------------------------------- SE(3) -------------------------------------------
def skew(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def so3_exp(w):
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + (math.sin(th) / th) * K + ((1.0 - math.cos(th)) / th ** 2) * (K @ K)


def se3_exp(xi):
    w, v = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-8:
        V = np.eye(3) + 0.5 * K
    else:
        V = np.eye(3) + ((1.0 - math.cos(th)) / th ** 2) * K + ((th - math.sin(th)) / th ** 3) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = so3_exp(w)
    T[:3, 3] = V @ v
    return T


def se3_log(T):
    w = Rot.from_matrix(T[:3, :3]).as_rotvec()
    th = float(np.linalg.norm(w))
    K = skew(w)
    if th < 1e-8:
        Vinv = np.eye(3) - 0.5 * K
    else:
        Vinv = np.eye(3) - 0.5 * K + (1.0 / th ** 2) * (1.0 - th * math.sin(th) / (2.0 * (1.0 - math.cos(th)))) * (K @ K)
    return np.concatenate([w, Vinv @ T[:3, 3]])


def inv(T):
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def planar_pose(T):
    """(x, y, yaw) of a frame; yaw = heading of its x axis projected on the floor (same as dock_env.yaw_of)."""
    return float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0])


def make_T(x, y, z, yaw, pitch=0.0, roll=0.0):
    T = np.eye(4)
    T[:3, :3] = Rot.from_euler("ZYX", [yaw, pitch, roll]).as_matrix()
    T[:3, 3] = (x, y, z)
    return T


def perturb_planar(T, dx, dy, dyaw):
    """T with a planar error applied in place: rotated by dyaw about its own vertical axis, moved by (dx, dy)."""
    out = T.copy()
    out[:3, :3] = make_T(0, 0, 0, dyaw)[:3, :3] @ T[:3, :3]
    out[:2, 3] += (dx, dy)
    return out


# ---------------------------------------------------------------- point clouds ------------------------------------
def voxel_downsample(pts, voxel):
    """Centroid of the points in each voxel."""
    key = np.floor(pts / voxel).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, inverse = np.unique(flat, return_inverse=True)
    cnt = np.bincount(inverse).astype(float)
    return np.stack([np.bincount(inverse, weights=pts[:, k]) for k in range(3)], axis=1) / cnt[:, None]


class Reference:
    """The taught station: points + unit normals + a KD-tree."""

    def __init__(self, pts, normals):
        self.Q = np.ascontiguousarray(pts, dtype=float)
        self.N = np.ascontiguousarray(normals, dtype=float)
        self.tree = cKDTree(self.Q)
        self.lo, self.hi = self.Q.min(axis=0), self.Q.max(axis=0)

    def transformed(self, T):
        """The same station expressed in another frame (T: 4x4, this reference's frame -> the new one).  Two identical racks
        at different places in a building share one taught reference this way."""
        return Reference(self.Q @ T[:3, :3].T + T[:3, 3], self.N @ T[:3, :3].T)

    @classmethod
    def from_points(cls, pts, voxel=0.02, k=12, k_big=40, flat_rms=0.004):
        """Normals by PCA.  Where a large neighbourhood is flat (plane-fit rms < flat_rms) its normal is used, because
        it is far less noisy; elsewhere (posts, edges, thin strips) the small neighbourhood.  Noisy normals on a
        flat face would otherwise leak fake information along the face."""
        P = voxel_downsample(pts, voxel)
        tree = cKDTree(P)

        def pca(kk):
            _, idx = tree.query(P, k=kk)
            nb = P[idx]
            nb = nb - nb.mean(axis=1, keepdims=True)
            w, V = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb) / kk)   # ascending: the normal is the smallest
            return np.sqrt(np.maximum(w[:, 0], 0.0)), V[:, :, 0]

        _, n_small = pca(k)
        rms_big, n_big = pca(k_big)
        flip = np.einsum("ij,ij->i", n_big, n_small) < 0                  # same sign as the small-neighbourhood one
        n_big[flip] *= -1
        return cls(P, np.where((rms_big < flat_rms)[:, None], n_big, n_small))


# ---------------------------------------------------------------- ICP ---------------------------------------------
@dataclass(frozen=True)
class IcpParams:
    levels: tuple = ((0.20, 30), (0.10, 30), (0.05, 30), (0.03, 30), (0.02, 20))
    #                 coarse to fine: (correspondence gate [m], max iterations); each level runs until converged
    levels_track: tuple = ((0.03, 15), (0.02, 15))   # when the previous fix is good the start is close: skip the coarse levels
    huber: float = 0.01                  # m, residual beyond which a match is down-weighted
    voxel: float = 0.03                  # m, scan downsampling
    crop_margin: float = 0.5             # m, scan points farther than this from the reference box are dropped
    min_match: int = 150                 # fewer matches than this: not a valid fix
    max_rms: float = 0.03                # m, point-to-plane rms above this: not a valid fix
    sigma_range: float = 0.02            # m, per-point range noise (scales the prior against the data)
    prior_pos: float = 0.10              # m, 1-sigma of the prior around the predicted pose
    prior_rot: float = math.radians(3.0)
    degenerate: float = 0.002            # directions whose information per match is below this are not updated
    tol: float = 2e-4                    # convergence: |delta| below this in m and rad (0.2 mm is far below the noise)


@dataclass
class IcpResult:
    T: np.ndarray
    ok: bool
    n_match: int
    rms: float
    iters: int
    n_weak: int              # directions the scan could not observe (held at the prior)
    H: np.ndarray            # data information (6x6, twist in the sensor frame, unit weights); prior not included
    Lam: np.ndarray          # prior information (same scaling)
    gated: bool = False      # rejected for disagreeing with the global pose


def prior_information(p: IcpParams):
    return p.sigma_range ** 2 * np.diag([1.0 / p.prior_rot ** 2] * 3 + [1.0 / p.prior_pos ** 2] * 3)


def register(pts_L, ref: Reference, T_init, T_prior, p: IcpParams = IcpParams(), tracking=False) -> IcpResult:
    """Point-to-plane ICP of sensor-frame points against the reference, starting from T_init and tied to T_prior.
    tracking=True uses the short level list (the start is already close)."""
    Lam = prior_information(p)
    T = T_init.copy()
    Pw0 = pts_L @ T[:3, :3].T + T[:3, 3]
    keep = np.all((Pw0 > ref.lo - p.crop_margin) & (Pw0 < ref.hi + p.crop_margin), axis=1)
    pts = voxel_downsample(pts_L[keep], p.voxel) if keep.sum() > 10 else pts_L[keep]
    H = np.zeros((6, 6))
    n_match, rms, iters, n_weak = 0, float("inf"), 0, 0
    Tp_inv = inv(T_prior)
    for gate, max_it in (p.levels_track if tracking else p.levels):
        for _ in range(max_it):
            iters += 1
            R, t = T[:3, :3], T[:3, 3]
            Pw = pts @ R.T + t
            dist, idx = ref.tree.query(Pw, distance_upper_bound=gate)
            m = np.isfinite(dist)
            n_match = int(m.sum())
            if n_match < 6:
                return IcpResult(T, False, n_match, float("inf"), iters, 0, np.zeros((6, 6)), Lam)
            nw = ref.N[idx[m]]
            r = np.einsum("ij,ij->i", Pw[m] - ref.Q[idx[m]], nw)
            w = np.where(np.abs(r) <= p.huber, 1.0, p.huber / np.maximum(np.abs(r), 1e-12))
            nl = nw @ R                                  # R^T n for every match
            J = np.hstack([np.cross(pts[m], nl), nl])
            Jw = J * w[:, None]
            H = Jw.T @ J
            e = se3_log(Tp_inv @ T)
            lam, V = np.linalg.eigh(H / n_match)         # information per match along each principal direction
            good = lam > p.degenerate
            n_weak = int((~good).sum())
            if n_weak == 0:
                delta = -np.linalg.solve(H + Lam, Jw.T @ r + Lam @ e)
            elif good.any():                             # update only what the scan observes; the rest stays put
                Vg = V[:, good]
                delta = -Vg @ np.linalg.solve(Vg.T @ (H + Lam) @ Vg, Vg.T @ (Jw.T @ r + Lam @ e))
            else:
                delta = np.zeros(6)
            T = T @ se3_exp(delta)
            rms = float(np.sqrt(np.mean(r ** 2)))
            if np.linalg.norm(delta[:3]) < p.tol and np.linalg.norm(delta[3:]) < p.tol:
                break
    ok = n_match >= p.min_match and rms <= p.max_rms
    return IcpResult(T, ok, n_match, rms, iters, n_weak, H, Lam)


def planar_sigma(T, res: IcpResult, T_LP, sigma_range):
    """Predicted 1-sigma of the base (x, y, yaw) from the ICP information matrix (Cramer-Rao style: it knows about
    geometry and range noise only, not about deskewing residuals or systematic range errors)."""
    C = sigma_range ** 2 * np.linalg.inv(res.H + res.Lam)
    base = planar_pose(T @ T_LP)
    A = np.zeros((3, 6))
    eps = 1e-6
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        q = planar_pose(T @ se3_exp(d) @ T_LP)
        dq = np.array(q) - np.array(base)
        dq[2] = (dq[2] + math.pi) % (2 * math.pi) - math.pi
        A[:, i] = dq / eps
    return np.sqrt(np.diag(A @ C @ A.T))


# ---------------------------------------------------------------- tracker -----------------------------------------
@dataclass(frozen=True)
class TrackerParams:
    deskew: str = "none"                 # none | cv (constant velocity from the last two fixes) | oracle (true poses)
    predict: str = "hold"                # hold: start each fix from the last pose; cv: extrapolate it with the last velocity
    icp: IcpParams = IcpParams()
    frame_dt: float = 0.1
    step_dt: float = 0.0025
    n_sub: int = 40                      # time slices per frame (one per physics step)
    max_jump_pos: float = 0.25           # m  a fix this far from its start is rejected
    max_jump_rot: float = math.radians(10.0)
    hint_gate_pos: float = 0.15          # m  a fix this far from the global pose is rejected (aliasing, runaway)
    hint_gate_rot: float = math.radians(8.0)


class StationTracker:
    """One scan in, one pose (sensor -> station at the end of the scan) out."""

    def __init__(self, ref: Reference, T_init, p: TrackerParams = TrackerParams()):
        self.ref, self.p = ref, p
        self.T = T_init.copy()           # last accepted pose, or the coarse initial guess
        self.xi = np.zeros(6)            # body-frame twist [rad/s, m/s] from the last two accepted fixes
        self.n_bad = 0
        self.n_fix = 0
        self.last = None

    def predict(self):
        if self.p.predict == "cv" or self.p.deskew == "cv":
            return self.T @ se3_exp(self.p.frame_dt * self.xi)
        return self.T

    def deskew(self, pts_L, sub, T_rel):
        p = self.p
        if p.deskew == "none":
            return pts_L
        if p.deskew == "cv":
            age = (p.n_sub - 1 - np.arange(p.n_sub)) * p.step_dt          # how long before the end of the scan
            T_rel = np.stack([se3_exp(-a * self.xi) for a in age])
        elif T_rel is None:
            raise ValueError("deskew 'oracle' needs T_rel")
        return np.einsum("nij,nj->ni", T_rel[sub, :3, :3], pts_L) + T_rel[sub, :3, 3]

    def update(self, pts_L, sub, T_rel=None, T_hint=None) -> IcpResult:
        """pts_L (N, 3): the frame's points, each in the sensor frame of its own instant; sub (N,): its time slice;
        T_rel (n_sub, 4, 4) = inv(T_end) @ T_slice (only for deskew 'oracle'); T_hint: the global localizer's pose of the
        sensor (optional).  With a hint, what the scan cannot see is taken from the hint, and a fix that disagrees with
        it by more than the gate is rejected and the tracker restarts from the hint."""
        P = self.deskew(pts_L, sub, T_rel)
        T_pred = self.predict()
        T_ref = T_hint if T_hint is not None else self.T
        res = register(P, self.ref, T_pred, T_ref, self.p.icp, tracking=self.n_fix > 0 and self.n_bad == 0)
        if res.n_weak > 0 and res.n_match >= 6:
            # directions the scan cannot see keep the reference pose (the global pose, else the last pose), never an
            # extrapolation: a constant-velocity guess in a direction nobody observes keeps sliding at whatever speed
            # noise once suggested
            lam, V = np.linalg.eigh(res.H / res.n_match)
            W = V[:, lam <= self.p.icp.degenerate]
            d = se3_log(inv(T_ref) @ res.T)
            res.T = T_ref @ se3_exp(d - W @ (W.T @ d))
        d = se3_log(inv(T_pred) @ res.T)
        if T_hint is not None:
            dh = se3_log(inv(T_hint) @ res.T)
            if np.linalg.norm(dh[3:]) > self.p.hint_gate_pos or np.linalg.norm(dh[:3]) > self.p.hint_gate_rot:
                res.ok, res.gated = False, True
                self.T, self.xi = T_hint.copy(), np.zeros(6)       # restart from the global pose
                self.n_bad += 1
                self.last = res
                return res
        if res.ok and np.linalg.norm(d[3:]) <= self.p.max_jump_pos and np.linalg.norm(d[:3]) <= self.p.max_jump_rot:
            if self.n_fix > 0:                                    # the jump from the coarse guess is not a velocity
                self.xi = se3_log(inv(self.T) @ res.T) / self.p.frame_dt
            self.n_fix += 1
            self.T = res.T
            self.n_bad = 0
        else:
            res.ok = False
            self.n_bad += 1
        self.last = res
        return res
