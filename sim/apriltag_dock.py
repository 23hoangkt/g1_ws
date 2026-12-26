#!/usr/bin/env python3
"""AprilTag docking perception for Step 6a: detect tag36h11 markers on a rack beam from D435 RGB and
estimate each slot's 2D dock frame (x_dock, y_dock, yaw_dock) and shelf height z_top without knowing
the rack's global map pose.

Pure SE(3)/pose helpers live at the top (no mujoco dependency); the MuJoCo EGL adapter is at the bottom.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

import layout as L

TAG_SIZE_M = 0.08                                  # active black-and-white AprilTag 36h11 edge length [m] (inside 10 cm white plaque)
TAG_X_IN_SLOT = 0.528                              # tag front face x in the slot's dock frame [m] (flush on rack beam front)
TAG_Z_TO_BOARD = 0.045                             # shelf board top minus tag centre z [m]
R_GL_TO_CV = np.diag([1.0, -1.0, -1.0])            # OpenGL camera (+x right, +y up, -z fwd) <-> OpenCV (+x right, +y down, +z fwd)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def camera_matrix(width: int, height: int, fovy_deg: float = 58.0) -> np.ndarray:
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
    return np.array([[f, 0.0, (width - 1) / 2.0], [0.0, f, (height - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=float)


def tag_to_slot_pose(p_tag_w: np.ndarray, R_wt: np.ndarray, tag_x_in_slot: float = TAG_X_IN_SLOT,
                     tag_z_to_board: float = TAG_Z_TO_BOARD) -> tuple[tuple[float, float, float], float]:
    """From a tag's world position and orientation R_wt (columns: +x right, +y up, +z outward toward robot),
    compute the slot's upright dock frame `(x_dock, y_dock, yaw_dock)` and shelf top height `z_top`.

    In the slot frame, +x points INTO the rack (-z_tag) and the dock goal sits `tag_x_in_slot` m in front of the tag."""
    into = -R_wt[:, 2]                             # inward normal into the shelf
    yaw = math.atan2(float(into[1]), float(into[0]))
    c, s = math.cos(yaw), math.sin(yaw)
    dock_x = float(p_tag_w[0]) - tag_x_in_slot * c
    dock_y = float(p_tag_w[1]) - tag_x_in_slot * s
    z_top = float(p_tag_w[2]) + tag_z_to_board
    return (dock_x, dock_y, yaw), z_top


def aggregate_slot_poses(samples: list[tuple[tuple[float, float, float], float]]) -> tuple[tuple[float, float, float], float]:
    """Robust median of multiple `(dock_pose, z_top)` observations (handles angle wrap around +-pi)."""
    xs = [p[0][0] for p in samples]
    ys = [p[0][1] for p in samples]
    zs = [p[1] for p in samples]
    yaws = [p[0][2] for p in samples]
    yaw0 = yaws[0]
    dyaws = [wrap(a - yaw0) for a in yaws]
    yaw_med = wrap(yaw0 + float(np.median(dyaws)))
    return (float(np.median(xs)), float(np.median(ys)), yaw_med), float(np.median(zs))


@dataclass
class TagObs:
    tag_id: int
    p_tag_w: np.ndarray        # (3,) tag centre in world/odom frame
    R_wt: np.ndarray           # (3, 3) tag orientation in world/odom frame
    slot_pose: tuple           # (x_dock, y_dock, yaw_dock)
    z_top: float               # shelf board top height [m]


def find_tags(gray):
    """(corners, ids) of the AprilTags 36h11 in a grey picture."""
    adict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    # A tag on a white plaque is two outlines, one in the other.  With OpenCV's 0.05 the two count as one marker seen twice as soon as the tag is large in the picture and the
    # INNER one, the tag, is thrown away: of 3-5 tags in plain view at the shelf none was read (2026-12-26)
    params.minMarkerDistanceRate = params.minCornerDistanceRate = 0.02
    params.perspectiveRemovePixelPerCell = 8
    params.cornerRefinementWinSize = 2         # px.  A small tag's cells are 2 px wide: a wider window (5) is drawn to the next cell's corner (median error 0.25 instead of 0.9 px)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, adict, parameters=params)
    return corners, ids


def detect_tags_in_rgb(rgb: np.ndarray, K: np.ndarray, R_wc_gl: np.ndarray, p_wc: np.ndarray,
                       tag_size: float = TAG_SIZE_M) -> list[TagObs]:
    """Detect AprilTag 36h11 markers in an RGB image and return their world-frame poses and slot frames."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    corners, ids = find_tags(gray)
    if ids is None or len(ids) == 0:
        return []
    dist = np.zeros(5, dtype=float)
    rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(corners, tag_size, K, dist)
    R_wc_cv = R_wc_gl @ R_GL_TO_CV
    out = []
    for i, tid in enumerate(ids.flatten()):
        R_ct, _ = cv2.Rodrigues(rvecs[i].reshape(3))
        t_ct = tvecs[i].reshape(3)
        p_w = p_wc + R_wc_cv @ t_ct
        R_wt = R_wc_cv @ R_ct
        sp, zt = tag_to_slot_pose(p_w, R_wt)
        out.append(TagObs(int(tid), p_w, R_wt, sp, zt))
    return out


@dataclass
class RackObs:
    tag_ids: tuple             # which tag IDs contributed
    rack_pose: tuple           # (x_dock, y_dock, yaw_dock) of the rack's dock origin in world/odom frame
    z_top: float               # shelf board top height [m]
    sd: tuple = (0.0, 0.0)     # how well these tags pin it down: 1 sigma of the place at the shelf [m] and of the yaw [rad]
    corners: tuple = ()        # ((tag id, 4 x 2 image corners), ...) of ALL tags read, for the picture in RViz


PIXEL_SD = 0.35                                    # px, 1 sigma of a refined tag corner taken for `sd`
RMS_MAX = 1.5                                      # px, a rack that fits its corners worse than this is no rack (a tag misread, or moved)
SD_POS, SD_YAW = 0.010, math.radians(0.6)          # m, rad: an image that pins the rack down worse than this is not used.  Two small tags seen from 2 m do; until 2026-12-26 such
                                                   # images were believed, and the rack came out turned by 3.6 deg (tote 104 mm beside its place)


def rack_tags(station: str) -> dict:
    """{tag id: (4 x 3 corners in the rack frame, order TL TR BR BL as seen from the robot)} of a rack: the front beam and the strip at the back of the board (CAD)."""
    out = {}
    for base, ys, x, z, h in ((L.TAG_ID[station], L.SLOT_Y, TAG_X_IN_SLOT - 0.001, L.ARMS_Z_TOP - TAG_Z_TO_BOARD, TAG_SIZE_M / 2),
                              (L.TAG_RAIL_ID[station], L.TAG_RAIL_Y, L.TAG_RAIL_X - 0.001, L.TAG_RAIL_Z, 0.06)):
        for k, y in enumerate(ys):             # facing the rack from -x: image-left is +y_rack, image-up is +z_rack
            out[base + k] = np.array([[x, y + h, z + h], [x, y - h, z + h], [x, y - h, z - h], [x, y + h, z - h]], dtype=float)
    return out


def solve_upright(obj, img, K, R_wc_cv, p_wc, guess):
    """The rack stands upright and the robot knows which way is down (IMU): so only (x, y, z, yaw) of the rack are free, 4 unknowns instead of 6.  A flat, narrow set of tags
    seen from 2 m leaves turning and tilting nearly alike in the image; known gravity takes that way out away.  Gauss-Newton on the corners' image error, from `guess`.
    Returns ((x, y, z, yaw) of the points' middle, that middle in the rack frame, rms [px], covariance for 1 px, error of every corner [px])."""
    q = np.array(guess, float)
    c0 = obj.mean(axis=0)

    def project(q_):
        c, s = math.cos(q_[3]), math.sin(q_[3])
        r = obj - c0
        Pw = np.column_stack([c * r[:, 0] - s * r[:, 1], s * r[:, 0] + c * r[:, 1], r[:, 2]]) + q_[:3]
        Pc = (Pw - p_wc) @ R_wc_cv
        zc = np.maximum(Pc[:, 2], 0.05)
        return np.column_stack([K[0, 0] * Pc[:, 0] / zc + K[0, 2], K[1, 1] * Pc[:, 1] / zc + K[1, 2]])

    step = np.array([1e-4, 1e-4, 1e-4, 1e-4])
    lam = 1e-3
    e = (img - project(q)).ravel()
    for _ in range(25):
        J = np.column_stack([(project(q + step * u) - project(q - step * u)).ravel() / (2 * step[k]) for k, u in enumerate(np.eye(4))])
        H = J.T @ J
        dq = np.linalg.solve(H + lam * np.diag(np.diag(H)), J.T @ e)
        e2 = (img - project(q + dq)).ravel()
        if e2 @ e2 < e @ e:
            q, e, lam = q + dq, e2, lam * 0.3
            if np.abs(dq).max() < 1e-6:
                break
        else:
            lam *= 10.0
            if lam > 1e6:
                break
    return q, c0, float(np.sqrt(2.0 * np.mean(e ** 2))), np.linalg.inv(H), np.linalg.norm(e.reshape(-1, 2), axis=1)


def detect_rack_in_rgb(rgb: np.ndarray, K: np.ndarray, R_wc_gl: np.ndarray, p_wc: np.ndarray, station: str = "B") -> RackObs | None:
    """The pose of a rack from all of its tags in one image: front beam and rear strip together.  `R_wc_gl`, `p_wc`: the camera in the robot's frame (its z axis is up)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    corners, ids = find_tags(gray)
    if ids is None or len(ids) == 0:
        return None
    seen = tuple((int(t), c.reshape(4, 2).astype(float)) for t, c in zip(ids.flatten(), corners))
    cad = rack_tags(station)
    mine = [(t, c) for t, c in seen if t in cad]
    none = RackObs((), None, float("nan"), (float("inf"), float("inf")), seen)
    if not mine:
        return none
    R_wc_cv = R_wc_gl @ R_GL_TO_CV
    guess = None
    while mine:
        obj, img = np.vstack([cad[t] for t, _ in mine]), np.vstack([c for _, c in mine])
        if guess is None:
            # first guess: distance from the size of the largest tag, direction from its middle, facing the camera; three headings, the best fit wins (no mirrored solution slips in)
            t0, c_img = max(mine, key=lambda q: np.ptp(q[1][:, 1]))
            size = float(np.linalg.norm(cad[t0][0] - cad[t0][3]))
            dist = K[1, 1] * size / max(2.0, 0.5 * (np.linalg.norm(c_img[0] - c_img[3]) + np.linalg.norm(c_img[1] - c_img[2])))
            uv = c_img.mean(axis=0)
            p0 = p_wc + dist * (R_wc_cv @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0]))
            look = math.atan2(R_wc_cv[1, 2], R_wc_cv[0, 2])
            guess = []
            for a in (look, look + 0.5, look - 0.5):
                c, s = math.cos(a), math.sin(a)
                guess.append((p0 - np.array([c * cad[t0].mean(axis=0)[0] - s * cad[t0].mean(axis=0)[1], s * cad[t0].mean(axis=0)[0] + c * cad[t0].mean(axis=0)[1], cad[t0].mean(axis=0)[2]]), a))
        m = obj.mean(axis=0)
        fits = [solve_upright(obj, img, K, R_wc_cv, p_wc, (o[0] + math.cos(a) * m[0] - math.sin(a) * m[1], o[1] + math.sin(a) * m[0] + math.cos(a) * m[1], o[2] + m[2], a)) for o, a in guess]
        q, c0, rms, cov, err = min(fits, key=lambda f: f[2])
        # a tag half behind the tote or a hand has a corner in the wrong place: leave out the one that fits worst, solve again
        worst = err.reshape(len(mine), 4).max(axis=1)
        k = int(np.argmax(worst))
        if len(mine) > 1 and (rms > RMS_MAX or (worst[k] > 2.0 and worst[k] > 3.0 * np.median(err))):
            mine.pop(k)
            continue
        break
    if rms > RMS_MAX:
        return none
    yaw = wrap(float(q[3]))
    c, s = math.cos(yaw), math.sin(yaw)
    pose = (float(q[0] - c * c0[0] + s * c0[1]), float(q[1] - s * c0[0] - c * c0[1]), yaw)
    # spread of the place where the tote goes (0.7 m into the rack), not of the tags' middle
    G = np.eye(3, 4)
    a = np.array([0.70, 0.0]) - c0[:2]
    G[:2, 3] = (-s * a[0] - c * a[1], c * a[0] - s * a[1])
    C = PIXEL_SD ** 2 * (G @ cov @ G.T)
    return RackObs(tuple(sorted(t for t, _ in mine)), pose, float(q[2] - c0[2] + L.ARMS_Z_TOP),
                   (float(math.sqrt(np.linalg.eigvalsh(C[:2, :2])[-1])), float(PIXEL_SD * math.sqrt(cov[3, 3]))), seen)


def good(ro) -> bool:
    """May the robot believe this image?"""
    return ro is not None and ro.rack_pose is not None and ro.sd[0] < SD_POS and ro.sd[1] < SD_YAW


class MuJoCoAprilTagDetector:
    """Offscreen EGL RGB renderer for a named MuJoCo camera (`d435_rgb`) + AprilTag 36h11 pose estimator."""

    def __init__(self, m, d, cam_name: str = "d435_rgb", width: int = 848, height: int = 480, tag_size: float = TAG_SIZE_M):
        import mujoco
        self.m, self.d = m, d
        self.cam_name = cam_name
        self.cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        assert self.cid >= 0, f"camera {cam_name!r} not found"
        self.width, self.height = width, height
        self.tag_size = tag_size
        self.K = camera_matrix(width, height, float(m.cam_fovy[self.cid]))
        self.renderer = mujoco.Renderer(m, height=height, width=width)

    def _capture(self):
        import mujoco
        mujoco.mj_kinematics(self.m, self.d)
        self.renderer.update_scene(self.d, camera=self.cam_name)
        rgb = self.renderer.render()
        R_wc_gl = self.d.cam_xmat[self.cid].reshape(3, 3).copy()
        p_wc = self.d.cam_xpos[self.cid].copy()
        return rgb, R_wc_gl, p_wc

    def detect(self) -> list[TagObs]:
        rgb, R_wc_gl, p_wc = self._capture()
        return detect_tags_in_rgb(rgb, self.K, R_wc_gl, p_wc, self.tag_size)

    def detect_rack(self, station: str = "B") -> RackObs | None:
        rgb, R_wc_gl, p_wc = self._capture()
        return detect_rack_in_rgb(rgb, self.K, R_wc_gl, p_wc, station)

    def close(self):
        self.renderer.close()
