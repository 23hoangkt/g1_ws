#!/usr/bin/env python3
"""How does the carried tote really hang between the hands?  Pure numpy: from depth points on its top face (the D435 looks down on it all the way) its pitch, and where its
middle is along the fingers.  The hands cannot feel that: on the walk the tote turns between the fingertips like a pendulum, up to 25 deg, and the robot, which took it to be
fixed to the hands, led the wrong edge onto the shelf (2026-12-26)."""
import numpy as np

HALF = (0.15, 0.20, 0.10)
BAND = 0.012                                      # m, a point this near the plane belongs to it
MIN_POINTS = 150


def tote_from_top(pts, c, R, half=HALF, pixel=0.004):
    """(centre, rotation) of the tote from depth points `pts` (N x 3), all in one frame, given where it is believed to be (`c`, `R`: x along the fingers, y to the left,
    z up).  Its pitch, and its place along x and z, come from the points; its y axis and its place along y stay as believed (the hands press there).  None: top not seen.
    `pixel`: half the spacing of the points along x, by which the outermost one misses the front edge."""
    q = (np.asarray(pts) - c) @ R
    near = (np.abs(q[:, 1]) < half[1] - 0.05) & (q[:, 0] > -half[0] - 0.02) & (q[:, 0] < half[0] + 0.05) & (np.abs(q[:, 2] - half[2]) < 0.10)
    q = q[near]
    if len(q) < MIN_POINTS:
        return None
    # z = a x + b over the face; what lies behind and below its front edge (board, floor, beam) is thrown out step by step, starting from the part nearest to the camera
    x, z = q[:, 0], q[:, 2]
    use = x < 0.05
    for band in (0.04, 0.02, BAND, BAND, BAND):
        if use.sum() < MIN_POINTS // 2:
            return None
        a, b = np.polyfit(x[use], z[use], 1)
        use = np.abs(z - a * x - b) < band
    if use.sum() < MIN_POINTS or np.std(z[use] - a * x[use] - b) > 0.006:
        return None
    s = 1.0 / np.hypot(1.0, a)
    ex, ez = np.array([s, 0.0, a * s]), np.array([-a * s, 0.0, s])
    front = np.percentile((q[use] @ ex), 99.8) + pixel
    top = float(np.median(q[use] @ ez))
    mid = (front - half[0]) * ex + (top - half[2]) * ez
    return c + R @ mid, R @ np.stack([ex, [0.0, 1.0, 0.0], ez], axis=1)
