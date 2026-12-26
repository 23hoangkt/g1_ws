#!/usr/bin/env python3
"""Shelf perception, pure numpy (no mujoco, no ROS): from depth rays decide, per shelf slot, whether it holds a tote, is free or
cannot be told, and where the tote is.  Sensor-agnostic: a sensor hands over (origin, hit points) in the RACK frame
(x toward the rack, y along it, z up, origin at the dock goal), a lidar frame and a depth image alike.

Two kinds of evidence per slot, from the segment origin -> hit point and a test box around the slot:
  hit inside   the return lands in the box: a surface (a tote's front face) is there            -> occupied
  through      the ray crosses the whole depth of the box without a return and lands behind it   -> free
A slot that neither kind of ray reaches (outside the field of view, hidden behind the carried tote, in the sensor's blind cone)
is `unknown`.  Unknown is never treated as free: the robot does not put a tote where it cannot see.

For an occupied slot the front face of the tote is fitted (depth of the face, lateral edges) and gives the tote's pose
(recess, lateral centre) with a confidence flag: a face cut by the edge of the field of view has the wrong width.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import layout as L

LEVELS, SLOTS = len(L.BEAM_Z), len(L.SLOT_Y)


@dataclass(frozen=True)
class PerceptionParams:
    ap_y: float = 0.12            # half width of the test box around a slot centre [m]: a tote is 0.40 wide and may sit 0.05 off centre
    margin_z: float = 0.04        # the test box stays this far from the shelf board and from the tote's top
    box_depth: float = 0.42       # depth of the test box from x_lo
    x_lo: float = L.XF - 0.03     # front of the box (the beams stand at XF - 0.02)
    n_occ: int = 25               # hits inside the box that make it occupied
    n_free: int = 25              # rays through the box that make it free
    ratio: float = 3.0            # the winning kind of evidence must outweigh the other by this factor
    through_frac: float = 0.85    # a ray counts as through when it spans this fraction of the box depth
    width_tol: float = 0.06       # a measured tote face this far from the known width is cut by the field of view
    min_face: int = 30            # face points needed for a pose
    peak_frac: float = 0.4        # a tote's face is a thin layer: this share of the hits in the box must lie within 4 cm of one depth
                                  # (the noisy returns of the shelf board, grazing a downward-looking camera, spread over the whole depth)


@dataclass
class SlotObs:
    level: int
    slot: int
    state: str                    # occupied | free | unknown
    n_hit: int
    n_through: int
    face: dict | None = None      # x_front, y_center, width, n, ok


def slot_box(level, slot, tote_half=L.TOTE_HALF, p: PerceptionParams = PerceptionParams(), z_top=None):
    """(lo, hi) corners of the test box of a slot in the rack frame."""
    z0 = (L.BEAM_Z[level] + 0.045) if z_top is None else z_top
    z1 = z0 + 2 * tote_half[2]
    yc = L.SLOT_Y[slot]
    return (np.array([p.x_lo, yc - p.ap_y, z0 + p.margin_z]), np.array([p.x_lo + p.box_depth, yc + p.ap_y, z1 - p.margin_z]))


def segment_box(origin, hits, lo, hi):
    """Slab test of the segments origin -> hits against a box.  Returns (end_inside, span_x): whether the end point is inside the
    box, and the length along x that the segment spends inside it (0 when it misses)."""
    d = hits - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - origin) / d, (hi - origin) / d
    tmin = np.where(np.isfinite(t1), np.minimum(t1, t2), -np.inf)
    tmax = np.where(np.isfinite(t1), np.maximum(t1, t2), np.inf)
    inside_axis = (origin >= lo) & (origin <= hi)                       # parallel to a slab: only inside it if the origin is
    bad = ~np.isfinite(t1) & ~inside_axis
    t_enter = np.maximum(tmin.max(axis=1), 0.0)
    t_exit = np.minimum(tmax.min(axis=1), 1.0)
    hit = (t_enter <= t_exit) & ~bad.any(axis=1)
    end_inside = np.all((hits >= lo) & (hits <= hi), axis=1)
    span_x = np.where(hit, (t_exit - t_enter) * np.abs(d[:, 0]), 0.0)
    return end_inside, span_x


class ShelfObserver:
    """Accumulates depth rays (from any number of frames and sensors) and judges the slots of one rack."""

    def __init__(self, tote_half=L.TOTE_HALF, params: PerceptionParams = PerceptionParams(), level_z_top=None):
        self.th, self.p = tote_half, params
        self.level_z_top = level_z_top or {}                         # optional {level: z_top} override (e.g. {1: 0.86} for arms scene)
        self.reset()

    def reset(self):
        n = (LEVELS, SLOTS)
        self.n_hit = np.zeros(n, dtype=int)
        self.n_through = np.zeros(n, dtype=int)
        self.hits = [[[] for _ in range(SLOTS)] for _ in range(LEVELS)]      # hit points near each slot (for the tote's face)
        self.xs = [[[] for _ in range(SLOTS)] for _ in range(LEVELS)]        # depth of the hits inside each slot's test box
        self.n_frames = 0

    def add(self, origin, hits_rack):
        """origin (3,), hits_rack (N, 3): one frame of returns, in the rack frame."""
        p, o = self.p, np.asarray(origin, float)
        H = np.asarray(hits_rack, float)
        H = H[np.all(np.isfinite(H), axis=1)]
        self.n_frames += 1
        if not len(H):
            return
        for l in range(LEVELS):
            zt = self.level_z_top.get(l)
            for s in range(SLOTS):
                lo, hi = slot_box(l, s, self.th, p, z_top=zt)
                end_in, span_x = segment_box(o, H, lo, hi)
                self.n_hit[l, s] += int(end_in.sum())
                if end_in.any():
                    self.xs[l][s].append(H[end_in, 0])
                self.n_through[l, s] += int(((span_x >= p.through_frac * p.box_depth) & ~end_in).sum())
                yc = L.SLOT_Y[s]                                              # points that can belong to this slot's tote face
                z0 = (L.BEAM_Z[l] + 0.045) if zt is None else zt
                near = (np.abs(H[:, 1] - yc) < 0.32) & (H[:, 2] > z0 + 0.02) & (H[:, 2] < z0 + 2 * self.th[2] - 0.02) & \
                       (H[:, 0] > L.XF - 0.03) & (H[:, 0] < L.XF + L.RECESS[1] + 0.05)
                if near.any():
                    self.hits[l][s].append(H[near])

    def face(self, l, s):
        """The front face of the tote in a slot: depth of the face plane, lateral edges, width, confidence.  The uprights are left out
        (they stand in front of a tote that sits back); the face plane is the busiest 1 cm layer of depth.  Lateral edges come from the
        largest contiguous high-density 1 cm run in y so sparse upright noise tails cannot inflate the width."""
        pts = np.concatenate(self.hits[l][s]) if self.hits[l][s] else np.zeros((0, 3))
        for py in L.POST_Y:
            pts = pts[np.abs(pts[:, 1] - py) > 0.05]
        if len(pts) < self.p.min_face:
            return None
        edges = np.arange(L.XF - 0.03, L.XF + L.RECESS[1] + 0.06, 0.01)
        hist, _ = np.histogram(pts[:, 0], bins=edges)
        x_mode = edges[int(np.argmax(hist))] + 0.005
        face = pts[np.abs(pts[:, 0] - x_mode) < 0.02]
        if len(face) < self.p.min_face:
            return None
        self.last_face_pts = face                                  # for diagnosis
        y = face[:, 1]
        yc = L.SLOT_Y[s]
        yb = np.arange(yc - 0.32, yc + 0.32 + 0.01, 0.01)
        yh, _ = np.histogram(y, bins=yb)
        nz = yh[yh > 0]
        if not len(nz):
            return None
        thr = max(2.0, 0.25 * float(np.percentile(nz, 75)))
        mask = yh >= thr
        best = (0, 0, 0)                                           # (point_count, start_bin, end_bin)
        i = 0
        while i < len(mask):
            if mask[i]:
                j = i
                while j < len(mask) and mask[j]:
                    j += 1
                cnt = int(yh[i:j].sum())
                if cnt > best[0]:
                    best = (cnt, i, j)
                i = j
            else:
                i += 1
        if best[0] < self.p.min_face:
            return None
        in_run = y[(y >= yb[best[1]]) & (y <= yb[best[2]])]
        y_lo, y_hi = np.percentile(in_run, [2, 98])
        width = float((y_hi - y_lo) / 0.96)
        return dict(x_front=float(np.median(face[:, 0])), y_center=float((y_lo + y_hi) / 2), width=width, n=int(len(in_run)),
                    ok=bool(abs(width - 2 * self.th[1]) < self.p.width_tol))

    def _layered(self, l, s):
        """Do the hits in the slot's box form a thin layer in depth (a tote's front face) rather than a smear (surface noise)?"""
        x = np.concatenate(self.xs[l][s])
        hist, _ = np.histogram(x, bins=np.arange(x.min(), x.max() + 0.02, 0.01))
        peak = np.convolve(hist, np.ones(4), mode="valid").max() if len(hist) >= 4 else hist.sum()
        return bool(peak >= self.p.peak_frac * len(x))

    def result(self):
        p = self.p
        out = {}
        for l in range(LEVELS):
            for s in range(SLOTS):
                h, t = int(self.n_hit[l, s]), int(self.n_through[l, s])
                layered = self._layered(l, s) if h >= p.n_occ else False
                if h >= p.n_occ and h >= p.ratio * t and layered:
                    state = "occupied"
                elif t >= p.n_free and t >= p.ratio * h:
                    state = "free"
                else:
                    state = "unknown"
                out[(l, s)] = SlotObs(l, s, state, h, t, self.face(l, s) if state == "occupied" else None)
        return out


# ------------------------------------------------------------------------------- decisions -------------------------
@dataclass
class PickResult:
    ok: bool
    reason: str
    y_center: float | None = None
    x_front: float | None = None


def check_pick(obs, level, slot, tote_half=L.TOTE_HALF):
    """Is the tote there, and where is its centre?  Without a trustworthy face the nominal slot centre is used, flagged low confidence."""
    o = obs[(level, slot)]
    if o.state == "free":
        return PickResult(False, "tote missing: the slot is empty")
    if o.state == "unknown":
        return PickResult(False, "cannot see the slot")
    f = o.face
    if f is None or not f["ok"]:
        return PickResult(True, "tote seen but its face is cut off: nominal position", L.SLOT_Y[slot], f["x_front"] if f else None)
    return PickResult(True, "tote located", f["y_center"], f["x_front"])


@dataclass
class PlaceChoice:
    slot: int | None
    y_target: float | None
    reason: str
    free: tuple = ()
    unknown: tuple = ()


def choose_place(obs, level, observer: ShelfObserver | None = None, tote_half=L.TOTE_HALF, prefer_y=0.0):
    """The free slot of a level nearest to prefer_y (the robot's lateral position: the shortest side step).  A slot that is
    unknown is not a candidate.  None when no slot is known to be free."""
    free = tuple(s for s in range(SLOTS) if obs[(level, s)].state == "free")
    unknown = tuple(s for s in range(SLOTS) if obs[(level, s)].state == "unknown")
    if not free:
        return PlaceChoice(None, None, "no free slot" + (f" ({len(unknown)} not visible)" if unknown else ""), free, unknown)
    s = min(free, key=lambda k: abs(L.SLOT_Y[k] - prefer_y))
    return PlaceChoice(s, L.SLOT_Y[s], "free slot found", free, unknown)


def place_y(obs, level, slot, post_face, tote_half=L.TOTE_HALF):
    """Where across the rack to put the tote's centre.  An inner slot: its centre.  A slot next to an upright: the middle between the upright's inner face (at +-post_face)
    and the side of the neighbouring tote as SEEN, so that the outer and the inner hand have the same room; at the slot's centre the outer one would have 1 cm.
    Without a trustworthy view of the neighbour its slot centre stands in for it.  The tote stays within its own slot."""
    yc = L.SLOT_Y[slot]
    if slot not in (0, SLOTS - 1):
        return yc
    side, nb = (1.0 if yc > 0 else -1.0), (1 if slot == 0 else SLOTS - 2)
    f = obs[(level, nb)].face
    y_nb = f["y_center"] if f is not None and f["ok"] else L.SLOT_Y[nb]
    half_slot = 0.5 * abs(L.SLOT_Y[1] - L.SLOT_Y[0])
    return side * float(np.clip(0.5 * (post_face + side * y_nb + tote_half[1]), abs(yc) - half_slot + tote_half[1], abs(yc)))


def side_room(obs, level, slot, y, post_face, tote_half=L.TOTE_HALF):
    """Free width [m] on the narrower side of a tote whose centre is at `y`: up to the side of the neighbouring tote as SEEN (its slot centre where the view of it cannot be
    trusted), up to the upright beside an outer slot, or a whole slot where the neighbour's place was seen to be free."""
    room = []
    for nb, sgn in ((slot - 1, -1.0), (slot + 1, 1.0)):
        if not 0 <= nb < SLOTS:
            room.append(post_face - sgn * y - tote_half[1])
        elif obs[(level, nb)].state == "free":
            room.append(L.SLOT_Y[1] - L.SLOT_Y[0])
        else:
            f = obs[(level, nb)].face
            room.append(sgn * ((f["y_center"] if f is not None and f["ok"] else L.SLOT_Y[nb]) - y) - 2 * tote_half[1])
    return float(min(room))
