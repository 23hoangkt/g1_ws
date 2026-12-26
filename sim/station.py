#!/usr/bin/env python3
"""A pallet-rack station in front of the dock pose: geometry, MJCF snippet and runtime variants.

World frame = station frame.  The dock goal is the pelvis at (0, 0) facing +x; the rack stands in front of it with
the front plane of its uprights at x = XF.  Three variants share one compiled model; they are switched at run
time by moving geoms between group 0 (hit by lidar rays) and group HIDDEN (not hit):

  plain    one long flat front panel (a wall of shelving seen as a single plane, 10 m wide)
  bare     uprights + beams + shelf boards (the rack structure a CAD model or a teach scan would contain)
  clutter  bare + totes on the shelves at random places and depths (what the rack really looks like on a shift)

All rack geoms are non-colliding: the robot never touches them, they only exist for the lidar.
"""
import numpy as np
import mujoco

XF = 0.55                              # m  pelvis (at the goal) to the front plane of the uprights
POSTS_Y = (-1.2, 0.0, 1.2)             # upright centres across the rack
POST_HALF = (0.03, 0.03, 1.05)         # 6 x 6 cm, 2.1 m tall
BEAM_Z = (0.45, 0.95, 1.45, 1.95)      # beam centre heights
BEAM_HALF = (0.02, 1.17, 0.025)        # 4 cm deep, 5 cm tall, between the outer uprights
BEAM_FRONT = -0.02                     # beams stand 2 cm in front of the upright faces
BOARD_DEPTH = 0.50                     # shelf decking behind the beams
SLOT_Y = (-0.9, -0.3, 0.3, 0.9)        # tote slots on every level
TOTE_HALF = (0.20, 0.25, 0.125)        # 40 x 50 x 25 cm
PLAIN_HALF_Y = 5.0                     # the plain variant is a long flat face: its ends are never in view
HIDDEN = 5                             # geom group the lidar mask excludes
VARIANTS = ("plain", "bare", "clutter")


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def xml(prefix="", pose=None, tote_half=TOTE_HALF):
    """<geom> lines for the worldbody.  Structure is in group 0; the panel and the totes start hidden.
    With pose=(x, y, yaw) the rack is a second station: its geoms get `prefix` in their names and sit in a static body
    placed at that pose (the dock goal of the station), so every position below stays in the station frame.
    tote_half: half extents of the shelf totes (Step 5 uses the 30 x 40 x 20 cm tote the robot carries)."""
    nc = 'contype="0" conaffinity="0"'
    out = []
    for i, y in enumerate(POSTS_Y):
        out.append(f'    <geom name="{prefix}rack_post_{i}" type="box" pos="{_fmt((XF + POST_HALF[0], y, POST_HALF[2]))}" '
                   f'size="{_fmt(POST_HALF)}" rgba="0.2 0.3 0.7 1" {nc}/>')
    for i, z in enumerate(BEAM_Z):
        out.append(f'    <geom name="{prefix}rack_beam_{i}" type="box" pos="{_fmt((XF + BEAM_FRONT + BEAM_HALF[0], 0.0, z))}" '
                   f'size="{_fmt(BEAM_HALF)}" rgba="0.9 0.5 0.1 1" {nc}/>')
        out.append(f'    <geom name="{prefix}rack_board_{i}" type="box" pos="{_fmt((XF + BOARD_DEPTH / 2, 0.0, z + 0.035))}" '
                   f'size="{_fmt((BOARD_DEPTH / 2, BEAM_HALF[1], 0.01))}" rgba="0.6 0.6 0.6 1" {nc}/>')
    out.append(f'    <geom name="{prefix}plain_panel" type="box" pos="{_fmt((XF + BEAM_FRONT + 0.02, 0.0, 1.05))}" '
               f'size="{_fmt((0.02, PLAIN_HALF_Y, 1.05))}" rgba="0.6 0.6 0.7 1" group="{HIDDEN}" {nc}/>')
    for l, z in enumerate(BEAM_Z):
        for s, y in enumerate(SLOT_Y):
            out.append(f'    <geom name="{prefix}tote_{l}_{s}" type="box" pos="{_fmt((XF + tote_half[0], y, z + 0.045 + tote_half[2]))}" '
                       f'size="{_fmt(tote_half)}" rgba="0.2 0.6 0.3 1" group="{HIDDEN}" {nc}/>')
    if pose is not None:
        x, y, yaw = pose
        out = [f'    <body name="{prefix}station" pos="{_fmt((x, y, 0.0))}" quat="{_fmt((np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)))}">'] \
            + ["  " + line for line in out] + ["    </body>"]
    return "\n".join(out)


class StationScene:
    """Switches the rack variant on a compiled model (changes geom_group / geom_pos only)."""

    def __init__(self, m, prefix=""):
        self.m = m
        ids = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g): g for g in range(m.ngeom)}
        self.struct = [g for n, g in ids.items() if n and n.startswith((prefix + "rack_post", prefix + "rack_beam", prefix + "rack_board"))]
        self.panel = ids[prefix + "plain_panel"]
        self.totes = {(l, s): ids[f"{prefix}tote_{l}_{s}"] for l in range(len(BEAM_Z)) for s in range(len(SLOT_Y))}

    def set_tote(self, level, slot, on, recess=0.05):
        """Put a tote on a shelf slot (on=True, at the given recess) or take it off.  The caller must run mj_forward."""
        g = self.totes[(level, slot)]
        if on:
            h = self.m.geom_size[g]
            self.m.geom_pos[g] = (XF + recess + h[0], SLOT_Y[slot], BEAM_Z[level] + 0.045 + h[2])
        self.m.geom_group[g] = 0 if on else HIDDEN

    def apply(self, variant, rng=None, fill=0.65, recess=(0.0, 0.12), force_on=(), force_off=(), jitter_forced=False):
        """Select a variant; for 'clutter' put a random subset of totes on the shelves (force_on / force_off: (level,
        slot) pairs that are always full / empty, the random draws of the other slots are unchanged).  Returns the placed
        totes as (level, slot, y, recess).  The caller must run mj_forward before casting rays."""
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}")
        m = self.m
        for g in self.struct:
            m.geom_group[g] = 0 if variant != "plain" else HIDDEN
        m.geom_group[self.panel] = 0 if variant == "plain" else HIDDEN
        placed = []
        for (l, s), g in self.totes.items():
            m.geom_group[g] = HIDDEN
            if variant == "clutter" and rng.random() < fill:
                y = SLOT_Y[s] + rng.uniform(-0.05, 0.05)
                r = rng.uniform(*recess)
                h = m.geom_size[g]
                m.geom_pos[g] = (XF + r + h[0], y, BEAM_Z[l] + 0.045 + h[2])
                m.geom_group[g] = 0
                placed.append((l, s, float(y), float(r)))
        if variant == "clutter":
            for l, s in force_on:
                if jitter_forced:                                           # scattered like every other tote (drawn after the random fill)
                    y, r = SLOT_Y[s] + rng.uniform(-0.05, 0.05), rng.uniform(*recess)
                else:
                    y, r = SLOT_Y[s], 0.05
                self.set_tote(l, s, True, recess=r)
                self.m.geom_pos[self.totes[(l, s)]][1] = y
                placed = [p for p in placed if p[:2] != (l, s)] + [(l, s, float(y), float(r))]
            for l, s in force_off:
                self.set_tote(l, s, False)
                placed = [p for p in placed if p[:2] != (l, s)]
        return placed


def plain_reference(step=0.02):
    """The flat face given exactly (a CAD plane): points on a grid and their normals.  A taught flat face is
    noisy, and noise in its normals leaks fake information along the face, so the plain case uses this."""
    x = XF + BEAM_FRONT
    ys = np.arange(-1.8, 1.8 + 1e-9, step)
    zs = np.arange(0.9, 2.3 + 1e-9, step)
    Y, Z = np.meshgrid(ys, zs)
    pts = np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], axis=1)
    return pts, np.tile([1.0, 0.0, 0.0], (len(pts), 1))
