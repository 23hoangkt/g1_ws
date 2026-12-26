#!/usr/bin/env python3
"""2-Story Freight-Elevator Warehouse layout (plain data: numpy/math only, no mujoco/ROS).

Floor 1 (z = 0.00 m):
  Room 1 (Storage / Zone A):   x in [-5.8,  2.0], y in [-4.5, 4.5]  — Rack A at (0.0, 0.0, 0 deg), AprilTag IDs 10..13
  Transfer Hallway (Floor 1):  x in [-11.5, -5.8], y in [-4.5, 11.5]
  Freight Elevator Shaft:      x in [-14.2, -11.5], y in [3.6, 6.4], opening at x = -11.5, y in [3.8, 6.2]

Floor 2 (z = 3.40 m, Mezzanine + Dispatch Room):
  Floor 2 Hallway & Overlook:  x in [-11.5, -5.8], y in [2.2, 11.5] (safety railing along y = 2.2 overlooking Room 1!)
  Floor 2 Dispatch Room (B):   x in [-5.8,  2.0], y in [4.5, 11.5]  — Rack B at (0.0, 8.2, 0 deg, z = 3.40), AprilTag IDs 0..3
  Doorway F2 (Hall <-> Room B): x = -5.8, y in [6.9, 9.5] (width 2.6 m)
"""
import math

from layout import (
    BEAM_FRONT,
    BEAM_Z,
    BOARD_DEPTH,
    JITTER_Y,
    POST_Y,
    PRE_DOCK_M,
    RACK_HALF_Y,
    RACK_NAMES,
    RACK_X0,
    RACK_X1,
    RECESS,
    SLOT_Y,
    TOTE_HALF,
    XF,
    pose_matrix2,
    to_world,
)
import layout_multiroom as LMR

Z_FLOOR1 = 0.0
Z_FLOOR2 = 3.40
H_FLOOR = 3.20
SLAB_THICK = 0.20

ROOM = LMR.ROOM
ROOM_F1 = LMR.ROOM
ROOM_F2 = dict(x0=-11.5, x1=2.0, y0=2.2, y1=11.5, H=H_FLOOR)
H = H_FLOOR

STATIONS = {
    "A": (0.0, 0.0, 0.0),      # Floor 1 Storage Room
    "B": (0.0, 8.2, 0.0),      # Floor 2 Dispatch Room (at z = Z_FLOOR2)
}
STATION_Z = {"A": Z_FLOOR1, "B": Z_FLOOR2}

ELEVATOR = dict(
    cab_xy=(-12.85, 5.0),      # cab center (2.7 m x 2.8 m interior: x in [-14.2, -11.5], y in [3.6, 6.4])
    pre_xy=(-9.7, 5.0),        # hall wait/exit point (1.8 m east of x = -11.5 door)
    door_x=-11.5,
    door_y=5.0,
    door_w=2.4,
    door_h=2.4,
    z_f1=Z_FLOOR1,
    z_f2=Z_FLOOR2,
)

DOORWAYS_F1 = LMR.DOORWAYS
DOORWAYS_F2 = [
    ("f2_door_2", -5.8, 8.2, 2.6, 2.4),
]

PALLET, COLUMN, MACHINE, WALL = LMR.PALLET, LMR.COLUMN, LMR.MACHINE, LMR.WALL

OBSTACLES_F1 = LMR.OBSTACLES

PARTITIONS_F2 = [
    ("f2_part_mid", "box", -1.9, 4.5, (3.9, 0.12), H_FLOOR / 2, WALL),
    ("f2_part_w_s", "box", -5.8, 4.55, (0.12, 2.35), H_FLOOR / 2, WALL),
    ("f2_part_w_n", "box", -5.8, 10.5, (0.12, 1.0), H_FLOOR / 2, WALL),
]

OBSTACLES_F2 = PARTITIONS_F2 + [
    ("f2_machine_hall_s", "box", -10.2, 3.0, (0.60, 0.50), 0.65, MACHINE),
    ("f2_column_hall_n", "cyl", -10.6, 8.8, (0.30,), H_FLOOR / 2, COLUMN),
    ("f2_pallets_hall_n", "box", -10.4, 10.4, (0.60, 0.60), 0.60, PALLET),
    ("f2_machine_pack_s", "box", -2.8, 5.4, (0.85, 0.45), 0.55, "0.45 0.5 0.55 1"),
    ("f2_pallets_b_n", "box", -2.5, 10.7, (0.60, 0.50), 0.60, PALLET),
    ("f2_column_b", "cyl", -4.2, 10.6, (0.28,), H_FLOOR / 2, COLUMN),
]


def _fp_from_obstacles(obs_list, station_keys):
    out = []
    for name, kind, cx, cy, size, _, _ in obs_list:
        out.append(("obox", cx, cy, size[0], size[1], 0.0) if kind == "box" else ("cyl", cx, cy, size[0]))
    for st in station_keys:
        pose = STATIONS[st]
        cx, cy = to_world(pose, ((RACK_X0 + RACK_X1) / 2, 0.0))
        out.append(("obox", cx, cy, (RACK_X1 - RACK_X0) / 2, RACK_HALF_Y, pose[2]))
    return out


def footprints_f1(with_racks=True):
    return _fp_from_obstacles(OBSTACLES_F1, ("A",) if with_racks else ())


def footprints_f2(with_racks=True):
    return _fp_from_obstacles(OBSTACLES_F2, ("B",) if with_racks else ())


def footprints(with_racks=True):
    return footprints_f1(with_racks=with_racks)


def station_axis(name):
    yaw = STATIONS[name][2]
    return math.cos(yaw), math.sin(yaw)
