#!/usr/bin/env python3
"""Multi-room / multi-zone warehouse layout (plain data: numpy/math only, no mujoco/ROS).

Three connected zones on one floor (13.5 x 16.0 x 3.2 m), designed both for multi-room SLAM navigation
through doorways & 90-degree corridor turns AND as Floor 1 of the future 2-story freight-elevator building:

  Room 1 (Storage / Zone A):   x in [-5.8,  2.0], y in [-4.5,  4.5]  — Rack A at (0.0, 0.0, 0 deg), AprilTag IDs 10..13
  Zone 2 (Transfer Hallway):   x in [-11.5, -5.8], y in [-4.5, 11.5] — L/U transfer corridor + Freight Elevator Bay (west wall y=5.0)
  Room 2 (Packing / Zone B):   x in [-5.8,  2.0], y in [ 4.5, 11.5]  — Rack B at (0.0, 8.2, 0 deg), AprilTag IDs 0..3

Solid partition wall at y = 4.5 separates Room 1 and Room 2 completely (zero direct line of sight).
Two 2.6 m-wide framed doorways in the x = -5.8 partition connect the rooms via the Transfer Hallway:
  Doorway 1 (Room 1 <-> Hallway):  x = -5.8, y in [0.7, 3.3] (center y = 2.0, lintel z in [2.4, 3.2])
  Doorway 2 (Hallway <-> Room 2):  x = -5.8, y in [6.9, 9.5] (center y = 8.2, lintel z in [2.4, 3.2])
"""
import math

# Re-export shared rack constants from layout.py so station.py / shelf_perception.py / arms_mission.py stay identical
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

ROOM = dict(x0=-11.5, x1=2.0, y0=-4.5, y1=11.5, H=3.2)
H = ROOM["H"]

STATIONS = {
    "A": (0.0, 0.0, 0.0),      # Room 1 (Storage), facing +x toward east wall
    "B": (0.0, 8.2, 0.0),      # Room 2 (Packing & Dispatch), facing +x toward east wall
}

# Framed doorways in the x = -5.8 partition wall: (name, x, y_center, width, clear_height)
DOORWAYS = [
    ("door_1", -5.8, 2.0, 2.6, 2.4),
    ("door_2", -5.8, 8.2, 2.6, 2.4),
]

# Future Phase-2 Freight Elevator bay alcove centered along the west wall of the Transfer Hallway
ELEVATOR_BAY = (-11.5, 5.0)

PALLET, COLUMN, MACHINE, WALL = "0.65 0.5 0.35 1", "0.5 0.55 0.65 1", "0.55 0.45 0.45 1", "0.75 0.77 0.79 1"

# Interior partition walls (floor-to-ceiling boxes, contype=3, included in planner footprints)
PARTITIONS = [
    # Solid wall separating Room 1 (Storage) and Room 2 (Packing): x in [-5.8, 2.0], y = 4.5
    ("wh_part_mid", "box", -1.9, 4.5, (3.9, 0.12), H / 2, WALL),
    # West partition of Room 1 (x = -5.8) split by Doorway 1 (y in [0.7, 3.3])
    ("wh_part_w1_s", "box", -5.8, -1.9, (0.12, 2.6), H / 2, WALL),
    ("wh_part_w1_n", "box", -5.8, 3.9, (0.12, 0.6), H / 2, WALL),
    # West partition of Room 2 (x = -5.8) split by Doorway 2 (y in [6.9, 9.5])
    ("wh_part_w2_s", "box", -5.8, 5.7, (0.12, 1.2), H / 2, WALL),
    ("wh_part_w2_n", "box", -5.8, 10.5, (0.12, 1.0), H / 2, WALL),
]

# Room clutter & industrial equipment (all checked >= 0.8 m from planned multi-room route)
OBSTACLES = PARTITIONS + [
    # Room 1 — Storage Zone
    ("wh_pallets_a_s", "box", -1.2, -3.7, (0.55, 0.55), 0.60, PALLET),
    ("wh_pallets_a_n", "box", -1.2, 3.7, (0.55, 0.55), 0.60, PALLET),
    ("wh_column_a", "cyl", -4.4, -3.2, (0.28,), H / 2, COLUMN),
    # Zone 2 — Transfer Hallway (features along west wall prevent corridor LiDAR degeneracy)
    ("wh_machine_hall_s", "box", -10.5, -1.8, (0.65, 0.85), 0.75, MACHINE),
    ("wh_column_hall_s", "cyl", -10.6, 1.5, (0.30,), H / 2, COLUMN),
    ("wh_column_hall_n", "cyl", -10.6, 8.5, (0.30,), H / 2, COLUMN),
    ("wh_pallets_hall_n", "box", -10.4, 10.4, (0.60, 0.60), 0.60, PALLET),
    ("wh_pallets_hall_sw", "box", -7.6, -3.5, (0.65, 0.55), 0.60, PALLET),
    # Room 2 — Packing & Dispatch Zone
    ("wh_machine_pack_s", "box", -2.8, 5.4, (0.85, 0.45), 0.55, "0.45 0.5 0.55 1"),
    ("wh_pallets_b_n", "box", -2.5, 10.7, (0.60, 0.50), 0.60, PALLET),
    ("wh_column_b", "cyl", -4.2, 10.6, (0.28,), H / 2, COLUMN),
]


def pre_dock(name, dist=PRE_DOCK_M):
    return to_world(STATIONS[name], (-dist, 0.0))


def footprints(with_racks=True):
    """Floor footprints for GridMap/A*: ("obox", cx, cy, hx, hy, yaw) and ("cyl", cx, cy, r)."""
    out = []
    for name, kind, cx, cy, size, _, _ in OBSTACLES:
        out.append(("obox", cx, cy, size[0], size[1], 0.0) if kind == "box" else ("cyl", cx, cy, size[0]))
    if with_racks:
        for st, pose in STATIONS.items():
            cx, cy = to_world(pose, ((RACK_X0 + RACK_X1) / 2, 0.0))
            out.append(("obox", cx, cy, (RACK_X1 - RACK_X0) / 2, RACK_HALF_Y, pose[2]))
    return out


def station_axis(name):
    yaw = STATIONS[name][2]
    return math.cos(yaw), math.sin(yaw)
