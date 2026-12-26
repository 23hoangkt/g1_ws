#!/usr/bin/env python3
"""The mission warehouse as plain data (numpy only: no mujoco, no ROS).

One place that says where everything is, shared by gen_model.py (writes scene_mission.xml) and mission_domain.py
(plans paths).  World frame = the frame of station A (its dock goal is the origin, the rack is at +x).

Two stations, the same pallet rack on both:
  A  east wall   dock goal (0, 0), facing +x          the tote is picked here
  B  west end    dock goal (-13.7, -3.0), facing -x   the tote is placed here
The dock goal is the pelvis pose of the robot at the station; the rack's front plane is XF = 0.55 m in front of it.
Between them stand two machines that form a gate (y in -1.9 .. 1.7 is free), so the straight line from A to B is blocked
and the planner has something to do.
"""
import math

ROOM = dict(x0=-15.5, x1=1.8, y0=-5.2, y1=5.2, H=3.2)      # interior; the old Step-3 warehouse was x0 = -9.5

STATIONS = {"A": (0.0, 0.0, 0.0), "B": (-13.7, -3.0, math.pi)}
PRE_DOCK_M = 3.0                                              # the straight final approach to a station is this long

# rack footprint in the station frame (see station.py: XF, BEAM_FRONT, BOARD_DEPTH, POST_HALF, POSTS_Y)
RACK_X0, RACK_X1, RACK_HALF_Y = 0.53, 1.05, 1.23
RACK_NAMES = {"A": "rack_a", "B": "rack_b"}

# the rack in the station frame (x toward the rack, y lateral, z up); see station.py
XF, BEAM_FRONT, BOARD_DEPTH = 0.55, -0.02, 0.50
SLOT_Y = (-0.9, -0.3, 0.3, 0.9)                 # tote slot centres on every level
BEAM_Z = (0.45, 0.95, 1.45, 1.95)               # beam heights; the shelf board is 0.035 above, tote bottoms 0.045 above
ARMS_Z_TOP = 0.70                                # top of the shelf board the 23-DoF robot works at (Step 6): hip height, the tote's middle at 0.80 m, so that the tote passes over the
                                                 # board in the carrying pose.  0.86 until 2026-12-26: the hands then had to go up to 1.10 m, over the shoulders (1.05 m), and the tote hid the tags
TAG_RAIL_X, TAG_RAIL_Z = 1.029, ARMS_Z_TOP + 0.30   # front face and middle of the strip of AprilTags standing on the back of that board: the robot sees it OVER the carried tote until the tote is
                                                 # on the board; the tags on the front beam disappear behind the tote 1 m before that
TAG_RAIL_Y = (-1.05, -0.75, -0.45, -0.15, 0.15, 0.45, 0.75, 1.05)
TAG_ID = {"A": 10, "B": 0}                       # first of the 4 tags on the front beam (8 cm) ...
TAG_RAIL_ID = {"A": 30, "B": 20}                 # ... and of the 8 on the strip (12 cm)
RECESS = (0.0, 0.12)                            # how far back from the front a tote may sit
JITTER_Y = 0.05                                 # lateral scatter of a tote in its slot
TOTE_HALF = (0.15, 0.20, 0.10)                  # the tote of Step 5: 30 x 40 x 20 cm, the one the robot carries (dock_env.TOTE_HALF)
POST_Y = (-1.2, 0.0, 1.2)

PALLET, COLUMN, MACHINE = "0.65 0.5 0.35 1", "0.5 0.55 0.65 1", "0.55 0.45 0.45 1"
H = ROOM["H"]

# (name, kind, cx, cy, size, half_height, rgba): box size = (hx, hy), cylinder size = (r,); everything stands on the floor
OBSTACLES = [
    ("wh_pallets_n", "box", -1.0, 4.5, (0.5, 0.5), 0.6, PALLET),
    ("wh_pallets_s", "box", -1.0, -4.5, (0.5, 0.5), 0.6, PALLET),
    ("wh_column_n", "cyl", -6.5, 4.6, (0.3,), H / 2, COLUMN),
    ("wh_column_s", "cyl", -6.5, -4.6, (0.3,), H / 2, COLUMN),
    ("wh_machine_a", "box", -8.8, 2.5, (0.5, 0.8), 0.5, MACHINE),
    ("wh_machine_b", "box", -8.8, -2.5, (0.5, 0.6), 0.8, "0.45 0.5 0.55 1"),
    # the part of the room added for the mission
    ("wh_pallets_w", "box", -12.5, 4.3, (0.6, 0.6), 0.6, PALLET),
    ("wh_column_w", "cyl", -11.5, 1.8, (0.3,), H / 2, COLUMN),
    ("wh_pallets_sw", "box", -11.0, -4.4, (0.6, 0.5), 0.6, PALLET),
    ("wh_machine_c", "box", -14.0, 3.0, (0.5, 0.9), 0.7, MACHINE),
]


def pose_matrix2(pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x, y, c, s


def to_world(pose, local):
    """A point of the station frame (xl, yl) in the world."""
    x, y, c, s = pose_matrix2(pose)
    return x + c * local[0] - s * local[1], y + s * local[0] + c * local[1]


def pre_dock(name, dist=PRE_DOCK_M):
    """(x, y) on the station's axis, dist in front of the dock goal on the side the robot comes from."""
    return to_world(STATIONS[name], (-dist, 0.0))


def footprints(with_racks=True):
    """What blocks the floor, for a planner: ("obox", cx, cy, hx, hy, yaw) and ("cyl", cx, cy, r)."""
    out = []
    for name, kind, cx, cy, size, _, _ in OBSTACLES:
        out.append(("obox", cx, cy, size[0], size[1], 0.0) if kind == "box" else ("cyl", cx, cy, size[0]))
    if with_racks:
        for st, pose in STATIONS.items():
            cx, cy = to_world(pose, ((RACK_X0 + RACK_X1) / 2, 0.0))
            out.append(("obox", cx, cy, (RACK_X1 - RACK_X0) / 2, RACK_HALF_Y, pose[2]))
    return out


def station_axis(name):
    """Unit vector the station faces (from the robot toward the rack), in the world."""
    yaw = STATIONS[name][2]
    return math.cos(yaw), math.sin(yaw)
