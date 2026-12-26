#!/usr/bin/env python3
"""Unit tests for the multi-room / multi-zone warehouse layout & A* path through both doorways."""
import math

import numpy as np
import mujoco

import layout_multiroom as LMR
from mission_domain import GridMap, footprint_distance, path_length, plan


def test_direct_line_between_rooms_is_blocked():
    gm = GridMap(LMR.ROOM, LMR.footprints(), res=0.1, inflate=0.8)
    assert not gm.line_free((-1.5, 0.0), (-1.5, 8.2)), "Room 1 and Room 2 must be separated by a solid wall"


def test_astar_routes_through_both_doorways_with_clearance():
    gm = GridMap(LMR.ROOM, LMR.footprints(), res=0.1, inflate=0.8)
    start = (-0.8, 0.0)
    goal = LMR.to_world(LMR.STATIONS["B"], (-1.5, 0.0))
    path = plan(gm, start, goal)
    assert path is not None, "A* failed to find multi-room path"
    length = path_length(path)
    assert 15.0 <= length <= 25.0, f"unexpected multi-room path length: {length:.2f} m"

    # Must enter the Transfer Hallway (x < -6.5) to bypass the solid partition wall at y = 4.5
    xs = [p[0] for p in path]
    assert min(xs) < -6.5, f"path did not go through Transfer Hallway: {path}"

    # Sample densely along path and verify clearance >= 0.75 m to every wall, obstacle, and rack
    fps = LMR.footprints(with_racks=True)
    min_clr = float("inf")
    for a, b in zip(path, path[1:]):
        for t in np.linspace(0.0, 1.0, 40):
            px = a[0] + t * (b[0] - a[0])
            py = a[1] + t * (b[1] - a[1])
            for fp in fps:
                min_clr = min(min_clr, footprint_distance(fp, px, py))
    assert min_clr >= 0.75, f"path too close to wall/obstacle: min clearance {min_clr:.3f} m"


def test_multiroom_xml_loads_with_both_racks_and_tags():
    m = mujoco.MjModel.from_xml_path("sim/scene_arms_multiroom.xml")
    for name in ("b_station", "wh_part_mid", "wh_part_lintel_door_1", "wh_part_lintel_door_2",
                 "a_tag_0", "b_tag_0", "carry_tote_geom", "b_rack_board_1"):
        obj = mujoco.mjtObj.mjOBJ_BODY if name == "b_station" else mujoco.mjtObj.mjOBJ_GEOM
        assert mujoco.mj_name2id(m, obj, name) >= 0, f"missing {name} in scene_arms_multiroom.xml"
