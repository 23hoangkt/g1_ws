#!/usr/bin/env python3
"""Unit tests for ROS 2 Nav2 occupancy map generation (PGM + YAML coordinate consistency)."""
import pytest
import yaml

import layout as L_WH
import layout_multiroom as L_MR
import layout_multistory as L_MS
from nav2_maps import generate_all, rasterize_map


def _cell_val(img, ox, oy, res, x, y):
    h, w = img.shape
    ix = int((x - ox) / res)
    iy_bottom = int((y - oy) / res)
    row = h - 1 - iy_bottom
    assert 0 <= row < h and 0 <= ix < w
    return int(img[row, ix])


def test_multiroom_and_multistory_maps_have_free_doorways_and_solid_walls():
    img_mr, (ox, oy) = rasterize_map(L_MR.ROOM, L_MR.footprints(), res=0.05)
    # Doorway 1 (-5.8, 2.0), Doorway 2 (-5.8, 8.2), look_a (-0.97, 0), look_b (-1.5, 8.2) must be FREE (254)
    for pt in ((-0.97, 0.0), (-5.8, 2.0), (-8.2, 5.0), (-5.8, 8.2), (-1.5, 8.2)):
        assert _cell_val(img_mr, ox, oy, 0.05, *pt) == 254, f"expected free at {pt}"
    # Solid dividing wall (-1.9, 4.5), Rack A (0.8, 0.0), Rack B (0.8, 8.2) must be OCCUPIED (0)
    for pt in ((-1.9, 4.5), (0.8, 0.0), (0.8, 8.2)):
        assert _cell_val(img_mr, ox, oy, 0.05, *pt) == 0, f"expected occupied at {pt}"

    img_f2, (ox2, oy2) = rasterize_map(L_MS.ROOM_F2, L_MS.footprints_f2(), res=0.05)
    for pt in (L_MS.ELEVATOR["pre_xy"], (-5.8, 8.2), (-1.5, 8.2)):
        assert _cell_val(img_f2, ox2, oy2, 0.05, *pt) == 254, f"expected F2 free at {pt}"
    assert _cell_val(img_f2, ox2, oy2, 0.05, -5.8, 4.5) == 0


def test_generate_all_writes_valid_nav2_yaml_and_pgm(tmp_path):
    paths = generate_all(out_dir=tmp_path)
    assert set(paths) == {"warehouse", "multiroom", "multistory_f1", "multistory_f2"}
    for name, yp in paths.items():
        cfg = yaml.safe_load(yp.read_text())
        assert cfg["resolution"] == 0.05
        assert (tmp_path / cfg["image"]).exists()


def test_spin_nav_reads_everything_that_waits():
    """spin_once() runs one callback, /cmd_vel first: with one call per tick a slow simulation loop never saw a /plan (2026-12-24)."""
    pytest.importorskip("rclpy")                                       # needs a sourced ROS 2
    from nav2_bridge import Nav2Bridge

    class OneAtATime:
        def __init__(self, bridge):
            self.b, self.cmd, self.plan = bridge, 3, 1

        def spin_once(self, timeout_sec=None):
            if self.cmd:
                self.cmd -= 1
                self.b._n_msgs += 1
            elif self.plan:
                self.plan -= 1
                self.b._n_msgs += 1

    b = object.__new__(Nav2Bridge)
    b._n_msgs, b._goal_status = 0, "idle"
    b.executor = OneAtATime(b)
    assert b.spin_nav(0.0) == "idle"
    assert b.executor.cmd == 0 and b.executor.plan == 0
