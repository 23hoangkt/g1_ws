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


def turn_commands(tmp_path, domain, told):
    """The real Nav2 turns a robot that faces 90 deg off its path; its hips swing with every step.  `told(command, hips)` -> the turn rate /odom reports.
    -> (largest |turn rate| it commands, share of commands whose sign differs from the one before)"""
    import math
    import time
    from nav2_bridge import Nav2Bridge
    b = Nav2Bridge(domain, generate_all(out_dir=tmp_path)["multiroom"], log_dir=tmp_path)
    x, y, yaw, goal = -6.6, 5.7, 0.0, (-1.5, 8.2)
    for attempt in range(3):
        try:
            b.start(0.0, (x, y, yaw), timeout=30.0)
            break
        except RuntimeError:
            if attempt == 2:
                raise
    try:
        turning, was, w, wall = [], 0.0, 0.0, time.time()
        for k in range(500):
            t = 1.0 + 0.02 * k
            hips = w + 1.0 * math.sin(2 * math.pi * 1.25 * t) + 0.4 * math.sin(2 * math.pi * 3.75 * t)
            b.publish_state(t, (x, y, yaw), (0.0, 0.0, told(was, hips)))
            if k == 25:
                b.send_goal(t, *goal)
            b.spin_nav(0.0)
            vx, _, wz = b.cmd_vel
            was += max(-0.04, min(0.04, wz - was))
            w += (was - w) * 0.02 / 0.3
            yaw += 0.02 * w
            if abs(vx) < 0.02 and abs(wz) > 0.03:
                turning.append(wz)
            time.sleep(max(0.0, wall + 0.02 * (k + 1) - time.time()))
    finally:
        b.stop()
    assert len(turning) > 40
    return max(map(abs, turning)), sum(p * q < 0 for p, q in zip(turning, turning[1:])) / len(turning)


def test_nav2_turns_steadily_though_the_hips_swing(tmp_path):
    """Nav2 limits its turn rate around the one in /odom.  Told what the hips do it sent their own swing back, up to 1.6 rad/s with changing sign, and the robot stood turning on the
    spot for up to 34 s (2026-12-28).  Told the velocity it walks by, it turns at the 0.45 rad/s it is set to.  Needs a sourced ROS 2; ~30 s."""
    pytest.importorskip("rclpy")
    now = turn_commands(tmp_path, 98, lambda command, hips: command)
    was = turn_commands(tmp_path, 98, lambda command, hips: hips)
    print("largest rad/s, share of sign changes:", now, was)
    assert now[0] < 0.47 and now[1] < 0.03
    assert was[0] > 0.8
