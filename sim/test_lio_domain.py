"""Tests for the odometry-to-station alignment and the Livox message encoder."""
import math

import numpy as np
import pytest

from icp_domain import inv, make_T, perturb_planar, planar_pose
from lio_domain import StationAlignment
from livox_msg import POINT_DTYPE, encode_custom_msg, make_points


def pose(x, y, yaw, z=0.8):
    return make_T(x, y, z, yaw, pitch=0.02, roll=-0.01)


def test_exact_initialization_reproduces_the_truth_along_a_path():
    rng = np.random.default_rng(0)
    T_PI = make_T(0.0095, 0.023, 0.37, 0.0, pitch=0.04)
    T_so_true = make_T(-3.0, 1.0, 0.1, 0.7, pitch=0.01, roll=0.02)          # where the odometry frame really is
    truth = [pose(-4.0 + 0.1 * k, 0.5 - 0.02 * k, 0.3 - 0.01 * k) for k in range(40)]
    odom = [inv(T_so_true) @ T @ T_PI for T in truth]                        # what the odometry would report
    al = StationAlignment(T_PI)
    assert not al.ready
    al.initialize(truth[0], odom[0])
    assert al.ready
    for T, O in zip(truth, odom):
        assert np.allclose(al.pelvis(O), T, atol=1e-9)


def test_initial_heading_error_grows_with_distance_travelled():
    T_PI = make_T(0.0, 0.0, 0.37, 0.0)
    T_so_true = make_T(0.0, 0.0, 0.0, 0.0)
    start = pose(-4.5, 0.0, 0.0)
    truth = [pose(-4.5 + 0.045 * k, 0.0, 0.0) for k in range(101)]           # 4.5 m straight ahead
    odom = [inv(T_so_true) @ T @ T_PI for T in truth]
    al = StationAlignment(T_PI)
    al.initialize(perturb_planar(truth[0], 0.0, 0.0, math.radians(1.0)), odom[0])   # a 1 deg error of the start heading
    e0 = np.array(planar_pose(al.pelvis(odom[0]))) - np.array(planar_pose(truth[0]))
    e1 = np.array(planar_pose(al.pelvis(odom[-1]))) - np.array(planar_pose(truth[-1]))
    assert abs(e0[1]) < 1e-9
    assert e1[1] == pytest.approx(4.5 * math.tan(math.radians(1.0)), abs=2e-3)   # ~7.9 cm sideways at the end
    assert e1[2] == pytest.approx(e0[2], abs=1e-9)                                # the heading error itself is constant


def test_position_error_at_start_stays_a_constant_offset():
    T_PI = make_T(0.0, 0.0, 0.37, 0.0)
    truth = [pose(-4.0 + 0.04 * k, 0.1, 0.0) for k in range(100)]
    odom = [T @ T_PI for T in truth]
    al = StationAlignment(T_PI)
    al.initialize(perturb_planar(truth[0], 0.03, -0.01, 0.0), odom[0])
    for T, O in zip(truth, odom):
        e = np.array(planar_pose(al.pelvis(O))) - np.array(planar_pose(T))
        assert e[:2] == pytest.approx([0.03, -0.01], abs=1e-9)


def test_custom_msg_encoding_round_trips_through_rclpy():
    pytest.importorskip("rclpy")
    msg_mod = pytest.importorskip("livox_ros_driver2.msg")
    from rclpy.serialization import deserialize_message
    rng = np.random.default_rng(1)
    pts = rng.normal(0, 1, (50, 3))
    sub = rng.integers(0, 40, 50)
    line = rng.integers(0, 4, 50).astype(np.uint8)
    arr = make_points(pts, sub, line, 2_500_000)
    assert arr.dtype == POINT_DTYPE and arr["t"][0] == (sub[0] + 1) * 2_500_000
    ns = 123_456_789_012
    msg = deserialize_message(encode_custom_msg(ns, arr), msg_mod.CustomMsg)
    assert msg.point_num == 50 and len(msg.points) == 50
    assert msg.timebase == ns and msg.header.stamp.sec == ns // 1_000_000_000
    assert msg.points[7].x == pytest.approx(float(np.float32(pts[7, 0]))) and msg.points[7].line == line[7]
    assert msg.points[7].offset_time == (sub[7] + 1) * 2_500_000 and msg.points[7].tag == 0x10
