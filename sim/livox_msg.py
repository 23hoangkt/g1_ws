#!/usr/bin/env python3
"""livox_ros_driver2/msg/CustomMsg as CDR bytes, no ROS imports (rclpy's Publisher.publish accepts raw bytes).

Same encoder as record_bag.py (which writes the same bytes into a bag); test_lio_domain.py round-trips it through
rclpy's deserializer when ROS is sourced."""
import struct

import numpy as np

POINT_DTYPE = np.dtype([("t", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("refl", "u1"), ("tag", "u1"), ("line", "u1"), ("pad", "u1")])
assert POINT_DTYPE.itemsize == 20
FRAME_ID = b"livox_frame\x00"


def make_points(pts, sub, line, step_ns):
    """Structured point array: pts (N, 3) in the sensor frame, sub (N,) the physics step of each point inside the
    frame (its offset time is (sub + 1) * step_ns), line (N,) the scan line."""
    out = np.zeros(len(pts), dtype=POINT_DTYPE)
    out["t"] = ((np.asarray(sub, dtype=np.int64) + 1) * int(step_ns)).astype(np.uint32)
    out["x"], out["y"], out["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    out["refl"], out["tag"], out["line"] = 100, 0x10, line
    return out


def encode_custom_msg(ns, pts):
    """CDR (little endian) for livox_ros_driver2/msg/CustomMsg; ns = header stamp = time base of the frame."""
    n = len(pts)
    head = struct.pack("<4s", b"\x00\x01\x00\x00")
    body = struct.pack("<iI", ns // 1_000_000_000, ns % 1_000_000_000)
    body += struct.pack("<I", len(FRAME_ID)) + FRAME_ID          # ends at offset 24
    body += struct.pack("<QI", ns, n)                             # timebase (ns), point_num
    body += struct.pack("<B3sI", 0, b"\x00\x00\x00", n)           # lidar_id, rsvd[3], points length
    return head + body + pts.tobytes()
