#!/usr/bin/env python3
"""Watch one docking trial with real FAST-LIO in the loop, in real time.

Two windows:
  MuJoCo  the truth: robot, rack, warehouse (walls see-through).  On the floor: red = the dock goal, blue disc = where
          FAST-LIO says the robot is, green disc = where the ICP says once it has locked on to the rack.
  RViz    what FAST-LIO builds from the lidar: current scan (yellow), map, trajectory, in the station frame (the rack
          is at +x); the station <- FAST-LIO-frame transform appears once the robot has been told where it is.
The terminal prints one status line per second.  Close the MuJoCo window to quit (RViz is closed with it).

Needs ROS sourced and DISPLAY set.  Usage:
  venv/bin/python sim/lio_live.py [--cell lio_icp|lio] [--idx 5] [--kg 3] [--eps-pos 0.03] [--eps-yaw 1.0] [--speed 1]
A bigger alignment error (--eps-pos 0.08 --eps-yaw 3 --gate 0.3) makes the blue disc visibly miss the robot.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import math
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
RVIZ_BIN = "/opt/ros/humble/lib/rviz2/rviz2"

ap = argparse.ArgumentParser()
ap.add_argument("--cell", choices=("lio_icp", "lio"), default="lio_icp", help="lio = FAST-LIO alone, lio_icp = FAST-LIO + ICP into the rack")
ap.add_argument("--idx", type=int, default=5, help="which start pose (seed 10000 + idx)")
ap.add_argument("--kg", type=float, default=3.0)
ap.add_argument("--eps-pos", type=float, default=0.03, help="error of the pose the robot is told at the start [m]")
ap.add_argument("--eps-yaw", type=float, default=1.0, help="... and of its heading [deg]")
ap.add_argument("--gate", type=float, default=0.15, help="ICP vs FAST-LIO consistency gate [m]")
ap.add_argument("--domain", type=int, default=60, help="ROS domain (must not be one of the batch workers, 30-39)")
ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
ap.add_argument("--no-rviz", action="store_true")
args = ap.parse_args()

os.environ["ROS_DOMAIN_ID"] = str(args.domain)
os.environ["ROS_LOCALHOST_ONLY"] = "1"

import mujoco                                        # noqa: E402
from mujoco import viewer as mjviewer                # noqa: E402
from geometry_msgs.msg import TransformStamped       # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402
from tf2_msgs.msg import TFMessage                   # noqa: E402

import lio_experiment as le                          # noqa: E402
from dock_domain import wrap                         # noqa: E402
from fastlio_bridge import clean_shm_ports           # noqa: E402
from icp_domain import planar_pose                   # noqa: E402

deg = math.degrees


# ------------------------------------------------------------------ configs for the view
def write_view_cfg():
    """FAST-LIO config of the batch with the publishers (path, map, registered scan) switched on."""
    out = []
    for line in (HERE / "mid360_live.yaml").read_text().splitlines():
        out.append(re.sub(r"^(\s*(?:path_en|map_en|scan_publish_en):\s*)false", r"\1true", line))
    p = RES / "mid360_view.yaml"
    p.write_text("\n".join(out) + "\n")
    return p


def write_rviz_cfg():
    cfg = yaml.safe_load((HERE / "fastlio_sim.rviz").read_text())
    vm = cfg["Visualization Manager"]
    vm["Global Options"]["Fixed Frame"] = "station"
    for d in vm["Displays"]:
        if d["Name"] == "TF":
            d["Enabled"], d["Value"] = True, True
            d["Show Names"] = False
        elif d["Name"] == "CloudRegistered":
            d["Decay Time"] = 0.3
    vm["Views"]["Current"].update({"Distance": 15.0, "Pitch": 0.9, "Yaw": math.pi + 0.7,
                                   "Focal Point": {"X": -2.0, "Y": 0.0, "Z": 0.5}})
    p = RES / "lio_view.rviz"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def publish_static_tf(link, T):
    """station <- FAST-LIO world (camera_init): the alignment the robot got at the start (latched)."""
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST)
    link._tf_pub = link.node.create_publisher(TFMessage, "/tf_static", qos)
    m = TransformStamped()
    m.header.frame_id, m.child_frame_id = "station", "camera_init"
    m.header.stamp = link.node.get_clock().now().to_msg()
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = map(float, T[:3, 3])
    q = Rot.from_matrix(T[:3, :3]).as_quat()
    m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = map(float, q)
    link._tf_pub.publish(TFMessage(transforms=[m]))


# ------------------------------------------------------------------ drawing in the MuJoCo window
def disc(radius, xy, z, rgba, yaw=None):
    """A flat disc on the floor, and (if yaw is given) a bar showing the heading."""
    I = np.eye(3).ravel()
    items = [(mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, 0.004, 0.0]), np.array([xy[0], xy[1], z]), I, rgba)]
    if yaw is not None:
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).ravel()
        items.append((mujoco.mjtGeom.mjGEOM_BOX, np.array([radius * 0.9, 0.012, 0.004]),
                      np.array([xy[0] + 0.5 * radius * c, xy[1] + 0.5 * radius * s, z + 0.002]), R, rgba))
    return items


def draw(viewer, items):
    with viewer.lock():
        scn = viewer.user_scn
        scn.ngeom = 0
        for gtype, size, pos, mat, rgba in items:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], gtype, size, pos, mat, np.asarray(rgba, dtype=np.float32))
            scn.ngeom += 1


def main():
    RES.mkdir(exist_ok=True)
    clean_shm_ports(args.domain)                           # before anything of ours is live in this domain
    le.LINK_KW = dict(cfg=write_view_cfg(), clean_ports=False)
    le.LINK_DOMAIN = args.domain
    env, scene = le.ctx()
    m = env.m
    for g in range(m.ngeom):                               # see-through walls and ceiling, as in the bag viewer
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("wh_wall_"):
            m.geom_rgba[g, 3] = 0.12
        elif name == "wh_ceiling":
            m.geom_rgba[g, 3] = 0.04

    rviz = None
    if not args.no_rviz:
        rviz = subprocess.Popen([RVIZ_BIN, "-d", str(write_rviz_cfg())], env=os.environ.copy(),
                                stdout=open(RES / "lio_view_rviz.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    viewer = mjviewer.launch_passive(m, env.d)
    with viewer.lock():
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.pelvis
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 6.5, 100, -20
    print("Cửa sổ: MuJoCo (sự thật) + RViz (bản đồ FAST-LIO). Chấm đỏ = đích, xanh dương = FAST-LIO nghĩ robot ở đây, xanh lá = ICP.", flush=True)
    for i in range(6, 0, -1):
        print(f"  bắt đầu sau {i} s ...", flush=True)
        time.sleep(1)

    S = dict(t0=0.0, last=-1e9, tf=False, fast=False)

    def cb(s):
        e, st, loc, align = s["e"], s["st"], s["loc"], s["align"]
        if s["k"] == 0:
            S.update(t0=time.time(), last=-1e9, tf=False)
        if not viewer.is_running():
            S["fast"] = True                               # window closed: let the trial finish quickly
        if not S["fast"]:
            ahead = S["t0"] + e.t / args.speed - time.time()
            if ahead > 0:
                time.sleep(ahead)
        if not S["tf"] and align.ready and s["link"] is not None:
            publish_static_tf(s["link"], align.T_so)
            S["tf"] = True
        true = e.pose
        lio = st["latest"]
        icp = planar_pose(loc.tracker.T @ loc.T_LP) if (loc is not None and loc.active and s["locked"]) else None
        if viewer.is_running():
            items = disc(0.16, (0.0, 0.0), 0.004, (0.95, 0.15, 0.15, 0.9), yaw=0.0)        # the dock goal
            if lio is not None:
                items += disc(0.26, lio[:2], 0.008, (0.15, 0.4, 1.0, 0.75), yaw=lio[2])
            if icp is not None:
                items += disc(0.20, icp[:2], 0.012, (0.1, 0.85, 0.2, 0.85), yaw=icp[2])
            draw(viewer, items)
            viewer.sync()
        now = time.time()
        if now - S["last"] >= 1.0:
            S["last"] = now
            dist = math.hypot(true[0], true[1])
            seen = icp if icp is not None else lio
            who = "ICP" if icp is not None else ("FAST-LIO" if lio is not None else "- (đang khởi tạo)")
            phase = "đứng yên cho FAST-LIO khởi tạo" if e.t < le.T_STAND else (
                "ICP đã bám kệ" if icp is not None else
                ("ICP đang bắt (chưa khóa)" if (loc is not None and loc.active) else "chỉ FAST-LIO (ICP chưa bắt đầu)"))
            err = "" if seen is None else f"lệch pose bộ điều khiển thấy: ({100 * (seen[0] - true[0]):+5.1f}, {100 * (seen[1] - true[1]):+5.1f}) cm  {deg(wrap(seen[2] - true[2])):+5.2f}°"
            print(f"t={e.t:5.1f}s  cách đích {dist:4.2f} m  | {phase:34s} | nguồn pose: {who:9s} {err}", flush=True)

    le.TICK_CB = cb
    kw = dict(eps_pos=args.eps_pos, eps_yaw_deg=args.eps_yaw)
    if args.cell == "lio_icp":
        kw["gate"] = args.gate
    arrive = (0.01, math.radians(1))
    t_start = time.time()
    try:
        r = le.lio_trial((args.cell, "pi_avg", args.kg, args.idx, "clutter", 10000, kw, arrive))
        print(f"\nXong sau {time.time() - t_start:.0f} s: {r['outcome']}, thành công={r['success']}, đến đích sau {r['t_arr'] and round(r['t_arr'], 1)} s, "
              f"offset (pose thấy − thật) {100 * r.get('meas_off_xy', float('nan')):.2f} cm, số lần thử {r.get('tries', 1)}", flush=True)
        print("Đóng cửa sổ MuJoCo để thoát (RViz đóng theo).", flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
    finally:
        if le._link is not None:
            le._link.close()
        if rviz is not None:
            try:
                os.killpg(rviz.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        clean_shm_ports(args.domain)


if __name__ == "__main__":
    main()
