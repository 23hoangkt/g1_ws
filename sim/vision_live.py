#!/usr/bin/env python3
"""Watch one tote run WITH EYES in real time: look at rack A, take the tote, walk to B, look at rack B, find a free slot, place it.

Two windows:
  MuJoCo  the truth: robot, both racks, the warehouse (walls see-through).  On the floor: red = the two dock goals, green line =
          the planned path, blue disc = where FAST-LIO says the robot is, green disc = where the ICP says once it has locked on
          to a rack.  The orange box is THE tote: a real object in the scene (the lidar and the camera see it), it slides off its
          shelf to the robot's chest and later into the slot the robot chose.  After each look the slots of the rack are tinted by what the
          sensors made of them: green = free, red = occupied, grey = cannot tell; the white outline is the slot the robot chose.
  RViz    what FAST-LIO builds from the lidar (scan, map, trajectory) in the building frame; the building <- FAST-LIO frame
          transform is re-published when the odometry frame is re-anchored at A.
The terminal prints one status line per second.  Close the MuJoCo window to quit (RViz is closed with it).

Needs ROS sourced and DISPLAY set.  Usage (see mission_live.sh):
  venv/bin/python sim/vision_live.py [--sensor lidar|d435_urdf|d435_20|lidar+d435_20|none|oracle] [--idx 1] [--cam track|top]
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
ap.add_argument("--sensor", choices=("lidar", "d435_urdf", "d435_20", "lidar+d435_20", "none", "oracle"), default="lidar",
                help="what the robot looks with (none = blind, nominal slots; oracle = told the truth)")
ap.add_argument("--idx", type=int, default=1, help="which trial (seed 10000 + idx): the start pose and what is on the shelves")
ap.add_argument("--kg", type=float, default=3.0)
ap.add_argument("--eps-pos", type=float, default=0.03, help="error of the pose the robot is told at the start [m]")
ap.add_argument("--eps-yaw", type=float, default=1.0, help="... and of its heading [deg]")
ap.add_argument("--gate", type=float, default=0.30, help="ICP vs FAST-LIO consistency gate [m]")
ap.add_argument("--no-anchor", action="store_true", help="do not re-pin the odometry frame to the ICP pose after the dock at A")
ap.add_argument("--domain", type=int, default=60, help="ROS domain (must not be one of the batch workers, 30-39)")
ap.add_argument("--speed", type=float, default=1.0, help="1 = real time")
ap.add_argument("--cam", choices=("track", "top"), default="track")
ap.add_argument("--no-rviz", action="store_true")
ap.add_argument("--countdown", type=int, default=20, help="seconds the windows stay up before the robot starts (time to arrange them)")
args = ap.parse_args()

os.environ["ROS_DOMAIN_ID"] = str(args.domain)
os.environ["ROS_LOCALHOST_ONLY"] = "1"

import mujoco                                        # noqa: E402
from mujoco import viewer as mjviewer                # noqa: E402
from geometry_msgs.msg import TransformStamped       # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402
from tf2_msgs.msg import TFMessage                   # noqa: E402

import layout                                        # noqa: E402
import lio_experiment as le                          # noqa: E402
import vision_mission as me                          # noqa: E402
from shelf_perception import slot_box                # noqa: E402
from dock_domain import wrap                         # noqa: E402
from fastlio_bridge import clean_shm_ports           # noqa: E402
from icp_domain import planar_pose                   # noqa: E402

deg = math.degrees
PHASE_VI = {"stand": "đứng yên cho FAST-LIO khởi tạo", "approach_a": "tiến tới điểm nhìn kệ A (cách 1,5 m)", "look_a": "đứng nhìn kệ A", "decide_a": "quyết định",
            "dock_a": "căn vào tote cần lấy", "hold_a": "giữ vị trí để nhấc tote (5 s)", "load": "nhấc tote (tote trượt lên ngực)", "leave_a": "lùi khỏi kệ A",
            "travel": "đi tới B theo đường A*", "approach_b": "tiến tới điểm nhìn kệ B (cách 1,5 m)", "look_b": "đứng nhìn kệ B", "decide_b": "quyết định",
            "dock_b": "căn vào ô trống đã chọn", "hold_b": "giữ vị trí để đặt tote (5 s)", "unload": "đặt tote (tote trượt vào ô)",
            "done": "xong", "fail": "THẤT BẠI", "abort": "DỪNG (quyết định không làm tiếp)"}
STATE_RGBA = {"free": (0.1, 0.8, 0.2, 0.28), "occupied": (0.9, 0.15, 0.15, 0.28), "unknown": (0.55, 0.55, 0.55, 0.22)}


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
    vm["Views"]["Current"].update({"Distance": 26.0, "Pitch": 1.2, "Yaw": math.pi + 0.5,
                                   "Focal Point": {"X": -7.0, "Y": 0.0, "Z": 0.0}})
    p = RES / "vision_view.rviz"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def publish_static_tf(link, T):
    """building (station A frame) <- FAST-LIO world (camera_init): the alignment the robot has now (latched)."""
    if not hasattr(link, "_tf_pub"):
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
    items = [("geom", mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([radius, 0.004, 0.0]), np.array([xy[0], xy[1], z]), I, rgba)]
    if yaw is not None:
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).ravel()
        items.append(("geom", mujoco.mjtGeom.mjGEOM_BOX, np.array([radius * 0.9, 0.012, 0.004]),
                      np.array([xy[0] + 0.5 * radius * c, xy[1] + 0.5 * radius * s, z + 0.002]), R, rgba))
    return items


def line(p, q, z, rgba, width=0.025):
    return [("line", np.array([p[0], p[1], z]), np.array([q[0], q[1], z]), width, rgba)]


def draw(viewer, items):
    with viewer.lock():
        scn = viewer.user_scn
        scn.ngeom = 0
        for it in items:
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            if it[0] == "geom":
                _, gtype, size, pos, mat, rgba = it
                mujoco.mjv_initGeom(g, gtype, size, pos, mat, np.asarray(rgba, dtype=np.float32))
            else:
                _, a, b, width, rgba = it
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(rgba, dtype=np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
            scn.ngeom += 1


def slot_items(name, perceived, chosen_slot):
    """Tinted boxes over the slots of a rack: what the sensors made of them (all four levels); the chosen chest-level slot is outlined."""
    x, y, yaw = layout.STATIONS[name]
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).ravel()
    items = []
    for key, state in perceived.items():
        l, sl = map(int, key.split("_"))
        lo, hi = slot_box(l, sl)
        ctr, half = (lo + hi) / 2, (hi - lo) / 2
        pw = np.array([x + c * ctr[0] - s * ctr[1], y + s * ctr[0] + c * ctr[1], ctr[2]])
        items.append(("geom", mujoco.mjtGeom.mjGEOM_BOX, half, pw, R, STATE_RGBA[state]))
        if l == me.LEVEL and sl == chosen_slot:
            items.append(("geom", mujoco.mjtGeom.mjGEOM_BOX, half * 1.08, pw, R, (1.0, 1.0, 1.0, 0.35)))
    return items


def main():
    RES.mkdir(exist_ok=True)
    clean_shm_ports(args.domain)                           # before anything of ours is live in this domain
    le.LINK_KW = dict(cfg=write_view_cfg(), clean_ports=False)
    le.LINK_DOMAIN = args.domain
    c = me.ctx()
    env = c["env"]
    m = env.m
    for g in range(m.ngeom):                               # see-through walls and ceiling
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("wh_wall_"):
            m.geom_rgba[g, 3] = 0.12
        elif name == "wh_ceiling":
            m.geom_rgba[g, 3] = 0.04

    rviz = None
    if not args.no_rviz:
        rviz = subprocess.Popen([RVIZ_BIN, "-d", str(write_rviz_cfg())], env=os.environ.copy(),
                                stdout=open(RES / "vision_view_rviz.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    viewer = mjviewer.launch_passive(m, env.d)
    with viewer.lock():
        if args.cam == "track":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.pelvis
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 7.0, 100, -30
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = (-7.0, 0.0, 0.0)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 24.0, 90, -89
    print("Cửa sổ: MuJoCo (sự thật) + RViz (bản đồ FAST-LIO). Đĩa đỏ = hai điểm dock, đường xanh lá = kế hoạch, xanh dương = FAST-LIO nghĩ robot ở đây, "
          "xanh lá = ICP, hộp cam = tote (vật thật trong cảnh); ô kệ tô màu: xanh = trống, đỏ = có hàng, xám = không rõ.", flush=True)
    try:
        for i in range(args.countdown, 0, -1):
            if i <= 5 or i % 10 == 0:
                print(f"  bắt đầu sau {i} s ...", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:                              # Ctrl-C during the countdown: close both windows cleanly, no segfault, no orphan RViz
        print("  đã hủy trước khi bắt đầu.", flush=True)
        viewer.close()
        if rviz is not None:
            try:
                os.killpg(rviz.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        clean_shm_ports(args.domain)
        return

    S = dict(t0=0.0, last=-1e9, fast=False, T_so=None)

    def cb(s):
        e, st, loc, locked, align, mi = s["e"], s["st"], s["loc"], s["locked"], s["align"], s["mission"]
        if s["k"] == 0:
            S.update(t0=time.time(), last=-1e9)
        if not viewer.is_running():
            S["fast"] = True                               # window closed: let the trial finish quickly
        if not S["fast"]:
            ahead = S["t0"] + e.t / args.speed - time.time()
            if ahead > 0:
                time.sleep(ahead)
        if align.ready and s["link"] is not None and (S["T_so"] is None or not np.allclose(S["T_so"], align.T_so)):
            publish_static_tf(s["link"], align.T_so)       # first alignment, and again after the re-anchoring
            S["T_so"] = align.T_so.copy()
        true, g = e.pose, s["g"]
        stn = me.STATION_OF_PHASE.get(mi.phase)
        icp = None
        if stn is not None and stn in loc and loc[stn].active and locked[stn]:
            icp = planar_pose(loc[stn].tracker.T @ s["T_LP"])
        if viewer.is_running():
            items = []
            for name, (x, y, yaw) in layout.STATIONS.items():
                items += disc(0.16, (x, y), 0.004, (0.95, 0.15, 0.15, 0.9), yaw=yaw)
            if mi.path is not None:
                for a, b in zip(mi.path, mi.path[1:]):
                    items += line(a, b, 0.02, (0.1, 0.75, 0.2, 0.8))
            if g is not None:
                items += disc(0.26, g[:2], 0.008, (0.15, 0.4, 1.0, 0.75), yaw=g[2])
            if icp is not None:
                items += disc(0.20, icp[:2], 0.012, (0.1, 0.85, 0.2, 0.85), yaw=icp[2])
            for name in "AB":                              # what the sensors made of the rack, after the look and until the robot has left it
                if s["perceived"].get(name) and (name == "A" and mi.phase not in ("travel", "approach_b", "look_b", "decide_b", "dock_b", "hold_b", "unload", "done")
                                                  or name == "B" and mi.phase in ("decide_b", "dock_b", "hold_b", "unload", "done", "abort")):
                    dec = s["decision"].get(name, {})
                    items += slot_items(name, s["perceived"][name], dec.get("slot") if dec.get("action") == "dock" else None)
            draw(viewer, items)
            viewer.sync()
        now = time.time()
        if now - S["last"] >= 1.0:
            S["last"] = now
            seen = icp if icp is not None else g
            who = "ICP" if icp is not None else ("FAST-LIO" if g is not None else "-")
            goal = layout.STATIONS[stn or ("B" if mi.phase in ("travel",) else "A")]
            dist = math.hypot(true[0] - goal[0], true[1] - goal[1])
            err = "" if seen is None else (f"lệch pose thấy−thật ({100 * (seen[0] - true[0]):+5.1f}, {100 * (seen[1] - true[1]):+5.1f}) cm "
                                          f"{deg(wrap(seen[2] - true[2])):+5.2f}°")
            print(f"t={e.t:6.1f}s {PHASE_VI.get(mi.phase, mi.phase):38s} cách trạm {dist:5.2f} m | nguồn: {who:8s} {err} | tải {e.tote_kg:.1f} kg | tote: {s['anim'].mode}", flush=True)
        for ev in s["out"].events:
            if ev.startswith(("look_done", "abort", "arrived", "loaded", "unloaded", "left_a")):
                print(f"           >>> {ev}", flush=True)
                if ev.startswith("look_done"):
                    nm = ev[-1].upper()
                    pv = s["perceived"].get(nm)
                    if pv:
                        print(f"           >>> kệ {nm}, tầng ngực (ô 0..3): " + ", ".join({"free": "TRỐNG", "occupied": "có hàng", "unknown": "không rõ"}[pv[f'{me.LEVEL}_{k}']] for k in range(4)) +
                              f"   (số khung nhìn hợp lệ: {s['st']['n_look_frames'][nm]})", flush=True)

    me.TICK_CB = cb
    kw = dict(me.DEFAULT_KW, eps_pos=args.eps_pos, eps_yaw_deg=args.eps_yaw, gate=args.gate, anchor=not args.no_anchor)
    t_start = time.time()
    try:
        r = me.vision_trial((args.sensor, args.kg, args.idx, 10000, kw))
        sc = r["scenario"]
        print(f"\nXong sau {time.time() - t_start:.0f} s ({r['outcome']}).  Kịch bản: lấy tote ở ô {sc['s_pick']} tầng ngực của kệ A ({'tote KHÔNG có ở đó' if sc['missing'] else 'có tote'}); "
              f"kệ B có ô trống: {sc['free_b'] or 'không còn ô nào'}.", flush=True)
        print(f"Lấy: {r['a_result']}.  Đặt: {r['b_result']}.  Quyết định đúng: {'ĐÚNG' if r['correct'] else 'SAI'}; giao được hàng: {'có' if r['delivered'] else 'không'}; đụng vật cản: {r.get('collided')}", flush=True)
        for nm in "AB":
            if f"perception_{nm.lower()}" in r:
                p = r[f"perception_{nm.lower()}"]
                print(f"Nhìn kệ {nm}: {p['right']} ô đúng, {p['wrong']} sai, {p['unknown']} không rõ (trên 16); tầng ngực: robot thấy {p['chest']}, thật {p['chest_truth']}", flush=True)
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
