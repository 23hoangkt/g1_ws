#!/usr/bin/env python3
"""Run the pre-trained G1 walking policy in MuJoCo and record a Livox-style rosbag.

Outputs (ROS 2 bag, sqlite3):
  /livox/lidar  livox_ros_driver2/msg/CustomMsg   10 Hz, 20k pts/frame, per-point offset_time
  /livox/imu    sensor_msgs/msg/Imu               200 Hz (Mid-360 internal IMU position)
and a TUM-format ground truth file of the IMU frame (what FAST-LIO calls "body").

The lidar is a ray-cast approximation of the Mid-360: 360 deg azimuth, -7..+52 deg
elevation, 200k pts/s, low-discrepancy (non-repeating) pattern, 2 cm range noise.
Every ray is cast with the sensor pose at its own timestamp, so gait-induced motion
distortion is real and FAST-LIO has to undistort it.
"""
import argparse
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import mujoco
import torch
import yaml
from scipy.spatial.transform import Rotation as Rot

import rosbag2_py
from rclpy.serialization import serialize_message, deserialize_message
from builtin_interfaces.msg import Time as TimeMsg
from sensor_msgs.msg import Imu
from livox_ros_driver2.msg import CustomMsg

from gen_model import LOOP  # walking loop; gen_model.py checks obstacles stay clear of it

RL_ROOT = Path("/home/kt/humanoid/unitree_rl_gym")
HERE = Path(__file__).resolve().parent

# ---- timing -----------------------------------------------------------------
DT = 0.0025                 # physics step (400 Hz)
STEPS_PER_POLICY = 8        # 50 Hz policy
STEPS_PER_IMU = 2           # 200 Hz IMU
STEPS_PER_FRAME = 40        # 10 Hz lidar
T0 = 100.0                  # stamp offset so no message has stamp 0

# ---- lidar (Livox Mid-360-like) ---------------------------------------------
PTS_PER_FRAME = 20000
PTS_PER_STEP = PTS_PER_FRAME // STEPS_PER_FRAME
EL_MIN, EL_MAX = math.radians(-7.0), math.radians(52.0)
MIN_RANGE, MAX_RANGE = 0.1, 40.0
RANGE_SIGMA = 0.02
R2_A1, R2_A2 = 0.7548776662466927, 0.5698402909980532


def get_gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)])


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def stamp_ns(sim_t):
    return int(round((T0 + sim_t) * 1e9))


def to_time_msg(ns):
    return TimeMsg(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


# ---- CDR encoder for CustomMsg (python object-per-point is ~100x slower) ----
POINT_DTYPE = np.dtype([("t", "<u4"), ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                        ("refl", "u1"), ("tag", "u1"), ("line", "u1"), ("pad", "u1")])
assert POINT_DTYPE.itemsize == 20
FRAME_ID = b"livox_frame\x00"


def encode_custom_msg(ns, pts):
    """CDR (little endian) for livox_ros_driver2/msg/CustomMsg."""
    n = len(pts)
    head = struct.pack("<4s", b"\x00\x01\x00\x00")
    body = struct.pack("<iI", ns // 1_000_000_000, ns % 1_000_000_000)
    body += struct.pack("<I", len(FRAME_ID)) + FRAME_ID          # ends at offset 24
    body += struct.pack("<QI", ns, n)                             # timebase (ns), point_num
    body += struct.pack("<B3sI", 0, b"\x00\x00\x00", n)           # lidar_id, rsvd[3], points length
    return head + body + pts.tobytes()


def load_policy_and_cfg():
    cfg = yaml.safe_load(open(RL_ROOT / "deploy/deploy_mujoco/configs/g1.yaml"))
    policy = torch.jit.load(str(RL_ROOT / "deploy/pre_train/g1/motion.pt"))
    return policy, cfg


def waypoints(laps):
    return list(LOOP) * laps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "bags/g1_room"))
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=400.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true",
                    help="open a MuJoCo window and run in real time; writes no bag, skips lidar/IMU")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    policy, cfg = load_policy_and_cfg()
    kps = np.array(cfg["kps"], dtype=np.float32)
    kds = np.array(cfg["kds"], dtype=np.float32)
    default_angles = np.array(cfg["default_angles"], dtype=np.float32)
    cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)
    ang_vel_scale, dof_pos_scale = cfg["ang_vel_scale"], cfg["dof_pos_scale"]
    dof_vel_scale, action_scale = cfg["dof_vel_scale"], cfg["action_scale"]
    num_actions, num_obs = cfg["num_actions"], cfg["num_obs"]

    m = mujoco.MjModel.from_xml_path(str(HERE / "scene_slam.xml"))
    d = mujoco.MjData(m)
    m.opt.timestep = DT
    # start at the beginning of the loop, facing the first waypoint
    d.qpos[0:2] = (-1.0, -3.0)
    mujoco.mj_forward(m, d)

    sid_lidar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360")
    sid_imu = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mid360_imu")
    bid_pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # only group 0 (collision) geoms

    # ---- bag (not written in --viewer mode) ----
    out = Path(args.out)
    writer = None
    if not args.viewer:
        if out.exists():
            print(f"refusing to overwrite existing bag dir {out}", file=sys.stderr)
            sys.exit(1)
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = rosbag2_py.SequentialWriter()
        writer.open(rosbag2_py.StorageOptions(uri=str(out), storage_id="sqlite3"),
                    rosbag2_py.ConverterOptions("", ""))
        writer.create_topic(rosbag2_py.TopicMetadata(
            name="/livox/lidar", type="livox_ros_driver2/msg/CustomMsg", serialization_format="cdr"))
        writer.create_topic(rosbag2_py.TopicMetadata(
            name="/livox/imu", type="sensor_msgs/msg/Imu", serialization_format="cdr"))

    gt_rows = []

    # ---- state ----
    action = np.zeros(num_actions, dtype=np.float32)
    target = default_angles.copy()
    obs = np.zeros(num_obs, dtype=np.float32)
    cmd = np.zeros(3, dtype=np.float32)
    wps = waypoints(args.laps)
    wp_i = 0
    done_t = None
    frame_idx = 0
    frame_pts = []
    n_steps = int(args.max_seconds / DT)
    ray_dist = np.zeros(PTS_PER_STEP)
    ray_geom = np.zeros(PTS_PER_STEP, dtype=np.int32)

    viewer = None
    if args.viewer:
        from mujoco import viewer as mjviewer  # (not `import mujoco.viewer`: that would shadow `mujoco` in main())
        # see-through room so the camera can look in from outside the walls
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("wall_"):
                m.geom_rgba[g, 3] = 0.25
            elif name == "ceiling":
                m.geom_rgba[g, 3] = 0.06
        viewer = mjviewer.launch_passive(m, d)
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = bid_pelvis
            viewer.cam.distance = 5.5
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -28

    wall0 = time.time()
    fell = False
    for step in range(1, n_steps + 1):
        t = step * DT
        # PD control every physics step, policy every STEPS_PER_POLICY steps
        tau = (target - d.qpos[7:]) * kps + (0.0 - d.qvel[6:]) * kds
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)

        if step % STEPS_PER_POLICY == 0:
            # ---- waypoint follower -> velocity command (the layer a Nav stack would replace) ----
            x, y = d.qpos[0], d.qpos[1]
            yaw = yaw_of(d.qpos[3:7])
            if wp_i < len(wps):
                gx, gy = wps[wp_i]
                if math.hypot(gx - x, gy - y) < 0.5:
                    wp_i += 1
                if wp_i < len(wps):
                    gx, gy = wps[wp_i]
                    err = wrap(math.atan2(gy - y, gx - x) - yaw)
                    vx_t = 0.45 * max(0.0, 1.0 - abs(err) / 0.6)
                    wz_t = float(np.clip(1.5 * err, -0.7, 0.7))
                else:
                    vx_t, wz_t = 0.0, 0.0
                    done_t = t
            else:
                vx_t, wz_t = 0.0, 0.0
            # accel limits so the policy is never asked for a step change
            cmd[0] += np.clip(vx_t - cmd[0], -0.02, 0.02)
            cmd[2] += np.clip(wz_t - cmd[2], -0.04, 0.04)

            qj = (d.qpos[7:] - default_angles) * dof_pos_scale
            dqj = d.qvel[6:] * dof_vel_scale
            phase = (t % 0.8) / 0.8
            obs[:3] = d.qvel[3:6] * ang_vel_scale
            obs[3:6] = get_gravity_orientation(d.qpos[3:7])
            obs[6:9] = cmd * cmd_scale
            obs[9:9 + num_actions] = qj
            obs[9 + num_actions:9 + 2 * num_actions] = dqj
            obs[9 + 2 * num_actions:9 + 3 * num_actions] = action
            obs[9 + 3 * num_actions:9 + 3 * num_actions + 2] = (
                math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase))
            with torch.no_grad():
                action = policy(torch.from_numpy(obs).unsqueeze(0)).numpy().squeeze()
            target = action * action_scale + default_angles

        if viewer is not None:  # live view: physics + policy only, paced to wall-clock time
            if step % STEPS_PER_POLICY == 0:
                viewer.sync()
                ahead = t - (time.time() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
                if not viewer.is_running():
                    break
            if d.qpos[2] < 0.45:
                fell = True
                print(f"FELL at sim t={t:.1f}s (pelvis z={d.qpos[2]:.2f})", flush=True)
                break
            if done_t is not None and t - done_t > 3.0:
                break
            continue

        # ---- lidar rays for this step (cast at the sensor pose of this instant) ----
        s_in_frame = (step - 1) % STEPS_PER_FRAME
        j = frame_idx * PTS_PER_FRAME + s_in_frame * PTS_PER_STEP + np.arange(PTS_PER_STEP)
        u = (0.5 + R2_A1 * j) % 1.0
        v = (0.5 + R2_A2 * j) % 1.0
        az = 2 * math.pi * u
        el = EL_MIN + (EL_MAX - EL_MIN) * v
        dirs_local = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        R_l = d.site_xmat[sid_lidar].reshape(3, 3)
        dirs_world = dirs_local @ R_l.T
        mujoco.mj_multiRay(m, d, d.site_xpos[sid_lidar].copy(), dirs_world.reshape(-1), geomgroup,
                           True, bid_pelvis, ray_geom, ray_dist, None, PTS_PER_STEP, MAX_RANGE)
        hit = (ray_dist > MIN_RANGE) & (ray_geom >= 0)
        rng_h = ray_dist[hit] + rng.normal(0, RANGE_SIGMA, hit.sum())
        p = dirs_local[hit] * rng_h[:, None]
        pts = np.zeros(hit.sum(), dtype=POINT_DTYPE)
        pts["t"] = int(round((s_in_frame + 1) * DT * 1e9))
        pts["x"], pts["y"], pts["z"] = p[:, 0], p[:, 1], p[:, 2]
        pts["refl"] = 100
        pts["tag"] = 0x10
        pts["line"] = (j[hit] % 4).astype(np.uint8)
        frame_pts.append(pts)

        # ---- IMU (200 Hz) and ground truth ----
        if step % STEPS_PER_IMU == 0:
            gyro = d.sensordata[0:3]
            acc = d.sensordata[3:6]
            imu = Imu()
            imu.header.stamp = to_time_msg(stamp_ns(t))
            imu.header.frame_id = "livox_frame"
            imu.orientation_covariance[0] = -1.0
            imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, gyro)
            imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, acc)
            writer.write("/livox/imu", serialize_message(imu), stamp_ns(t))
            q_xyzw = Rot.from_matrix(d.site_xmat[sid_imu].reshape(3, 3)).as_quat()
            gt_rows.append((T0 + t, *d.site_xpos[sid_imu], *q_xyzw))

        # ---- publish lidar frame at its end (header stamp = frame start) ----
        if step % STEPS_PER_FRAME == 0:
            frame_start = (step - STEPS_PER_FRAME) * DT
            all_pts = np.concatenate(frame_pts)
            frame_pts = []
            raw = encode_custom_msg(stamp_ns(frame_start), all_pts)
            if frame_idx == 0:  # one-off check that the hand-written CDR round-trips
                msg = deserialize_message(raw, CustomMsg)
                assert msg.point_num == len(all_pts) == len(msg.points), (msg.point_num, len(msg.points), len(all_pts))
                assert abs(msg.points[10].x - float(all_pts["x"][10])) < 1e-6
                assert msg.points[-1].offset_time == int(all_pts["t"][-1])
                print(f"CDR check ok: {len(all_pts)} points/frame")
            writer.write("/livox/lidar", raw, stamp_ns(t))
            frame_idx += 1

        # ---- bookkeeping ----
        if d.qpos[2] < 0.45:
            fell = True
            print(f"FELL at sim t={t:.1f}s (pelvis z={d.qpos[2]:.2f})")
            break
        if done_t is not None and t - done_t > 3.0:
            break
        if step % (STEPS_PER_FRAME * 50) == 0:
            print(f"sim t={t:6.1f}s  wp {wp_i}/{len(wps)}  pos=({d.qpos[0]:.2f},{d.qpos[1]:.2f}) "
                  f"yaw={math.degrees(yaw_of(d.qpos[3:7])):6.1f}  wall={time.time() - wall0:.0f}s", flush=True)

    if viewer is not None:
        print(f"sim finished at t={t:.1f}s (fell={fell}); close the MuJoCo window to exit", flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
        sys.exit(2 if fell else 0)

    del writer
    gt = np.array(gt_rows)
    np.savetxt(out.parent / (out.name + "_gt.tum"), gt, fmt="%.9f")
    print(f"done: {t:.1f}s sim, {frame_idx} lidar frames, {len(gt)} IMU samples, fell={fell}")
    print(f"bag: {out}   gt: {out.parent / (out.name + '_gt.tum')}")
    sys.exit(2 if fell else 0)


if __name__ == "__main__":
    main()
