#!/usr/bin/env python3
"""FAST-LIO as a separate process, driven in lockstep by the simulator over ROS 2.  Adapter: needs ROS sourced.

The simulator publishes its Mid-360 frames (livox_ros_driver2/CustomMsg, as raw CDR bytes) and its 200 Hz IMU on
/livox/lidar and /livox/imu, exactly what record_bag.py puts in a bag, then waits for FAST-LIO's /Odometry of that
frame before it goes on.  The robot's physics, FAST-LIO's input and its output therefore stay in step whatever the
speed of either side, and FAST-LIO runs unmodified.  The time it takes to answer is measured (wall clock).

One rclpy node per worker process (ROS_DOMAIN_ID makes workers independent), one FAST-LIO process per trial
(it has no reset).  Stamps are sim time + T0, so use_sim_time is not needed: FAST-LIO only looks at message stamps.
"""
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
import rclpy.context
from builtin_interfaces.msg import Time as TimeMsg
from livox_ros_driver2.msg import CustomMsg  # noqa: F401  (the type of /livox/lidar, published as raw bytes)
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation as Rot
from sensor_msgs.msg import Imu

from livox_msg import encode_custom_msg, make_points
from lidar_model import STEP_DT

WS = Path(__file__).resolve().parent.parent
FASTLIO_EXE = WS / "install/fast_lio/lib/fast_lio/fastlio_mapping"
LIVE_CFG = Path(__file__).resolve().parent / "mid360_live.yaml"
T0 = 100.0                                       # stamp offset (as in record_bag.py): no message has stamp 0


def stamp_ns(t):
    return int(round((T0 + t) * 1e9))


def _time_msg(ns):
    return TimeMsg(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class FastLioLost(RuntimeError):
    pass


def clean_shm_ports(domain_id):
    """Delete the FastDDS shared-memory port locks of this domain.  A FAST-LIO killed while it holds one leaves it
    locked: the next participant on that port still discovers its peer but never gets data (seen in ~8% of the
    trials before this was added).  Ports of a domain are 7400 + 250 * domain + 0..249; no other worker shares them.
    Do not call it while another process (RViz) is live in the same domain."""
    base = 7400 + 250 * domain_id
    for f in Path("/dev/shm").glob("*fastrtps_port*"):
        m = re.search(r"port(\d+)", f.name)
        if m and base <= int(m.group(1)) < base + 250:
            f.unlink(missing_ok=True)


class FastLioLink:
    def __init__(self, domain_id, cfg=LIVE_CFG, log_path="/dev/null", clean_ports=True):
        self.domain_id = domain_id
        self.clean_ports = clean_ports
        self.cfg, self.log_path = Path(cfg), log_path
        self.ctx = self.node = self.executor = None
        self.proc = None
        self.odom = []                           # (stamp s, 4x4 T_odom_imu, wall time received)
        self.latency = []                        # wall seconds from publishing a frame to its odometry
        self._t_pub = None

    # ---- process ---------------------------------------------------------------------------------------------
    def start(self, timeout=40.0):
        """Launch a fresh FAST-LIO and a fresh ROS context/node to talk to it.  (A context that outlives a killed
        FAST-LIO keeps counting its dead endpoints as matched and can lose the new one's first messages.)"""
        self.stop()
        if self.clean_ports:
            clean_shm_ports(self.domain_id)
        os.environ["ROS_DOMAIN_ID"] = str(self.domain_id)
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        self.ctx = rclpy.context.Context()
        rclpy.init(context=self.ctx, domain_id=self.domain_id)
        self.node = rclpy.create_node(f"sim_bridge_{self.domain_id}", context=self.ctx)
        self.executor = SingleThreadedExecutor(context=self.ctx)
        self.executor.add_node(self.node)
        rel = lambda depth: QoSProfile(depth=depth, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_lidar = self.node.create_publisher(CustomMsg, "/livox/lidar", rel(20))
        self.pub_imu = self.node.create_publisher(Imu, "/livox/imu", rel(2000))
        self.sub_odom = self.node.create_subscription(Odometry, "/Odometry", self._on_odom, rel(2000))
        self.odom, self.latency, self._t_pub = [], [], None
        log = open(self.log_path, "w")
        self.proc = subprocess.Popen([str(FASTLIO_EXE), "--ros-args", "--params-file", str(self.cfg)], stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        try:
            while self.pub_lidar.get_subscription_count() < 1 or self.pub_imu.get_subscription_count() < 1 \
                    or self.node.count_publishers("/Odometry") < 1:
                self.executor.spin_once(timeout_sec=0.05)
                if self.proc.poll() is not None:
                    raise FastLioLost(f"FAST-LIO exited at start (code {self.proc.returncode}), see {self.log_path}")
                if time.time() - t0 > timeout:
                    raise FastLioLost("FAST-LIO did not connect in time")
        except BaseException:
            self.stop()                                      # never leave a FAST-LIO behind
            raise

    def stop(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)       # its SIGINT handler can hang; nothing to save
            except ProcessLookupError:
                pass
            self.proc.wait(timeout=10)
            self.proc = None
        if self.ctx is not None:
            self.executor.shutdown()
            self.node.destroy_node()
            self.ctx.try_shutdown()
            self.ctx = self.node = self.executor = None
            if self.clean_ports:
                clean_shm_ports(self.domain_id)

    def close(self):
        self.stop()

    # ---- publishing --------------------------------------------------------------------------------------------
    def publish_imu(self, t, gyro, acc):
        m = Imu()
        m.header.stamp = _time_msg(stamp_ns(t))
        m.header.frame_id = "livox_frame"
        m.orientation_covariance[0] = -1.0
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, acc)
        self.pub_imu.publish(m)

    def publish_frame(self, frame):
        """frame: lidar_model.Frame.  Header stamp = frame start; every point carries its offset time."""
        pts = make_points(frame.pts, frame.sub, frame.line, int(round(STEP_DT * 1e9)))
        raw = encode_custom_msg(stamp_ns(frame.t_end - STEP_DT * 40), pts)
        self._t_pub = time.perf_counter()
        self.pub_lidar.publish(raw)

    # ---- odometry ------------------------------------------------------------------------------------------------
    def _on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        T = np.eye(4)
        T[:3, :3] = Rot.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T[:3, 3] = (p.x, p.y, p.z)
        now = time.perf_counter()
        self.odom.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, T, now))
        if self._t_pub is not None:
            self.latency.append(now - self._t_pub)

    def wait_odometry(self, t_end, timeout=3.0):
        """Block until FAST-LIO has answered the frame that ends at sim time t_end; returns (T_odom_imu or None, found).
        None means it did not answer in time (a dropped scan or a lost filter)."""
        want = T0 + t_end - 0.006
        t0 = time.time()
        while True:
            if self.odom and self.odom[-1][0] >= want:
                return self.odom[-1][1], True
            if self.proc is None or self.proc.poll() is not None:
                raise FastLioLost("FAST-LIO process died")
            if time.time() - t0 > timeout:
                return None, False
            self.executor.spin_once(timeout_sec=0.002)


class LioFeed:
    """The simulator's side of the lockstep: a physics-step hook.

    Casts the lidar (FrameCaster), publishes every IMU sample as it is produced, and publishes a frame only once an IMU
    sample beyond its end exists (FAST-LIO does not process a scan before the IMU has covered it, and a frame whose last
    IMU sample lands on lidar_end_time can stall on a floating-point tie).  Then it waits for FAST-LIO's odometry of
    that frame.  on_frame(frame, T_odom_imu or None, wall_latency) is called for every answered or unanswered frame."""

    def __init__(self, caster, link, on_frame):
        self.caster, self.link, self.on_frame = caster, link, on_frame
        self.pending = []

    def reset(self):
        self.caster.reset()
        self.pending = []

    def on_substep(self, i):
        imu, frame = self.caster.on_substep(i)
        if imu is not None:
            self.link.publish_imu(*imu)
        if frame is not None:
            self.pending.append(frame)
        if imu is not None and self.pending and imu[0] >= self.pending[0].t_end + 2 * STEP_DT - 1e-9:
            frame = self.pending.pop(0)
            n_before = len(self.link.latency)
            self.link.publish_frame(frame)
            T, found = self.link.wait_odometry(frame.t_end, timeout=3.0 if self.link.odom else 0.5)   # it needs ~3 scans to start
            lat = self.link.latency[-1] if found and len(self.link.latency) > n_before else None
            self.on_frame(frame, T, lat)
