#!/usr/bin/env python3
"""Real ROS 2 Humble Nav2 bridge for Unitree G1 in MuJoCo (works alongside FAST-LIO2 on the same ROS_DOMAIN_ID).

Launches the real Nav2 C++ stack:
  - map_server (loads PGM/YAML floor map; hot-swaps Floor 1 -> Floor 2 via /map_server/load_map)
  - planner_server (Navfn A* on global_costmap with static + /scan obstacle + inflation layers)
  - controller_server (RotationShimController -> RegulatedPurePursuitController with collision lookahead)
  - behavior_server (Spin / Wait recoveries)
  - bt_navigator (navigate_to_pose_w_replanning_and_recovery.xml)
  - lifecycle_manager

Publishes /clock (use_sim_time=true), TF (station -> map -> odom -> base_link), /odom, and tilt-compensated
2D /scan sliced from the real 3D Mid-360 LiDAR point cloud, and receives Nav2 /cmd_vel commands.
"""
from __future__ import annotations

import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np

from fastlio_bridge import T0, _time_msg, stamp_ns

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
NAV2_LIB = Path("/opt/ros/humble/lib")
DEFAULT_PARAMS = HERE / "nav2_g1_params.yaml"


def points_to_laserscan(pts_slam: np.ndarray, robot_pose: tuple[float, float, float], floor_z: float,
                        n_bins: int = 360, z_min: float = 0.25, z_max: float = 1.80,
                        r_min: float = 0.58, r_max: float = 8.0) -> np.ndarray:
    """Project tilt-compensated 3D Mid-360 points in the SLAM map frame into a clean 360-deg 2D LaserScan
    in base_link (rejecting floor returns from humanoid gait pitch and rejecting the carried tote r < 0.58 m)."""
    ranges = np.full(n_bins, r_max + 1.0, dtype=np.float32)
    P = np.asarray(pts_slam, dtype=float)
    if len(P) == 0:
        return ranges
    mask = (P[:, 2] >= floor_z + z_min) & (P[:, 2] <= floor_z + z_max)
    P = P[mask]
    if len(P) == 0:
        return ranges
    x, y, yaw = robot_pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = P[:, 0] - x, P[:, 1] - y
    bx = c * dx + s * dy
    by = -s * dx + c * dy
    r = np.hypot(bx, by)
    valid = (r >= r_min) & (r <= r_max)
    if not np.any(valid):
        return ranges
    r = r[valid].astype(np.float32)
    ang = np.arctan2(by[valid], bx[valid])                             # [-pi, pi]
    idx = np.floor((ang + math.pi) / (2.0 * math.pi) * n_bins).astype(np.int32)
    idx = np.clip(idx, 0, n_bins - 1)
    np.minimum.at(ranges, idx, r)
    return ranges


class Nav2Bridge:
    """Manages the real ROS 2 Nav2 C++ stack and bridges it cleanly to the MuJoCo simulation loop."""

    def __init__(self, domain_id: int, map_yaml: Path, params_file: Path = DEFAULT_PARAMS,
                 log_dir: Path = RES):
        self.domain_id = domain_id
        self.map_yaml = Path(map_yaml).resolve()
        self.params_file = Path(params_file).resolve()
        self.log_dir = Path(log_dir)
        self.procs: list[subprocess.Popen] = []
        self.ctx = self.node = self.executor = None
        self.cmd_vel = (0.0, 0.0, 0.0)
        self.cmd_stamp_wall = 0.0
        self.cmd_count = 0
        self.plan_count = 0
        self._n_msgs = 0
        self.plan_len = 0.0
        self.plan_pts: list[tuple[float, float]] = []
        self._goal_handle = None
        self._goal_status = "idle"     # idle | sending | active | succeeded | failed | canceled
        self._result_future = None
        self._send_future = None

    def start(self, t_sim: float = 0.0, init_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
              floor_z: float = 0.0, timeout: float = 45.0):
        """Start bridge ROS node, publish /clock + TF, launch real Nav2 nodes, wait until NavigateToPose is active."""
        import rclpy
        import rclpy.context
        from action_msgs.msg import GoalStatus
        from geometry_msgs.msg import TransformStamped, Twist
        from nav2_msgs.action import NavigateToPose
        from nav2_msgs.srv import ClearEntireCostmap, LoadMap
        from nav_msgs.msg import Odometry, Path as NavPath
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import LaserScan
        from std_srvs.srv import Trigger
        from tf2_msgs.msg import TFMessage

        self.stop()
        self.log_dir.mkdir(exist_ok=True)
        os.environ["ROS_DOMAIN_ID"] = str(self.domain_id)
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
        env = os.environ.copy()

        self.ctx = rclpy.context.Context()
        rclpy.init(context=self.ctx, domain_id=self.domain_id)
        self.node = rclpy.create_node(f"nav2_sim_bridge_{self.domain_id}", context=self.ctx)
        self.executor = SingleThreadedExecutor(context=self.ctx)
        self.executor.add_node(self.node)

        qos_clk = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        qos_rel = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        qos_static = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub_clock = self.node.create_publisher(Clock, "/clock", qos_clk)
        self.pub_tf = self.node.create_publisher(TFMessage, "/tf", qos_rel)
        self.pub_tf_static = self.node.create_publisher(TFMessage, "/tf_static", qos_static)
        self.pub_odom = self.node.create_publisher(Odometry, "/odom", qos_rel)
        self.pub_scan = self.node.create_publisher(LaserScan, "/scan", qos_clk)
        qos_newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)       # an old velocity command is worth nothing
        self.sub_cmd = self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, qos_newest)
        self.sub_plan = self.node.create_subscription(NavPath, "/plan", self._on_plan, qos_rel)

        self.act_nav = ActionClient(self.node, NavigateToPose, "navigate_to_pose")
        self.cli_lm_active = self.node.create_client(Trigger, "/lifecycle_manager/is_active")
        self.cli_load_map = self.node.create_client(LoadMap, "/map_server/load_map")
        self.cli_clear_global = self.node.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")
        self.cli_clear_local = self.node.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap")
        self._GoalStatus = GoalStatus
        self._NavigateToPose = NavigateToPose
        self._LoadMap = LoadMap
        self._ClearCostmap = ClearEntireCostmap
        self._Trigger = Trigger

        # Publish initial /clock and static TFs (station -> map -> odom) before launching Nav2 nodes
        self.publish_static_frames(t_sim, floor_z)
        self.publish_state(t_sim, init_pose, (0.0, 0.0, 0.0))

        nodes = [
            ("map_server", [str(NAV2_LIB / "nav2_map_server/map_server"), "--ros-args",
                            "--params-file", str(self.params_file),
                            "-p", f"yaml_filename:={self.map_yaml}"]),
            ("planner_server", [str(NAV2_LIB / "nav2_planner/planner_server"), "--ros-args",
                                "--params-file", str(self.params_file)]),
            ("controller_server", [str(NAV2_LIB / "nav2_controller/controller_server"), "--ros-args",
                                   "--params-file", str(self.params_file)]),
            ("behavior_server", [str(NAV2_LIB / "nav2_behaviors/behavior_server"), "--ros-args",
                                 "--params-file", str(self.params_file)]),
            ("bt_navigator", [str(NAV2_LIB / "nav2_bt_navigator/bt_navigator"), "--ros-args",
                              "--params-file", str(self.params_file)]),
            ("lifecycle_manager", [str(NAV2_LIB / "nav2_lifecycle_manager/lifecycle_manager"), "--ros-args",
                                   "--params-file", str(self.params_file)]),
        ]
        for name, cmd in nodes:
            logf = open(self.log_dir / f"nav2_{name}_{self.domain_id}.log", "w")
            p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            self.procs.append(p)

        # Keep publishing /clock + TF while lifecycle_manager brings all 5 Nav2 servers ACTIVE
        t0 = time.time()
        sim_tick = t_sim
        active_fut = None
        while time.time() - t0 < timeout:
            sim_tick += 0.001
            self.publish_state(sim_tick, init_pose, (0.0, 0.0, 0.0))
            self.executor.spin_once(timeout_sec=0.05)
            for p in self.procs:
                if p.poll() is not None:
                    raise RuntimeError(f"Nav2 node exited early (code {p.returncode}), check {self.log_dir}/nav2_*_{self.domain_id}.log")
            if self.cli_lm_active.service_is_ready():
                if active_fut is None:
                    active_fut = self.cli_lm_active.call_async(self._Trigger.Request())
                elif active_fut.done():
                    res = active_fut.result()
                    if res is not None and res.success and self.act_nav.server_is_ready():
                        return
                    active_fut = None
        self.stop()
        raise RuntimeError(f"Nav2 lifecycle_manager did not reach ACTIVE within {timeout} s")

    def stop(self):
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        self.procs = []
        if self.ctx is not None:
            try:
                self.executor.shutdown()
                self.node.destroy_node()
                self.ctx.try_shutdown()
            except Exception:
                pass
            self.ctx = self.node = self.executor = None

    def _on_cmd_vel(self, msg):
        self._n_msgs += 1
        self.cmd_vel = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
        self.cmd_stamp_wall = time.perf_counter()
        self.cmd_count += 1

    def _on_plan(self, msg):
        self._n_msgs += 1
        pts = [(float(p.pose.position.x), float(p.pose.position.y)) for p in msg.poses]
        self.plan_pts = pts
        self.plan_len = float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])))
        self.plan_count += 1

    def publish_static_frames(self, t_sim: float, floor_z: float = 0.0):
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage

        st = _time_msg(stamp_ns(t_sim))
        t1 = TransformStamped()
        t1.header.stamp, t1.header.frame_id, t1.child_frame_id = st, "station", "map"
        t1.transform.translation.z = float(floor_z)
        t1.transform.rotation.w = 1.0

        t2 = TransformStamped()
        t2.header.stamp, t2.header.frame_id, t2.child_frame_id = st, "map", "odom"
        t2.transform.rotation.w = 1.0
        self.pub_tf_static.publish(TFMessage(transforms=[t1, t2]))

    def publish_state(self, t_sim: float, pose: tuple[float, float, float], body_vel: tuple[float, float, float]):
        """Publish /clock, odom -> base_link TF, and /odom at every 50 Hz sim step."""
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from rosgraph_msgs.msg import Clock
        from tf2_msgs.msg import TFMessage

        st = _time_msg(stamp_ns(t_sim))
        self.pub_clock.publish(Clock(clock=st))

        x, y, yaw = pose
        qz, qw = math.sin(yaw / 2.0), math.cos(yaw / 2.0)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = st
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = float(x)
        tf_msg.transform.translation.y = float(y)
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.pub_tf.publish(TFMessage(transforms=[tf_msg]))

        od = Odometry()
        od.header.stamp = st
        od.header.frame_id = "odom"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x = float(x)
        od.pose.pose.position.y = float(y)
        od.pose.pose.orientation.z = qz
        od.pose.pose.orientation.w = qw
        od.twist.twist.linear.x = float(body_vel[0])
        od.twist.twist.linear.y = float(body_vel[1])
        od.twist.twist.angular.z = float(body_vel[2])
        self.pub_odom.publish(od)

    def publish_scan(self, t_sim: float, pts_slam: np.ndarray, pose: tuple[float, float, float], floor_z: float):
        """Publish tilt-compensated 2D /scan to Nav2 local_costmap & global_costmap obstacle layers."""
        from sensor_msgs.msg import LaserScan

        n_bins = 360
        ranges = points_to_laserscan(pts_slam, pose, floor_z, n_bins=n_bins)
        sc = LaserScan()
        sc.header.stamp = _time_msg(stamp_ns(t_sim))
        sc.header.frame_id = "base_link"
        sc.angle_min = -math.pi
        sc.angle_max = math.pi - 2.0 * math.pi / n_bins
        sc.angle_increment = 2.0 * math.pi / n_bins
        sc.range_min = 0.10
        sc.range_max = 8.0
        sc.ranges = ranges.tolist()
        self.pub_scan.publish(sc)

    def switch_floor_map(self, map_yaml: Path, t_sim: float, pose: tuple[float, float, float], floor_z: float):
        """Hot-swap Nav2 map_server from Floor 1 to Floor 2 and clear both costmaps."""
        self.map_yaml = Path(map_yaml).resolve()
        self.publish_static_frames(t_sim, floor_z)
        self.publish_state(t_sim, pose, (0.0, 0.0, 0.0))

        req = self._LoadMap.Request(map_url=str(self.map_yaml))
        fut = self.cli_load_map.call_async(req)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 8.0:
            self.publish_state(t_sim, pose, (0.0, 0.0, 0.0))
            self.executor.spin_once(timeout_sec=0.02)
        if not fut.done() or fut.result().result != 0:
            raise RuntimeError(f"Nav2 /map_server/load_map failed for {self.map_yaml}")

        for cli in (self.cli_clear_global, self.cli_clear_local):
            if cli.service_is_ready():
                cf = cli.call_async(self._ClearCostmap.Request())
                t1 = time.time()
                while not cf.done() and time.time() - t1 < 2.0:
                    self.executor.spin_once(timeout_sec=0.02)

    def send_goal(self, t_sim: float, x: float, y: float, yaw: float = 0.0):
        """Send an asynchronous NavigateToPose goal in frame `map`."""
        goal = self._NavigateToPose.Goal()
        goal.pose.header.stamp = _time_msg(stamp_ns(t_sim))
        goal.pose.header.frame_id = "map"
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.cmd_vel = (0.0, 0.0, 0.0)
        self._goal_handle = None
        self._result_future = None
        self._goal_status = "sending"
        self._send_future = self.act_nav.send_goal_async(goal)

    def spin_nav(self, max_wait_s: float = 0.002):
        """Run every ROS 2 callback that is ready and update Nav2 goal status.  One spin_once() per call is not enough: it runs one callback, /cmd_vel first,
        so whenever the simulation loop was slower than the controller (20 Hz) no /plan came through and /cmd_vel was up to 0.7 s old."""
        self.executor.spin_once(timeout_sec=max_wait_s)
        for k in range(20):
            was = self._n_msgs
            self.executor.spin_once(timeout_sec=0.0)
            if self._n_msgs == was and k >= 1:
                break
        if self._goal_status == "sending" and self._send_future is not None and self._send_future.done():
            gh = self._send_future.result()
            if gh is None or not gh.accepted:
                self._goal_status = "failed"
            else:
                self._goal_handle = gh
                self._result_future = gh.get_result_async()
                self._goal_status = "active"
        if self._goal_status == "active" and self._result_future is not None and self._result_future.done():
            st = self._result_future.result().status
            if st == self._GoalStatus.STATUS_SUCCEEDED:
                self._goal_status = "succeeded"
            elif st == self._GoalStatus.STATUS_CANCELED:
                self._goal_status = "canceled"
            else:
                self._goal_status = "failed"
        return self._goal_status

    def cancel_goal(self):
        if self._goal_handle is not None and self._goal_status == "active":
            fut = self._goal_handle.cancel_goal_async()
            t0 = time.time()
            while not fut.done() and time.time() - t0 < 1.5:
                self.executor.spin_once(timeout_sec=0.02)
        self._goal_status = "idle"
        self.cmd_vel = (0.0, 0.0, 0.0)
