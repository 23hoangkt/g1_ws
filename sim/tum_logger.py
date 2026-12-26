#!/usr/bin/env python3
"""Subscribe to FAST-LIO /Odometry and write a TUM trajectory file (t x y z qx qy qz qw)."""
import sys
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from nav_msgs.msg import Odometry


class Logger(Node):
    def __init__(self, path):
        super().__init__("tum_logger")
        self.f = open(path, "w")
        self.n = 0
        self.create_subscription(Odometry, "/Odometry", self.cb, 200)

    def cb(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.f.write(f"{t:.9f} {p.x} {p.y} {p.z} {q.x} {q.y} {q.z} {q.w}\n")
        self.n += 1
        if self.n % 200 == 0:
            self.f.flush()


def main():
    rclpy.init()
    node = Logger(sys.argv[1])
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    node.f.close()
    print(f"tum_logger wrote {node.n} poses")
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
