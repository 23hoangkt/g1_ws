"""The robot's D435 colour picture on ROS 2, so that RViz shows what the robot sees while it docks:
  /d435/color/image_raw, /d435/color/camera_info   the plain picture (848 x 480, 10 Hz of simulated time)
  /d435/tags/image                                 the same with every AprilTag the robot read, and whether it may use this picture to dock
Only what the robot itself has is drawn: the tags found in the picture, never the simulator's truth."""
import array

import cv2
import numpy as np

import layout as L
from apriltag_dock import good

FRAME_ID = "d435_color_optical_frame"


def draw(rgb, ro, station, phase, tracking):
    """The picture with the tags read in it: green = tags of the rack the robot works at, yellow = others; a line of text on top."""
    im = rgb.copy()
    front = rear = 0
    for tid, c in (ro.corners if ro is not None else ()):
        f, b = 0 <= tid - L.TAG_ID[station] < 4, 0 <= tid - L.TAG_RAIL_ID[station] < 8
        front, rear = front + f, rear + b
        col = (40, 230, 60) if f or b else (250, 210, 40)
        cv2.polylines(im, [np.round(c * 8).astype(np.int32)], True, col, 2, cv2.LINE_AA, 3)
        x, y = c[:, 0].mean(), c[:, 1].min() - 6
        cv2.putText(im, str(tid), (int(x) - 10, int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    ok = good(ro)
    im = cv2.copyMakeBorder(im, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))          # the text goes above the picture: the tags are at its upper edge
    text = f"{phase} | rack {station}: front tags {front}/4, rear tags {rear}/8 | " + (f"rack pose +-{1000 * ro.sd[0]:.0f} mm" if ok else "no usable rack pose")
    if not (front or rear or tracking) and not phase.startswith(("look", "pick", "place", "tag_lock", "reanchor")):
        text = f"{phase} | no rack in work, tags not used"
    cv2.putText(im, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 235, 80) if ok else (245, 150, 60), 1, cv2.LINE_AA)
    if tracking:
        cv2.putText(im, "DOCKING ON TAGS", (im.shape[1] - 170, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 190, 255), 1, cv2.LINE_AA)
    return im


class CameraStream:
    """Has a ROS participant of its own and sends best-effort: 10 pictures a second of 1.2 MB each through the node that feeds FAST-LIO2 its lidar and IMU, reliable, can choke that link for good
    when the computer is busy (seen once: FAST-LIO2 got nothing any more in the middle of a mission).  A picture that is lost does not matter."""

    def __init__(self, domain_id, K, width, height):
        import rclpy
        from rclpy.context import Context
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image
        self.ctx = Context()
        rclpy.init(context=self.ctx, domain_id=domain_id)
        self.node = node = rclpy.create_node(f"d435_{domain_id}", context=self.ctx)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.Image = Image
        self.raw = node.create_publisher(Image, "/d435/color/image_raw", qos)
        self.info = node.create_publisher(CameraInfo, "/d435/color/camera_info", qos)
        self.tags = node.create_publisher(Image, "/d435/tags/image", qos)
        ci = self.ci = CameraInfo()
        ci.header.frame_id, ci.width, ci.height, ci.distortion_model = FRAME_ID, width, height, "plumb_bob"
        ci.d, ci.k = [0.0] * 5, [float(v) for v in K.ravel()]
        ci.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        ci.p = [float(v) for v in np.column_stack([K, np.zeros(3)]).ravel()]

    def _msg(self, im, stamp):
        msg = self.Image()
        msg.header.stamp, msg.header.frame_id = stamp, FRAME_ID
        msg.height, msg.width, msg.encoding, msg.step = im.shape[0], im.shape[1], "rgb8", 3 * im.shape[1]
        msg.data = array.array("B", im.tobytes())
        return msg

    def publish(self, t, rgb, ro, station, phase, tracking):
        from builtin_interfaces.msg import Time
        stamp = Time(sec=int(t), nanosec=int((t % 1.0) * 1e9))
        self.ci.header.stamp = stamp
        self.info.publish(self.ci)
        if self.raw.get_subscription_count():
            self.raw.publish(self._msg(rgb, stamp))
        if self.tags.get_subscription_count():
            self.tags.publish(self._msg(draw(rgb, ro, station, phase, tracking), stamp))

    def close(self):
        self.node.destroy_node()
        self.ctx.try_shutdown()
