"""Item detector node.

Service  /detect_items (ur5e_pick_place_interfaces/srv/DetectItems)
  1. waits for a fresh RGB + depth frame (captured after the request, so the arm has left the view)
  2. runs the 2-D detector (YOLO weights, or colour baseline)
  3. back-projects the depth inside each box, transforms to `world` through TF and estimates the
     item centre from its top face (see geometry3d.estimate_item_center)
Publishes /perception/debug_image with the detections drawn on it.
"""
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from ur5e_pick_place_interfaces.msg import ItemPose
from ur5e_pick_place_interfaces.srv import DetectItems

from .detectors import ColorDetector
from .geometry3d import (Intrinsics, deproject_bbox, estimate_item_center, make_transform,
                         quat_to_matrix)
from .image_utils import image_to_depth, image_to_rgb, rgb_to_image
from .layout import load_layout


class DetectorNode(Node):
    def __init__(self):
        super().__init__("item_detector")
        self.declare_parameter("backend", "auto")            # auto | yolo | color
        self.declare_parameter("weights", "")                 # path to YOLO .pt
        self.declare_parameter("conf_threshold", 0.4)
        self.declare_parameter("layout_file", "")
        self.declare_parameter("target_frame", "world")
        self.declare_parameter("rgb_topic", "/camera/image")
        self.declare_parameter("depth_topic", "/camera/depth_image")
        self.declare_parameter("info_topic", "/camera/camera_info")
        self.declare_parameter("frame_timeout", 5.0)
        self.declare_parameter("bbox_padding", 12)

        self.layout = load_layout(self.get_parameter("layout_file").value)
        self.items = self.layout["items"]
        self.board_tops = self.layout["shelf"]["board_tops"]
        self.target_frame = self.get_parameter("target_frame").value
        self.detector = self._make_detector()

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._lock = threading.Lock()
        self._rgb = self._depth = self._info = None
        sub_cb = ReentrantCallbackGroup()
        p = self.get_parameter
        self.create_subscription(Image, p("rgb_topic").value, self._on_rgb, qos_profile_sensor_data,
                                 callback_group=sub_cb)
        self.create_subscription(Image, p("depth_topic").value, self._on_depth, qos_profile_sensor_data,
                                 callback_group=sub_cb)
        self.create_subscription(CameraInfo, p("info_topic").value, self._on_info, qos_profile_sensor_data,
                                 callback_group=sub_cb)
        self.debug_pub = self.create_publisher(Image, "/perception/debug_image", 1)
        self.create_service(DetectItems, "/detect_items", self._on_detect,
                            callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info("item_detector ready")

    # -- setup ---------------------------------------------------------------------------
    def _make_detector(self):
        backend = self.get_parameter("backend").value
        weights = os.path.expanduser(self.get_parameter("weights").value)
        if backend in ("auto", "yolo") and weights and os.path.isfile(weights):
            from .detectors import YoloDetector
            self.get_logger().info(f"detector backend: YOLO ({weights})")
            return YoloDetector(weights, conf=self.get_parameter("conf_threshold").value)
        if backend == "yolo":
            raise RuntimeError(f"backend=yolo but weights '{weights}' not found")
        self.get_logger().warn("detector backend: HSV colour baseline (no YOLO weights found)")
        return ColorDetector(self.items)

    # -- subscriptions -------------------------------------------------------------------
    def _on_rgb(self, msg):
        with self._lock:
            self._rgb = msg

    def _on_depth(self, msg):
        with self._lock:
            self._depth = msg

    def _on_info(self, msg):
        with self._lock:
            self._info = msg

    def _stamp(self, msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _wait_fresh_frames(self):
        """Return (rgb_msg, depth_msg, info) captured after now (simulation time)."""
        t0 = self.get_clock().now().nanoseconds * 1e-9
        deadline = time.monotonic() + self.get_parameter("frame_timeout").value
        while time.monotonic() < deadline:
            with self._lock:
                rgb, depth, info = self._rgb, self._depth, self._info
            if rgb and depth and info and self._stamp(rgb) >= t0 and self._stamp(depth) >= t0 \
                    and abs(self._stamp(rgb) - self._stamp(depth)) < 0.2:
                return rgb, depth, info
            time.sleep(0.02)
        return None

    # -- service -------------------------------------------------------------------------
    def _on_detect(self, req, res):
        frames = self._wait_fresh_frames()
        if frames is None:
            res.success, res.message = False, "no fresh camera frames (is the camera bridge running?)"
            return res
        rgb_msg, depth_msg, info = frames
        try:
            tf = self.tf_buffer.lookup_transform(self.target_frame, depth_msg.header.frame_id,
                                                 rclpy.time.Time())
        except Exception as e:  # tf2 raises several exception types
            res.success, res.message = False, f"TF {self.target_frame}<-{depth_msg.header.frame_id}: {e}"
            return res
        q, t = tf.transform.rotation, tf.transform.translation
        T_wc = make_transform(quat_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])

        rgb = image_to_rgb(rgb_msg)
        depth = image_to_depth(depth_msg)
        K = Intrinsics.from_k(info.k, depth_msg.width, depth_msg.height)

        detections = self.detector.detect(rgb)
        wanted = set(req.item_names) if req.item_names else None
        best = {}
        for d in detections:
            if d.name in self.items and (wanted is None or d.name in wanted):
                if d.name not in best or d.conf > best[d.name].conf:
                    best[d.name] = d

        found, notes = [], []
        for name, d in best.items():
            pad = self.get_parameter("bbox_padding").value
            x1, y1, x2, y2 = d.xyxy
            pts_cam = deproject_bbox(depth, (x1 - pad, y1 - pad, x2 + pad, y2 + pad), K)
            pts_w = (T_wc[:3, :3] @ pts_cam.T).T + T_wc[:3, 3] if len(pts_cam) else pts_cam
            centre, n, board = estimate_item_center(pts_w, self.items[name]["size"][2], self.board_tops)
            if centre is None:
                notes.append(f"{name}: detected but depth gave no top face")
                continue
            ip = ItemPose()
            ip.name, ip.confidence = name, float(d.conf)
            ip.pose = PoseStamped()
            ip.pose.header.frame_id = self.target_frame
            ip.pose.header.stamp = depth_msg.header.stamp
            ip.pose.pose.position.x, ip.pose.pose.position.y, ip.pose.pose.position.z = map(float, centre)
            ip.pose.pose.orientation.w = 1.0
            found.append(ip)
            self.get_logger().info(f"{name}: conf={d.conf:.2f} board={board} "
                                   f"centre=({centre[0]:.3f},{centre[1]:.3f},{centre[2]:.3f}) n={n}")
        self._publish_debug(rgb, best, rgb_msg.header)

        found_names = {f.name for f in found}
        res.items = found
        if wanted:
            missing = sorted(wanted - found_names)
            res.success = not missing
            res.message = "ok" if res.success else f"not found: {missing}. " + "; ".join(notes)
        else:
            res.success = bool(found)
            res.message = f"{len(found)} item(s) found" if found else "nothing detected"
        return res

    def _publish_debug(self, rgb, best, header):
        import cv2
        img = np.ascontiguousarray(rgb.copy())
        for name, d in best.items():
            x1, y1, x2, y2 = map(int, d.xyxy)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
            cv2.putText(img, f"{name} {d.conf:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        self.debug_pub.publish(rgb_to_image(img, header))


def main():
    rclpy.init()
    node = DetectorNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
