"""Self-labelling synthetic dataset generator for the YOLO item detector.

Randomises the pose of every item on the shelf boards through Gazebo's set_pose service
(bridged by sim.launch.py with `dataset_mode:=true`), grabs an RGB frame, and writes YOLO
labels computed from the known item geometry projected through the camera model. Samples where
an item is mostly occluded or outside the image are discarded so the labels stay clean.

    ros2 launch ur5e_shelf_bringup sim.launch.py dataset_mode:=true launch_rviz:=false
    ros2 run ur5e_shelf_perception dataset_collector --ros-args -p output_dir:=~/shelf_dataset \
         -p num_samples:=400 -p use_sim_time:=true
"""
import math
import os
import random
import threading
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

from .geometry3d import (Intrinsics, bbox_from_points, item_surface_points, make_transform,
                         project, quat_to_matrix, to_yolo_label)
from .image_utils import image_to_depth, image_to_rgb
from .layout import load_layout


class DatasetCollector(Node):
    def __init__(self):
        super().__init__("dataset_collector")
        self.declare_parameter("output_dir", "~/shelf_dataset")
        self.declare_parameter("num_samples", 400)
        self.declare_parameter("seed", 0)
        self.declare_parameter("val_fraction", 0.15)
        self.declare_parameter("p_present", 0.85)
        self.declare_parameter("settle_time", 1.0)      # simulated seconds
        self.declare_parameter("layout_file", "")
        self.declare_parameter("min_visibility", 0.35)

        self.layout = load_layout(self.get_parameter("layout_file").value)
        self.world = self.layout["world_name"]
        self.rng = random.Random(self.get_parameter("seed").value)
        self.out = os.path.expanduser(self.get_parameter("output_dir").value)

        self._lock = threading.Lock()
        self._rgb = self._depth = self._info = None
        cb = ReentrantCallbackGroup()
        self.create_subscription(Image, "/camera/image", self._set("_rgb"), qos_profile_sensor_data, callback_group=cb)
        self.create_subscription(Image, "/camera/depth_image", self._set("_depth"), qos_profile_sensor_data, callback_group=cb)
        self.create_subscription(CameraInfo, "/camera/camera_info", self._set("_info"), qos_profile_sensor_data, callback_group=cb)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.set_pose = self.create_client(SetEntityPose, f"/world/{self.world}/set_pose")

    def _set(self, attr):
        def cb(msg):
            with self._lock:
                setattr(self, attr, msg)
        return cb

    # ------------------------------------------------------------------------------------
    def random_scene(self):
        """Returns {name: None | (x, y, z_bottom, yaw)} (None = parked outside the camera view)."""
        sh = self.layout["shelf"]
        cx, cy = sh["center"]
        depth, width = sh["size"]
        x_lo, x_hi = cx - depth / 2 + 0.09, cx + depth / 2 - 0.07
        y_lim = width / 2 - 0.08
        names = list(self.layout["items"])
        present = [n for n in names if self.rng.random() < self.get_parameter("p_present").value]
        if not present:
            present = [self.rng.choice(names)]
        placed, scene = [], {}
        for n in names:
            scene[n] = None
        for n in present:
            for _ in range(50):
                b = self.rng.randrange(len(sh["board_tops"]))
                x, y = self.rng.uniform(x_lo, x_hi), self.rng.uniform(-y_lim, y_lim)
                if all(b != pb or math.hypot(x - px, y - py) > 0.12 for pb, px, py in placed):
                    placed.append((b, x, y))
                    scene[n] = (x, y, sh["board_tops"][b], self.rng.uniform(-0.5, 0.5))
                    break
        return scene

    def apply_scene(self, scene):
        for i, (name, pose) in enumerate(scene.items()):
            it = self.layout["items"][name]
            if pose is None:  # park far outside the camera's horizontal field of view
                x, y, z, yaw = 1.0 + 0.3 * i, 2.5, 0.0, 0.0
            else:
                x, y, z, yaw = pose
            req = SetEntityPose.Request()
            req.entity.name, req.entity.type = name, Entity.MODEL
            req.pose = Pose()
            req.pose.position.x, req.pose.position.y = float(x), float(y)
            req.pose.position.z = float(z + it["size"][2] / 2 + 0.003)
            req.pose.orientation.z, req.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            fut = self.set_pose.call_async(req)
            while not fut.done():
                time.sleep(0.005)

    def wait_frame(self, t0):
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            with self._lock:
                rgb, depth, info = self._rgb, self._depth, self._info
            if rgb and depth and info:
                s = rgb.header.stamp.sec + rgb.header.stamp.nanosec * 1e-9
                sd = depth.header.stamp.sec + depth.header.stamp.nanosec * 1e-9
                if s >= t0 and abs(s - sd) < 0.2:
                    return rgb, depth, info
            time.sleep(0.02)
        return None

    def labels_for(self, scene, depth_msg, info):
        tf = self.tf_buffer.lookup_transform("world", depth_msg.header.frame_id, rclpy.time.Time())
        q, t = tf.transform.rotation, tf.transform.translation
        T = make_transform(quat_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])
        K = Intrinsics.from_k(info.k, depth_msg.width, depth_msg.height)
        depth = image_to_depth(depth_msg)
        lines = []
        for name, pose in scene.items():
            if pose is None:
                continue
            it = self.layout["items"][name]
            x, y, z, yaw = pose
            pts = item_surface_points((x, y), z, it["size"], it["shape"], yaw)
            uv, d = project(pts, T, K)
            bbox, inside = bbox_from_points(uv, K)
            if inside < 0.9:
                return None                                   # partly outside the image
            x1, y1, x2, y2 = map(int, bbox)
            patch = depth[y1:y2 + 1, x1:x2 + 1]
            ok = np.isfinite(patch) & (patch >= d.min() - 0.03) & (patch <= d.max() + 0.03)
            if ok.mean() < self.get_parameter("min_visibility").value:
                return None                                   # occluded by another item / board
            lines.append(to_yolo_label(it["id"], bbox, K))
        return lines

    # ------------------------------------------------------------------------------------
    def run(self):
        if not self.set_pose.wait_for_service(timeout_sec=20.0):
            self.get_logger().error(f"service {self.set_pose.srv_name} not available - "
                                    "launch the simulation with dataset_mode:=true")
            return
        n = self.get_parameter("num_samples").value
        val_frac = self.get_parameter("val_fraction").value
        for split in ("train", "val"):
            os.makedirs(f"{self.out}/images/{split}", exist_ok=True)
            os.makedirs(f"{self.out}/labels/{split}", exist_ok=True)
        saved = tries = 0
        while saved < n and rclpy.ok():
            tries += 1
            scene = self.random_scene()
            self.apply_scene(scene)
            self.get_clock().sleep_for(rclpy.duration.Duration(seconds=self.get_parameter("settle_time").value))
            t0 = self.get_clock().now().nanoseconds * 1e-9
            frames = self.wait_frame(t0)
            if frames is None:
                self.get_logger().warn("no camera frame, retrying")
                continue
            rgb_msg, depth_msg, info = frames
            lines = self.labels_for(scene, depth_msg, info)
            if not lines:
                continue
            split = "val" if self.rng.random() < val_frac else "train"
            stem = f"{saved:05d}"
            cv2.imwrite(f"{self.out}/images/{split}/{stem}.png", image_to_rgb(rgb_msg)[..., ::-1])
            with open(f"{self.out}/labels/{split}/{stem}.txt", "w") as f:
                f.write("\n".join(lines) + "\n")
            saved += 1
            if saved % 20 == 0:
                self.get_logger().info(f"{saved}/{n} samples ({tries} scenes tried)")
        names = {it["id"]: k for k, it in self.layout["items"].items()}
        with open(f"{self.out}/dataset.yaml", "w") as f:
            f.write(f"path: {self.out}\ntrain: images/train\nval: images/val\nnames:\n")
            for i in sorted(names):
                f.write(f"  {i}: {names[i]}\n")
        self.get_logger().info(f"dataset written to {self.out} ({saved} images)")


def main():
    rclpy.init()
    node = DatasetCollector()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
