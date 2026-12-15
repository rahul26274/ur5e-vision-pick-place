"""Order executive: subscribes to /order, runs one behaviour tree per order, reports on /order_status.

    ros2 topic pub --once /order ur5e_pick_place_interfaces/msg/Order "{items: ['red_cube', 'green_can']}"
"""
import queue
import threading
import time

import py_trees
import rclpy
from py_trees.common import Status
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from std_srvs.srv import Trigger
from ur5e_pick_place_interfaces.msg import Order, OrderStatus
from ur5e_pick_place_interfaces.srv import DetectItems

from .behaviour_tree import OrderResult, OrderTreeBuilder
from .layout import load_layout
from .robot_interface import GripperClient, MoveItClient, wait_future
from .scene import camera_keepout_boxes, cell_collision_boxes

RESET = "__reset_scene__"  # queue marker: not an order id
UR_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


class RosRobot:
    """Implements the RobotPort used by the behaviour tree on top of the ROS interfaces."""

    def __init__(self, node, moveit, gripper, scan_joints, carry_velocity=0.12, carry_cart_velocity=0.25):
        self.node, self.moveit, self.gripper, self.scan_joints = node, moveit, gripper, scan_joints
        self.carry_velocity, self.carry_cart_velocity = carry_velocity, carry_cart_velocity
        self.detect_client = node.create_client(DetectItems, "/detect_items")

    def go_scan(self):
        return self.moveit.move_to_joints(UR_JOINTS, self.scan_joints)

    def open_gripper(self):
        return self.gripper.open()

    def close_gripper(self, displacement):
        return self.gripper.close(displacement)

    def move_pose(self, T):
        return self.moveit.move_to_pose(T)

    def carry_pose(self, T):
        """Free-space move while holding an item: slower, so the item does not slip out."""
        return self.moveit.move_to_pose(T, vel=self.carry_velocity)

    def carry_path(self, targets):
        "Cartesian carry along plan_transit waypoints (item stays upright)."
        return self.moveit.cartesian(targets, vel=self.carry_cart_velocity, jump=5.0, timeout=600.0)

    def check_holding(self, commanded):
        if not self.gripper.check_holding(commanded):
            raise RuntimeError("item lost: the fingers closed all the way (gripper is empty)")
        return True

    def cartesian(self, targets):
        return self.moveit.cartesian(targets)

    def detect(self, name):
        req = DetectItems.Request()
        req.item_names = [name]
        res = wait_future(self.detect_client.call_async(req), timeout=30.0)
        if not res.success or not res.items:
            raise RuntimeError(f"detection failed for '{name}': {res.message}")
        p = res.items[0].pose.pose.position
        if res.items[0].pose.header.frame_id != self.moveit.frame:
            raise RuntimeError(f"detection returned in frame {res.items[0].pose.header.frame_id}")
        return (p.x, p.y, p.z)


class OrderExecutive(Node):
    def __init__(self):
        super().__init__("order_executive")
        d = self.declare_parameter
        d("layout_file", "")
        d("group_name", "ur_manipulator")
        d("tcp_link", "tcp")
        d("planning_frame", "world")
        d("scan_joints", [1.2, -2.0, -2.2, -2.0, -1.6, -1.57])
        d("velocity_scaling", 0.3)
        d("cartesian_velocity_scaling", 0.1)
        d("carry_velocity_scaling", 0.12)
        d("carry_cartesian_scaling", 0.12)
        d("transit_height", 0.60)
        d("transit_back", 0.08)
        d("planning_time", 5.0)
        d("grasp_approach_distance", 0.20)
        d("lift_height", 0.02)
        d("min_tcp_clearance", 0.055)
        d("squeeze", 0.006)
        d("gripper_half_gap", 0.044)
        d("gripper_stroke", 0.044)
        d("place_approach_distance", 0.15)
        d("place_drop", 0.003)
        d("add_scene", True)
        p = lambda k: self.get_parameter(k).value  # noqa: E731

        self.layout = load_layout(p("layout_file"))
        self.cfg = {
            "items": self.layout["items"],
            "table": self.layout["table"],
            "grasp": dict(approach_distance=p("grasp_approach_distance"), lift_height=p("lift_height"),
                          min_tcp_clearance=p("min_tcp_clearance"), squeeze=p("squeeze"),
                          half_gap=p("gripper_half_gap"), stroke=p("gripper_stroke")),
            "place": dict(approach_distance=p("place_approach_distance"), place_drop=p("place_drop")),
            "transit": dict(height=p("transit_height"), back=p("transit_back")),
        }
        self.moveit = MoveItClient(self, p("group_name"), p("tcp_link"), p("planning_frame"),
                                   p("velocity_scaling"), p("cartesian_velocity_scaling"), p("planning_time"))
        self.gripper = GripperClient(self, stroke=p("gripper_stroke"))
        self.robot = RosRobot(self, self.moveit, self.gripper, list(p("scan_joints")),
                              p("carry_velocity_scaling"), p("carry_cartesian_scaling"))

        self.orders = queue.Queue()
        self.slots_used = 0
        self.order_counter = 0
        self.status_pub = self.create_publisher(OrderStatus, "/order_status", 10)
        self.create_subscription(Order, "/order", self._on_order, 10)
        self.create_service(Trigger, "/reset_delivery_table", self._on_reset)
        self.create_service(Trigger, "/reset_scene", self._on_reset_scene)
        self.set_pose = self.create_client(SetEntityPose, f"/world/{self.layout['world_name']}/set_pose")
        self.get_logger().info("order_executive waiting for MoveIt, controllers and detector ...")

    # -- ROS callbacks (never block) ------------------------------------------------------
    def _on_order(self, msg):
        self.order_counter += 1
        oid = msg.order_id or f"order_{self.order_counter}"
        self.get_logger().info(f"received {oid}: {list(msg.items)}")
        self._publish(oid, "QUEUED", message=f"items: {list(msg.items)}")
        self.orders.put((oid, list(msg.items)))

    def _on_reset(self, _req, res):
        self.slots_used = 0
        res.success, res.message = True, "delivery table slots reset (clear the items in the simulator first)"
        return res

    def _on_reset_scene(self, _req, res):
        """Queued like an order, so it runs after any order already in progress."""
        if not self.set_pose.service_is_ready():
            res.success, res.message = False, "Gazebo set_pose bridge is not available (launch with reset_scene:=true)"
            return res
        self.orders.put((RESET, None))
        res.success, res.message = True, "scene reset queued: items return to the shelf, delivery slots are freed"
        return res

    def reset_scene(self):
        """Park the arm, put every item back on its shelf slot and free the delivery slots."""
        self.get_logger().info("[reset] arm to scan pose, items back on the shelf")
        self.robot.go_scan()
        sh = self.layout["shelf"]
        for name, it in self.layout["items"].items():
            req = SetEntityPose.Request()
            req.entity.name, req.entity.type = name, Entity.MODEL
            req.pose.position.x, req.pose.position.y = float(it["xy"][0]), float(it["xy"][1])
            req.pose.position.z = float(sh["board_tops"][it["board"]] + it["size"][2] / 2 + 0.003)
            req.pose.orientation.w = 1.0
            wait_future(self.set_pose.call_async(req), timeout=10.0)
        time.sleep(1.5)  # let the items settle before the next detection
        self.slots_used = 0
        self._publish("reset", "DONE", message="items restored, delivery slots free")
        self.get_logger().info("[reset] done - ready for the next order")

    def _publish(self, oid, state, result=None, message=""):
        s = OrderStatus()
        s.order_id, s.state, s.message = oid, state, message
        if result:
            s.current_item, s.picked, s.failed = result.current_item, result.picked, result.failed
        self.status_pub.publish(s)

    # -- main loop (own thread, not an executor callback) ----------------------------------
    def wait_for_system(self):
        self.get_logger().info("waiting for MoveIt / gripper controller ...")
        if not (self.moveit.wait_ready() and self.gripper.wait_ready()):
            raise RuntimeError("MoveIt or the gripper controller did not come up")
        if not self.robot.detect_client.wait_for_service(timeout_sec=60.0):
            raise RuntimeError("/detect_items service not available")
        if self.get_parameter("add_scene").value:
            boxes = dict(cell_collision_boxes(self.layout))
            boxes.update(camera_keepout_boxes(self.layout))
            ok = self.moveit.add_boxes(boxes)
            self.get_logger().info(f"planning scene (shelf + table) {'added' if ok else 'FAILED'}")
        self.get_logger().info("ready - publish an Order on /order")

    def process(self, oid, items):
        slots_total = len(self.layout["table"]["slots_xy"])
        result = OrderResult()
        known = []
        for name in items:
            if name not in self.layout["items"]:
                result.failed.append(name)
                result.messages.append(f"unknown item '{name}'")
            else:
                known.append(name)
        free = slots_total - self.slots_used
        todo, skipped = known[:free], known[free:]
        for name in skipped:
            result.failed.append(name)
            result.messages.append(f"no free slot on the delivery table for '{name}'")

        if not todo:
            self._publish(oid, "FAILED", result, "; ".join(result.messages) or "nothing to do")
            return
        tree = OrderTreeBuilder(self.robot, self.cfg, result,
                                lambda: self.slots_used + len(result.picked)).build(oid, todo)
        tree.setup()
        self._publish(oid, "RUNNING", result)
        last_tip = None
        while rclpy.ok():
            tree.tick()
            tip = tree.tip()
            if tip is not None and tip.name != last_tip:
                last_tip = tip.name
                self.get_logger().info(f"[{oid}] {tip.name}")
                self._publish(oid, "RUNNING", result, message=f"{result.current_item}: {tip.name}")
            if tree.root.status != Status.RUNNING:
                break
            time.sleep(0.05)
        self.get_logger().info("\n" + py_trees.display.unicode_tree(tree.root, show_status=True))
        self.slots_used += len(result.picked)
        if tree.root.status != Status.SUCCESS:
            state = "FAILED"
        elif result.failed:
            state = "PARTIAL" if result.picked else "FAILED"
        else:
            state = "DONE"
        self._publish(oid, state, result, "; ".join(result.messages))
        self.get_logger().info(f"[{oid}] {state}: picked={result.picked} failed={result.failed}")

    def run(self):
        self.wait_for_system()
        while rclpy.ok():
            try:
                oid, items = self.orders.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if oid == RESET:
                    self.reset_scene()
                else:
                    self.process(oid, items)
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"[{oid}] unexpected error: {e}")
                self._publish(oid, "FAILED", message=str(e))


def main():
    rclpy.init()
    node = OrderExecutive()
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
