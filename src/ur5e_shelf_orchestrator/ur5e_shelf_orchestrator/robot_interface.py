"""Thin blocking wrappers around the MoveIt 2 and controller ROS interfaces.

All methods block the calling thread (they are run on a worker thread by the behaviour tree)
while the node is spun by an executor in another thread, so we poll futures instead of
calling spin_until_future_complete.
"""
import random
import time

import numpy as np
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (CollisionObject, Constraints, JointConstraint, MoveItErrorCodes,
                             OrientationConstraint, PlanningScene, PositionConstraint)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectoryPoint

from .planning import rot_to_quat

UR_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def wait_future(fut, timeout=60.0):
    t_end = time.monotonic() + timeout
    while not fut.done():
        if time.monotonic() > t_end:
            raise TimeoutError("timed out waiting for ROS response")
        time.sleep(0.01)
    return fut.result()


def pose_msg(T) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, T[:3, 3])
    q = rot_to_quat(T[:3, :3])
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)
    return p


class MoveItClient:
    def __init__(self, node, group="ur_manipulator", tcp="tcp", frame="world",
                 velocity_scaling=0.3, cartesian_scaling=0.1, planning_time=5.0):
        self.node, self.group, self.tcp, self.frame = node, group, tcp, frame
        self.vel, self.cart_vel, self.planning_time = velocity_scaling, cartesian_scaling, planning_time
        self._move = ActionClient(node, MoveGroup, "/move_action")
        self._exec = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
        self._cart = node.create_client(GetCartesianPath, "/compute_cartesian_path")
        self._scene = node.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self._ik_srv = node.create_client(GetPositionIK, "/compute_ik")
        self.max_joint_travel = 3.0          # reject IK solutions that swing any joint further [rad]
        self._q = {}
        node.create_subscription(JointState, "/joint_states", self._on_js, 10)

    def _on_js(self, msg):
        for n, p in zip(msg.name, msg.position):
            if n in UR_JOINTS:
                self._q[n] = p

    def wait_ready(self, timeout=60.0):
        ok = (self._move.wait_for_server(timeout) and self._exec.wait_for_server(timeout)
              and self._cart.wait_for_service(timeout) and self._scene.wait_for_service(timeout)
              and self._ik_srv.wait_for_service(timeout))
        return ok

    # ---- constraints -------------------------------------------------------------------
    def _pose_goal(self, T):
        pos = PositionConstraint()
        pos.header.frame_id, pos.link_name = self.frame, self.tcp
        sphere = SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.002])
        pos.constraint_region.primitives.append(sphere)
        pos.constraint_region.primitive_poses.append(pose_msg(T))
        pos.weight = 1.0
        ori = OrientationConstraint()
        ori.header.frame_id, ori.link_name = self.frame, self.tcp
        ori.orientation = pose_msg(T).orientation
        ori.absolute_x_axis_tolerance = ori.absolute_y_axis_tolerance = ori.absolute_z_axis_tolerance = 0.01
        ori.weight = 1.0
        c = Constraints()
        c.position_constraints.append(pos)
        c.orientation_constraints.append(ori)
        return c

    @staticmethod
    def _joint_goal(names, values):
        c = Constraints()
        for n, v in zip(names, values):
            jc = JointConstraint(joint_name=n, position=float(v), tolerance_above=0.001,
                                 tolerance_below=0.001, weight=1.0)
            c.joint_constraints.append(jc)
        return c

    # ---- motion ------------------------------------------------------------------------
    def _plan_and_execute(self, goal_constraints, attempts=5, vel=None):
        last = None
        for _ in range(attempts):
            goal = MoveGroup.Goal()
            r = goal.request
            r.group_name = self.group
            r.pipeline_id = "ompl"
            r.num_planning_attempts = 10
            r.allowed_planning_time = self.planning_time
            r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = vel or self.vel
            r.goal_constraints.append(goal_constraints)
            goal.planning_options.plan_only = False
            goal.planning_options.planning_scene_diff.is_diff = True
            goal.planning_options.planning_scene_diff.robot_state.is_diff = True
            handle = wait_future(self._move.send_goal_async(goal))
            if not handle.accepted:
                last = "goal rejected"
                continue
            res = wait_future(handle.get_result_async(), timeout=120.0).result
            if res.error_code.val == MoveItErrorCodes.SUCCESS:
                return True
            last = f"MoveIt error code {res.error_code.val}"
            self.node.get_logger().warn(f"planning/execution failed ({last}), retrying")
        raise RuntimeError(f"move failed: {last}")

    # "arm forward, elbow up" configuration facing the shelf. Seeding the IK with it keeps every
    # pick on the branch whose pan joint has ~2.5 rad of room each way for the carry to the table
    # (seeded from the stow pose the solver picked a pan=+2.2 branch that ran out of range).
    FORWARD_SEED = (-0.16, -2.45, -1.67, -2.15, -1.73, -1.57)
    HIGH_SEED = (0.44, -1.32, -1.68, 3.0, -1.13, -1.57)     # upper board (TCP z > 0.7)

    def _ik(self, T, tries=3, random_seed=False, seed=None):
        """Collision-aware IK for the TCP pose. The seed is the current joint state, or a random
        configuration when `random_seed` (gives a different IK branch). Returns
        {joint: value} or None. Planning to a joint goal is far more reliable than
        sampling a tight 6-D pose goal (KDL often fails to hit a 2 mm / 0.01 rad region)."""
        for _ in range(tries):
            req = GetPositionIK.Request()
            r = req.ik_request
            r.group_name, r.ik_link_name, r.avoid_collisions = self.group, self.tcp, True
            r.timeout = Duration(sec=0, nanosec=300_000_000)
            if random_seed:
                r.robot_state.joint_state.name = list(UR_JOINTS)
                r.robot_state.joint_state.position = [random.uniform(-np.pi, np.pi) for _ in UR_JOINTS]
            elif seed is not None:
                r.robot_state.joint_state.name = list(UR_JOINTS)
                r.robot_state.joint_state.position = [float(v) for v in seed]
            r.pose_stamped.header.frame_id = self.frame
            r.pose_stamped.pose = pose_msg(T)
            res = wait_future(self._ik_srv.call_async(req), timeout=10.0)
            if res.error_code.val == MoveItErrorCodes.SUCCESS:
                js = res.solution.joint_state
                sol = dict(zip(js.name, js.position))
                sol = {j: sol[j] for j in UR_JOINTS if j in sol}
                if seed is None and len(self._q) == len(UR_JOINTS):
                    travel = max(abs(sol[j] - self._q[j]) for j in UR_JOINTS)
                    if travel > self.max_joint_travel:
                        continue        # a different IK branch needing a huge swing: ask again
                return sol
        return None

    def _ik_best(self, T, samples=8):
        """IK solutions seeded around the forward configuration; keep the one furthest from the
        joint limits (smallest worst-case |q|), so the carry that follows has room to move."""
        # the upper board needs the elbow-up / wrist-up branch; lower targets the forward one
        base = np.array(self.HIGH_SEED if T[2, 3] > 0.70 else self.FORWARD_SEED)
        best, best_score = None, 1e9
        for i in range(samples):
            seed = base + (np.random.normal(0, 0.15, 6) if i else 0.0)
            sol = self._ik(T, tries=1, seed=seed)
            if sol is None:
                continue
            score = float(np.linalg.norm(np.array([sol[j] for j in UR_JOINTS]) - base))
            if score < best_score:                   # nearest to the intended branch
                best, best_score = sol, score
            if i == 0:
                break                                # a solution at the exact seed is the branch asked for
        return best

    def move_to_pose(self, T, vel=None, candidates=6):
        """Plan to the TCP pose through its IK solutions: first the one nearest the current state,
        then solutions from random seeds, so a goal configuration OMPL cannot reach (wrist or
        elbow branch) does not sink the whole motion."""
        last = None
        for k in range(candidates):
            sol = (self._ik_best(T) if k == 0 else self._ik(T, random_seed=k > 1))
            if sol is None:
                continue
            try:
                return self._plan_and_execute(self._joint_goal(list(sol), list(sol.values())),
                                              attempts=3 if k == 0 else 1, vel=vel)
            except RuntimeError as e:
                last = e
                self.node.get_logger().warn(f"IK candidate {k} could not be planned to: {e}")
        self.node.get_logger().warn(f"no plannable IK solution ({last}), trying a sampled pose goal")
        return self._plan_and_execute(self._pose_goal(T), attempts=2, vel=vel)

    def move_to_joints(self, names, values):
        return self._plan_and_execute(self._joint_goal(names, values))

    def cartesian(self, targets, min_fraction=0.98, vel=None, jump=0.0, timeout=120.0):
        """Straight-line (Cartesian) motion through the 4x4 target TCP poses."""
        req = GetCartesianPath.Request()
        req.header.frame_id = self.frame
        req.start_state.is_diff = True
        req.group_name, req.link_name = self.group, self.tcp
        req.waypoints = [pose_msg(T) for T in targets]
        req.max_step = 0.005
        req.jump_threshold = jump   # >0 rejects IK branch flips (a joint-space jump flings the item)
        # short, controlled moves next to the shelf: collisions with the shelf are ignored
        # on purpose (the item itself is not in the scene); free-space moves use OMPL.
        req.avoid_collisions = False
        req.max_velocity_scaling_factor = req.max_acceleration_scaling_factor = vel or self.cart_vel
        resp = wait_future(self._cart.call_async(req))
        if resp.fraction < min_fraction:
            pts = resp.solution.joint_trajectory.points
            if pts:
                import numpy as _np
                print(f"[CART-DIAG] start q={_np.round(pts[0].positions, 2)} "
                      f"end q={_np.round(pts[-1].positions, 2)} fraction={resp.fraction:.2f}", flush=True)
                print("[CART-DIAG] targets:", [_np.round(T[:3, 3], 2).tolist() for T in targets], flush=True)
            raise RuntimeError(f"Cartesian path only {resp.fraction:.0%} feasible")
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = resp.solution
        handle = wait_future(self._exec.send_goal_async(goal))
        if not handle.accepted:
            raise RuntimeError("trajectory execution rejected")
        res = wait_future(handle.get_result_async(), timeout=timeout).result
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f"Cartesian execution failed (code {res.error_code.val})")
        return True

    # ---- planning scene ----------------------------------------------------------------
    def add_boxes(self, boxes):
        """boxes: {id: (center_xyz, size_xyz)} in the planning frame."""
        scene = PlanningScene()
        scene.is_diff = True
        for name, (c, s) in boxes.items():
            co = CollisionObject()
            co.id, co.operation = name, CollisionObject.ADD
            co.header.frame_id = self.frame
            co.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in s]))
            p = Pose()
            p.position.x, p.position.y, p.position.z = map(float, c)
            p.orientation.w = 1.0
            co.primitive_poses.append(p)
            scene.world.collision_objects.append(co)
        req = ApplyPlanningScene.Request()
        req.scene = scene
        return wait_future(self._scene.call_async(req)).success


class GripperClient:
    def __init__(self, node, joints=("gripper_left_finger_joint", "gripper_right_finger_joint"),
                 action="/gripper_controller/follow_joint_trajectory", stroke=0.044):
        self.node, self.joints, self.stroke = node, list(joints), stroke
        self._ac = ActionClient(node, FollowJointTrajectory, action)
        self._fingers = {}
        node.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)

    def _on_joint_state(self, msg):
        for n, p in zip(msg.name, msg.position):
            if n in self.joints:
                self._fingers[n] = p

    def check_holding(self, commanded, margin=0.0012):
        """True if the fingers are still blocked short of the commanded closing travel, i.e. an item
        is between them. An empty gripper closes all the way to the command."""
        if len(self._fingers) < len(self.joints):
            return True                      # no feedback: do not fail the pick on missing data
        pos = sum(self._fingers[j] for j in self.joints) / len(self.joints)
        return pos < commanded - margin

    def wait_ready(self, timeout=60.0):
        return self._ac.wait_for_server(timeout)

    def move(self, displacement, duration=1.5, settle=0.5):
        """Drive both fingers to `displacement` metres of closing travel (0 = fully open).
        The goal result is deliberately ignored: a finger blocked by the item never reaches
        its target, which is exactly what a successful grasp looks like."""
        d = float(np.clip(displacement, 0.0, self.stroke))
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = self.joints
        pt = JointTrajectoryPoint(positions=[d, d])
        pt.time_from_start = Duration(sec=int(duration), nanosec=int((duration % 1) * 1e9))
        goal.trajectory.points.append(pt)
        handle = wait_future(self._ac.send_goal_async(goal))
        if not handle.accepted:
            raise RuntimeError("gripper goal rejected")
        wait_future(handle.get_result_async(), timeout=duration + 10.0)
        time.sleep(settle)
        return True

    def open(self):
        return self.move(0.0)

    def close(self, displacement):
        return self.move(displacement, duration=2.0, settle=0.8)
