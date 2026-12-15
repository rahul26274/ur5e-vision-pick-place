"""Grasp and place pose planning (pure numpy, no ROS).

Conventions: all poses are 4x4 matrices of the gripper TCP in the `world` frame.
The TCP z axis points out of the gripper (forward), y is the finger-opening axis and x points
down when the gripper is horizontal.

* Picking from the shelf uses a horizontal approach: tool z -> world +x.
* The item keeps its orientation relative to the gripper, so placing yaws the gripper about
  the vertical axis only (item stays upright) and approaches the delivery table sideways.
"""
from dataclasses import dataclass

import numpy as np


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


R_PICK = rot_y(np.pi / 2)          # tool z -> world +x, tool y -> world +y, tool x -> world -z


def T_from(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rot_to_quat(R):
    """Rotation matrix -> (x, y, z, w)."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1.0)
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def quat_to_rot(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class GraspPlan:
    pregrasp: np.ndarray
    grasp: np.ndarray
    lift: np.ndarray
    retreat: np.ndarray
    T_tool_item: np.ndarray       # item centre expressed in the TCP frame while grasped
    close_displacement: float     # finger travel [m] to command when closing


@dataclass
class PlacePlan:
    preplace: np.ndarray
    place: np.ndarray
    slot_xy: tuple


def plan_grasp(item_center, item_cfg, *, approach_distance=0.20, lift_height=0.02,
               min_tcp_clearance=0.055, squeeze=0.003, half_gap=0.044, stroke=0.044) -> GraspPlan:
    """Horizontal grasp at the detected item centre.

    The TCP is raised above the item centre when needed so that the bulky gripper palm
    clears the shelf board the item stands on (min_tcp_clearance above the item's base)."""
    cx, cy, cz = item_center
    height = item_cfg["size"][2]
    width = item_cfg["size"][1]
    base_z = cz - height / 2
    tcp_z = max(cz, base_z + min_tcp_clearance)
    grasp = T_from(R_PICK, [cx, cy, tcp_z])
    back = R_PICK[:, 2] * approach_distance
    pregrasp = T_from(R_PICK, grasp[:3, 3] - back)
    lift = T_from(R_PICK, grasp[:3, 3] + [0, 0, lift_height])
    retreat = T_from(R_PICK, pregrasp[:3, 3] + [0, 0, lift_height])
    T_world_item = T_from(np.eye(3), [cx, cy, cz])
    T_tool_item = np.linalg.inv(grasp) @ T_world_item
    d = float(np.clip(half_gap - width / 2 + squeeze, 0.0, stroke))
    return GraspPlan(pregrasp, grasp, lift, retreat, T_tool_item, d)


def plan_place(grasp: GraspPlan, item_cfg, table, slot_index, *, approach_distance=0.15,
               place_drop=0.003) -> PlacePlan:
    """Place the grasped item upright at a slot on the delivery table."""
    sx, sy = table["slots_xy"][slot_index]
    yaw = table["place_yaw"]
    height = item_cfg["size"][2]
    item_target = T_from(rot_z(yaw), [sx, sy, table["top"] + height / 2 + place_drop])
    place = item_target @ np.linalg.inv(grasp.T_tool_item)       # TCP pose that puts the item there
    back = place[:3, 2] * approach_distance
    preplace = place.copy()
    preplace[:3, 3] = place[:3, 3] - back + [0, 0, 0.01]
    return PlacePlan(preplace, place, (sx, sy))


def plan_transit(retreat, preplace, *, height=0.60, back=0.08, min_radius=0.62):
    """Cartesian waypoints that carry a held item from the shelf to the pre-place pose.

    The tool x axis points down at both ends (pick and place differ only by a yaw about the
    vertical), so interpolating the orientation between them is a pure rotation about the
    vertical: the item stays upright the whole way, whatever the joints do. Planning the carry
    in joint space instead lets the wrist roll through arbitrary tool orientations, which tipped
    and even inverted held bottles.

    back    - first pull the item straight out of the shelf by this much more
    height  - TCP height of the horizontal leg; clears items already on the table (top 0.42 m)
              with the item hanging up to 0.06 m below the TCP
    """
    a = retreat.copy()
    a[:3, 3] = retreat[:3, 3] - retreat[:3, 2] * back          # out of the shelf
    b = a.copy()
    height = max(height, float(retreat[2, 3]))     # never dive from the upper board: lift/elbow run out of range
    b[2, 3] = height                                         # up / down to the transit height
    c = preplace.copy()
    c[2, 3] = height                                           # over the table, place yaw
    height_end = float(c[2, 3])
    # Sweep round the robot base on an arc instead of the straight chord: the chord passes close
    # to the shoulder axis where the arm has no tidy IK branch (Cartesian path died at ~60%).
    import math
    ra, rc = math.hypot(b[0, 3], b[1, 3]), math.hypot(c[0, 3], c[1, 3])
    ta, tc = math.atan2(b[1, 3], b[0, 3]), math.atan2(c[1, 3], c[0, 3])
    # the tool yaw turns with the arm: the held item only ever rotates about the vertical, and the
    # arm keeps almost the same shape (only the pan joint moves) instead of reaching sideways.
    yaw_b = math.atan2(b[1, 0], b[0, 0])
    dyaw = math.atan2(c[1, 0], c[0, 0]) - yaw_b
    dyaw = (dyaw + math.pi) % (2 * math.pi) - math.pi
    mid = []
    for k in range(1, 5):
        s = k / 5.0
        r = max(ra + (rc - ra) * s, min_radius)
        th = ta + (tc - ta) * s
        w = b.copy()
        cz, sz = math.cos(s * dyaw), math.sin(s * dyaw)
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        w[:3, :3] = Rz @ b[:3, :3]
        w[0, 3], w[1, 3] = r * math.cos(th), r * math.sin(th)
        w[2, 3] = height + (height_end - height) * s     # come down gradually along the arc
        mid.append(w)
    return [a, b, *mid, c, preplace.copy()]                    # then down to the pre-place pose
