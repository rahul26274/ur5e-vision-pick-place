"""Pure numpy geometry helpers for the perception pipeline (no ROS dependency)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_k(cls, k, width, height):
        """k: row-major 3x3 camera matrix (sensor_msgs/CameraInfo.k)."""
        return cls(fx=k[0], fy=k[4], cx=k[2], cy=k[5], width=width, height=height)


def quat_to_matrix(x, y, z, w):
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([[1 - yy - zz, xy - wz, xz + wy],
                     [xy + wz, 1 - xx - zz, yz - wx],
                     [xz - wy, yz + wx, 1 - xx - yy]])


def make_transform(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def project(points_world, T_world_cam, K: Intrinsics):
    """Project Nx3 world points. Returns (uv Nx2, depth N) using the optical-frame convention
    (z forward, x right, y down)."""
    T_cam_world = np.linalg.inv(T_world_cam)
    pc = (T_cam_world[:3, :3] @ points_world.T).T + T_cam_world[:3, 3]
    z = pc[:, 2]
    u = K.fx * pc[:, 0] / z + K.cx
    v = K.fy * pc[:, 1] / z + K.cy
    return np.stack([u, v], axis=1), z


def deproject_bbox(depth, bbox_xyxy, K: Intrinsics, central_fraction=1.0):
    """Back-project the valid depth pixels in the central part of a bounding box to the
    camera frame. Returns Nx3 points (camera optical frame)."""
    x1, y1, x2, y2 = bbox_xyxy
    cxb, cyb = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) / 2 * central_fraction, (y2 - y1) / 2 * central_fraction
    u0, u1 = int(max(0, np.floor(cxb - hw))), int(min(K.width, np.ceil(cxb + hw) + 1))
    v0, v1 = int(max(0, np.floor(cyb - hh))), int(min(K.height, np.ceil(cyb + hh) + 1))
    patch = depth[v0:v1, u0:u1]
    vs, us = np.mgrid[v0:v1, u0:u1]
    ok = np.isfinite(patch) & (patch > 0)
    z = patch[ok]
    u = us[ok]
    v = vs[ok]
    x = (u - K.cx) * z / K.fx
    y = (v - K.cy) * z / K.fy
    return np.stack([x, y, z], axis=1)


def estimate_item_center(points_world, item_height, board_tops, tol=0.006):
    """Estimate the centre of an upright item resting on one of the shelf boards.

    The camera looks down on the shelf, so the item's top face is its most reliable surface:
    its centroid gives the item's (x, y). Because items rest on boards of known height, the
    top face must lie at z = board_top + item_height; this also rejects everything else in a
    loose detector box (board edges, back wall, neighbours). The board with the most points
    on its expected top plane wins. Returns (xyz centre, n_top_points, board_index) or
    (None, 0, -1)."""
    if points_world is None or len(points_world) < 5:
        return None, 0, -1
    best_n, best_i, best_pts = 0, -1, None
    for i, top in enumerate(board_tops):
        sel = np.abs(points_world[:, 2] - (top + item_height)) <= tol
        n = int(sel.sum())
        if n > best_n:
            best_n, best_i, best_pts = n, i, points_world[sel]
    if best_n < 5:
        return None, 0, -1
    cx, cy = best_pts[:, 0].mean(), best_pts[:, 1].mean()
    return np.array([cx, cy, board_tops[best_i] + item_height / 2.0]), best_n, best_i


def item_surface_points(center_xy, z_bottom, size, shape, yaw=0.0, n=16):
    """Sample points on an upright item (for projecting it into the image)."""
    sx, sy, sz = size
    pts = []
    if shape == "box":
        for dx in (-sx / 2, sx / 2):
            for dy in (-sy / 2, sy / 2):
                for z in (0.0, sz):
                    pts.append((dx, dy, z))
    else:
        r = sx / 2
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            for z in (0.0, sz):
                pts.append((r * np.cos(a), r * np.sin(a), z))
    pts = np.array(pts)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    xy = pts[:, :2] @ R.T + np.asarray(center_xy)
    return np.column_stack([xy, pts[:, 2] + z_bottom])


def bbox_from_points(uv, K: Intrinsics):
    """Axis-aligned bbox (x1,y1,x2,y2) of projected points, plus the fraction of its area
    that lies inside the image."""
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    area = max(x2 - x1, 1e-6) * max(y2 - y1, 1e-6)
    cx1, cy1 = max(x1, 0), max(y1, 0)
    cx2, cy2 = min(x2, K.width - 1), min(y2, K.height - 1)
    inside = max(cx2 - cx1, 0) * max(cy2 - cy1, 0) / area
    return (cx1, cy1, cx2, cy2), inside


def to_yolo_label(class_id, bbox_xyxy, K: Intrinsics):
    x1, y1, x2, y2 = bbox_xyxy
    return (f"{class_id} {(x1 + x2) / 2 / K.width:.6f} {(y1 + y2) / 2 / K.height:.6f} "
            f"{(x2 - x1) / K.width:.6f} {(y2 - y1) / K.height:.6f}")
