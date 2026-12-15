"""End-to-end test of the depth -> world pose maths using a numpy ray-caster as a fake camera.

Run: python3 -m pytest ur5e_shelf_perception/test -q   (no ROS needed)
"""
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ur5e_shelf_perception.geometry3d import (Intrinsics, bbox_from_points, deproject_bbox,  # noqa: E402
                                              estimate_item_center, item_surface_points,
                                              make_transform, project)

LAYOUT = pathlib.Path(__file__).resolve().parents[2] / "ur5e_shelf_description/config/shelf_layout.yaml"


def optical_to_world(layout):
    cam = layout["camera"]
    p = cam["pitch"]
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    R_opt = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # optical -> camera_link (x fwd)
    return make_transform(Ry @ R_opt, cam["xyz"])


def raycast_depth(T_wc, K, boxes):
    """Depth (z along optical axis) of a set of axis-aligned boxes [(min, max)], inf elsewhere."""
    v, u = np.mgrid[0:K.height, 0:K.width]
    dirs_c = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u, float)], -1)
    dirs_w = dirs_c @ T_wc[:3, :3].T
    o = T_wc[:3, 3]
    best = np.full(u.shape, np.inf)
    for lo, hi in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (lo - o) / dirs_w
            t2 = (hi - o) / dirs_w
        tmin = np.minimum(t1, t2).max(-1)
        tmax = np.maximum(t1, t2).min(-1)
        hit = (tmax >= np.maximum(tmin, 0))
        t = np.where(hit, np.maximum(tmin, 0), np.inf)
        best = np.minimum(best, t)  # ray parameter == optical depth because dirs_c has z = 1
    return best


def test_cube_pose_recovered():
    layout = yaml.safe_load(LAYOUT.read_text())
    cam = layout["camera"]
    K = Intrinsics(fx=cam["width"] / (2 * np.tan(cam["hfov"] / 2)), fy=cam["width"] / (2 * np.tan(cam["hfov"] / 2)),
                   cx=cam["width"] / 2, cy=cam["height"] / 2, width=cam["width"], height=cam["height"])
    T = optical_to_world(layout)
    sh = layout["shelf"]
    errs = []
    for name, it in layout["items"].items():
        z0 = sh["board_tops"][it["board"]]
        sx, sy, sz = it["size"]
        x, y = it["xy"]
        # cylinders are approximated by their bounding box here; the top-face centroid is identical
        item_box = (np.array([x - sx / 2, y - sy / 2, z0]), np.array([x + sx / 2, y + sy / 2, z0 + sz]))
        boards = [(np.array([sh["center"][0] - sh["size"][0] / 2, -sh["size"][1] / 2, top - sh["thickness"]]),
                   np.array([sh["center"][0] + sh["size"][0] / 2, sh["size"][1] / 2, top]))
                  for top in sh["board_tops"]]
        depth = raycast_depth(T, K, boards + [item_box])
        depth[~np.isfinite(depth)] = 0.0
        pts = item_surface_points((x, y), z0, it["size"], it["shape"])
        uv, _ = project(pts, T, K)
        bbox, inside = bbox_from_points(uv, K)
        assert inside > 0.95, f"{name} not fully in view"
        pad = 8  # a detector's box is never pixel-perfect
        bbox = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
        p_cam = deproject_bbox(depth.astype(np.float32), bbox, K)
        p_w = (T[:3, :3] @ p_cam.T).T + T[:3, 3]
        c, n, board = estimate_item_center(p_w, sz, sh["board_tops"])
        assert board == it["board"]
        assert c is not None and n > 10
        truth = np.array([x, y, z0 + sz / 2])
        errs.append(np.linalg.norm(c - truth))
        assert np.linalg.norm(c[:2] - truth[:2]) < 0.012, (name, c, truth)
        assert abs(c[2] - truth[2]) < 0.012, (name, c, truth)
    print("mean 3D error [mm]:", 1000 * np.mean(errs))
