#!/usr/bin/env python3
"""Offline sanity check of the work-cell geometry (numpy + pyyaml only, no ROS needed).

1. Camera: projects every item into the fixed camera image and reports pixel position.
2. Reachability: damped-least-squares IK for the UR5e TCP at every grasp / place pose.

Usage: python3 tools/check_geometry.py [path/to/shelf_layout.yaml]
"""
import sys
import numpy as np
import yaml

LAYOUT = sys.argv[1] if len(sys.argv) > 1 else \
    "src/ur5e_shelf_description/config/shelf_layout.yaml"

# ----- UR5e DH (standard UR convention, base frame = UR "base") -----
D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
A = [0, -0.425, -0.3922, 0, 0, 0]
ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]
TCP_Z = 0.105          # tool0 -> tcp (see parallel_gripper.xacro)
LIMITS = np.pi * 2


def dh(a, alpha, d, th):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0, sa, ca, d],
                     [0, 0, 0, 1]])


def fk(q):
    T = np.eye(4)
    for i in range(6):
        T = T @ dh(A[i], ALPHA[i], D[i], q[i])
    return T @ trans_z(TCP_Z)


def trans_z(z):
    T = np.eye(4)
    T[2, 3] = z
    return T


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def pose_err(T, Tt):
    e_p = Tt[:3, 3] - T[:3, 3]
    Re = Tt[:3, :3] @ T[:3, :3].T
    e_r = 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return np.hstack([e_p, e_r])


def ik(Tt, seeds=60, rng=np.random.default_rng(0)):
    best = None
    for s in range(seeds):
        q = rng.uniform(-np.pi, np.pi, 6) if s else np.array([0, -1.57, 1.57, -1.57, -1.57, 0.0])
        for _ in range(200):
            T = fk(q)
            e = pose_err(T, Tt)
            if np.linalg.norm(e) < 1e-4:
                break
            J = np.zeros((6, 6))
            for j in range(6):
                dq = np.zeros(6)
                dq[j] = 1e-6
                J[:, j] = pose_err(T, fk(q + dq)) / 1e-6
            lam = 1e-3
            q = q + np.linalg.solve(J.T @ J + lam * np.eye(6), J.T @ e)
        if np.linalg.norm(pose_err(fk(q), Tt)) < 1e-3 and np.all(np.abs(q) < LIMITS):
            return q
        best = q
    return None


def main():
    L = yaml.safe_load(open(LAYOUT))
    ped_h = L["pedestal"]["size"][2]
    sh = L["shelf"]
    tb = L["table"]

    def to_base(p, R):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.array(p) - np.array([0, 0, ped_h])
        return T

    # ---- camera projection ----
    cam = L["camera"]
    pitch = cam["pitch"]
    R_wc = rot_y(pitch) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])  # optical frame -> world
    c = np.array(cam["xyz"])
    f = cam["width"] / (2 * np.tan(cam["hfov"] / 2))
    cx, cy = cam["width"] / 2, cam["height"] / 2
    print("== camera projection (u, v, depth) ==")
    for name, it in L["items"].items():
        z_bot = sh["board_tops"][it["board"]]
        p = np.array([it["xy"][0], it["xy"][1], z_bot + it["size"][2] / 2])
        pc = R_wc.T @ (p - c)
        u, v = f * pc[0] / pc[2] + cx, f * pc[1] / pc[2] + cy
        ok = 0 < u < cam["width"] and 0 < v < cam["height"]
        print(f"{name:14s} u={u:6.1f} v={v:6.1f} depth={pc[2]:.2f} m  {'OK' if ok else 'OUT OF VIEW'}")
    # occlusion of lower board by upper board front edge
    x_front = sh["center"][0] - sh["size"][0] / 2
    for name, it in L["items"].items():
        if it["board"] != 0:
            continue
        p = np.array([it["xy"][0], it["xy"][1], sh["board_tops"][0] + it["size"][2]])
        t = (x_front - c[0]) / (p[0] - c[0])
        z_ray = c[2] + t * (p[2] - c[2])
        gap = (sh["board_tops"][1] - sh["thickness"]) - z_ray
        print(f"{name:14s} line of sight clears upper board by {gap:+.3f} m")

    # ---- reachability ----
    print("== reachability (TCP poses) ==")
    R_pick = rot_y(np.pi / 2)
    tests = []
    for name, it in L["items"].items():
        z_bot = sh["board_tops"][it["board"]]
        cz = z_bot + it["size"][2] / 2
        tcp_z = max(cz, z_bot + 0.055)
        x, y = it["xy"]
        tests.append((f"{name} pregrasp", [x - 0.20, y, tcp_z], R_pick))
        tests.append((f"{name} grasp", [x, y, tcp_z], R_pick))
    R_place = rot_z(tb["place_yaw"]) @ R_pick
    d = np.array([np.cos(tb["place_yaw"]), np.sin(tb["place_yaw"]), 0])
    for i, (sx, sy) in enumerate(tb["slots_xy"]):
        z = tb["top"] + 0.03 + 0.015
        tests.append((f"slot{i} preplace", list(np.array([sx, sy, z]) - 0.15 * d), R_place))
        tests.append((f"slot{i} place", [sx, sy, z], R_place))
    bad = 0
    for label, p, R in tests:
        q = ik(to_base(p, R))
        print(f"{label:24s} {'reachable' if q is not None else 'NO IK SOLUTION'}")
        bad += q is None
    print("RESULT:", "all poses reachable" if not bad else f"{bad} pose(s) unreachable")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
