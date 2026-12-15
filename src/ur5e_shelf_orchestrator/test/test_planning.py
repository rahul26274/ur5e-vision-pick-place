import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ur5e_shelf_orchestrator.planning import (R_PICK, plan_grasp, plan_place, quat_to_rot,  # noqa: E402
                                              rot_to_quat)

LAYOUT = yaml.safe_load((pathlib.Path(__file__).resolve().parents[2] /
                         "ur5e_shelf_description/config/shelf_layout.yaml").read_text())


def test_quat_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_rot(*q)
        q2 = rot_to_quat(R)
        assert np.allclose(R, quat_to_rot(*q2), atol=1e-9)


def test_pick_orientation_points_into_shelf():
    assert np.allclose(R_PICK @ [0, 0, 1], [1, 0, 0])      # tool z -> +x
    assert np.allclose(R_PICK @ [1, 0, 0], [0, 0, -1])     # tool x -> down


def test_grasp_clears_board_and_pregrasp_is_in_front():
    sh = LAYOUT["shelf"]
    for name, it in LAYOUT["items"].items():
        top = sh["board_tops"][it["board"]]
        c = [it["xy"][0], it["xy"][1], top + it["size"][2] / 2]
        g = plan_grasp(c, it)
        assert g.grasp[2, 3] >= top + 0.04 - 1e-9
        assert g.pregrasp[0, 3] < sh["center"][0] - sh["size"][0] / 2 + 0.02   # outside shelf front
        assert 0 <= g.close_displacement <= 0.044


def test_place_puts_item_on_table_upright_and_inside_slot():
    table = LAYOUT["table"]
    for name, it in LAYOUT["items"].items():
        top = LAYOUT["shelf"]["board_tops"][it["board"]]
        c = [it["xy"][0], it["xy"][1], top + it["size"][2] / 2]
        g = plan_grasp(c, it)
        for slot in range(len(table["slots_xy"])):
            p = plan_place(g, it, table, slot)
            item_T = p.place @ g.T_tool_item                       # where the item ends up
            assert np.allclose(item_T[:2, 3], table["slots_xy"][slot], atol=1e-9)
            assert abs(item_T[2, 3] - (table["top"] + it["size"][2] / 2)) < 0.005
            assert np.allclose(item_T[:3, 2], [0, 0, 1], atol=1e-9)   # still upright
            assert np.allclose(p.place[:3, 2], [0, 1, 0], atol=1e-4)  # tool points +y (place_yaw = pi/2)
            assert p.preplace[1, 3] < p.place[1, 3]                   # approaches from the robot side


def test_transit_keeps_the_tool_vertical_and_clears_the_table():
    from ur5e_shelf_orchestrator.planning import plan_transit
    table = LAYOUT["table"]
    for name, it in LAYOUT["items"].items():
        top = LAYOUT["shelf"]["board_tops"][it["board"]]
        g = plan_grasp([it["xy"][0], it["xy"][1], top + it["size"][2] / 2], it)
        p = plan_place(g, it, table, 2)
        wps = plan_transit(g.retreat, p.preplace, height=0.60, back=0.08)
        assert len(wps) == 8
        for T in wps:
            assert np.allclose(T[:3, 0] @ [0, 0, -1], 1.0, atol=1e-6), "tool x must point down"
        assert wps[1][2, 3] >= wps[-2][2, 3] >= 0.60           # descends gradually, never below 0.60
        assert wps[0][0, 3] < g.retreat[0, 3]                  # first pulled out of the shelf
        assert np.allclose(wps[-1], p.preplace)
