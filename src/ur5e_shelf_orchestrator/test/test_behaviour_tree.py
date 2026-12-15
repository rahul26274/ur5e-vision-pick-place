"""Offline test of the order behaviour tree with a mock robot (no ROS, no simulator)."""
import pathlib
import sys
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import py_trees  # noqa: E402
from py_trees.common import Status  # noqa: E402
from ur5e_shelf_orchestrator.behaviour_tree import OrderResult, OrderTreeBuilder  # noqa: E402

LAYOUT = yaml.safe_load((pathlib.Path(__file__).resolve().parents[2] /
                         "ur5e_shelf_description/config/shelf_layout.yaml").read_text())
CFG = {"items": LAYOUT["items"], "table": LAYOUT["table"], "grasp": {}, "place": {}}


class MockRobot:
    def __init__(self, fail_detect=()):
        self.log, self.fail_detect = [], set(fail_detect)

    def go_scan(self):
        self.log.append("scan")

    def open_gripper(self):
        self.log.append("open")

    def close_gripper(self, d):
        self.log.append(f"close {d:.3f}")

    def move_pose(self, T):
        self.log.append("move")

    def carry_pose(self, T):
        self.log.append("move")

    def carry_path(self, targets):
        assert len(targets) == 8
        self.log.append("move")

    def check_holding(self, d):
        self.log.append("held")

    def cartesian(self, targets):
        self.log.append("cart")

    def detect(self, name):
        if name in self.fail_detect:
            raise RuntimeError(f"{name} not found")
        it = LAYOUT["items"][name]
        z0 = LAYOUT["shelf"]["board_tops"][it["board"]]
        return (it["xy"][0], it["xy"][1], z0 + it["size"][2] / 2)


def run(robot, items):
    res, slots = OrderResult(), iter(range(10))
    tree = OrderTreeBuilder(robot, CFG, res, lambda: next(slots)).build("t", items)
    tree.setup()
    t_end = time.time() + 10
    while time.time() < t_end:
        tree.tick()
        if tree.root.status != Status.RUNNING:
            break
        time.sleep(0.002)
    return tree, res


def test_two_item_order_succeeds():
    robot = MockRobot()
    tree, res = run(robot, ["red_cube", "yellow_bottle"])
    assert tree.root.status == Status.SUCCESS
    assert res.picked == ["red_cube", "yellow_bottle"] and res.failed == []
    assert robot.log.count("cart") == 2 * 5 and robot.log.count("move") == 2 * 2
    assert sum(e.startswith("close") for e in robot.log) == 2


def test_missing_item_is_recovered_and_order_continues():
    robot = MockRobot(fail_detect={"green_can"})
    tree, res = run(robot, ["green_can", "blue_box"])
    assert tree.root.status == Status.SUCCESS            # recovery keeps the order going
    assert res.failed == ["green_can"] and res.picked == ["blue_box"]
    print(py_trees.display.unicode_tree(tree.root, show_status=True))
