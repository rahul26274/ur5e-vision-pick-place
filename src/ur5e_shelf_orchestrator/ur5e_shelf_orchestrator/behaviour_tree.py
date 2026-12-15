"""py_trees behaviour tree for fulfilling one order.

A fresh tree is built for every order (items are only known at run time):

  Order[id]                           Sequence
  ├── OpenGripper
  ├── Fulfil[red_cube]                Selector   - recover from any failure of the item sequence
  │   ├── Item[red_cube]              Sequence
  │   │   ├── ToScan  OpenGripper  Detect  PlanGrasp
  │   │   ├── Pregrasp  Approach  Grasp  Lift  Retreat  CheckHeld
  │   │   └── ToPlace (slow)  StillHeld  Place  Release  Withdraw  MarkPicked
  │   └── Recover[red_cube]           Sequence   - MarkFailed, OpenGripper, ToScan
  ├── Fulfil[...] ...
  └── ToScan

Leaf behaviours (`Action`) run a blocking robot call on a worker thread and report RUNNING
until it finishes, so ticking never blocks. Data flows between leaves through the py_trees
blackboard (keys `grasp` and `place`).

The robot is reached through a small `RobotPort` duck-typed interface, which makes the tree
testable without ROS (see test/test_behaviour_tree.py).
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import py_trees
from py_trees.common import Access, Status

from .planning import plan_grasp, plan_place, plan_transit


@dataclass
class OrderResult:
    picked: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    current_item: str = ""


class Action(py_trees.behaviour.Behaviour):
    """Run `fn()` on a worker thread. SUCCESS if it returns anything but False, FAILURE if it
    returns False or raises."""

    _pool = ThreadPoolExecutor(max_workers=1)

    def __init__(self, name: str, fn: Callable[[], Optional[bool]]):
        super().__init__(name)
        self.fn = fn
        self._future = None

    def initialise(self):
        self._future = self._pool.submit(self.fn)

    def update(self):
        if not self._future.done():
            return Status.RUNNING
        try:
            ok = self._future.result()
        except Exception as e:  # noqa: BLE001 - any robot error is a behaviour failure
            self.feedback_message = f"{type(e).__name__}: {e}"
            self.logger.warning(self.feedback_message)
            print(f"[BT-FAIL] {self.name}: {self.feedback_message}", flush=True)
            return Status.FAILURE
        if ok is False:
            self.feedback_message = "returned False"
            return Status.FAILURE
        return Status.SUCCESS


class OrderTreeBuilder:
    """Builds the behaviour tree for an order.

    robot: object providing
        go_scan(), open_gripper(), close_gripper(displacement),
        move_pose(T), cartesian(list_of_T), detect(name) -> (x, y, z)
    cfg:   dict with layout ('items', 'table'), 'grasp' and 'place' parameter dicts
    """

    def __init__(self, robot, cfg: dict, result: OrderResult, next_slot: Callable[[], int]):
        self.robot, self.cfg, self.result, self.next_slot = robot, cfg, result, next_slot
        py_trees.blackboard.Blackboard.clear()
        self.bb = py_trees.blackboard.Client(name="order")
        for key in ("grasp", "place"):
            self.bb.register_key(key, access=Access.WRITE)

    # -- item sequence --------------------------------------------------------------------
    def _item_sequence(self, name):
        r, bb, cfg = self.robot, self.bb, self.cfg
        item_cfg = cfg["items"][name]

        def detect_and_plan():
            centre = r.detect(name)
            self.result.current_item = name
            bb.grasp = plan_grasp(centre, item_cfg, **cfg["grasp"])
            slot = self.next_slot()
            bb.place = plan_place(bb.grasp, item_cfg, cfg["table"], slot, **cfg["place"])
            return True

        def mark_picked():
            self.result.picked.append(name)
            return True

        return py_trees.composites.Sequence(f"Item[{name}]", memory=True, children=[
            Action("ToScan", r.go_scan),
            Action("OpenGripper", r.open_gripper),
            Action("Detect+PlanGrasp", detect_and_plan),
            Action("Pregrasp", lambda: r.move_pose(bb.grasp.pregrasp)),
            Action("Approach", lambda: r.cartesian([bb.grasp.grasp])),
            Action("Grasp", lambda: r.close_gripper(bb.grasp.close_displacement)),
            Action("Lift", lambda: r.cartesian([bb.grasp.lift])),
            Action("Retreat", lambda: r.cartesian([bb.grasp.retreat])),
            Action("CheckHeld", lambda: r.check_holding(bb.grasp.close_displacement)),
            Action("ToPlace", lambda: r.carry_path(plan_transit(bb.grasp.retreat, bb.place.preplace,
                                                               **cfg.get("transit", {})))),
            Action("StillHeld", lambda: r.check_holding(bb.grasp.close_displacement)),
            Action("Place", lambda: r.cartesian([bb.place.place])),
            Action("Release", r.open_gripper),
            Action("Withdraw", lambda: r.cartesian([bb.place.preplace])),
            Action("MarkPicked", mark_picked),
        ])

    def _recovery(self, name):
        def mark_failed():
            self.result.failed.append(name)
            return True

        return py_trees.composites.Sequence(f"Recover[{name}]", memory=True, children=[
            Action("MarkFailed", mark_failed),
            Action("OpenGripper", self.robot.open_gripper),
            Action("ToScan", self.robot.go_scan),
        ])

    # -- whole order ----------------------------------------------------------------------
    def build(self, order_id: str, items: list):
        children = [Action("OpenGripper", self.robot.open_gripper)]
        for name in items:
            children.append(py_trees.composites.Selector(
                f"Fulfil[{name}]", memory=True,
                children=[self._item_sequence(name), self._recovery(name)]))
        # parking the arm is best effort: every item has already been served at this point
        children.append(py_trees.composites.Selector("Park", memory=True, children=[
            Action("ToScan", self.robot.go_scan), py_trees.behaviours.Success("ParkSkipped")]))
        root = py_trees.composites.Sequence(f"Order[{order_id}]", memory=True, children=children)
        return py_trees.trees.BehaviourTree(root)
