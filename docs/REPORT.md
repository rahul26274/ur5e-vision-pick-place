# Report: UR5e Vision-Guided Pick-and-Place in Simulation

## 1. What was built

A ROS 2 Jazzy system in which a UR5e arm in Gazebo Harmonic fulfils orders published on `/order`:
it locates the requested items on a shelf with a fixed RGB-D camera and a trained YOLO model,
plans with MoveIt 2, grasps with a parallel-jaw gripper and places the items on a delivery table.

| Milestone | Delivered |
|---|---|
| 1. UR5e, shelf with items, MoveIt 2, launch files | Official `ur_simulation_gz` launch re-used with our description, world and controllers; own MoveIt config package; two-level shelf with four items and a delivery table |
| 2. Camera + perception model | Gazebo `rgbd_camera` bridged to ROS 2; self-labelling dataset generator; YOLOv8n training; depth back-projection to a 3-D item pose in the robot frame |
| 3. Orchestration | py_trees behaviour tree, one tree per order, with per-item recovery |
| 3. Gripper | Two-finger parallel-jaw gripper in the URDF, actuated through a `JointTrajectoryController` |

## 2. Architecture

```
/order ─► order_executive ──► /detect_items ─► item_detector ◄── /camera/{image,depth_image,camera_info} ◄─ Gazebo rgbd_camera
             │  (py_trees)                       (YOLO | HSV)          TF: world ← camera_optical_frame
             ├─► /move_action, /compute_cartesian_path, /execute_trajectory ─► MoveIt 2 ─► scaled_joint_trajectory_controller
             └─► /gripper_controller/follow_joint_trajectory
/order_status ◄─ order_executive
```

ROS interfaces (package `ur5e_pick_place_interfaces`):
`Order{order_id, items[]}` on `/order`; `OrderStatus{order_id, state, current_item, picked[], failed[], message}`
on `/order_status`; `DetectItems.srv{item_names[]} → {success, message, ItemPose[]}`; `Trigger /reset_delivery_table` (frees the slots only) and `Trigger /reset_scene` (arm to scan, items back on the shelf, slots freed).

Design principles:

* **One source of truth** (`shelf_layout.yaml`): shelf, table, camera, item sizes/colours/poses. The Gazebo SDF
  is generated from it, the URDF reads it, MoveIt's scene and the perception use it. A test asserts that the
  MoveIt collision scene equals the SDF.
* **Reuse, don't fork**: the UR launch file, controllers config and MoveIt YAMLs come from the official packages;
  only the description, world and gripper controller are ours.
* **Separation of concerns**: perception only returns item poses; the orchestrator owns sequencing; geometry
  (`planning.py`, `geometry3d.py`) is pure numpy and tested without ROS; the robot is reached through a small
  port (`go_scan, move_pose, cartesian, open/close_gripper, detect`) so the tree runs against a mock.

## 3. Simulation

* UR5e on a 0.4 m pedestal, yawed by π so robot-forward is world +x; shelf front 0.55 m ahead.
  Boards at z = 0.35 and 0.85 m, side walls and back wall. Delivery table to the robot's left (+y), centred at
  (0.20, 0.76), 0.48 x 0.24 m, three slots side by side at y = 0.76 (x = 0.34, 0.20, 0.06). It is narrow and set
  out so that the forearm never touches it while the tool points along +y.
* The cell is dressed as a store aisle by `generate_world.py`, with visual-only models (no collision, so physics,
  planning and depth are unaffected): tiled floor with grout lines, four room walls with a skirting stripe, a
  floor safety square round the robot cell, steel corner posts, kick plate and white price-tag rails on the shelf
  (with grey tags), and outlined drop-off slots plus edge trim on the delivery table. The decor is deliberately
  neutral (grey / white): red, green, blue and yellow appear only on the four items, so the colour baseline and
  the YOLO detector are not distracted. The real-time factor is 1.0 with and without it.
* Reachability and camera visibility were checked offline (`tools/check_geometry.py`): all grasp, pre-grasp and
  place poses have IK solutions, every item projects inside the image, and the line of sight to the lower board
  clears the upper board by 5–9 cm.
* The fixed camera hangs from an overhead boom behind the robot (visual + collision, also in MoveIt), pitched
  57° down; the arm waits in a stowed "scan" pose at the side (panned 1.2 rad towards the delivery table, tool
  pointing +y) so the shelf is unobstructed during detection. The pose uses the same IK branch as the picking
  poses, so no pick starts with an elbow flip. In MoveIt only, a thin keep-out slab just under the camera
  (z 1.30-1.38 m) keeps planned paths a hand's width clear of the camera body.

## 4. Gripper

A primitive-geometry parallel-jaw gripper (palm + two prismatic fingers, 88 mm opening, 80 mm tall finger pads, TCP frame 105 mm from the
flange) attached at `tool0`. The RG6 model suggested in the brief is a closed four-bar linkage with six mimic
joints; Gazebo cannot close kinematic loops, so a faithful RG6 either drifts or explodes. The primitive gripper
keeps the function (parallel jaws, similar size) and is robust. `gz_ros2_control` turns position commands into proportional velocity
set-points (verified in its source), so a finger blocked by the item keeps pushing; the joint effort limit (40 N) is
bounds the squeeze force (raised from 40 N to 80 N after the small cube slipped out during the carry). Finger
travel is computed per item from its known width (+6 mm squeeze). Friction coefficients are 2.0 on the fingers,
1.5 on items.

## 5. Perception

**Data.** `dataset_collector` randomises every item (present with p = 0.85, random board, position, ±0.5 rad
yaw) through Gazebo's `set_pose` service, waits for the items to settle and saves an RGB frame. Labels are
computed, not drawn: the known item geometry is projected through the camera intrinsics and TF extrinsics to a
YOLO box. Samples with an item cropped by the image border or occluded (checked against the depth image) are
discarded, so labels are clean.

**Model.** YOLOv8n fine-tuned on CPU (241 train / 59 val images, 12 epochs, about 30 minutes), flips disabled (left/right matters), class names tied to the
layout file. A training-free HSV colour detector is provided as baseline and fallback (`backend: auto`).

**From box to 6-D pose.** The robot needs a pose, not a box.
1. Back-project the depth pixels inside the box into the camera frame with the intrinsics, transform to `world`
   with TF.
2. Items rest on boards of known height and have known heights, so their top face must lie at
   `z = board_top + item_height`. Points on that plane (±6 mm) are the top face; this also rejects board edges,
   the back wall and neighbours that fall inside a loose box.
3. The top-face centroid gives (x, y); z is the item centre from the board height. Orientation is assumed
   upright and axis-aligned (5-DoF grasp).

A numpy ray-caster test (a synthetic depth camera with the real extrinsics) recovers all four items to
2.3 mm mean 3-D error, including with boxes padded by 8 px. An earlier version that used only the central part
of the box was biased by 14 mm for the tall can; the test exposed it and the board-plane constraint fixed it.

## 6. Orchestration

One behaviour tree per order (items are only known at run time):

```
Order[id]  Sequence
├─ OpenGripper
├─ Fulfil[item]  Selector ── Item[item]: ToScan, OpenGripper, Detect+PlanGrasp, Pregrasp, Approach, Grasp, Lift,
│                                          Retreat, CheckHeld, ToPlace, StillHeld, Place, Release, Withdraw, MarkPicked
│                          └─ Recover[item]: MarkFailed, OpenGripper, ToScan
└─ ToScan
```
Leaves run the blocking ROS call on a worker thread and return RUNNING, so ticking never blocks. Free-space
moves use OMPL through the `MoveGroup` action with the shelf and table in the planning scene; the short straight
approach/lift/retreat/place segments use `compute_cartesian_path`. Pick: horizontal approach (tool z → +x).
The pick IK is seeded with a fixed "arm forward, elbow as when picking" configuration (a second seed for the upper
board), so the solver always lands on the branch that leaves room for the carry; the solver's own choice from the
stow pose sometimes picked a branch whose pan joint ran out of range.

The carry from shelf to table is one Cartesian path (`plan_transit`): pull the item out of the shelf, rise to
at least 0.60 m (the pick height for the upper board), sweep round the robot base on an arc while the tool yaw
turns from +x to +y with the pan joint, then descend to the pre-place pose. The item only ever rotates about the
vertical axis, so it stays upright; the arm keeps nearly the same shape and only the pan joint moves. A jump
threshold rejects IK branch flips (a joint-space jump flung the cube out of the gripper), and the carry runs at
0.07 velocity scaling. A failed item (not detected, unreachable, motion failure) is recorded, the
gripper opened and the arm returned to scan; the order continues and ends `DONE`, `PARTIAL` or `FAILED`.

## 7. Verification status

**Run live** (Ubuntu 24.04 under WSL2, ROS 2 Jazzy, Gazebo Harmonic, software rendering, no GPU, `gazebo_gui:=false`):

* One launch file starts everything; the camera publishes at ~8 Hz.
* **Trained detector:** YOLOv8n on 300 auto-labelled simulator images (241 train / 59 val): mAP50 = 1.000,
  mAP50-95 = 0.974 on the validation split (weights and log in `models/`). Validation images come from the same
  simulator and camera, so this measures the in-simulation task, not generalisation.
  Detected 3-D positions are within about 1 cm of ground truth, with the colour baseline and with YOLO.
* **End to end with the YOLO backend:** the order `['yellow_bottle','green_can','red_cube']` finished `DONE`
  (upper and lower shelf); all three items stand upright on the three delivery slots, the order took about
  2 min 15 s and the log shows no planning retries and no failed step. A second fresh run with the final
  configuration, `['blue_box','yellow_bottle']`, also finished `DONE` (about 93 s). Together the two runs cover all
  four items and both shelves. Earlier runs with the colour baseline fulfilled all four items in one- and
  two-item orders (before the carry was redesigned). The configuration was tuned over a series of runs.
* **Repeatability.** Measured with the `/reset_scene` service (items back on the shelf, no simulator restart).
  With the carry at 0.12 velocity scaling the three-item order finished `DONE` 3 of 3 times, but the red cube
  alone, ordered by itself, was dropped in the carry in 4 of 8 attempts (it leaves the gripper near the end of the
  arc, where the tool yaw finishes turning). Raising the squeeze to 12 mm made it worse (0 of 5, the cube was
  ejected). Slowing the carry to 0.07 fixed it: the cube alone was picked and placed 5 of 5 times, and then,
  with the final configuration, the three-item order finished `DONE` 3 of 3 times on freshly started simulations
  (147 s, 147 s, 173 s, no failed step, no planning retry). The bottle and can stayed upright in every run (tilt
  measure 1.00). The red cube's tilt measure dipped to about 0.0 while moving in two of those three runs: a cube
  looks the same when turned 90 degrees, so it may have been rotated onto another face during the pick; the
  final orientation was not inspected. A two-order sequence on one simulation
  (`['yellow_bottle','green_can']`, `/reset_scene`, `['red_cube','blue_box']`) finished `DONE` and `DONE`.
  After the decor was added (same code, detection unchanged) nine more three-item runs on fresh simulations gave
  eight `DONE` and one `PARTIAL` (the green can was lost in the carry); in one of the eight `DONE` runs the bottle
  ended lying on its side on the table, which the order status does not report. The bottle and can stayed upright
  (tilt measure >= 0.99) in the other runs. Over all twelve runs at the final carry speed that is 11 `DONE`, 1
  `PARTIAL`, and 2 runs with a problem (one fallen item, one lost item), i.e. roughly 80-90 % clean runs, not 100 %.
  The cube's tilt measure often reads about 0 in these runs; a cube is symmetric, so that most likely means it was
  turned onto another face, which cannot be told apart by that measure.
  These are small samples, not statistical success rates.
* An item that is no longer on the shelf is reported as failed while the rest of the order continues.
* Offline: all 8 unit tests pass with the final code (`pytest` in `ur5e_shelf_orchestrator`: grasp, place and transit
  geometry, and the behaviour tree against a mock robot, including the 8-waypoint carry), and
  `tools/check_geometry.py` reports every pose reachable with the final layout.

Problems found in the live runs, and what fixed them:

| Symptom | Cause | Fix |
|---|---|---|
| Pregrasp / ToPlace planning failed or flailed, knocking items over | a 2 mm / 0.01 rad sampled pose goal is rarely solved by KDL | `MoveItClient.move_to_pose` solves collision-aware IK (`/compute_ik`) and plans to the joint goal; if OMPL cannot reach that configuration it tries IK solutions from random seeds (up to 6), the sampled pose goal is the last resort |
| Arm hit the camera support on the way to the stow pose | mast stood in the arm's swing radius | mast moved to x = -1.10 m (`shelf_layout.yaml`) |
| Long swings aborted with `PATH_TOLERANCE_VIOLATED` | pan joint lagged by 0.2 rad, the controller limit | path tolerance 0.5 rad, goal tolerance unchanged |
| Occasional `INVALID_MOTION_PLAN` after planning | OMPL path valid, time-parameterised path touches the boom | up to 5 planning attempts per move |
| Palm scraped the shelf board | 80 mm tall finger pads (hold tall items better) | `min_tcp_clearance` 0.055 m |
| Can dropped in transit, order still reported it as picked | no grasp verification | `CheckHeld` / `StillHeld` leaves compare the finger positions with the commanded closing (an empty gripper closes fully) |
| Bottle placed lying down, even upside down | joint-space carry between very different IK solutions let the wrist roll | Cartesian carry that only yaws about the vertical (`plan_transit`) |
| Arm swung a full half-turn before every pick | stow pose on a different IK branch (elbow flipped) than the picking poses; the solver also picked a backward pan branch | stow pose on the picking branch; pick IK seeded with the forward configuration |
| Arm passed very close to the camera | no collision shape on the camera link, nothing keeping paths away | collision box on `camera_link`, thin keep-out slab under it, joint limits that remove wrapped branches |
| Carry failed at 18-60 % feasibility | straight chord to the table passes near the shoulder axis; table too close to the arm; lift joint ran past a limit on the upper board | arc carry round the base, narrower and further table, shoulder lift limit -3.6 rad, wrist_1 +-4.5 rad |
| Red cube thrown out of the gripper at the start of the carry | small item, weak grip, fast carry | squeeze 6 mm, finger effort 80 N, carry slowed to 0.12 and then 0.07 velocity scaling (the cube alone was still dropped in 4 of 8 attempts at 0.12, 0 of 5 at 0.07; a 12 mm squeeze ejected it) |
| Second order needed a restarted simulation | placed items stay on the table, nothing put them back | `/reset_scene` service: arm to scan, items teleported back to their shelf slots through Gazebo `set_pose`, slots freed |
| `Place` hung until timeout | forearm touched the delivery table | table made narrower and moved to y = 0.76 |
| Carry took longer than the execution timeout | slow carry, 120 s result timeout | 600 s timeout for the carry only |

**Demo video:** `docs/demo_video.mp4` (screen recording of the Gazebo window during the three-item order above).
**Not done:** the runs behind the table above were headless; only the video run had the Gazebo window open. Success is not guaranteed per attempt
(a drop is reported as a failed item, not hidden). If a carry fails, the gripper opens where the arm is and the item
falls; a recovery that puts it back is not implemented. Placed items stay on the table (3 slots) until
`/reset_scene` is called (or the simulation is restarted).
## 8. Limitations and future work

* Grasp is 5-DoF; estimating item yaw (e.g. `minAreaRect` on the top-face points) and rotating the gripper about
  its approach axis would handle rotated items.
* Items are assumed upright; items resting on their side are not handled.
* Detection is evaluated by pose error in simulation only; no sim-to-real domain randomisation (lighting, textures).
* Held items are not attached to the planning scene; Cartesian segments next to the shelf ignore collisions.
* Gazebo contact is the main source of grasp variability; a detachable-joint "magic grasp" fallback could be added
  for demo robustness.

## 9. Reproducing

See `README.md` (install, run, dataset, training, tests). Demo video: launch `bringup.launch.py`, publish
`{items: ['red_cube', 'yellow_bottle', 'green_can']}` on `/order`, and screen-record Gazebo, RViz and
`rqt_image_view /perception/debug_image`.
