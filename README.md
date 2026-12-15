# UR5e Vision-Guided Pick-and-Place in Simulation

A UR5e arm in Gazebo picks items from a retail shelf on request. An order published on
`/order` triggers: **perceive** (fixed RGB-D camera + YOLO) → **plan** (MoveIt 2) →
**pick** (parallel-jaw gripper) → **place** (delivery table), orchestrated by a py_trees
behaviour tree.

**Demo video** (below, about 2 min 20 s): one order, `['yellow_bottle','green_can','red_cube']`, picked from
both shelves and placed upright on the delivery table. A full-quality copy (37 MB, download only) is in
[docs/demo_video.mp4](docs/demo_video.mp4). Report: [docs/REPORT.pdf](docs/REPORT.pdf) ([Markdown source](docs/REPORT.md)).



https://github.com/user-attachments/assets/ff0acdca-55c5-4e39-b909-347367b2b327



Target: Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, 8–16 GB RAM, no GPU required.

```
 /order ──► order_executive (py_trees) ──► /detect_items ──► item_detector (YOLO + depth)
                 │                                                ▲  /camera/{image,depth_image,camera_info}
                 ├──► MoveIt 2 move_group (OMPL + Cartesian)      │
                 └──► gripper_controller (JTC)                 Gazebo (UR5e, shelf, items, RGB-D camera)
```

## Packages

| Package | Role |
|---|---|
| `ur5e_shelf_description` | UR5e + pedestal + gripper + camera xacro, Gazebo world generator, controllers, **`shelf_layout.yaml` (single source of truth)** |
| `ur5e_shelf_moveit_config` | SRDF (group ends at the gripper TCP), kinematics, OMPL, `move_group` launch |
| `ur5e_shelf_perception` | Detector node, depth→pose maths, self-labelled dataset collector, YOLO training |
| `ur5e_shelf_orchestrator` | Behaviour tree, grasp/place planning, MoveIt + gripper clients, `/order` executive |
| `ur5e_pick_place_interfaces` | `Order`, `OrderStatus`, `ItemPose` messages, `DetectItems` service |
| `ur5e_shelf_bringup` | `sim.launch.py`, `bringup.launch.py` |

## 1. Install

```bash
sudo apt update
sudo apt install -y ros-jazzy-ur ros-jazzy-ur-simulation-gz ros-jazzy-moveit \
  ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-py-trees \
  ros-jazzy-ros-gz-interfaces python3-opencv python3-colcon-common-extensions
# if ros-jazzy-ur-simulation-gz is not available, build it from source:
#   https://github.com/UniversalRobots/Universal_Robots_ROS2_GZ_Simulation (branch jazzy)

mkdir -p ~/ur5e_ws && cd ~/ur5e_ws && cp -r <this repo>/src .
rosdep install --from-paths src --ignore-src -r -y
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

YOLO (only needed for the trained detector; the colour baseline needs nothing extra):

```bash
pip install --user --break-system-packages "numpy<2" ultralytics \
    --extra-index-url https://download.pytorch.org/whl/cpu
```
(`numpy<2` keeps ROS's own compiled packages happy. On a fresh Ubuntu / WSL install `pip` itself may be missing: `sudo apt install python3-pip`.)

## 2. Run

```bash
ros2 launch ur5e_shelf_bringup bringup.launch.py            # Gazebo + RViz + MoveIt + perception + orchestrator
# no GPU / slow machine:  ros2 launch ur5e_shelf_bringup bringup.launch.py gazebo_gui:=false

# place an order (one or more items)
ros2 topic pub --once /order ur5e_pick_place_interfaces/msg/Order "{items: ['red_cube', 'green_can']}"
ros2 topic echo /order_status
```
Items: `red_cube`, `green_can`, `blue_box` (lower shelf), `yellow_bottle` (upper shelf).
Picked items land on the delivery table (3 slots). To run another order without restarting the simulation, call
`ros2 service call /reset_scene std_srvs/srv/Trigger`: the arm goes to the scan pose, every item is put back on
its shelf slot and the slots are freed (it is queued behind a running order). `/reset_delivery_table` only frees
the slots, for use after you reset the world yourself.
Detections are drawn on `/perception/debug_image` (view with `rqt_image_view`).

Without trained weights the detector automatically falls back to an HSV colour baseline
(`backend:=color`), so the full pipeline works before you train anything.

## 3. Train the perception model

```bash
# terminal 1: simulation with the set_pose bridge, no MoveIt
ros2 launch ur5e_shelf_bringup sim.launch.py dataset_mode:=true with_moveit:=false launch_rviz:=false gazebo_gui:=false
# terminal 2: randomise items, render, auto-label (300 images)
ros2 run ur5e_shelf_perception dataset_collector --ros-args -p use_sim_time:=true \
     -p output_dir:=~/shelf_dataset -p num_samples:=300
# terminal 3: fine-tune YOLOv8n on CPU (~tens of minutes) -> ~/shelf_models/best.pt
ros2 run ur5e_shelf_perception train_yolo --data ~/shelf_dataset --epochs 12
```
Then run `bringup.launch.py backend:=yolo`. Labels come for free: item geometry is known, so
each 3-D box is projected through the camera model; occluded or cropped samples are rejected.

## 4. Tests that need neither ROS nor Gazebo

```bash
pip install numpy pyyaml opencv-python-headless py_trees pytest
scripts/run_offline_tests.sh
```
Covers: reachability + camera visibility of every pose (`tools/check_geometry.py`), depth→world
pose recovery against a numpy ray-caster, colour detector, grasp/place geometry, the behaviour tree
with a mock robot (success path and recovery), and that the MoveIt scene equals the Gazebo world.

## 5. Verified behaviour

Run live on Ubuntu 24.04 (WSL2, no GPU, YOLO backend): the order `['yellow_bottle','green_can','red_cube']`
(upper and lower shelf) ends in `DONE` with all three items on the delivery table, in 2 min 30 s to 3 min with
no planning retries. Over twelve runs on fresh simulations with the final settings it finished `DONE` 11 times and
`PARTIAL` once, with one more run leaving the bottle lying down: about 5 in 6 runs are clean, not every run. The red
cube alone was picked 5 of 5 times, and a two-order sequence with `/reset_scene` in between finished `DONE` twice
(small samples; see docs/REPORT.md section 7 for the numbers, the fixes that got there and the open points).

Placed items stay on the table, which has 3 slots: call `/reset_scene` (or restart the simulation) between orders.
Always stop an old launch completely first (`pkill -9 -f "gz sim"`), a leftover Gazebo server makes the
controller spawners fail with "more than one action server".

## 6. Changing the cell

Edit `ur5e_shelf_description/config/shelf_layout.yaml` (shelf, table, camera, items), then
`python3 src/ur5e_shelf_description/scripts/generate_world.py` and rebuild. The URDF, MoveIt
scene, perception and orchestrator all read the same file. The stowed "scan" pose exists in
four places that must agree: `ur5e_shelf.urdf.xacro` (spawn pose), `ur5e_shelf.srdf.xacro`,
`orchestrator.yaml` and the default in `order_executive.py`. The stow pose is deliberately on the same
IK branch as the picking poses (arm panned to the delivery table, elbow as when picking); a stow pose on
another branch makes every pick begin with a half-turn elbow flip.

## Design notes and known limitations

See [docs/REPORT.md](docs/REPORT.md). In short: 5-DoF grasp (position + fixed horizontal
orientation, no yaw estimation); the gripper is a primitive-geometry parallel jaw instead of the
RG6 meshes (closed linkage + mimic joints do not simulate reliably in Gazebo); grasp quality
depends on Gazebo contact tuning (friction/kp/kd in `parallel_gripper.xacro`, `generate_world.py`).
