#!/usr/bin/env bash
# Tests that need neither ROS nor Gazebo: geometry, perception maths, grasp planning, behaviour tree.
# Requires: pip install numpy pyyaml opencv-python-headless py_trees pytest
set -euo pipefail
cd "$(dirname "$0")/.."
python3 tools/check_geometry.py
python3 -m pytest src/ur5e_shelf_perception/test src/ur5e_shelf_orchestrator/test -q
