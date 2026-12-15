"""Everything: simulation, MoveIt, perception and the order executive.

    ros2 launch ur5e_shelf_bringup bringup.launch.py
    ros2 topic pub --once /order ur5e_pick_place_interfaces/msg/Order "{items: ['red_cube']}"
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    here = get_package_share_directory("ur5e_shelf_bringup")
    perception = get_package_share_directory("ur5e_shelf_perception")
    orchestrator = get_package_share_directory("ur5e_shelf_orchestrator")

    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(here, "launch", "sim.launch.py")),
        launch_arguments={"gazebo_gui": LaunchConfiguration("gazebo_gui"),
                          "launch_rviz": LaunchConfiguration("launch_rviz"),
                          "with_moveit": "true"}.items())
    perception_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(perception, "launch", "perception.launch.py")),
        launch_arguments={"backend": LaunchConfiguration("backend"),
                          "weights": LaunchConfiguration("weights")}.items())
    orchestrator_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(orchestrator, "launch", "orchestrator.launch.py")))

    return LaunchDescription([
        DeclareLaunchArgument("gazebo_gui", default_value="true"),
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("backend", default_value="auto", description="auto | yolo | color"),
        DeclareLaunchArgument("weights", default_value="~/shelf_models/best.pt"),
        sim,
        perception_launch,
        orchestrator_launch,
    ])
