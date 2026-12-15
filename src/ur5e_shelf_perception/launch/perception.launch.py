from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import os


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("ur5e_shelf_perception"), "config", "perception.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="auto", description="auto | yolo | color"),
        DeclareLaunchArgument("weights", default_value="~/shelf_models/best.pt"),
        Node(
            package="ur5e_shelf_perception",
            executable="detector_node",
            name="item_detector",
            output="screen",
            parameters=[cfg, {"backend": LaunchConfiguration("backend"),
                              "weights": LaunchConfiguration("weights")}],
        ),
    ])
