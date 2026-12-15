import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("ur5e_shelf_orchestrator"), "config", "orchestrator.yaml")
    return LaunchDescription([
        Node(package="ur5e_shelf_orchestrator", executable="order_executive",
             name="order_executive", output="screen", parameters=[cfg]),
    ])
