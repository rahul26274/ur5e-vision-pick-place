"""Gazebo world + UR5e + gripper + camera bridge (+ MoveIt).

Re-uses the official ur_simulation_gz launch file (ros_gz_sim, controller spawners,
robot_state_publisher, /clock bridge) and only swaps in our description, world and controllers.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory("ur5e_shelf_description")
    ur_sim = get_package_share_directory("ur_simulation_gz")
    moveit_cfg = get_package_share_directory("ur5e_shelf_moveit_config")

    gazebo_gui = LaunchConfiguration("gazebo_gui")
    launch_rviz = LaunchConfiguration("launch_rviz")
    with_moveit = LaunchConfiguration("with_moveit")
    dataset_mode = LaunchConfiguration("dataset_mode")
    reset_scene = LaunchConfiguration("reset_scene")

    ur_control = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(ur_sim, "launch", "ur_sim_control.launch.py")),
        launch_arguments={
            "ur_type": "ur5e",
            "safety_limits": "true",
            "description_file": os.path.join(desc, "urdf", "ur5e_shelf.urdf.xacro"),
            "controllers_file": os.path.join(desc, "config", "controllers.yaml"),
            "world_file": os.path.join(desc, "worlds", "retail_shelf.sdf"),
            "gazebo_gui": gazebo_gui,
            "launch_rviz": "false",
        }.items(),
    )

    gripper_controller = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["gripper_controller", "-c", "/controller_manager",
                   "--controller-manager-timeout", "120"],
        output="screen",
    )

    camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="camera_bridge",
        arguments=[
            "/camera/image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
            "/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ],
        output="screen",
    )

    # Lets the dataset generator and the /reset_scene service teleport the items through Gazebo.
    set_pose_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="set_pose_bridge",
        arguments=["/world/retail_shelf/set_pose@ros_gz_interfaces/srv/SetEntityPose"],
        condition=IfCondition(PythonExpression(
            ["'", dataset_mode, "' == 'true' or '", reset_scene, "' == 'true'"])),
        output="screen",
    )

    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(moveit_cfg, "launch", "moveit.launch.py")),
        launch_arguments={"use_sim_time": "true", "launch_rviz": launch_rviz}.items(),
        condition=IfCondition(with_moveit),
    )

    return LaunchDescription([
        DeclareLaunchArgument("gazebo_gui", default_value="true"),
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("with_moveit", default_value="true"),
        DeclareLaunchArgument("dataset_mode", default_value="false",
                              description="Bridge Gazebo's set_pose service for dataset generation"),
        DeclareLaunchArgument("reset_scene", default_value="true",
                              description="Bridge set_pose so /reset_scene can put the items back on the shelf"),
        ur_control,
        gripper_controller,
        camera_bridge,
        set_pose_bridge,
        moveit,
    ])
