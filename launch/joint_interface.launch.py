"""
Starts only the joint interface node, with the settings in config/params.yaml.

Use this for hardware checks while the other nodes are still stubs:

    ros2 launch jacobian_online_estimator joint_interface.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params = os.path.join(
        get_package_share_directory('jacobian_online_estimator'), 'config', 'params.yaml')
    return LaunchDescription([
        Node(
            package='jacobian_online_estimator',
            executable='joint_interface_node',
            name='joint_interface_node',
            parameters=[params],
            output='screen',
        ),
    ])
