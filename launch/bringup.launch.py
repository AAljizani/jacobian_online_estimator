# Copyright 2026 Abdullah Aljizani
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.


"""
Start everything: the joint interface, ArUco pose, estimator, and controller.

All four nodes read their settings from config/params.yaml (the installed copy), so the
measured marker sizes, gate settings and limits are the same every run. Two launch arguments:

    ros2 launch jacobian_online_estimator bringup.launch.py estimator:=kalman
    ros2 launch jacobian_online_estimator bringup.launch.py params_file:=/path/to/other.yaml

estimator overrides the one in the params file, so a trial order can switch between Broyden
and Kalman without editing the file. Whatever is used gets recorded by the logger.
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import yaml


def nodes(context):
    params = LaunchConfiguration('params_file').perform(context)
    estimator = LaunchConfiguration('estimator').perform(context)
    if estimator not in ('', 'broyden', 'kalman', 'model'):
        raise ValueError(f"estimator has to be broyden, kalman or model, got '{estimator}'")
    # The override has to be written under the node's own name. A plain dict here would end up
    # under /** in a temporary file, and ROS lets the node's own section in params.yaml win over
    # /**, so the override was ignored (found on the arm 2026-12-05)
    override = []
    if estimator:
        f = tempfile.NamedTemporaryFile('w', prefix='observo_estimator_', suffix='.yaml',
                                        delete=False)
        yaml.safe_dump({'jacobian_estimator_node': {'ros__parameters': {'estimator': estimator}}},
                       f)
        f.close()
        override = [f.name]
    # servo loads are off in params.yaml, the reach limit test turns them on with load_rate_hz:=5.
    # smooth_time_s:=0 brings back the old jump to every goal, for the before and after test
    joint_params = {k: float(v) for k in ('load_rate_hz', 'smooth_time_s')
                    if (v := LaunchConfiguration(k).perform(context))}
    joint_override = []
    if joint_params:
        f = tempfile.NamedTemporaryFile('w', prefix='observo_joint_', suffix='.yaml',
                                        delete=False)
        yaml.safe_dump({'joint_interface_node': {'ros__parameters': joint_params}}, f)
        f.close()
        joint_override = [f.name]

    # a second file whose values win over params_file, for example config/params_demo.yaml for
    # the live demo. Empty means none
    extra_file = LaunchConfiguration('extra_params_file').perform(context)
    extra_params = [os.path.abspath(extra_file)] if extra_file else []

    def node(executable, extra=()):
        return Node(package='jacobian_online_estimator', executable=executable,
                    name=executable, parameters=[params, *extra_params, *extra],
                    output='screen')

    return [node('joint_interface_node', joint_override),
            node('aruco_pose_node'),
            node('jacobian_estimator_node', override),
            node('visual_servo_controller_node')]


def generate_launch_description():
    default_params = os.path.join(
        get_package_share_directory('jacobian_online_estimator'), 'config', 'params.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_params,
                              description='parameter file for all nodes'),
        DeclareLaunchArgument('extra_params_file', default_value='',
                              description='parameter file that wins over params_file, for '
                              'example config/params_demo.yaml. Empty means none'),
        DeclareLaunchArgument('estimator', default_value='',
                              description='broyden or kalman, empty keeps the params file'),
        DeclareLaunchArgument('smooth_time_s', default_value='',
                              description='goal slide time in s, empty keeps the params file'),
        DeclareLaunchArgument('load_rate_hz', default_value='',
                              description='servo load reads per second, empty keeps the '
                              'params file (off)'),
        OpaqueFunction(function=nodes),
    ])
