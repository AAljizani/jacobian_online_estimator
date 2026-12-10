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


from setuptools import find_packages, setup

package_name = 'jacobian_online_estimator'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch',
            ['launch/bringup.launch.py', 'launch/joint_interface.launch.py']),
        ('share/' + package_name + '/config',
            ['config/params.yaml', 'config/params_demo.yaml', 'config/observo_follower.json',
             'config/camera_intrinsics.yaml', 'config/gripper_board.yaml',
             'config/calibrated_model.yaml']),
        ('share/' + package_name + '/urdf', ['urdf/so101_new_calib.urdf']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Abdullah Aljizani',
    maintainer_email='SchoolAljizani@gmail.com',
    description=('Online Jacobian estimation (Broyden / Kalman) for an uncalibrated robot arm '
                 'using a fixed eye-to-hand camera.'),
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'joint_interface_node = jacobian_online_estimator.joint_interface_node:main',
            'aruco_pose_node = jacobian_online_estimator.aruco_pose_node:main',
            'jacobian_estimator_node = jacobian_online_estimator.jacobian_estimator_node:main',
            'visual_servo_controller_node = '
            'jacobian_online_estimator.visual_servo_controller_node:main',
            'trial_logger = jacobian_online_estimator.trial_logger_node:main',
        ],
    },
)
