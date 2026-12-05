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
A fake arm as a ROS node, for the tests that run the real nodes.

It follows joint_commands with a short lag (no deadband or backlash) and publishes
joint_states, gripper_pose and gripper_pose_quality from the made up arm in arm_model.py, the
same way joint_interface_node and aruco_pose_node do.
"""
import time

from arm_model import fk
from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.pose_math import quat_from_matrix
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, Header

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


class FakeArm(Node):
    def __init__(self, q0, tau=0.05):
        super().__init__('fake_arm')
        self.q, self.goal, self.tau = q0.copy(), q0.copy(), tau
        self.marker_on, self.commands, self.k = True, 0, 0
        self.joints_on = True  # False: stop publishing joint states, like a dead driver
        self.sag = np.zeros(len(q0))  # how far each joint stays short of its goal (gravity)
        # play between the servo shaft and the link (rad, total): the link (what the marker
        # shows) only follows once the shaft has taken up the play. joint_states is the shaft
        self.play = np.zeros(len(q0))
        self.link = q0.copy()
        self.js = self.create_publisher(JointState, 'joint_states', 100)
        self.pose = self.create_publisher(PoseStamped, 'gripper_pose', 100)
        self.qual = self.create_publisher(Float64MultiArray, 'gripper_pose_quality', 100)
        self.create_subscription(JointState, 'joint_commands', self.on_cmd, 100)
        self.create_timer(0.01, self.step)

    def on_cmd(self, msg):
        self.commands += 1
        for n, v in zip(msg.name, msg.position):
            self.goal[NAMES.index(n)] = v

    def step(self):
        self.q += (self.goal - self.sag - self.q) * min(1.0, 0.01 / self.tau)
        self.link = np.clip(self.link, self.q - self.play / 2, self.q + self.play / 2)
        now = self.get_clock().now()
        stamp = now.to_msg()
        t = stamp.sec + 1e-9 * stamp.nanosec
        if self.k % 2 == 0 and self.joints_on:
            self.js.publish(JointState(header=Header(stamp=stamp), name=NAMES,
                                       position=[float(v) for v in self.q]))
        self.k += 1
        if not self.marker_on:
            self.qual.publish(Float64MultiArray(data=[t, float('nan'), float('nan')]))
            return
        p, R = fk(self.link)
        m = PoseStamped()
        m.header.stamp = stamp
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        o = quat_from_matrix(R)
        (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
         m.pose.orientation.w) = (float(v) for v in o)
        self.pose.publish(m)
        self.qual.publish(Float64MultiArray(data=[t, 0.2, 0.1, 1.0]))


def send_target(io, q):
    p, R = fk(q)
    m = PoseStamped()
    m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
    o = quat_from_matrix(R)
    (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
     m.pose.orientation.w) = (float(v) for v in o)
    io.target_pub.publish(m)
    time.sleep(0.2)
