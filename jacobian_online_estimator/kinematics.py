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
Forward kinematics of the SO-101 from its URDF. No ROS in here.

The arm joints are read from urdf/so101_new_calib.urdf (TheRobotStudio SO-ARM100, see
urdf/README.md). Each joint is its fixed origin from the URDF followed by a turn about the
joint axis:
    T = T_origin(1) R(axis1, q1) T_origin(2) R(axis2, q2) ... T_origin(5) R(axis5, q5)
which gives the pose of gripper_link (the link after wrist_roll) in base_link. Joint angles are
in radians, in the order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, and
go in as the servos report them. offsets are added to q first (zero offsets for now; the
kinematic calibration fits them).
"""

import os
import xml.etree.ElementTree as ET

from jacobian_online_estimator.pose_math import matrix_from_rotvec
import numpy as np

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
DEFAULT_URDF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'urdf', 'so101_new_calib.urdf')


def rpy_matrix(roll, pitch, yaw):
    """URDF rpy: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = (np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch),
                              np.cos(yaw), np.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


class Arm:
    """The 5 arm joints of the URDF: origins, axes and limits."""

    def __init__(self, urdf=DEFAULT_URDF):
        root = ET.parse(urdf).getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}
        self.origins, self.axes, self.limits = [], [], []
        child = 'base_link'
        for name in JOINTS:
            j = joints[name]
            if j.find('parent').get('link') != child:
                raise ValueError(f'{name} does not follow {child} in the URDF')
            child = j.find('child').get('link')
            o = j.find('origin')
            xyz = [float(v) for v in o.get('xyz', '0 0 0').split()]
            rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
            self.origins.append(transform(rpy_matrix(*rpy), xyz))
            a = np.array([float(v) for v in j.find('axis').get('xyz').split()])
            self.axes.append(a / np.linalg.norm(a))
            lim = j.find('limit')
            self.limits.append((float(lim.get('lower')), float(lim.get('upper'))))
        self.tip = child

    def frames(self, q, offsets=None):
        """Pose (4x4, base_link) of every joint frame before its turn, and of the tip."""
        q = np.asarray(q, float) + (0.0 if offsets is None else np.asarray(offsets, float))
        T = np.eye(4)
        out = []
        for orig, a, qi in zip(self.origins, self.axes, q):
            T = T @ orig
            out.append(T.copy())
            T = T @ transform(matrix_from_rotvec(a * qi))
        return out, T

    def fk(self, q, offsets=None):
        """Pose of the tip link (gripper_link) in base_link, 4x4."""
        return self.frames(q, offsets)[1]

    def jacobian(self, q, point=None, offsets=None):
        """
        Geometric Jacobian (6x5, base_link) of a point fixed to the tip link.

        Rows 1 to 3 are the point's velocity (m/rad), rows 4 to 6 the angular velocity of
        the tip (rad/rad). point is in tip coordinates (m), the tip origin if not given.
        """
        frames, T = self.frames(q, offsets)
        p = T[:3, 3] if point is None else (T @ np.append(np.asarray(point, float), 1.0))[:3]
        J = np.zeros((6, len(frames)))
        for i, (F, a) in enumerate(zip(frames, self.axes)):
            z = F[:3, :3] @ a
            J[:3, i] = np.cross(z, p - F[:3, 3])
            J[3:, i] = z
        return J
