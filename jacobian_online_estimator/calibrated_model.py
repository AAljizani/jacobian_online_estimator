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
The calibrated model of the arm (DECISIONS.md, Dec 6): the URDF plus what the hand-eye fit found.

The model has three parts:
  X        camera from base_link (4x4, m), where the arm sits in front of the camera
  Y[id]    gripper_link to marker id (4x4, m), where each marker sits on the gripper
  offsets  joint zero offsets (rad), added to the servo readings before the URDF
With these, the pose of a marker in the camera frame at joint angles q is
    T = X FK(q + offsets) Y[id]
and J at any pose comes from the model instead of from test moves. jacobian() gives J in the
same form the estimators use: rows 1 to 3 are the marker's velocity in the camera frame
(m/rad), rows 4 to 6 are L times its angular velocity in the camera frame (m/rad).

No ROS in here. save() and load() use a yaml file, write_urdf() writes a URDF with the
offsets folded into the joint origins and fixed links for the camera and the markers, so the
model can be used by anything that reads URDF.
"""

import xml.etree.ElementTree as ET

from jacobian_online_estimator.kinematics import Arm, DEFAULT_URDF, JOINTS, rpy_matrix, transform
from jacobian_online_estimator.pose_math import matrix_from_rotvec
import numpy as np
import yaml


def rpy_from_matrix(R):
    """Inverse of kinematics.rpy_matrix, URDF rpy (roll, pitch, yaw) in rad."""
    R = np.asarray(R, float)
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    if np.hypot(R[0, 0], R[1, 0]) < 1e-12:
        # pitch is +-90 degrees, roll and yaw turn about the same axis, put it all in roll
        return np.array([np.arctan2(-R[1, 2], R[1, 1]), pitch, 0.0])
    return np.array([np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])])


def _matrix(rows):
    return np.array(rows, float).reshape(4, 4)


def _rows(T, digits=9):
    return [[round(float(v), digits) for v in row] for row in np.asarray(T)]


class CalibratedModel:
    """X, Y and joint offsets on top of the URDF arm."""

    def __init__(self, X, Y, offsets, L=0.05, urdf=DEFAULT_URDF):
        self.X = _matrix(X)
        self.Y = {int(k): _matrix(v) for k, v in Y.items()}
        self.offsets = np.asarray(offsets, float).reshape(5)
        self.L = float(L)
        self.urdf = urdf
        self.arm = Arm(urdf)

    @classmethod
    def from_solution(cls, path, urdf=DEFAULT_URDF):
        """Model from a hand-eye solution yaml (analysis/cube_solve.py or handeye_solve.py)."""
        with open(path) as f:
            sol = yaml.safe_load(f)
        return cls(sol['X_camera_from_base'], sol['Y_gripper_link_to_marker'],
                   np.radians(sol['offsets_deg']), sol.get('rotation_length_m', 0.05), urdf)

    @classmethod
    def load(cls, path, urdf=DEFAULT_URDF):
        """Model from a file written by save()."""
        with open(path) as f:
            d = yaml.safe_load(f)
        if list(d['joints']) != JOINTS:
            raise ValueError(f'{path}: joints are {d["joints"]}, expected {JOINTS}')
        return cls(d['X_camera_from_base'], d['Y_gripper_link_to_marker'], d['offsets_rad'],
                   d['rotation_length_m'], urdf)

    def to_dict(self):
        return {'joints': list(JOINTS),
                'rotation_length_m': self.L,
                'offsets_rad': [float(v) for v in self.offsets],
                'offsets_deg': [round(float(v), 6) for v in np.degrees(self.offsets)],
                'X_camera_from_base': _rows(self.X),
                'Y_gripper_link_to_marker': {k: _rows(v) for k, v in sorted(self.Y.items())}}

    def save(self, path, header=None, extra=None):
        """Write the model to a yaml file. header is a comment line, extra more keys."""
        d = self.to_dict()
        d.update(extra or {})
        with open(path, 'w') as f:
            if header:
                for line in header.splitlines():
                    f.write(f'# {line}\n')
            yaml.safe_dump(d, f, sort_keys=False, default_flow_style=None, width=100)

    def gripper_pose(self, q):
        """gripper_link in the camera frame (4x4) at servo angles q (rad)."""
        return self.X @ self.arm.fk(q, self.offsets)

    def marker_pose(self, q, marker=1):
        """Marker in the camera frame (4x4) at servo angles q (rad)."""
        return self.gripper_pose(q) @ self.Y[marker]

    def base_jacobian(self, q, marker=1):
        """Geometric J (6x5, base_link) of the marker origin, rows m/rad and rad/rad."""
        return self.arm.jacobian(q, point=self.Y[marker][:3, 3], offsets=self.offsets)

    def jacobian(self, q, marker=1):
        """J in the estimators' form (6x5, camera frame), rows dp and L dphi, all m/rad."""
        Jb = self.base_jacobian(q, marker)
        R = self.X[:3, :3]
        return np.vstack([R @ Jb[:3], self.L * (R @ Jb[3:])])

    def calibrated_origins(self):
        """URDF joint origins with the offsets folded in: T_origin R(axis, offset)."""
        return [T @ transform(matrix_from_rotvec(a * o))
                for T, a, o in zip(self.arm.origins, self.arm.axes, self.offsets)]

    def write_urdf(self, path, comment=None, camera_link='camera', marker_prefix='marker_'):
        """
        Write a URDF of the calibrated arm.

        It is the original URDF with two changes. The origin of each arm joint with a nonzero
        offset becomes T_origin R(axis, offset), so the servo angles go in as they are and the
        offsets are no longer needed. And fixed links are added: the camera (OpenCV optical
        frame, z out of the lens) under base_link, and one link per marker under gripper_link.
        Everything else, including the mesh paths, stays as it was.
        """
        tree = ET.parse(self.urdf, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
        root = tree.getroot()
        joints = {j.get('name'): j for j in root.findall('joint')}
        for name, T, off in zip(JOINTS, self.calibrated_origins(), self.offsets):
            if off == 0.0:
                continue
            o = joints[name].find('origin')
            o.set('xyz', ' '.join(repr(float(v)) for v in T[:3, 3]))
            o.set('rpy', ' '.join(repr(float(v)) for v in rpy_from_matrix(T[:3, :3])))
        fixed = [(camera_link, 'base_link', np.linalg.inv(self.X))]
        fixed += [(f'{marker_prefix}{k}', self.arm.tip, Y) for k, Y in sorted(self.Y.items())]
        for child, parent, T in fixed:
            ET.SubElement(root, 'link', {'name': child})
            j = ET.SubElement(root, 'joint', {'name': f'{parent}_to_{child}', 'type': 'fixed'})
            ET.SubElement(j, 'origin', {
                'xyz': ' '.join(repr(float(v)) for v in T[:3, 3]),
                'rpy': ' '.join(repr(float(v)) for v in rpy_from_matrix(T[:3, :3]))})
            ET.SubElement(j, 'parent', {'link': parent})
            ET.SubElement(j, 'child', {'link': child})
        if comment:
            if '--' in comment:
                raise ValueError('an XML comment cannot contain --')
            root.insert(0, ET.Comment(f' {comment} '))
        ET.indent(tree, space='  ')
        with open(self.urdf, encoding='utf-8') as f:
            text = f.read()
        # ElementTree keeps no comments outside <robot>, so the original header is copied over
        prolog = text[:text.index('<robot')]
        with open(path, 'w', encoding='utf-8') as f:
            f.write(prolog + ET.tostring(root, encoding='unicode') + '\n')


def fixed_joint(urdf, child):
    """Origin (4x4) of the fixed joint whose child is child, read back from a URDF file."""
    for j in ET.parse(urdf).getroot().findall('joint'):
        if j.find('child').get('link') == child:
            o = j.find('origin')
            xyz = [float(v) for v in o.get('xyz', '0 0 0').split()]
            rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
            return transform(rpy_matrix(*rpy), xyz)
    raise KeyError(f'no joint with child {child} in {urdf}')
