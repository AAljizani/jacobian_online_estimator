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
Small pose helpers shared by the nodes. No ROS in here.

Task space x is the gripper pose: 3 position values (m) and 3 rotation values (a rotation
vector, rad). Rotation is multiplied by a fixed length L (m per rad) so meters and radians can
be compared in one vector:
    dx = [dp ; L * dphi]
where dphi is the rotation vector of R_k R_(k-1)^T. Rotations are never subtracted directly.
"""

import numpy as np


def rotvec_from_matrix(R):
    """Rotation vector (axis times angle, rad) of a 3x3 rotation matrix."""
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(c)
    if angle < 1e-8:
        # small angle: R is about I + [w]x
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - angle < 1e-6:
        # near 180 degrees the formula below divides by zero. Use the diagonal instead
        axis = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
        k = int(np.argmax(axis))
        # fix the signs from the off diagonal terms, relative to the biggest component
        for j in range(3):
            if j != k:
                axis[j] = np.copysign(axis[j], R[k, j] + R[j, k])
        return angle * axis / np.linalg.norm(axis)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return angle * w / (2 * np.sin(angle))


def matrix_from_rotvec(w):
    w = np.asarray(w, float)
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3)
    k = w / angle
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * Kx + (1 - np.cos(angle)) * Kx @ Kx


def quat_from_matrix(R):
    """Quaternion (x, y, z, w) with w >= 0, the order ROS messages use."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2 * np.sqrt(tr + 1)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                      (R[1, 0] - R[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    q /= np.linalg.norm(q)
    return q if q[3] >= 0 else -q


def matrix_from_quat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_delta(p0, R0, p1, R1, L):
    """Change in task space from pose 0 to pose 1: [p1 - p0 ; L * rotvec(R1 R0^T)] (6)."""
    return np.r_[np.asarray(p1, float) - p0, L * rotvec_from_matrix(np.asarray(R1) @ R0.T)]


def pose_error(p, R, p_goal, R_goal, L):
    """
    Task error e = [p* - p ; L * rotvec(R* R^T)] (6), goal minus current.

    Moving by dx = e (to first order) takes the pose to the goal.
    """
    return np.r_[np.asarray(p_goal, float) - p,
                 L * rotvec_from_matrix(np.asarray(R_goal) @ np.asarray(R).T)]
