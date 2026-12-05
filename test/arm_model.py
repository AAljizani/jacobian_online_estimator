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
A made up 5 joint arm for the tests. Rough SO-101 sizes, not the real model.

fk(q) gives the gripper pose, true_J(q) the 6x5 Jacobian by finite differences with the same
dx convention as the estimators ([dp ; L * rotvec(R1 R0^T)]).
"""
from jacobian_online_estimator.pose_math import matrix_from_rotvec, pose_delta
import numpy as np

L = 0.1  # m per rad, only for the tests
Q0 = np.radians([10.0, -20.0, 30.0, 40.0, 15.0])  # a pose away from singularities


def rel_err(J, J_true):
    return np.linalg.norm(J - J_true) / np.linalg.norm(J_true)


def rot(axis, a):
    return matrix_from_rotvec(a * np.eye(3)['xyz'.index(axis)])


def fk(q):
    """Gripper pose of the made up arm: pan (z), lift, elbow, wrist flex (y), wrist roll (x)."""
    links = [np.array([0, 0, 0.12]), np.array([0.03, 0, 0.11]), np.array([0.13, 0, 0]),
             np.array([0.10, 0, 0]), np.array([0.06, 0, 0])]
    axes = ['z', 'y', 'y', 'y', 'x']
    R, p = np.eye(3), np.zeros(3)
    for a, qi, link in zip(axes, q, links):
        R = R @ rot(a, qi)
        p = p + R @ link
    return p, R


def true_J(q, h=1e-6):
    p0, R0 = fk(q)
    J = np.zeros((6, 5))
    for i in range(5):
        dq = np.zeros(5)
        dq[i] = h
        p1, R1 = fk(q + dq)
        J[:, i] = pose_delta(p0, R0, p1, R1, L) / h
    return J
