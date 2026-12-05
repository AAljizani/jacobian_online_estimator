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


"""Tests for pose_math.py, checked against OpenCV's Rodrigues and against each other."""
import cv2
from jacobian_online_estimator.pose_math import (
    matrix_from_quat, matrix_from_rotvec, pose_delta, pose_error, quat_from_matrix,
    rotvec_from_matrix)
import numpy as np
import pytest

RNG = np.random.default_rng(12345)  # fixed seed so the random cases are the same every run


def random_rotvecs(n):
    axes = RNG.normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return axes * RNG.uniform(0, np.pi - 1e-3, size=(n, 1))


@pytest.mark.parametrize('w', list(random_rotvecs(50)) + [
    np.zeros(3), np.array([1e-10, 0, 0]), np.array([0, 0, 1e-5]),
    np.array([np.pi - 1e-7, 0, 0]), np.array([0, np.pi - 1e-7, 0]),
    np.array([0, 0, -(np.pi - 1e-7)]),
    (np.pi - 1e-7) * np.array([1, 1, 0]) / np.sqrt(2),
    (np.pi - 1e-7) * np.array([1, -1, 1]) / np.sqrt(3)])
def test_rotvec_round_trip(w):
    R = matrix_from_rotvec(w)
    assert np.allclose(R, cv2.Rodrigues(w)[0], atol=1e-9)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    # near 180 degrees w and -w are the same rotation, so compare matrices there
    assert np.allclose(matrix_from_rotvec(rotvec_from_matrix(R)), R, atol=1e-6)
    if np.linalg.norm(w) < np.pi - 1e-3:
        assert np.allclose(rotvec_from_matrix(R), w, atol=1e-8)


def test_exactly_180_degrees():
    for axis in np.eye(3):
        R = matrix_from_rotvec(np.pi * axis)
        w = rotvec_from_matrix(R)
        assert np.isclose(np.linalg.norm(w), np.pi)
        assert np.allclose(matrix_from_rotvec(w), R, atol=1e-9)


HALF_TURNS = [np.zeros(3), np.array([np.pi, 0, 0]), np.array([0, np.pi, 0]),
              np.array([0, 0, np.pi])]


@pytest.mark.parametrize('w', list(random_rotvecs(50)) + HALF_TURNS)
def test_quaternion_round_trip(w):
    R = matrix_from_rotvec(w)
    q = quat_from_matrix(R)
    assert np.isclose(np.linalg.norm(q), 1) and q[3] >= 0
    assert np.allclose(matrix_from_quat(q), R, atol=1e-9)


def test_quaternion_order_is_xyzw():
    # 90 degrees about z
    q = quat_from_matrix(matrix_from_rotvec([0, 0, np.pi / 2]))
    assert np.allclose(q, [0, 0, np.sqrt(0.5), np.sqrt(0.5)])


def test_pose_delta_and_error():
    L = 0.1
    p0, R0 = np.array([0.1, 0.2, 0.5]), matrix_from_rotvec([0.1, -0.2, 0.3])
    w = np.array([0.0, 0.05, -0.02])
    p1, R1 = p0 + [0.01, -0.02, 0.003], matrix_from_rotvec(w) @ R0
    d = pose_delta(p0, R0, p1, R1, L)
    assert d.shape == (6,)
    assert np.allclose(d[:3], [0.01, -0.02, 0.003])
    assert np.allclose(d[3:], L * w)
    # error from pose 0 toward pose 1 as the goal is the same as the delta
    assert np.allclose(pose_error(p0, R0, p1, R1, L), d)
    assert np.allclose(pose_error(p1, R1, p1, R1, L), 0)
