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
Tests for marker_pose.py.

The pose tests draw an ArUco marker into an empty image at a known pose with a known camera,
then check that MarkerPoseEstimator gets the same pose back.
"""
import os

import cv2
from jacobian_online_estimator.marker_pose import (
    load_intrinsics, marker_corners_3d, MarkerPoseEstimator, pick_one_per_id, prepare,
    solve_square)
import numpy as np
import pytest
from rendering import FACING, H, K, NO_DIST, render, rot, W

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.parametrize('tilt_x, tilt_y, t', [
    (0, 0, (0.0, 0.0, 0.5)),
    (20, 15, (0.05, -0.03, 0.5)),
    (-30, 25, (-0.10, 0.05, 0.4)),
])
def test_pose_recovered(tilt_x, tilt_y, t):
    R = FACING @ rot('x', tilt_x) @ rot('y', tilt_y)
    t = np.array(t)
    est = MarkerPoseEstimator(K, NO_DIST, {1: 0.05})
    poses = est.detect(render([(1, 0.05, R, t)]))
    assert 1 in poses
    p = poses[1]
    assert np.linalg.norm(p['t'] - t) < 0.002  # m
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(p['R'] @ R.T)[0]))
    assert angle < 1.5
    assert p['reproj_px'] < 0.5
    assert 0.0 <= p['ambiguity'] <= 1.0
    assert np.allclose(p['R'] @ p['R'].T, np.eye(3), atol=1e-9)


def test_size_scales_distance():
    # the same image read with a marker size twice as big puts it twice as far away
    R, t = FACING @ rot('y', 10), np.array([0.0, 0.0, 0.5])
    img = render([(1, 0.05, R, t)])
    near = MarkerPoseEstimator(K, NO_DIST, {1: 0.05}).detect(img)[1]['t']
    far = MarkerPoseEstimator(K, NO_DIST, {1: 0.10}).detect(img)[1]['t']
    assert np.allclose(far, 2 * near, rtol=1e-6)


def test_unknown_ids_ignored():
    img = render([(1, 0.05, FACING, np.array([-0.1, 0, 0.5])),
                  (7, 0.05, FACING, np.array([0.1, 0, 0.5]))])
    poses = MarkerPoseEstimator(K, NO_DIST, {1: 0.05}).detect(img)
    assert set(poses) == {1}


def test_duplicate_id_skipped():
    img = render([(1, 0.05, FACING, np.array([-0.1, 0, 0.5])),
                  (1, 0.05, FACING, np.array([0.1, 0, 0.5])),
                  (4, 0.04, FACING, np.array([0.0, 0.1, 0.5]))])
    poses = MarkerPoseEstimator(K, NO_DIST, {1: 0.05, 4: 0.04}).detect(img)
    assert set(poses) == {4}


def test_nested_double_detection_keeps_outer():
    # the same marker found twice, nested, as OpenCV 4.6 does with minMarkerDistanceRate 0.02
    outer = np.array([[596.0, 355], [685, 356], [684, 445], [595, 444]], np.float32)
    inner = np.array([[601.0, 362], [678, 361], [679, 438], [602, 439]], np.float32)
    out = pick_one_per_id([inner.reshape(1, 4, 2), outer.reshape(1, 4, 2)], np.array([1, 1]))
    assert set(out) == {1} and np.allclose(out[1], outer)


def test_frontal_marker_found_once():
    # this image makes OpenCV 4.6 return ID 1 twice (nested). It has to come out as one pose
    t = np.array([0.0, 0.0, 0.5])
    poses = MarkerPoseEstimator(K, NO_DIST, {1: 0.05}).detect(render([(1, 0.05, FACING, t)]))
    assert set(poses) == {1}
    assert np.linalg.norm(poses[1]['t'] - t) < 0.002
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(poses[1]['R'] @ FACING.T)[0]))
    assert angle < 1.5


def test_head_on_corners_not_mirrored():
    # OpenCV 4.6 IPPE_SQUARE alone returns a mirrored pose (63 px error) for these corners
    img = np.array([[595.1, 355.1], [684.9, 355.1], [684.9, 444.9], [595.1, 444.9]])
    p = solve_square(marker_corners_3d(0.05), img, K, NO_DIST)
    assert p['reproj_px'] < 0.1
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(p['R'] @ FACING.T)[0])) < 1.0
    assert abs(p['t'][2] - 0.5) < 0.005


def test_no_markers():
    img = np.full((H, W), 90, np.uint8)
    assert MarkerPoseEstimator(K, NO_DIST, {1: 0.05}).detect(img) == {}


def test_prepare_rotates_180():
    frame = np.zeros((H, W, 3), np.uint8)
    frame[0, 0] = 255
    g = prepare(frame)
    assert g.shape == (H, W) and g[H - 1, W - 1] == 255 and g[0, 0] == 0
    assert prepare(frame, rotate_180=False)[0, 0] == 255


def test_load_intrinsics():
    K_, dist, size = load_intrinsics(os.path.join(HERE, '..', 'config', 'camera_intrinsics.yaml'))
    assert K_.shape == (3, 3) and dist.shape == (1, 5) and size == (1280, 800)
    assert K_[2, 2] == 1.0 and K_[0, 1] == 0.0
    assert 800 < K_[0, 0] < 1000 and 800 < K_[1, 1] < 1000
