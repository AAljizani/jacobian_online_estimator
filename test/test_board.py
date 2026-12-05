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


"""Tests for the two gripper marker set: solving with both markers, and fitting the offset."""
import cv2
from jacobian_online_estimator.board_calibration import calibrate_set
from jacobian_online_estimator.marker_pose import MarkerPoseEstimator, MarkerSet
import numpy as np
import pytest
from rendering import FACING, GRIPPER_SET, K, NO_DIST, render_set, rot

SIZES = {1: 0.05, 11: 0.025}


def angle(Ra, Rb):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(Ra @ Rb.T)[0]))


def view(yaw, pitch, t):
    """Gripper turned yaw degrees about its up axis (negative shows the right side)."""
    return FACING @ rot('y', yaw) @ rot('x', pitch), np.array(t, float)


@pytest.mark.parametrize('yaw, only', [(-45, None), (-30, None), (-60, None),
                                       (-10, [1]), (-70, [11])])
def test_set_pose_recovered(yaw, only):
    R, t = view(yaw, 10, [0.02, 0.0, 0.4])
    img, drawn = render_set(R, t, only=only)
    est = MarkerPoseEstimator(K, NO_DIST, SIZES)
    _, pose = est.detect_with_set(img, MarkerSet(GRIPPER_SET))
    assert pose is not None and pose['ids'] == sorted(drawn)
    assert np.linalg.norm(pose['t'] - t) < 0.003
    assert angle(pose['R'], R) < 2.0


def test_two_markers_resolve_flips():
    # head on to ID 1 a single marker is ambiguous, with ID 11 in view as well it isn't
    R, t = view(-40, 0, [0.0, 0.0, 0.4])
    img, drawn = render_set(R, t)
    assert drawn == [1, 11]
    est = MarkerPoseEstimator(K, NO_DIST, SIZES)
    poses, pose = est.detect_with_set(img, MarkerSet(GRIPPER_SET))
    assert pose['ambiguity'] < 0.05


def test_single_marker_set_matches_marker():
    R, t = view(-15, 5, [0.0, 0.02, 0.45])
    img, _ = render_set(R, t, only=[1])
    est = MarkerPoseEstimator(K, NO_DIST, SIZES)
    poses, pose = est.detect_with_set(img, MarkerSet.single(1, 0.05))
    assert np.allclose(pose['t'], poses[1]['t'], atol=1e-6)
    assert angle(pose['R'], poses[1]['R']) < 1e-3


def test_no_set_marker_in_view():
    R, t = view(-15, 5, [0.0, 0.02, 0.45])
    img, _ = render_set(R, t, only=[1])
    est = MarkerPoseEstimator(K, NO_DIST, SIZES)
    _, pose = est.detect_with_set(img, MarkerSet.single(11, 0.025))
    assert pose is None


def test_from_yaml(tmp_path):
    T = GRIPPER_SET[11][1]
    w = cv2.Rodrigues(T[:3, :3])[0].flatten()
    p = tmp_path / 'set.yaml'
    p.write_text('markers:\n  1: {size_m: 0.05, rotvec: [0, 0, 0], t: [0, 0, 0]}\n'
                 f'  11: {{size_m: 0.025, rotvec: [{w[0]}, {w[1]}, {w[2]}], '
                 f't: [{T[0, 3]}, {T[1, 3]}, {T[2, 3]}]}}\n')
    ms = MarkerSet.from_yaml(str(p))
    assert np.allclose(ms.markers[11][1], T, atol=1e-12)
    assert ms.markers[1][0] == 0.05 and np.allclose(ms.markers[1][1], np.eye(4))


def test_calibrate_set_recovers_offset():
    rng = np.random.default_rng(7)
    views = []
    est = MarkerPoseEstimator(K, NO_DIST, SIZES)
    for _ in range(25):
        R, t = view(rng.uniform(-65, -25), rng.uniform(-20, 20),
                    [rng.uniform(-0.08, 0.08), rng.uniform(-0.05, 0.05), rng.uniform(0.3, 0.5)])
        img, drawn = render_set(R, t)
        poses = est.detect(img)
        views.append({i: p['corners'] for i, p in poses.items()})
    res = calibrate_set(views, 1, SIZES, K, NO_DIST)
    T_true, T = GRIPPER_SET[11][1], res['offsets'][11]
    assert res['views_used'] >= 20
    assert np.linalg.norm(T[:3, 3] - T_true[:3, 3]) < 0.0005  # m
    assert angle(T[:3, :3], T_true[:3, :3]) < 0.5
    assert res['rms_px'] < 0.5
    assert np.allclose(res['offsets'][1], np.eye(4))


def test_calibrate_set_needs_both_markers():
    R, t = view(-10, 0, [0.0, 0.0, 0.4])
    img, _ = render_set(R, t, only=[1])
    poses = MarkerPoseEstimator(K, NO_DIST, SIZES).detect(img)
    with pytest.raises(ValueError):
        calibrate_set([{i: p['corners'] for i, p in poses.items()}], 1, SIZES, K, NO_DIST)
