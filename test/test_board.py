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


"""Tests for the gripper marker sets: solving with several markers, and getting the layout."""
import os

import cv2
from jacobian_online_estimator.board_calibration import (calibrate_set, set_from_handeye,
                                                         set_to_dict)
from jacobian_online_estimator.marker_pose import MarkerPoseEstimator, MarkerSet
import numpy as np
import pytest
from rendering import FACING, GRIPPER_SET, K, NO_DIST, render_set, rot
import yaml

SIZES = {1: 0.05, 11: 0.025}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def side(sign):
    """Place a 30 mm face on the +x (sign 1) or -x edge of ID 1, turned 90 deg, like ID 7 and 8."""
    T = np.eye(4)
    T[:3, :3] = rot('y', 90 * sign)
    T[:3, 3] = [0.03 * sign, 0.0, -0.024]
    return T


CUBE = {1: (0.05, np.eye(4)), 7: (0.03, side(1)), 8: (0.03, side(-1))}
CUBE_SIZES = {1: 0.05, 7: 0.03, 8: 0.03}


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


def test_set_from_handeye_puts_markers_in_the_ref_frame():
    rng = np.random.default_rng(3)

    def pose():
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(rng.normal(size=3))[0]
        T[:3, 3] = rng.normal(scale=0.1, size=3)
        return T

    Ys = {1: pose(), 7: pose(), 8: pose()}
    ms = set_from_handeye(Ys, {1: 0.05, 7: 0.03, 8: 0.03})
    assert np.array_equal(ms.markers[1][1], np.eye(4))
    for i in (7, 8):
        assert np.allclose(Ys[1] @ ms.markers[i][1], Ys[i], atol=1e-12)
    assert ms.markers[7][0] == 0.03


def test_set_to_dict_round_trips(tmp_path):
    p = tmp_path / 'board.yaml'
    ms = MarkerSet(CUBE)
    p.write_text(yaml.safe_dump({'markers': set_to_dict(ms)}))
    back = MarkerSet.from_yaml(str(p))
    for i in CUBE:
        assert np.allclose(back.markers[i][1], CUBE[i][1], atol=1e-8)


def test_installed_board_file_matches_the_marker_list():
    with open(os.path.join(REPO, 'config', 'params.yaml')) as f:
        aruco = yaml.safe_load(f)['aruco_pose_node']['ros__parameters']
    sizes = dict(zip(aruco['marker_ids'], aruco['marker_sizes_m']))
    ms = MarkerSet.from_yaml(os.path.join(REPO, 'config', 'gripper_board.yaml'))
    assert sorted(ms.markers) == [1, 7, 8]
    assert np.array_equal(ms.markers[1][1], np.eye(4))
    for i, (s, T) in ms.markers.items():
        assert abs(s - sizes[i]) < 1e-9
        if i != 1:
            # side faces: turned about 90 deg about ID 1's y axis, about 30 mm to the side
            turn = np.degrees(np.linalg.norm(cv2.Rodrigues(T[:3, :3])[0]))
            assert 80 < turn < 100 and 0.02 < abs(T[0, 3]) < 0.04


@pytest.mark.parametrize('yaw, only', [(-45, None), (45, None), (-75, [7]), (75, [8]),
                                       (-10, [1])])
def test_cube_pose_recovered(yaw, only):
    R, t = view(yaw, 10, [0.0, 0.0, 0.4])
    img, drawn = render_set(R, t, marker_set=CUBE, only=only)
    est = MarkerPoseEstimator(K, NO_DIST, CUBE_SIZES)
    _, pose = est.detect_with_set(img, MarkerSet(CUBE))
    assert pose is not None and pose['ids'] == sorted(drawn)
    assert np.linalg.norm(pose['t'] - t) < 0.003
    assert angle(pose['R'], R) < 2.0


def test_badly_placed_marker_is_dropped():
    # ID 7 in view with ID 1, but ID 1's corners pushed 8 px off, like a nearly edge on marker
    R, t = view(-50, 10, [0.0, 0.0, 0.4])
    img, drawn = render_set(R, t, marker_set=CUBE)
    assert drawn == [1, 7]
    est = MarkerPoseEstimator(K, NO_DIST, CUBE_SIZES)
    poses = est.detect(img)
    corners = {i: p['corners'] for i, p in poses.items()}
    corners[1] = corners[1] + np.array([8.0, 0.0])
    loose = MarkerSet(CUBE).solve(corners, K, NO_DIST)
    assert loose['ids'] == [1, 7] and loose['dropped'] == []
    strict = MarkerSet(CUBE, max_marker_px=3.0).solve(corners, K, NO_DIST)
    assert strict['ids'] == [7] and strict['dropped'] == [1]
    assert np.linalg.norm(strict['t'] - t) < np.linalg.norm(loose['t'] - t)
    assert np.linalg.norm(strict['t'] - t) < 0.003


def test_good_markers_are_kept():
    R, t = view(-40, 10, [0.0, 0.0, 0.4])
    img, _ = render_set(R, t, marker_set=CUBE)
    corners = {i: p['corners'] for i, p in
               MarkerPoseEstimator(K, NO_DIST, CUBE_SIZES).detect(img).items()}
    pose = MarkerSet(CUBE, max_marker_px=3.0).solve(corners, K, NO_DIST)
    assert pose['ids'] == [1, 7] and pose['dropped'] == []
    assert max(pose['marker_px'].values()) < 1.0


def test_calibrate_set_recovers_both_side_faces():
    # ID 7 and ID 8 are never in view together, each one only with ID 1
    rng = np.random.default_rng(11)
    views = []
    est = MarkerPoseEstimator(K, NO_DIST, CUBE_SIZES)
    for k in range(30):
        yaw = rng.uniform(25, 55) * (1 if k % 2 else -1)
        R, t = view(yaw, rng.uniform(-20, 20),
                    [rng.uniform(-0.06, 0.06), rng.uniform(-0.04, 0.04), rng.uniform(0.3, 0.45)])
        img, drawn = render_set(R, t, marker_set=CUBE)
        if len(drawn) >= 2:
            views.append({i: p['corners'] for i, p in est.detect(img).items()})
    r = calibrate_set(views, 1, CUBE_SIZES, K, NO_DIST)
    for i in (7, 8):
        T = r['offsets'][i]
        assert np.linalg.norm(T[:3, 3] - CUBE[i][1][:3, 3]) < 0.001
        assert angle(T[:3, :3], CUBE[i][1][:3, :3]) < 0.5
    assert r['rms_px'] < 0.5
