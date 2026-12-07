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
Runs aruco_pose_node with a fake camera that serves rendered frames.

Checks what the node publishes: the gripper pose against the true pose, the stamp coming from
the frame capture time, the quality message, and the camera events when a read fails.
"""
import os
import time

import cv2
from geometry_msgs.msg import PoseStamped
import jacobian_online_estimator.aruco_pose_node as node_mod
from jacobian_online_estimator.pose_math import matrix_from_quat
import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from rendering import FACING, K, render, rot
from std_msgs.msg import Float64MultiArray, String

R_TRUE = FACING @ rot('x', 20) @ rot('y', -15)
T_TRUE = np.array([0.03, -0.02, 0.45])
FRAME_AGE = 0.005  # the fake driver stamps each frame 5 ms before it is read


class FakeCamera:
    """Stands in for cv2.VideoCapture. Frames come out upside down, like the real camera."""

    opened = 0

    def __init__(self, fail_at=None):
        gray = render([(1, 0.05, R_TRUE, T_TRUE)])
        self.frame = cv2.cvtColor(cv2.rotate(gray, cv2.ROTATE_180), cv2.COLOR_GRAY2BGR)
        self.n, self.fail_at = 0, fail_at
        FakeCamera.opened += 1

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.01)
        self.n += 1
        if self.fail_at is not None and self.n == self.fail_at:
            return False, None
        self.read_mono = time.monotonic()
        return True, self.frame

    def get(self, prop):
        assert prop == cv2.CAP_PROP_POS_MSEC
        return 1000.0 * (self.read_mono - FRAME_AGE)

    def release(self):
        pass


@pytest.fixture
def ros(tmp_path):
    path = tmp_path / 'intrinsics.yaml'
    path.write_text('image_width: 1280\nimage_height: 800\n'
                    f'camera_matrix: [{", ".join(str(v) for v in K.flatten())}]\n'
                    'distortion: [0, 0, 0, 0, 0]\n')
    rclpy.init()
    yield str(path)
    rclpy.shutdown()


def run_node(monkeypatch, intrinsics, fail_at=None, seconds=1.5, extra=()):
    cams = []

    def fake_open(index, fourcc='MJPG'):
        # only the first camera fails, the reopened one works
        cams.append(FakeCamera(fail_at if not cams else None))
        return cams[-1]

    monkeypatch.setattr(node_mod, 'open_camera', fake_open)
    monkeypatch.setattr(node_mod, 'lock_exposure', lambda cap, dev: True)
    params = [Parameter('intrinsics_file', value=intrinsics), *extra]
    node = node_mod.ArucoPoseNode(parameter_overrides=params)
    sub = rclpy.create_node('test_listener')
    got = {'pose': [], 'quality': [], 'events': [], 'recv': [], 'corners': []}

    def on_pose(m):
        got['pose'].append(m)
        got['recv'].append(sub.get_clock().now().nanoseconds * 1e-9)

    sub.create_subscription(PoseStamped, 'gripper_pose', on_pose, 100)
    sub.create_subscription(Float64MultiArray, 'gripper_pose_quality',
                            lambda m: got['quality'].append(m), 100)
    sub.create_subscription(String, 'camera_events', lambda m: got['events'].append(m.data),
                            100)
    sub.create_subscription(Float64MultiArray, 'gripper_marker_corners',
                            lambda m: got['corners'].append(list(m.data)), 100)
    end = time.time() + seconds
    while time.time() < end:
        rclpy.spin_once(sub, timeout_sec=0.05)
    node.destroy_node()
    sub.destroy_node()
    return got, cams


def test_publishes_true_pose(monkeypatch, ros):
    got, _ = run_node(monkeypatch, ros)
    assert len(got['pose']) > 20
    m = got['pose'][-1]
    assert m.header.frame_id == 'camera_optical'
    p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
    assert np.linalg.norm(p - T_TRUE) < 0.002
    q = m.pose.orientation
    R = matrix_from_quat([q.x, q.y, q.z, q.w])
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(R @ R_TRUE.T)[0])) < 1.5
    # every quality message starts with the stamp of a pose, so the two can be matched
    pose_stamps = {round(1e6 * (x.header.stamp.sec + 1e-9 * x.header.stamp.nanosec))
                   for x in got['pose']}
    quals = [list(x.data) for x in got['quality']]
    matched = [qd for qd in quals if round(1e6 * qd[0]) in pose_stamps]
    assert len(matched) >= len(quals) - 2  # the last one or two may arrive before their pose
    qual = matched[-1]
    assert qual[1] < 0.5 and 0.0 <= qual[2] <= 1.0 and qual[3:] == [1.0]
    assert got['events'][:1] == ['started']


def test_gripper_board_with_only_id1_in_view(monkeypatch, ros):
    # the board file from the repo: with only ID 1 in view the pose is the ID 1 pose
    board = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'config', 'gripper_board.yaml')
    extra = [Parameter('marker_ids', value=[1, 7, 8]),
             Parameter('marker_sizes_m', value=[0.05, 0.03, 0.03]),
             Parameter('use_gripper_board', value=True),
             Parameter('gripper_board_file', value=board)]
    got, _ = run_node(monkeypatch, ros, extra=extra)
    m = got['pose'][-1]
    p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
    assert np.linalg.norm(p - T_TRUE) < 0.002
    assert list(got['quality'][-1].data)[3:] == [1.0]
    # raw corners of the gripper markers in view: stamp, then id 1 and its 8 values
    c = got['corners'][-1]
    assert len(c) == 10 and c[1] == 1.0 and all(0 < v < 1280 for v in c[2:])


def test_gripper_board_size_mismatch_is_refused(monkeypatch, ros):
    board = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'config', 'gripper_board.yaml')
    extra = [Parameter('marker_ids', value=[1, 7, 8]),
             Parameter('marker_sizes_m', value=[0.05, 0.025, 0.03]),
             Parameter('use_gripper_board', value=True),
             Parameter('gripper_board_file', value=board)]
    with pytest.raises(ValueError):
        run_node(monkeypatch, ros, extra=extra, seconds=0.1)


def test_stamp_is_capture_time(monkeypatch, ros):
    got, _ = run_node(monkeypatch, ros)
    # each pose is stamped FRAME_AGE before the frame was read, and arrives after the read
    lags = [r - (m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec)
            for m, r in zip(got['pose'], got['recv'])]
    assert min(lags) >= FRAME_AGE - 0.001
    assert np.median(lags) < 0.1


def test_failed_read_reopens_and_flags(monkeypatch, ros):
    got, cams = run_node(monkeypatch, ros, fail_at=5)
    assert len(cams) == 2
    assert got['events'][:3] == ['started', 'stalled', 'relocked']
    assert len(got['pose']) > 20  # it kept going after reopening
