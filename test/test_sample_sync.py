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


"""Tests for matching camera frames with joint angles at their capture time."""
from jacobian_online_estimator.estimators.sync import SampleSync
import numpy as np

NAN = float('nan')
R0 = np.eye(3)


def test_joints_are_interpolated_at_the_frame_time():
    s = SampleSync()
    s.add_joints(1.00, np.zeros(5))
    s.add_joints(1.02, np.full(5, 0.2))
    s.add_pose(1.005, [0, 0, 0.4], R0)
    s.add_quality(1.005, 0.2, 0.1, [1])
    out = s.pop_ready()
    assert len(out) == 1
    np.testing.assert_allclose(out[0].q, np.full(5, 0.05))
    assert out[0].ids == (1,) and out[0].reproj_px == 0.2 and out[0].problem is None


def test_frame_waits_for_a_newer_joint_state():
    s = SampleSync()
    s.add_joints(1.00, np.zeros(5))
    s.add_pose(1.01, [0, 0, 0.4], R0)
    s.add_quality(1.01, 0.2, 0.1, [1])
    assert s.pop_ready() == []
    s.add_joints(1.02, np.full(5, 0.2))
    out = s.pop_ready()
    np.testing.assert_allclose(out[0].q, np.full(5, 0.1))


def test_frame_waits_for_both_messages_in_either_order():
    s = SampleSync()
    s.add_joints(1.00, np.zeros(5))
    s.add_joints(1.10, np.zeros(5))
    s.add_quality(1.01, 0.2, 0.1, [1])
    assert s.pop_ready() == []  # quality says there is a pose, it hasn't come yet
    s.add_pose(1.01, [0, 0, 0.4], R0)
    s.add_pose(1.02, [0, 0, 0.4], R0)
    out = s.pop_ready()
    assert [f.t for f in out] == [1.01]  # 1.02 still waits for its quality
    s.add_quality(1.02, 0.2, 0.1, [1])
    assert [f.t for f in s.pop_ready()] == [1.02]


def test_frame_with_no_marker():
    s = SampleSync()
    s.add_joints(1.00, np.zeros(5))
    s.add_joints(1.02, np.zeros(5))
    s.add_quality(1.01, NAN, NAN, [])
    out = s.pop_ready()
    assert len(out) == 1 and out[0].p is None and out[0].q is not None


def test_lost_message_is_given_out_as_no_pose_after_max_wait():
    s = SampleSync(max_wait=0.3)
    s.add_joints(1.00, np.zeros(5))
    s.add_joints(1.50, np.zeros(5))
    s.add_quality(1.01, 0.2, 0.1, [1])  # its pose never comes
    s.add_quality(1.20, NAN, NAN, [])
    assert s.pop_ready() == []  # the 1.01 frame holds the line
    s.add_quality(1.40, NAN, NAN, [])
    out = s.pop_ready()
    assert [f.t for f in out] == [1.01, 1.20, 1.40]
    assert out[0].p is None and out[0].ids == ()


def test_no_joints_when_gap_is_too_long_or_frame_is_too_old():
    s = SampleSync(max_joint_gap=0.1)
    s.add_joints(1.00, np.zeros(5))
    s.add_joints(1.50, np.zeros(5))  # bus stalled for half a second
    s.add_quality(1.20, NAN, NAN, [])
    s.add_quality(0.90, NAN, NAN, [])  # before the first joint state
    out = s.pop_ready()
    assert [f.t for f in out] == [0.90, 1.20]
    assert all(f.problem == 'no_joints' and f.q is None for f in out)


def test_old_joint_states_are_dropped_and_repeats_ignored():
    s = SampleSync(history=1.0)
    for k in range(300):
        s.add_joints(0.01 * k, np.zeros(5))
    s.add_joints(0.5, np.ones(5))  # older than the last one
    assert len(s.joints) <= 101
    assert s.joints[-1][1][0] == 0.0
