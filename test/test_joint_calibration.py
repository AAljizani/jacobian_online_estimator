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


"""Tests that the angle conversion matches LeRobot and that goals get clamped."""

import math
import os

from jacobian_online_estimator.joint_calibration import load_calibration
from jacobian_online_estimator.joint_interface_node import clamp_goal, ramp_goal
import pytest

CALIB = os.path.join(os.path.dirname(__file__), '..', 'config', 'observo_follower.json')


def test_angles_match_lerobot_saved_poses():
    # raw counts and LeRobot degrees from data/poses/poses_20261102_2026.csv and
    # poses_20261112_1501.csv, saved by LeRobot during PS5 teleop
    rows = [
        ({'shoulder_pan': 2108, 'shoulder_lift': 1275, 'elbow_flex': 2798,
          'wrist_flex': 2061, 'wrist_roll': 2090},
         {'shoulder_pan': 4.0, 'shoulder_lift': -55.78, 'elbow_flex': 53.63,
          'wrist_flex': 2.55, 'wrist_roll': 3.74}),
        ({'shoulder_pan': 2137, 'shoulder_lift': 749, 'elbow_flex': 3060,
          'wrist_flex': 2889, 'wrist_roll': 2076},
         {'shoulder_pan': 6.55, 'shoulder_lift': -102.02, 'elbow_flex': 76.66,
          'wrist_flex': 75.34, 'wrist_roll': 2.51}),
        ({'shoulder_pan': 2093, 'shoulder_lift': 1857, 'elbow_flex': 2548,
          'wrist_flex': 2778, 'wrist_roll': 2075},
         {'shoulder_pan': 2.68, 'shoulder_lift': -4.62, 'elbow_flex': 31.65,
          'wrist_flex': 65.58, 'wrist_roll': 2.42}),
    ]
    joints = load_calibration(CALIB)
    for raw, deg in rows:
        for name in raw:
            got = math.degrees(joints[name].raw_to_rad(raw[name]))
            assert got == pytest.approx(deg[name], abs=0.006), name


def test_raw_round_trip():
    joints = load_calibration(CALIB)
    for cal in joints.values():
        for raw in range(cal.range_min, cal.range_max + 1):
            assert cal.rad_to_raw(cal.raw_to_rad(raw)) == raw


def test_file_order_and_ids():
    joints = load_calibration(CALIB)
    assert list(joints) == ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
                            'wrist_flex', 'wrist_roll', 'gripper']
    assert [j.id for j in joints.values()] == [1, 2, 3, 4, 5, 6]


def test_limits_stay_inside_range():
    cal = load_calibration(CALIB)['elbow_flex']
    lo, hi = cal.limits_rad(math.radians(3.0))
    assert cal.raw_to_rad(cal.range_min) < lo < hi < cal.raw_to_rad(cal.range_max)


def test_clamp_goal():
    # inside everything: unchanged
    assert clamp_goal(0.1, 0.0, -1.0, 1.0, 0.2) == 0.1
    # too far from present: held to present + lead
    assert clamp_goal(0.5, 0.0, -1.0, 1.0, 0.2) == 0.2
    assert clamp_goal(-0.5, 0.0, -1.0, 1.0, 0.2) == -0.2
    # past a limit: held at the limit, even if the lead would allow more
    assert clamp_goal(1.5, 0.95, -1.0, 1.0, 0.2) == 1.0


def test_ramp_goal():
    # a 1 deg step over 0.1 s, written every 20 ms, is five even steps that end on the target
    step = math.radians(1.0)
    goals = [ramp_goal(0.0, step, t, 0.1) for t in (0.02, 0.04, 0.06, 0.08, 0.10)]
    assert goals == pytest.approx([step * k / 5 for k in range(1, 6)])
    assert ramp_goal(0.0, step, 0.25, 0.1) == step  # late ticks stay on the target
    assert ramp_goal(0.3, step, -0.01, 0.1) == 0.3  # a tick before the start stays put
    assert ramp_goal(0.0, step, 0.0, 0.0) == step  # no smoothing jumps straight there
