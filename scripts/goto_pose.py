#!/usr/bin/env python3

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


# Send the arm to a pose saved with the PS5 teleop (data/poses/*.csv), through the controller.
#
#   /usr/bin/python3 scripts/goto_pose.py data/poses/poses_20261112_1501.csv --list
#   /usr/bin/python3 scripts/goto_pose.py data/poses/poses_20261112_1501.csv --row 2
#   /usr/bin/python3 scripts/goto_pose.py data/poses/poses_20261102_2026.csv --row 0 \
#       --offset-deg 8 -6 5 7 10
#
# --list only prints the saved poses in degrees and moves nothing. --row sends that pose to
# visual_servo_controller_node on goto_joints, which ramps the joints there in joint space
# (max_step_rad per tick) and goes back to idle when every joint is within goto_tolerance_rad.
# This script waits for that and prints the result. The arm only moves if bringup is running
# and torque was turned on with the enable_torque service. Run it only when someone is at the
# arm with a hand near the stop.
#
# --offset-deg adds 5 angles (deg, one per arm joint) to the saved pose, for a target close to
# a start pose. Each one has to be 15 deg or less.
#
# The raw counts in the file are turned into radians with the locked calibration, the same
# way joint_interface_node does, so the controller gets the same angles the servos report.

import argparse
import csv
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402, I100

ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


def read_poses(path, calib):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    poses = []
    for r in rows:
        poses.append((r['time'], {n: calib[n].raw_to_rad(int(r[f'{n}_raw'])) for n in ARM_JOINTS}))
    return poses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('poses_csv')
    ap.add_argument('--row', type=int, help='which saved pose to go to (see --list)')
    ap.add_argument('--list', action='store_true', help='print the saved poses and exit')
    ap.add_argument('--calib', default='config/observo_follower.json')
    ap.add_argument('--timeout', type=float, default=20.0)
    ap.add_argument('--offset-deg', type=float, nargs=5, metavar='DEG',
                    help='add this to the saved pose, one angle per arm joint, at most 15 deg')
    args = ap.parse_args()
    if args.offset_deg is not None and max(abs(v) for v in args.offset_deg) > 15:
        raise SystemExit('--offset-deg values have to be 15 deg or less')
    poses = read_poses(args.poses_csv, load_calibration(args.calib))
    if args.list or args.row is None:
        for k, (t, q) in enumerate(poses):
            angles = '  '.join(f'{n} {math.degrees(v):7.2f}' for n, v in q.items())
            print(f'{k}: {t}  {angles}')
        return
    if not 0 <= args.row < len(poses):
        raise SystemExit(f'--row has to be 0 to {len(poses) - 1}')

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    t, q = poses[args.row]
    if args.offset_deg is not None:
        q = {n: v + math.radians(d) for (n, v), d in zip(q.items(), args.offset_deg)}
        t += ' plus offset ' + ' '.join(f'{d:g}' for d in args.offset_deg) + ' deg'
    rclpy.init()
    node = rclpy.create_node('goto_pose')
    pub = node.create_publisher(JointState, 'goto_joints', 10)
    states = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String, 'controller_state', lambda m: states.append(m.data),
                             latched)
    end = time.time() + 3.0
    while pub.get_subscription_count() == 0 and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if pub.get_subscription_count() == 0:
        raise SystemExit('no controller is listening on goto_joints, is bringup running?')
    print(f'going to pose {args.row} saved {t}: '
          + ', '.join(f'{n} {math.degrees(v):.1f}' for n, v in q.items()) + ' deg', flush=True)
    pub.publish(JointState(name=ARM_JOINTS, position=list(q.values())))
    end, seen_moving = time.time() + args.timeout, False
    result = 'no answer from the controller'
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if states:
            last = states[-1]
            seen_moving = seen_moving or last.startswith('moving')
            if seen_moving and not last.startswith('moving'):
                result = last
                break
    print(result, flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
