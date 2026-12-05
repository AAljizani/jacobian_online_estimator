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


# Record the gripper pose and its quality from aruco_pose_node to a csv, for a fixed time.
# Used for the marker noise at rest measurement (arm still, torque off or holding).
#
#   source install/setup.bash
#   ros2 run jacobian_online_estimator aruco_pose_node   (in another terminal)
#   /usr/bin/python3 scripts/record_marker_poses.py --seconds 30 \
#       --out data/raw/<date>_marker_noise/rest.csv
#
# Columns: stamp (s, frame capture time), receive time (s), position x y z (m, camera frame),
# quaternion x y z w, reprojection error px, ambiguity, ids of the markers used (space
# separated). Quality is matched to the pose by the frame stamp, which the quality message
# carries first. Frames where the gripper wasn't found have no row, their count is written at
# the end of the file.

import argparse
import csv
import os
import time

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray, String


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f'{args.out} already exists')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    rclpy.init()
    node = Node('record_marker_poses')
    poses, quality, events = [], [], []

    def on_pose(m):
        p, q = m.pose.position, m.pose.orientation
        poses.append([m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, time.time(),
                      p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    node.create_subscription(PoseStamped, 'gripper_pose', on_pose, 100)
    node.create_subscription(Float64MultiArray, 'gripper_pose_quality',
                             lambda m: quality.append(list(m.data)), 100)
    node.create_subscription(String, 'camera_events',
                             lambda m: events.append((time.time(), m.data)), 10)
    end = time.time() + args.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    by_stamp = {round(q[0] * 1e6): q[1:] for q in quality}
    missed = sum(1 for q in quality if q[1] != q[1])  # NaN: no gripper in that frame
    rows = [(row, by_stamp[round(row[0] * 1e6)]) for row in poses
            if round(row[0] * 1e6) in by_stamp]
    n = len(rows)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['stamp', 'recv', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'reproj_px',
                    'ambiguity', 'ids'])
        for row, qual in rows:
            w.writerow([f'{row[0]:.6f}', f'{row[1]:.6f}'] + [f'{v:.7f}' for v in row[2:]]
                       + [f'{qual[0]:.4f}', f'{qual[1]:.4f}',
                          ' '.join(str(int(i)) for i in qual[2:])])
        f.write(f'# frames with no gripper marker: {missed}\n')
        f.write(f'# poses with no matching quality message: {len(poses) - n}\n')
        for t, e in events:
            f.write(f'# camera event at {t:.3f}: {e}\n')
    span = rows[-1][0][0] - rows[0][0][0] if n > 1 else 0
    print(f'{n} poses in {args.seconds:g} s ({n / args.seconds:.1f} per s, '
          f'stamps span {span:.2f} s), {missed} frames with no gripper, {len(events)} camera '
          f'events. Wrote {args.out}')


if __name__ == '__main__':
    main()
