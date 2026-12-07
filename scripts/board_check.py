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
# Checks the gripper pose from the gripper board over a shoulder_pan sweep. Needs bringup
# running with use_gripper_board on and install/setup.bash sourced. The arm moves: run it
# only with a hand near the stop.
#
#   /usr/bin/python3 scripts/board_check.py --name board1 --operator Abdullah
#
# Steps: torque on, start pose, then shoulder_pan in --step deg steps down to -(--pan) and up
# to +(--pan) with the other joints at the start pose, so every pan angle is passed once in
# each direction. At each step: wait --settle s, record --record s of gripper_pose and
# gripper_pose_quality (matched by stamp), joint readings and temperatures. The frames of a
# step are grouped by the set of marker IDs the pose was solved from. Per group it saves the
# share of frames, the mean pose and spread, the largest turn of a frame from the mean, and
# the median reprojection error and ambiguity. A step where the set changed while the arm was
# still has two groups, and the difference between them is how well the board's faces agree.
# analysis/board_check.py compares every group with the hand-eye model. Stops if a servo
# reaches --stop-temp C. Back to the start pose at the end. A trial logger records everything
# to data/raw/trials/<date>_board_<name>. Results go to data/raw/board/<date>_<name>_board.yaml,
# read-only, sha256 printed.
#
# With --layout it runs poses for fitting the board layout from image corners instead
# (analysis/calibrate_gripper_board.py --corners on the trial folder): shoulder_pan at -10,
# -20, -30, -40 deg (ID 1 and ID 8 in view on the 2026-12-06 sweep) and 35, 45, 55 deg (ID 1
# and ID 7), each with the start pose, wrist_roll +-20 deg and wrist_flex +-12 deg, so each
# pair of faces is seen from several angles. The trial logger keeps the corners
# (gripper_marker_corners.csv). Results go to <date>_<name>_board.yaml the same way.
import argparse
from datetime import datetime
import math
import os
import stat
import sys
import threading
import time

from geometry_msgs.msg import PoseStamped
from handeye_capture import git, sha256
from jacobian_online_estimator.controller_client import ControllerClient, NAMES
from jacobian_online_estimator.handeye import mean_pose
from jacobian_online_estimator.pose_math import matrix_from_quat, rotvec_from_matrix
import numpy as np
from run_batch import Logger
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import yaml

START = [3.21, -91.65, 78.24, 34.02, 3.21]


class BoardRecorder:
    """Keeps every gripper pose with the marker set it came from, and every joint reading."""

    def __init__(self, node):
        self.lock = threading.Lock()
        self.poses, self.quality, self.joints, self.frames = {}, {}, [], []
        node.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 200)
        node.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality,
                                 200)
        node.create_subscription(JointState, 'joint_states', self.on_joints, 100)

    @staticmethod
    def key(stamp_s):
        return round(stamp_s * 1e6)

    def on_pose(self, m):
        s = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        p = [m.pose.position.x, m.pose.position.y, m.pose.position.z]
        q = [m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
             m.pose.orientation.w]
        with self.lock:
            self.poses[self.key(s)] = (np.array(p), matrix_from_quat(q))

    def on_quality(self, m):
        d = list(m.data)
        with self.lock:
            self.frames.append((time.time(), self.key(d[0])))
            if not math.isnan(d[1]):
                self.quality[self.key(d[0])] = (d[1], d[2], tuple(int(v) for v in d[3:]))

    def on_joints(self, m):
        try:
            q = [m.position[list(m.name).index(n)] for n in NAMES]
        except ValueError:
            return
        with self.lock:
            self.joints.append((time.time(), q))

    def window(self, t0, t1):
        """Frames in [t0, t1): list of (pose or None, quality or None), and joint readings."""
        with self.lock:
            keys = [k for t, k in self.frames if t0 <= t < t1]
            frames = [(self.poses.get(k), self.quality.get(k)) for k in keys]
            joints = [q for t, q in self.joints if t0 <= t < t1]
            old = [k for t, k in self.frames if t < t0 - 60]
            for k in old:
                self.poses.pop(k, None)
                self.quality.pop(k, None)
            self.frames = [x for x in self.frames if x[0] >= t0 - 60]
            self.joints = [x for x in self.joints if x[0] >= t0 - 60]
        return frames, joints


def summarize(frames, joints):
    out = {'frames': len(frames), 'joint_readings': len(joints)}
    if joints:
        J = np.degrees(np.array(joints))
        out['joints_deg'] = [round(float(v), 4) for v in J.mean(axis=0)]
        out['joints_std_deg'] = [round(float(v), 4) for v in J.std(axis=0)]
    groups = {}
    for pose, qual in frames:
        if pose is not None and qual is not None:
            groups.setdefault(qual[2], []).append((pose, qual))
    out['no_pose_frames'] = len(frames) - sum(len(g) for g in groups.values())
    out['groups'] = []
    for ids, got in sorted(groups.items(), key=lambda g: -len(g[1])):
        p, R = mean_pose([g[0][0] for g in got], [g[0][1] for g in got])
        turns = [math.degrees(np.linalg.norm(rotvec_from_matrix(g[0][1] @ R.T))) for g in got]
        out['groups'].append({
            'ids': list(ids), 'n': len(got),
            'share': round(len(got) / len(frames), 4) if frames else 0.0,
            'p': [float(v) for v in p], 'R': [float(v) for v in R.ravel()],
            'p_std_mm': [round(float(v), 4)
                         for v in 1000 * np.std([g[0][0] for g in got], axis=0)],
            'turn_from_mean_deg_max': round(float(max(turns)), 4),
            'reproj_px_median': round(float(np.median([g[1][0] for g in got])), 4),
            'ambiguity_median': round(float(np.median([g[1][1] for g in got])), 4)})
    return out


def sweep(pan, step, start):
    """(goal deg, label): pan from the start down to -pan, then up to +pan, in step deg."""
    down = np.arange(math.floor(start[0] / step) * step, -pan - 1e-9, -step)
    up = np.arange(-pan + step, pan + 1e-9, step)
    return ([([round(float(v), 3)] + list(start[1:]), 'down') for v in down]
            + [([round(float(v), 3)] + list(start[1:]), 'up') for v in up])


LAYOUT_PANS = (-10.0, -20.0, -30.0, -40.0, 35.0, 45.0, 55.0)
# (label, wrist_flex change, wrist_roll change) in deg
LAYOUT_TURNS = (('start', 0.0, 0.0), ('roll+20', 0.0, 20.0), ('roll-20', 0.0, -20.0),
                ('flex+12', 12.0, 0.0), ('flex-12', -12.0, 0.0))


def layout_poses(start):
    """(goal deg, label) for the layout capture, pan by pan."""
    out = []
    for pan in LAYOUT_PANS:
        for label, dflex, droll in LAYOUT_TURNS:
            goal = [pan] + list(start[1:])
            goal[3] += dflex
            goal[4] += droll
            out.append(([round(float(v), 3) for v in goal], label))
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='check the gripper board over a pan sweep')
    ap.add_argument('--name', required=True)
    ap.add_argument('--operator', required=True)
    ap.add_argument('--pan', type=float, default=85.0)
    ap.add_argument('--step', type=float, default=5.0)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START)
    ap.add_argument('--settle', type=float, default=0.7)
    ap.add_argument('--record', type=float, default=1.5)
    ap.add_argument('--stop-temp', type=float, default=50.0)
    ap.add_argument('--layout', action='store_true',
                    help='poses for fitting the board layout instead of the pan sweep')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'board'))
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    name = f'{datetime.now():%Y%m%d}_{args.name}'
    trial_id = f'{datetime.now():%Y%m%d}_board_{args.name}'
    path = os.path.join(args.out_dir, f'{name}_board.yaml')
    if os.path.exists(path) or os.path.exists(os.path.join(args.trials_dir, trial_id)):
        sys.exit(f'{name} already exists, it is never replaced')
    pans = (layout_poses(args.start_deg) if args.layout
            else sweep(args.pan, args.step, args.start_deg))
    c = ControllerClient('observo_board_check')
    rec = BoardRecorder(c.node)
    logger, results, status = None, [], 'complete'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        if args.layout:
            input(f'Torque on, start pose, then {len(pans)} layout poses (shoulder_pan -40 to '
                  '55 deg, wrist_roll +-20, wrist_flex +-12). Hand near the stop. Enter ')
        else:
            input(f'Torque on, start pose, then {len(pans)} pan steps of {args.step:g} deg '
                  f'from {pans[0][0][0]:g} down to {-args.pan:g} and up to {args.pan:g} deg, '
                  'other joints at the start pose. Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  start pose: {c.goto(args.start_deg)}')
        logger = Logger(repo, args.trials_dir, trial_id, 'board', -1, args.operator,
                        'board layout capture' if args.layout else
                        f'board check, pan sweep +-{args.pan:g} deg in {args.step:g} deg')
        for k, (goal, direction) in enumerate(pans):
            if c.temps and max(c.temps) >= args.stop_temp:
                raise RuntimeError(f'a servo is at {max(c.temps):.0f} C')
            pan = goal[0]
            result = c.goto(goal)
            time.sleep(args.settle)
            t0 = time.time()
            time.sleep(args.record)
            s = summarize(*rec.window(t0, time.time()))
            s.update({'k': k, 'pan_goal_deg': pan, 'goal_deg': goal, 'direction': direction,
                      'goto': result,
                      'temp_max_c': max(c.temps) if c.temps else None})
            results.append(s)
            got = ', '.join(f'{"+".join(map(str, g["ids"]))} {100 * g["share"]:.0f}%'
                            for g in s['groups'])
            print(f'  {k + 1:2d}/{len(pans)} pan {pan:+6.1f} {direction:7s} '
                  f'{got or "no gripper pose"}'
                  f', hottest {s["temp_max_c"]} C', flush=True)
        print(f'  start pose: {c.goto(args.start_deg)}')
    except KeyboardInterrupt:
        status = 'stopped by Ctrl-C'
        c.trigger('stop')
    except RuntimeError as err:
        status = f'stopped: {err}'
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
    finally:
        print(logger.stop() if logger else 'no logger')
        c.close()
    print(status)
    if not results:
        sys.exit('nothing captured, nothing saved')
    os.makedirs(args.out_dir, exist_ok=True)
    board_file = os.path.join(repo, 'config', 'gripper_board.yaml')
    data = {'trial_id': trial_id, 'made': datetime.now().isoformat(timespec='seconds'),
            'status': status, 'operator': args.operator,
            'mode': 'layout' if args.layout else 'sweep', 'pan_deg': args.pan,
            'step_deg': args.step, 'start_deg': list(args.start_deg),
            'settle_s': args.settle, 'record_s': args.record,
            'git_commit': git(repo, 'rev-parse', 'HEAD'),
            'git_has_uncommitted_changes': bool(git(repo, 'status', '--porcelain')),
            'calibration_sha256': sha256(os.path.join(repo, 'config', 'observo_follower.json')),
            'gripper_board_sha256': sha256(board_file),
            'steps': results}
    with open(path, 'x') as f:
        f.write('# gripper board check, made by scripts/board_check.py. p in m and R row by '
                'row (gripper_pose in the camera frame, grouped by the marker ids used), '
                'joints in deg\n')
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f'saved {os.path.relpath(path, repo)}\n  sha256 {sha256(path)}')


if __name__ == '__main__':
    main()
