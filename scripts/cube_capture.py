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
# Captures the poses of a cube plan (scripts/plan_cube_poses.py): every gripper marker's own
# pose, not only ID 1. Needs bringup running and install/setup.bash sourced. The arm moves:
# run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/cube_capture.py data/handeye/<date>_<name>_plan.yaml \
#       --operator Abdullah
#
# Steps: torque on, start pose, then every pose of the plan in its order: goto (split in
# pieces of at most --max-move deg per joint, so no goto runs into the controller's timeout),
# wait --settle s, then record --record s of marker_<id>/pose for every id in --markers,
# marker_4/pose as the frame count (ID 4 is fixed on the table and always seen), joint
# readings and temperatures. Per pose and marker it saves the share of frames with that
# marker, the mean pose (mean position, rotation closest to the average) and its spread, and
# the largest turn of a frame from the mean. A marker counts as usable at a pose if it was in
# at least --min-seen of the frames and no frame turned more than 5 deg from the mean (a
# flip). It stops if any servo reaches --stop-temp C. Back to the start pose at the end.
# A trial logger records everything to data/raw/trials/<date>_cube_<name>. The results go to
# data/raw/handeye/<date>_<name>_capture.yaml, read-only, sha256 printed.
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
import yaml

CLOCK_ID = 4  # fixed marker, seen in every frame


class MarkerRecorder:
    """Keeps every marker pose and joint reading with its receive time."""

    def __init__(self, node, ids):
        self.lock = threading.Lock()
        self.poses = {i: [] for i in ids + [CLOCK_ID]}
        self.joints = []
        for i in self.poses:
            node.create_subscription(PoseStamped, f'marker_{i}/pose',
                                     lambda m, i=i: self.on_pose(i, m), 200)
        node.create_subscription(JointState, 'joint_states', self.on_joints, 100)

    def on_pose(self, i, m):
        p = [m.pose.position.x, m.pose.position.y, m.pose.position.z]
        q = [m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
             m.pose.orientation.w]
        with self.lock:
            self.poses[i].append((time.time(), np.array(p), matrix_from_quat(q)))

    def on_joints(self, m):
        try:
            q = [m.position[list(m.name).index(n)] for n in NAMES]
        except ValueError:
            return
        with self.lock:
            self.joints.append((time.time(), q))

    def window(self, t0, t1):
        with self.lock:
            poses = {i: [(p, R) for t, p, R in v if t0 <= t < t1] for i, v in self.poses.items()}
            joints = [q for t, q in self.joints if t0 <= t < t1]
            for i in self.poses:
                self.poses[i] = [x for x in self.poses[i] if x[0] >= t0 - 60]
            self.joints = [x for x in self.joints if x[0] >= t0 - 60]
        return poses, joints


def summarize(poses, joints, ids, min_seen):
    frames = len(poses[CLOCK_ID])
    out = {'frames': frames, 'joint_readings': len(joints)}
    if joints:
        J = np.degrees(np.array(joints))
        out['joints_deg'] = [round(float(v), 4) for v in J.mean(axis=0)]
        out['joints_std_deg'] = [round(float(v), 4) for v in J.std(axis=0)]
    markers = {}
    for i in ids:
        got = poses[i]
        seen = len(got) / frames if frames else 0.0
        m = {'seen': round(min(seen, 1.0), 4), 'n': len(got)}
        if got:
            p, R = mean_pose([g[0] for g in got], [g[1] for g in got])
            turns = [math.degrees(np.linalg.norm(rotvec_from_matrix(g[1] @ R.T))) for g in got]
            m.update({'p': [float(v) for v in p], 'R': [float(v) for v in R.ravel()],
                      'p_std_mm': [round(float(v), 4)
                                   for v in 1000 * np.std([g[0] for g in got], axis=0)],
                      'turn_from_mean_deg_median': round(float(np.median(turns)), 4),
                      'turn_from_mean_deg_max': round(float(np.max(turns)), 4)})
            why = []
            if seen < min_seen:
                why.append(f'seen in {100 * seen:.0f} percent of frames')
            if max(turns) > 5.0:
                why.append(f'a frame turned {max(turns):.1f} deg from the mean')
            m['usable'] = not why and 'joints_deg' in out
            m['why'] = '; '.join(why) if why else 'ok'
        else:
            m.update({'usable': False, 'why': 'not seen'})
        markers[i] = m
    out['markers'] = markers
    return out


def goto_split(c, goal, here, max_move):
    """Go to goal in pieces of at most max_move deg per joint."""
    goal, here = np.asarray(goal, float), np.asarray(here, float)
    pieces = max(1, int(math.ceil(np.max(np.abs(goal - here)) / max_move)))
    result = ''
    for k in range(1, pieces + 1):
        result = c.goto(list(here + (goal - here) * k / pieces))
    return result if pieces == 1 else f'{pieces} pieces, {result}'


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='capture the cube calibration poses')
    ap.add_argument('plan_yaml', help='from scripts/plan_cube_poses.py')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--markers', type=int, nargs='+', default=[1, 7, 8, 11])
    ap.add_argument('--settle', type=float, default=1.0)
    ap.add_argument('--record', type=float, default=2.0)
    ap.add_argument('--min-seen', type=float, default=0.9)
    ap.add_argument('--max-move', type=float, default=90.0)
    ap.add_argument('--stop-temp', type=float, default=50.0)
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'handeye'))
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    with open(args.plan_yaml) as f:
        plan = yaml.safe_load(f)
    name = f'{datetime.now():%Y%m%d}_{plan["name"]}'
    trial_id = f'{datetime.now():%Y%m%d}_cube_{plan["name"]}'
    path = os.path.join(args.out_dir, f'{name}_capture.yaml')
    if os.path.exists(path) or os.path.exists(os.path.join(args.trials_dir, trial_id)):
        sys.exit(f'{name} already exists, it is never replaced')
    c = ControllerClient('observo_cube_capture')
    rec = MarkerRecorder(c.node, list(args.markers))
    logger, results, status = None, [], 'complete'
    here = plan['start_deg']
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input(f'Torque on, start pose, then {len(plan["poses"])} poses (shoulder_pan up to '
              f'{plan["settings"]["pan_range"]} deg each way). Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  start pose: {c.goto(plan["start_deg"])}')
        note = f'cube capture, plan {os.path.basename(args.plan_yaml)}'
        logger = Logger(repo, args.trials_dir, trial_id, 'cube', plan['seed'],
                        args.operator, note)
        for pose in plan['poses']:
            if c.temps and max(c.temps) >= args.stop_temp:
                raise RuntimeError(f'a servo is at {max(c.temps):.0f} C')
            result = goto_split(c, pose['goal_deg'], here, args.max_move)
            here = pose['goal_deg']
            time.sleep(args.settle)
            t0 = time.time()
            time.sleep(args.record)
            s = summarize(*rec.window(t0, time.time()), list(args.markers), args.min_seen)
            s.update({'n': pose['n'], 'role': pose['role'], 'goal_deg': pose['goal_deg'],
                      'expected_faces': sorted(pose['expected_faces_tilt_deg']),
                      'goto': result, 'temp_max_c': max(c.temps) if c.temps else None})
            results.append(s)
            got = ', '.join(f'ID {i} {100 * m["seen"]:.0f}%'
                            + ('' if m['usable'] else ' (not used)')
                            for i, m in s['markers'].items() if m['n'])
            print(f'  {pose["n"]:2d}/{len(plan["poses"])} {pose["role"]:8s} '
                  f'{got or "no gripper marker"}, hottest {s["temp_max_c"]} C', flush=True)
        print(f'  start pose: {goto_split(c, plan["start_deg"], here, args.max_move)}')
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
    data = {'plan_file': os.path.relpath(args.plan_yaml, repo),
            'plan_sha256': sha256(args.plan_yaml), 'trial_id': trial_id,
            'made': datetime.now().isoformat(timespec='seconds'), 'status': status,
            'operator': args.operator, 'markers': list(args.markers),
            'settle_s': args.settle, 'record_s': args.record, 'min_seen': args.min_seen,
            'git_commit': git(repo, 'rev-parse', 'HEAD'),
            'git_has_uncommitted_changes': bool(git(repo, 'status', '--porcelain')),
            'calibration_sha256': sha256(os.path.join(repo, 'config', 'observo_follower.json')),
            'poses': results}
    with open(path, 'x') as f:
        f.write('# cube calibration capture, made by scripts/cube_capture.py. p in m and R row '
                'by row (each marker in the camera frame, from marker_<id>/pose), joints in '
                'deg\n')
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    used = {i: sum(r['markers'][i]['usable'] for r in results) for i in args.markers}
    print(f'saved {os.path.relpath(path, repo)}, usable poses per marker {used}\n'
          f'  sha256 {sha256(path)}')


if __name__ == '__main__':
    main()
