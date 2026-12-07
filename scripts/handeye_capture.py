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

# Captures the poses for the hand-eye and kinematic calibration. Needs bringup running and
# install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/handeye_capture.py data/handeye/<date>_<name>_plan.yaml \
#       --operator Abdullah
#
# Steps: torque on, start pose, then every pose of the plan in its order (gotos only, no
# servoing, no test moves): goto, wait --settle s, then record --record s of gripper poses
# (marker ID 1 only), joint readings and servo temperatures. Per pose it saves the mean marker
# pose (mean position, rotation closest to the average), the spread of the frames, the share
# of frames with the marker, ambiguity and reprojection error, and the mean joint angles. A
# pose is marked unusable (kept in the file) if the marker was in under 95 percent of the
# frames, a frame turned more than 5 deg from the mean (a flip), or the median ambiguity was
# over 0.6. It stops if any servo reaches --stop-temp C. Back to the start pose at the end.
# A trial logger records everything to data/raw/trials/<date>_handeye_<name>. The results go
# to data/raw/handeye/<date>_<name>_capture.yaml, read-only, sha256 printed.
import argparse
from datetime import datetime
import hashlib
import os
import stat
import subprocess
import sys
import threading
import time

from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.controller_client import ControllerClient, NAMES
from jacobian_online_estimator.handeye import mean_pose
from jacobian_online_estimator.pose_math import matrix_from_quat, rotvec_from_matrix
import numpy as np
from run_batch import Logger
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
import yaml


class Recorder:
    """Keeps the gripper poses, their quality rows and joint readings, with receive times."""

    def __init__(self, node):
        self.lock = threading.Lock()
        self.poses, self.quality, self.joints = [], [], []
        node.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 200)
        node.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality,
                                 200)
        node.create_subscription(JointState, 'joint_states', self.on_joints, 100)

    def on_pose(self, m):
        stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        p = [m.pose.position.x, m.pose.position.y, m.pose.position.z]
        q = [m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
             m.pose.orientation.w]
        with self.lock:
            self.poses.append((stamp, np.array(p), matrix_from_quat(q)))

    def on_quality(self, m):
        with self.lock:
            self.quality.append((time.time(), list(m.data)))

    def on_joints(self, m):
        try:
            q = [m.position[list(m.name).index(n)] for n in NAMES]
        except ValueError:
            return
        with self.lock:
            self.joints.append((time.time(), q))

    def window(self, t0, t1):
        """Frames, quality rows and joint readings received between t0 and t1."""
        with self.lock:
            qual = [d for t, d in self.quality if t0 <= t < t1]
            joints = [q for t, q in self.joints if t0 <= t < t1]
            stamps = np.array([x[0] for x in self.poses])
            frames = []
            for d in qual:
                if len(d) >= 4 and np.isfinite(d[1]) and len(stamps):
                    k = int(np.argmin(np.abs(stamps - d[0])))
                    if abs(stamps[k] - d[0]) < 1e-3:  # the same camera frame
                        frames.append((d, self.poses[k][1:]))
            self.poses = [x for x in self.poses if x[0] >= stamps.max() - 60] if len(stamps) \
                else []
            self.quality = [x for x in self.quality if x[0] >= t0 - 60]
            self.joints = [x for x in self.joints if x[0] >= t0 - 60]
        return qual, frames, joints


def summarize(qual, frames, joints):
    """Mean pose, spread and quality of one recording window."""
    ones = [(d, pose) for d, pose in frames if [int(v) for v in d[3:]] == [1]]
    out = {'quality_rows': len(qual), 'frames_id1': len(ones),
           'seen': round(len(ones) / len(qual), 4) if qual else 0.0,
           'joint_readings': len(joints)}
    if joints:
        J = np.degrees(np.array(joints))
        out['joints_deg'] = [round(float(v), 4) for v in J.mean(axis=0)]
        out['joints_std_deg'] = [round(float(v), 4) for v in J.std(axis=0)]
    if not ones:
        out.update({'usable': False, 'why': 'marker ID 1 not seen'})
        return out
    ps = np.array([pose[0] for _, pose in ones])
    Rs = [pose[1] for _, pose in ones]
    p, R = mean_pose(ps, Rs)
    turn = [np.degrees(np.linalg.norm(rotvec_from_matrix(Ri @ R.T))) for Ri in Rs]
    amb = [d[2] for d, _ in ones]
    out.update({'p': [float(v) for v in p], 'R': [float(v) for v in R.reshape(-1)],
                'p_std_mm': [round(float(v), 4) for v in 1000 * ps.std(axis=0)],
                'turn_from_mean_deg_median': round(float(np.median(turn)), 4),
                'turn_from_mean_deg_max': round(float(np.max(turn)), 4),
                'ambiguity_median': round(float(np.median(amb)), 4),
                'ambiguity_max': round(float(np.max(amb)), 4),
                'reproj_px_median': round(float(np.median([d[1] for d, _ in ones])), 4)})
    why = []
    if out['seen'] < 0.95:
        why.append(f'marker in {100 * out["seen"]:.0f} percent of frames')
    if out['turn_from_mean_deg_max'] > 5.0:
        why.append('a frame turned over 5 deg from the mean (flip)')
    if out['ambiguity_median'] > 0.6:
        why.append('median ambiguity over 0.6')
    if 'joints_deg' not in out:
        why.append('no joint readings')
    out['usable'] = not why
    out['why'] = '; '.join(why) if why else 'ok'
    return out


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def git(repo, *args):
    r = subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True)
    return r.stdout.strip()


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='capture the hand-eye calibration poses')
    ap.add_argument('plan_yaml', help='from scripts/plan_handeye_poses.py')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--settle', type=float, default=1.0)
    ap.add_argument('--record', type=float, default=2.0)
    ap.add_argument('--stop-temp', type=float, default=50.0)
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'handeye'))
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    with open(args.plan_yaml) as f:
        plan = yaml.safe_load(f)
    name = f'{datetime.now():%Y%m%d}_{plan["name"]}'
    trial_id = f'{datetime.now():%Y%m%d}_handeye_{plan["name"]}'
    path = os.path.join(args.out_dir, f'{name}_capture.yaml')
    if os.path.exists(path) or os.path.exists(os.path.join(args.trials_dir, trial_id)):
        sys.exit(f'{name} already exists, it is never replaced')
    c = ControllerClient('observo_handeye_capture')
    rec = Recorder(c.node)
    logger, results, status = None, [], 'complete'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input(f'Torque on, start pose, then {len(plan["poses"])} poses (gotos only, up to '
              f'{plan["settings"]["range"]} deg from the start pose). Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  start pose: {c.goto(plan["start_deg"])}')
        note = f'hand-eye capture, plan {os.path.basename(args.plan_yaml)}'
        logger = Logger(repo, args.trials_dir, trial_id, 'handeye', plan['seed'],
                        args.operator, note)
        for pose in plan['poses']:
            if c.temps and max(c.temps) >= args.stop_temp:
                raise RuntimeError(f'a servo is at {max(c.temps):.0f} C')
            result = c.goto(pose['goal_deg'])
            time.sleep(args.settle)
            t0 = time.time()
            time.sleep(args.record)
            s = summarize(*rec.window(t0, time.time()))
            s.update({'n': pose['n'], 'role': pose['role'], 'goal_deg': pose['goal_deg'],
                      'goto': result, 'temp_max_c': max(c.temps) if c.temps else None})
            results.append(s)
            print(f'  {pose["n"]:2d}/{len(plan["poses"])} {pose["role"]:4s} {s["why"]}, '
                  f'marker {100 * s["seen"]:.0f} percent, ambiguity '
                  f'{s.get("ambiguity_median", float("nan")):.2f}, '
                  f'hottest {s["temp_max_c"]} C', flush=True)
        print(f'  start pose: {c.goto(plan["start_deg"])}')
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
            'operator': args.operator, 'settle_s': args.settle, 'record_s': args.record,
            'git_commit': git(repo, 'rev-parse', 'HEAD'),
            'git_has_uncommitted_changes': bool(git(repo, 'status', '--porcelain')),
            'calibration_sha256': sha256(os.path.join(repo, 'config', 'observo_follower.json')),
            'poses': results}
    with open(path, 'x') as f:
        f.write('# hand-eye calibration capture, made by scripts/handeye_capture.py. p in m and '
                'R row by row (marker ID 1 in the camera frame), joints in deg\n')
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    usable = sum(r['usable'] for r in results)
    print(f'saved {os.path.relpath(path, repo)}, {usable} of {len(results)} poses usable\n'
          f'  sha256 {sha256(path)}')


if __name__ == '__main__':
    main()
