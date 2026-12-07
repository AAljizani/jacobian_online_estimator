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


# Makes the trial order for a batch and saves it to data/trial_orders/. Moves nothing.
# Gets a target sequence batch ready: J0 at the start pose, then for each target the gripper
# pose to servo to and a probe Jacobian from test moves there. Needs bringup running and
# install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/prepare_batch.py \
#       data/trial_orders/<date>_<batch>_seed<seed>_targets.yaml --operator Abdullah
#   /usr/bin/python3 scripts/prepare_batch.py <targets.yaml> --operator Abdullah \
#       --captures-only --compare data/raw/sequences/<date>_<batch>_prep.yaml
#
# Steps: torque on, start pose, test moves there (J0). Then for each target in turn: start
# pose, the target, capture the gripper pose (set_target_here), test moves there (probe J),
# back to the start pose. With --captures-only it skips all the test moves and only captures
# the target poses again, for the check at the end of a batch that nothing on the rig moved,
# and --compare prints how far each capture is from the one in another prep file.
# A trial logger records everything to data/raw/trials/<date>_<batch>_prep (or _end). The
# results go to data/raw/sequences/<date>_<batch>_prep.yaml (or _end.yaml), read-only, sha256
# printed. The test moves are 10 deg per joint (explore_step_rad), so the arm goes at most
# 10 deg past a target on one joint at a time.
import argparse
from datetime import datetime
import hashlib
import os
import stat
import subprocess
import sys

from jacobian_online_estimator.controller_client import ControllerClient
from jacobian_online_estimator.pose_math import rotvec_from_matrix
import numpy as np
from run_batch import Logger
import yaml


def git(repo, *args):
    r = subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True)
    return r.stdout.strip()


def explore(c):
    """Run the test moves where the arm is. Returns J (30), dQ, dX and the step size."""
    since = len(c.events)
    c.run_service('explore', 'idle: test moves done', 60.0)
    done = [e for e in c.events[since:] if e.get('event') == 'explore_done']
    if not done:
        raise RuntimeError('no explore_done event came in')
    e = done[-1]
    return {'jacobian': [float(v) for v in np.asarray(e['J0'], float).reshape(-1)],
            'test_moves_dq_rad': e.get('dQ'), 'test_moves_dx': e.get('dX'),
            'explore_step_rad': e.get('step_rad')}


def capture(c):
    """Capture the gripper pose where the arm is. Returns p (m) and R (9, row by row)."""
    since = len(c.events)
    c.run_service('set_target_here', 'idle: target captured', 10.0)
    got = [e for e in c.events[since:] if e.get('event') == 'target'
           and e.get('source') == 'set_target_here']
    if not got:
        raise RuntimeError('no target event came in')
    return ([float(v) for v in got[-1]['p']],
            [float(v) for v in np.asarray(got[-1]['R'], float).reshape(-1)])


def degrees(q):
    return None if q is None else [round(float(v), 3) for v in np.degrees(q)]


def compare(data, other_path):
    with open(other_path) as f:
        other = yaml.safe_load(f)['targets']
    print(f'capture differences from {other_path}:')
    for k, t in data['targets'].items():
        if k not in other:
            continue
        dp = 1000 * np.linalg.norm(np.subtract(t['p'], other[k]['p']))
        R1 = np.reshape(t['R'], (3, 3))
        R0 = np.reshape(other[k]['R'], (3, 3))
        dr = np.degrees(np.linalg.norm(rotvec_from_matrix(R1 @ R0.T)))
        print(f'  {k}: {dp:.2f} mm, {dr:.2f} deg')


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='J0, target poses and probe J for a batch')
    ap.add_argument('targets_yaml', help='from scripts/make_sequence_order.py')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--captures-only', action='store_true')
    ap.add_argument('--compare', help='a prep yaml to compare the captures to')
    ap.add_argument('--suffix', default='',
                    help='added to the name for a repeat, 2 gives <batch>_end2')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'sequences'))
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    with open(args.targets_yaml) as f:
        plan = yaml.safe_load(f)
    start = [float(v) for v in plan['start_deg']]
    kind = 'end' if args.captures_only else 'prep'
    name = f'{datetime.now():%Y%m%d}_{plan["batch"]}_{kind}{args.suffix}'
    path = os.path.join(args.out_dir, f'{name}.yaml')
    if os.path.exists(path) or os.path.exists(os.path.join(args.trials_dir, name)):
        sys.exit(f'{name} already exists, it is never replaced')

    c = ControllerClient('observo_prepare_batch')
    logger, data, status = None, None, 'complete'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input(f'Torque on, start pose, then {len(plan["targets"])} targets'
              f'{"" if args.captures_only else " with test moves at each"}. '
              'Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  {c.goto(start)}')
        logger = Logger(repo, args.trials_dir, name, kind, plan['seed'], args.operator,
                        f'{kind} for batch {plan["batch"]}, targets file '
                        f'{os.path.basename(args.targets_yaml)}')
        data = {'batch': plan['batch'], 'made': datetime.now().isoformat(timespec='seconds'),
                'targets_file': os.path.basename(args.targets_yaml), 'start_deg': start,
                'start_measured_deg': degrees(c.q), 'targets': {},
                'git_commit': git(repo, 'rev-parse', 'HEAD'),
                'git_has_uncommitted_changes': bool(git(repo, 'status', '--porcelain'))}
        if not args.captures_only:
            print('  test moves at the start pose (J0)', flush=True)
            data['j0'] = explore(c)
        for k, off in plan['targets'].items():
            goal = [s + o for s, o in zip(start, off)]
            c.goto(start)
            print(f'  target {k}: {c.goto(goal)}', flush=True)
            t = {'offsets_deg': [float(v) for v in off], 'goal_deg': goal,
                 'measured_deg': degrees(c.q)}
            t['p'], t['R'] = capture(c)
            if not args.captures_only:
                probe = explore(c)
                t.update({f'probe_{a}': b for a, b in probe.items()})
            data['targets'][k] = t
            print(f'    captured at {np.round(1000 * np.array(t["p"]), 1)} mm', flush=True)
        c.goto(start)
    except KeyboardInterrupt:
        status = 'stopped by Ctrl-C'
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
    except RuntimeError as err:
        status = f'stopped: {err}'
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
    finally:
        print(logger.stop() if logger else 'no logger')
        c.close()
    if status != 'complete' or data is None:
        sys.exit(f'{status}. Nothing saved to {path}')
    os.makedirs(args.out_dir, exist_ok=True)
    with open(path, 'x') as f:
        f.write(f'# {kind} for a target sequence batch, made by scripts/prepare_batch.py. '
                'p in m and R row by row, camera frame. Jacobians 6x5 row by row\n')
        yaml.safe_dump(data, f, sort_keys=False)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    with open(path, 'rb') as f:
        print(f'saved {path}\n  sha256 {hashlib.sha256(f.read()).hexdigest()}')
    if args.compare:
        compare(data, args.compare)


if __name__ == '__main__':
    main()
