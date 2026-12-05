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


# Runs the test moves at the start pose and saves the starting Jacobian (J0) to a file, so
# every trial of a batch can start both estimators from the same J0. Needs bringup running and
# install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/make_j0.py --name pilot1
#
# Steps: torque on, go to the start pose, test moves (explore service), then save the J0 from
# the controller's explore_done event to data/raw/j0/<date>_<name>.yaml with the test moves
# (dQ in rad, dX in m and L times rad), the step size, the start pose asked for and the joints
# measured there, and the git commit. The file is made read-only and its sha256 is printed for
# the data manifest. The estimator node can load it with initial_jacobian_file, and
# scripts/run_batch.py sends it before every trial.
import argparse
from datetime import datetime
import hashlib
import os
import stat
import subprocess
import sys

from jacobian_online_estimator.controller_client import ControllerClient
import numpy as np
import yaml

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]


def git(repo, *args):
    r = subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True)
    return r.stdout.strip()


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='run the test moves and save J0')
    ap.add_argument('--name', required=True, help='letters and digits, like pilot1')
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--out-dir', default=os.path.join(here, 'data', 'raw', 'j0'))
    args = ap.parse_args()
    if not args.name.isalnum():
        sys.exit('name: letters and digits only')
    path = os.path.join(args.out_dir, f'{datetime.now():%Y%m%d}_{args.name}.yaml')
    if os.path.exists(path):
        sys.exit(f'{path} already exists, a J0 file is never replaced')

    c = ControllerClient('observo_make_j0')
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input('Torque on, then the start pose and the test moves. Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  {c.goto(args.start_deg)}')
        q_start = None if c.q is None else np.degrees(c.q).round(2).tolist()
        since = len(c.events)
        print(f'  {c.run_service("explore", "idle: test moves done", 60.0)}')
        done = [e for e in c.events[since:] if e.get('event') == 'explore_done']
        if not done:
            raise RuntimeError('no explore_done event came in')
        e = done[-1]
        J0 = np.asarray(e['J0'], dtype=float)
        data = {
            'jacobian': [float(v) for v in J0.reshape(-1)],
            'made': datetime.now().isoformat(timespec='seconds'),
            'start_pose_goal_deg': [float(v) for v in args.start_deg],
            'start_pose_measured_deg': q_start,
            'explore_step_rad': e.get('step_rad'),
            'test_moves_dq_rad': e.get('dQ'),
            'test_moves_dx': e.get('dX'),
            'git_commit': git(here, 'rev-parse', 'HEAD'),
            'git_has_uncommitted_changes': bool(git(here, 'status', '--porcelain')),
        }
        os.makedirs(args.out_dir, exist_ok=True)
        with open(path, 'x') as f:
            f.write('# starting Jacobian (6x5, row by row) from the test moves, '
                    'made by scripts/make_j0.py\n')
            yaml.safe_dump(data, f, sort_keys=False)
        os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        with open(path, 'rb') as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        print(f'saved {path}\n  sha256 {digest}')
        print(f'  smallest singular value of J0: {np.linalg.svd(J0, compute_uv=False)[-1]:.4f}')
    except KeyboardInterrupt:
        print('\nCtrl-C, sending stop')
        c.trigger('stop')
        sys.exit(1)
    except RuntimeError as err:
        sys.exit(f'stopped: {err}')
    finally:
        c.close()


if __name__ == '__main__':
    main()
