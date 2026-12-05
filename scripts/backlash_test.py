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


# Backlash floor test: how much a joint's servo shaft turns after a reversal before the link
# (and the marker on the gripper) moves. The encoder only sees the shaft, so play between the
# shaft, the horn and the link only shows up on the camera. Needs bringup running and
# install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/backlash_test.py --name rig1 --operator Abdullah
#
# For each repeat, each joint and each direction d (+1 and -1), around the start pose:
#   1. go to start plus d x preload on that joint, then back to start. The last move was in -d,
#      so the play sits on the wrong side for a move in +d
#   2. hold still and record (step 0), then step the goal by d x step-deg on that joint, waiting
#      settle-s and recording window-s after each step, until sweep-deg
#   3. back to the start pose
# A trial logger records joint_states, gripper_pose and everything else, in
# data/raw/backlash/<date>_backlash_<name>/. This script writes the step timeline to
# data/raw/backlash/<date>_backlash_<name>_steps.csv (one row per recording window, times in
# seconds on the same clock as the logger's recv column). Both are made read-only.
# analysis/backlash_floor.py turns them into a backlash per joint and direction.
#
# Defaults: 3 repeats, all 5 joints, 0.2 deg steps over 4 deg, 4 deg preload. That is 30 sweeps
# and takes about 15 minutes. Every move stays within preload or sweep of the start pose.
import argparse
import csv
from datetime import datetime
import hashlib
import os
import stat
import sys
import time

from jacobian_online_estimator.controller_client import ControllerClient, NAMES
from run_batch import Logger

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
FIELDS = ['rep', 'joint', 'direction', 'step', 'goal_offset_deg', 't_start', 't_end',
          'result']


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def sweep(c, args, rep, j, d, rows):
    def goal(offset):
        g = list(args.start_deg)
        g[j] += offset
        return g

    c.goto(goal(d * args.preload_deg))
    c.goto(args.start_deg)
    n = int(round(args.sweep_deg / args.step_deg))
    for k in range(n + 1):
        result = c.goto(goal(d * k * args.step_deg)) if k else 'start'
        time.sleep(args.settle_s)
        t0 = time.time()
        time.sleep(args.window_s)
        rows.append({'rep': rep, 'joint': NAMES[j], 'direction': d, 'step': k,
                     'goal_offset_deg': round(d * k * args.step_deg, 4), 't_start': f'{t0:.3f}',
                     't_end': f'{time.time():.3f}', 'result': result})
    c.goto(args.start_deg)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='backlash floor test with the camera')
    ap.add_argument('--name', required=True, help='letters and digits, like rig1')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--joints', nargs='+', default=NAMES, choices=NAMES)
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--step-deg', type=float, default=0.2)
    ap.add_argument('--sweep-deg', type=float, default=4.0)
    ap.add_argument('--preload-deg', type=float, default=4.0)
    ap.add_argument('--settle-s', type=float, default=0.5)
    ap.add_argument('--window-s', type=float, default=0.3)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'backlash'))
    args = ap.parse_args()
    if not args.name.isalnum():
        sys.exit('name: letters and digits only')
    if max(args.sweep_deg, args.preload_deg) > 10 or args.step_deg <= 0:
        sys.exit('sweep and preload have to be 10 deg or less, and the step more than 0')
    trial_id = f'{datetime.now():%Y%m%d}_backlash_{args.name}'
    steps_path = os.path.join(args.out_dir, f'{trial_id}_steps.csv')
    if os.path.exists(steps_path) or os.path.exists(os.path.join(args.out_dir, trial_id)):
        sys.exit(f'{trial_id} already exists, a test is never replaced')

    c = ControllerClient('observo_backlash')
    rows, logger, status = [], None, 'complete'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input(f'Torque on, start pose, then {args.reps} x {len(args.joints)} joints x 2 '
              f'directions of small steps. Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        print(f'  {c.goto(args.start_deg)}')
        notes = (f'backlash test: step {args.step_deg} deg, sweep {args.sweep_deg} deg, preload '
                 f'{args.preload_deg} deg, settle {args.settle_s} s, window {args.window_s} s, '
                 f'start {args.start_deg} deg, joints {args.joints}, reps {args.reps}')
        logger = Logger(repo, args.out_dir, trial_id, 'backlash', -1, args.operator, notes)
        for rep in range(1, args.reps + 1):
            for name in args.joints:
                for d in (1, -1):
                    t = time.time()
                    sweep(c, args, rep, NAMES.index(name), d, rows)
                    print(f'  rep {rep} {name:13s} {"+" if d > 0 else "-"}  done in '
                          f'{time.time() - t:.0f} s, hottest servo '
                          f'{max(c.temps) if c.temps else float("nan"):.0f} C', flush=True)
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
        saved = logger.stop() if logger else 'no logger'
        c.close()
        if rows:
            os.makedirs(args.out_dir, exist_ok=True)
            with open(steps_path, 'x', newline='') as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            os.chmod(steps_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            print(f'{len(rows)} windows in {steps_path}\n  sha256 {sha256(steps_path)}')
        print(saved)
        print(status)
        if status != 'complete':
            sys.exit(1)


if __name__ == '__main__':
    main()
