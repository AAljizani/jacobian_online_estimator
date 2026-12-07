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

# Makes the trial order for a robustness batch (stretch 2) and saves it to data/trial_orders/.
# Moves nothing.
#
#   /usr/bin/python3 scripts/make_robustness_order.py --batch rb1 --repeats 2 \
#       --estimators broyden kalman model --targets "A:8 -6 5 7 8" "C:5 5 -5 8 8"
#
# Two kinds of trial, both from the start pose and the good J0:
#   target_change  servo toward the first target, and after --change-s in run_robustness.py
#                  switch to the second one while the arm is still moving
#   disturbance    servo to the first target, then the joints get knocked off by a goto
#                  (--kick-deg in run_robustness.py) and the servo starts again to the same
#                  target
# The order has every (estimator, kind) pair once per block, shuffled, at most --max-run of one
# estimator in a row (trial_order.make_order). Saves <date>_<batch>_seed<s>.csv and
# _targets.yaml in the same form as make_sequence_order.py, so prepare_batch.py takes it.
import argparse
from datetime import date
import os
import secrets
import sys

from jacobian_online_estimator.trial_order import (balance, condition_rows, make_order,
                                                   SEQUENCE_FIELDS, write)
import yaml

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
KINDS = ['target_change', 'disturbance']


def target(text):
    try:
        label, rest = text.split(':')
        deg = [float(v) for v in rest.split()]
    except ValueError:
        raise argparse.ArgumentTypeError('a target looks like "A:8 -6 5 7 8"')
    if not label.isalpha() or len(deg) != 5 or max(abs(v) for v in deg) > 10:
        raise argparse.ArgumentTypeError('a target is a letter and 5 offsets, each 10 or less')
    return label, deg


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='trial order for a robustness batch')
    ap.add_argument('--batch', required=True)
    ap.add_argument('--targets', type=target, nargs=2, required=True,
                    help='first and second target (the second is only for target_change)')
    ap.add_argument('--estimators', nargs='+', default=['broyden', 'kalman', 'model'])
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--seed', type=int)
    ap.add_argument('--max-run', type=int, default=2)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--out-dir', default=os.path.join(here, 'data', 'trial_orders'))
    args = ap.parse_args()
    if not args.batch.isalnum():
        sys.exit('batch name: letters and digits only')
    if not set(args.estimators) <= {'broyden', 'kalman', 'model'}:
        sys.exit('estimators: broyden, kalman, model')
    (a, _), (b, _) = args.targets
    if a == b:
        sys.exit('the two targets need different letters')
    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    today = date.today().strftime('%Y%m%d')
    order = make_order(args.estimators, KINDS, args.repeats, seed, args.max_run)
    table = condition_rows(order, KINDS, [a, b], args.batch, seed, today)
    for r in table:
        r['targets'] = f'{a} {b}' if r['condition'] == 'target_change' else a
    stem = os.path.join(args.out_dir, f'{today}_{args.batch}_seed{seed}')
    if os.path.exists(stem + '_targets.yaml'):
        sys.exit(f'{stem}_targets.yaml already exists, an order is never replaced')
    try:
        write(stem + '.csv', table, SEQUENCE_FIELDS)
    except FileExistsError as e:
        sys.exit(str(e))
    with open(stem + '_targets.yaml', 'x') as f:
        f.write('# targets (offsets in deg from the start pose) for a robustness batch, made by '
                'scripts/make_robustness_order.py\n')
        yaml.safe_dump({'batch': args.batch, 'seed': seed, 'start_deg': args.start_deg,
                        'targets': dict(args.targets), 'kinds': KINDS}, f, sort_keys=False)
    print(f'seed {seed}, {len(table)} trials, saved to {stem}.csv and {stem}_targets.yaml')
    for line in balance(order):
        print(f'  {line}')
    for r in table:
        print(f'{r["order"]:3d}  {r["estimator"]:8s} {r["condition"]:14s} {r["targets"]}')


if __name__ == '__main__':
    main()
