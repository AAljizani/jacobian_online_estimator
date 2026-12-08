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
# Makes the target sequences and the trial order for a target sequence batch and saves them to
# data/trial_orders/. Moves nothing.
#
#   /usr/bin/python3 scripts/make_sequence_order.py --batch main1 --sequences 4 --repeats 3 \
#       --targets "A:8 -6 5 7 8" "B:-6 4 -5 -6 8" "C:5 5 -5 8 8" \
#                 "D:-8 -4 6 -4 -8" "E:4 -6 6 -6 -8" "F:-4 6 -6 4 -8"
#
# Each target is a letter, then 5 joint offsets in deg from the start pose (each 10 deg or less).
# The wrist_roll offset can't be 0: the sequences run the targets with wrist_roll above 0 and
# the ones below 0 as two groups (jacobian_online_estimator/trial_order.py, make_sequences).
# The trial order has every (estimator, sequence) pair once per block, shuffled, at most
# --max-run of one estimator in a row. Without --seed a new seed is drawn. Saves
# <date>_<batch>_seed<seed>.csv (one row per trial) and <date>_<batch>_seed<seed>_targets.yaml
# (start pose, targets and sequences). Neither file is ever replaced.
#
# With --conditions (for example the wrong J0 batch) every trial runs the one --sequence given,
# and each block has every (estimator, condition) pair once instead:
#
#   /usr/bin/python3 scripts/make_sequence_order.py --batch wj1 --repeats 3 \
#       --conditions good rot_z60 pos_x2 flip_pan --sequence A C B E D F --targets ...
#
# The condition names are checked against jacobian_online_estimator/wrong_j0.py and
# dither_condition.py (dither_roll1.5 and the like start from the good J0).
import argparse
from datetime import date
import os
import secrets
import sys

from jacobian_online_estimator.dither_condition import dither_amplitude, j0_condition
from jacobian_online_estimator.trial_order import (
    balance, condition_rows, make_order, make_sequences, SEQUENCE_FIELDS, sequence_rows,
    write)
from jacobian_online_estimator.wrong_j0 import condition_j0
import numpy as np
import yaml

MAX_OFFSET_DEG = 10.0
START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]


def target(text):
    try:
        label, rest = text.split(':')
        deg = [float(v) for v in rest.split()]
    except ValueError:
        raise argparse.ArgumentTypeError('a target looks like "A:8 -6 5 7 8"')
    if not label.isalpha() or len(deg) != 5 or max(abs(v) for v in deg) > MAX_OFFSET_DEG:
        raise argparse.ArgumentTypeError(
            f'a target is a letter and 5 offsets in deg, each {MAX_OFFSET_DEG:.0f} or less')
    return label, deg


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='make target sequences and a seeded trial order')
    ap.add_argument('--batch', required=True, help='batch name, like main1 (letters, digits)')
    ap.add_argument('--targets', type=target, nargs='+', required=True)
    ap.add_argument('--sequences', type=int, default=4)
    ap.add_argument('--estimators', nargs='+', default=['broyden', 'kalman'])
    ap.add_argument('--repeats', type=int, default=3, help='blocks, each has every pair once')
    ap.add_argument('--seed', type=int, help='default: a new random seed')
    ap.add_argument('--max-run', type=int, default=2)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--out-dir', default=os.path.join(here, 'data', 'trial_orders'))
    ap.add_argument('--conditions', nargs='+',
                    help='J0 or dither conditions, see wrong_j0.py and dither_condition.py')
    ap.add_argument('--sequence', nargs='+', help='the one target order, with --conditions')
    args = ap.parse_args()
    if not args.batch.isalnum():
        sys.exit('batch name: letters and digits only')
    targets = dict(args.targets)
    if len(targets) != len(args.targets):
        sys.exit('a target letter is used twice')

    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    today = date.today().strftime('%Y%m%d')
    if args.conditions:
        if not args.sequence or sorted(args.sequence) != sorted(targets):
            sys.exit('with --conditions, --sequence has to list every target once')
        if len(set(args.conditions)) != len(args.conditions):
            sys.exit('a condition is listed twice')
        for name in args.conditions:
            try:
                condition_j0(np.eye(6, 5), j0_condition(name))
                dither_amplitude(name)
            except ValueError as e:
                sys.exit(str(e))
        sequences = [args.sequence]
        order = make_order(args.estimators, args.conditions, args.repeats, seed, args.max_run)
        table = condition_rows(order, args.conditions, args.sequence, args.batch, seed, today)
    else:
        if args.sequence:
            sys.exit('--sequence only goes with --conditions')
        try:
            sequences = make_sequences(targets, args.sequences, seed)
        except ValueError as e:
            sys.exit(str(e))
        order = make_order(args.estimators, sequences, args.repeats, seed, args.max_run)
        table = sequence_rows(order, sequences, args.batch, seed, today)
    stem = os.path.join(args.out_dir, f'{today}_{args.batch}_seed{seed}')
    if os.path.exists(stem + '_targets.yaml'):
        sys.exit(f'{stem}_targets.yaml already exists, an order is never replaced')
    try:
        write(stem + '.csv', table, SEQUENCE_FIELDS)
    except FileExistsError as e:
        sys.exit(str(e))
    with open(stem + '_targets.yaml', 'x') as f:
        f.write('# targets (offsets in deg from the start pose) and sequences, made by '
                'scripts/make_sequence_order.py\n')
        yaml.safe_dump({'batch': args.batch, 'seed': seed, 'start_deg': args.start_deg,
                        'targets': targets,
                        'sequences': dict(enumerate(sequences, 1)),
                        'conditions': args.conditions},
                       f, sort_keys=False)

    print(f'seed {seed}, {len(table)} trials, saved to {stem}.csv and {stem}_targets.yaml')
    for k, v in targets.items():
        print(f'  target {k}: start + {v} deg')
    for i, s in enumerate(sequences, 1):
        print(f'  sequence {i}: {" ".join(s)}')
    for line in balance(order):
        print(f'  {line}')
    for r in table:
        print(f'{r["order"]:3d}  {r["estimator"]:8s} {r["condition"]:10s} sequence '
              f'{r["sequence"]}  {r["targets"]}')


if __name__ == '__main__':
    main()
