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
#
#   /usr/bin/python3 scripts/make_trial_order.py --batch pilot1 --repeats 2 \
#       --targets "8 -6 5 7 10" "-6 4 -5 -6 -10" "5 5 -5 8 -8"
#
# Each target is 5 joint offsets in deg from the start pose, each 15 deg or less, the same as
# scripts/demo.py. Without --seed a new seed is drawn and printed, and it is saved in the file
# name and in every row, so the order can always be made again with --seed. The file is never
# replaced. Prints the order and the trial logger arguments for each trial.
import argparse
from datetime import date
import os
import secrets
import sys

from jacobian_online_estimator.trial_order import balance, make_order, rows, write

MAX_OFFSET_DEG = 15.0


def offsets(text):
    deg = [float(v) for v in text.split()]
    if len(deg) != 5 or max(abs(v) for v in deg) > MAX_OFFSET_DEG:
        raise argparse.ArgumentTypeError(
            f'a target is 5 offsets in deg, each {MAX_OFFSET_DEG:.0f} or less')
    return deg


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='make a seeded, interleaved trial order')
    ap.add_argument('--batch', required=True, help='batch name, like pilot1 (letters, digits)')
    ap.add_argument('--targets', type=offsets, nargs='+', required=True)
    ap.add_argument('--estimators', nargs='+', default=['broyden', 'kalman'])
    ap.add_argument('--repeats', type=int, default=2, help='blocks, each has every pair once')
    ap.add_argument('--seed', type=int, help='default: a new random seed')
    ap.add_argument('--max-run', type=int, default=2)
    ap.add_argument('--condition', default='static_target')
    ap.add_argument('--out-dir', default=os.path.join(here, 'data', 'trial_orders'))
    args = ap.parse_args()
    if not args.batch.isalnum():
        sys.exit('batch name: letters and digits only')

    seed = args.seed if args.seed is not None else secrets.randbelow(2**31)
    today = date.today().strftime('%Y%m%d')
    order = make_order(args.estimators, args.targets, args.repeats, seed, args.max_run)
    table = rows(order, args.targets, args.batch, seed, today, args.condition)
    path = os.path.join(args.out_dir, f'{today}_{args.batch}_seed{seed}.csv')
    try:
        write(path, table)
    except FileExistsError as e:
        sys.exit(str(e))

    print(f'seed {seed}, {len(table)} trials, saved to {path}')
    for t, off in enumerate(args.targets, 1):
        print(f'  target {t}: start + {off} deg')
    for line in balance(order):
        print(f'  {line}')
    print()
    for r in table:
        print(f'{r["order"]:3d}  {r["estimator"]:8s} target {r["target"]}   logger: -p trial_id:='
              f'{r["trial_id"]} -p condition:={args.condition} -p seed:={seed}')


if __name__ == '__main__':
    main()
