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


# Deadband per joint from the 2026-11-02 step test (scripts/measure_deadband.py).
#
#   /usr/bin/python3 analysis/deadband_per_joint.py data/deadband/deadband_20261102_1955.csv
#
# For each joint and direction, the deadband here is the smallest commanded step (in counts)
# that moved the joint on every repeat. A joint's value is the bigger of its two directions,
# because the controller has to get past the deadband whichever way it moves. Prints the
# table and the list for deadband_rad in config/params.yaml (1 count = 2 pi / 4096 rad).

import argparse
from collections import defaultdict
import csv
import math

ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv')
    args = ap.parse_args()
    moved = defaultdict(lambda: defaultdict(list))
    with open(args.csv) as f:
        for r in csv.DictReader(f):
            moved[(r['joint'], r['direction'])][int(r['step_cmd_counts'])].append(
                int(r['moved_counts']))
    per_joint = []
    for j in ARM_JOINTS:
        both = []
        for d in ('+', '-'):
            steps = moved[(j, d)]
            ok = [s for s, m in steps.items() if m and all(x > 0 for x in m)]
            both.append(min(ok) if ok else None)
        if None in both:
            print(f'{j:14s} not every step size moved in both directions, or no data')
            per_joint.append(None)
            continue
        worst = max(both)
        per_joint.append(worst)
        print(f'{j:14s} + {both[0]} counts, - {both[1]} counts, used {worst} counts '
              f'({worst * 360 / 4096:.2f} deg)')
    if None in per_joint:
        return
    rad = [round(c * 2 * math.pi / 4096, 6) for c in per_joint]
    print(f'deadband_rad: {rad}')


if __name__ == '__main__':
    main()
