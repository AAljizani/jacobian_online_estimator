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


# Does any joint reading change while the arm is still? Reads joint_states.csv of a trial
# recorded at rest (torque off, nobody touching the table).
#
#   /usr/bin/python3 analysis/joint_flicker.py data/raw/trials/<trial_id>
#
# For each joint: how many readings, how many times the reading changed, how many changes per
# second, and the spread in counts (1 count = 360 / 4095 deg, the LeRobot scale). A joint that
# flickers by a count at rest makes the gate collect fake motion between updates.

import argparse
import csv
import math
import os

import numpy as np

COUNT = 2 * math.pi / 4095


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trial')
    args = ap.parse_args()
    with open(os.path.join(args.trial, 'joint_states.csv')) as f:
        rows = list(csv.reader(f))
    header, data = rows[0], np.array(rows[1:], dtype=float)
    t = data[:, header.index('stamp')]
    seconds = t[-1] - t[0]
    print(f'{len(data)} readings over {seconds:.1f} s ({len(data) / seconds:.1f} per s)')
    for i, name in enumerate(header):
        if name in ('stamp', 'recv'):
            continue
        counts = np.round(data[:, i] / COUNT).astype(int)
        changes = int(np.count_nonzero(np.diff(counts)))
        print(f'{name:14s} changes {changes:5d} ({changes / seconds:6.2f} per s), '
              f'spread {counts.max() - counts.min()} counts, '
              f'{len(np.unique(counts))} different values')


if __name__ == '__main__':
    main()
