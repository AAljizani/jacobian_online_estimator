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


# Plots a saved deadband CSV and checks it for problems.
# Usage: python scripts/plot_deadband.py data/deadband/deadband_<date>.csv

from collections import defaultdict
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

DEG = 360 / 4095

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
for r in rows:
    for k in ('step_cmd_counts', 'moved_counts', 'offset_before'):
        r[k] = int(r[k])

joints = list(dict.fromkeys(r['joint'] for r in rows))
steps = sorted({r['step_cmd_counts'] for r in rows})

# checks
unsettled = [r for r in rows if r.get('settled') == 'False']
print(f'{len(rows)} steps, {len(unsettled)} where the joint never fully settled')
for name in joints:
    offs = [r['offset_before'] for r in rows if r['joint'] == name]
    print(f'  {name:13} sits {sum(offs) / len(offs):+.1f} counts off its goal on average '
          'while holding')

# plot: commanded vs measured, both directions
fig, axes = plt.subplots(1, len(joints), figsize=(3.6 * len(joints), 3.8), squeeze=False)
for ax, name in zip(axes[0], joints):
    for d, style in (('+', 'o-'), ('-', 's--')):
        by_step = defaultdict(list)
        for r in rows:
            if r['joint'] == name and r['direction'] == d:
                by_step[r['step_cmd_counts']].append(r['moved_counts'] * DEG)
        xs = [s * DEG for s in steps if s in by_step]
        ys = [sum(by_step[s]) / len(by_step[s]) for s in steps if s in by_step]
        lo = [min(by_step[s]) for s in steps if s in by_step]
        hi = [max(by_step[s]) for s in steps if s in by_step]
        ax.plot(xs, ys, style, label=f'{d} direction')
        ax.fill_between(xs, lo, hi, alpha=0.2)
    top = max(steps) * DEG
    ax.plot([0, top], [0, top], ':', color='gray', label='moved = commanded')
    ax.set_title(name)
    ax.set_xlabel('commanded step (deg)')
    ax.set_ylabel('measured move (deg)')
    ax.legend(fontsize=7)
fig.suptitle('Deadband: flat at 0 = joint ignored the step. Shaded = min to max of repeats.',
             fontsize=9)
fig.tight_layout()
png = path.replace('.csv', '.png')
fig.savefig(png, dpi=150)
print(f'saved {png}')
