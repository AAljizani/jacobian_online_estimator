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


# Plots the task error against time for every trial of a batch, Broyden and Kalman on the same
# axes, from the batch log and each trial's controller_step.csv.
#
#   /usr/bin/python3 analysis/batch_error_plot.py \
#       data/raw/batches/20261205_pilot1_seed1656228771_log.csv
#
# Top: position error (mm). Bottom: rotation error (deg). Time 0 is the first servoing step of
# each trial, and each line runs until the controller said reached (or stopped). Broyden is
# amber and solid, Kalman is cyan and dashed, so the two can be told apart without color. The
# dotted lines are the reach tolerances from the trial metadata. Saves a PDF and a 300 dpi PNG
# to figures/<batch name>_error.pdf and .png, and prints what it used.
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
STYLES = {'broyden': '-', 'kalman': '--'}
SERVOING = 4.0  # index of 'servoing' in visual_servo_controller_node.STATES


def trial_curve(trial_dir):
    """Time (s from the first servoing step), position error (mm), rotation error (deg)."""
    with open(os.path.join(trial_dir, 'controller_step.csv')) as f:
        rows = list(csv.DictReader(f))
    first = next(i for i, r in enumerate(rows) if float(r['state']) == SERVOING)
    # the servoing rows, then the first row after them (the step where it reached)
    last = first
    while last + 1 < len(rows) and float(rows[last + 1]['state']) == SERVOING:
        last += 1
    use = rows[first:last + 2]
    t0 = float(use[0]['stamp'])
    t = np.array([float(r['stamp']) - t0 for r in use])
    return (t, np.array([float(r['e_pos_mm']) for r in use]),
            np.array([float(r['e_rot_deg']) for r in use]))


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='error against time for every trial in a batch')
    ap.add_argument('batch_log')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    with open(args.batch_log) as f:
        trials = list(csv.DictReader(f))

    fig, (ax_p, ax_r) = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
    tol = None
    for tr in trials:
        d = os.path.join(args.trials_dir, tr['trial_id'])
        if tol is None:
            with open(os.path.join(d, 'metadata.yaml')) as f:
                ctl = yaml.safe_load(f)['parameters']['/visual_servo_controller_node']
            tol = (1000 * ctl['reach_pos_m'], np.degrees(ctl['reach_rot_rad']))
        t, ep, er = trial_curve(d)
        est = tr['estimator']
        kw = {'color': COLORS[est], 'linestyle': STYLES[est], 'linewidth': 1.4, 'alpha': 0.9}
        ax_p.plot(t, ep, **kw)
        ax_r.plot(t, er, **kw)
        print(f'{tr["trial_id"]}: {len(t)} steps, {ep[0]:.1f} mm {er[0]:.1f} deg -> '
              f'{ep[-1]:.1f} mm {er[-1]:.1f} deg at {t[-1]:.2f} s')
    for ax, value, unit in ((ax_p, tol[0], 'mm'), (ax_r, tol[1], 'deg')):
        ax.axhline(value, color='0.4', linestyle=':', linewidth=1)
        ax.text(ax.get_xlim()[1], value, f' reach {value:.0f} {unit}', va='bottom', ha='right',
                fontsize=8, color='0.3')
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    n = {e: sum(t['estimator'] == e for t in trials) for e in COLORS}
    for est in COLORS:
        ax_p.plot([], [], color=COLORS[est], linestyle=STYLES[est], label=f'{est} (n = {n[est]})')
    ax_p.legend(frameon=False)
    ax_p.set_ylabel('position error (mm)')
    ax_r.set_ylabel('rotation error (deg)')
    ax_r.set_xlabel('time since servo start (s)')
    name = os.path.splitext(os.path.basename(args.batch_log))[0].replace('_log', '')
    ax_p.set_title(f'{name}: task error per trial', fontsize=10)
    fig.tight_layout()
    os.makedirs(args.out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        path = os.path.join(args.out_dir, f'{name}_error.{ext}')
        fig.savefig(path, dpi=300)
        print('saved', path)


if __name__ == '__main__':
    main()
