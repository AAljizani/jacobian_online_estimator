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

# Servo temperature against the main metrics of a target sequence batch (the thermal check in
# the analysis plan, notebook entry 2026-12-05 main batch plan). Described only, not tested
# for claims.
#
#   /usr/bin/python3 analysis/thermal_check.py data/trial_orders/<date>_<batch>_seed<s>.csv
#
# Needs analysis/sequence_batch.py to have been run first (it reads its _trials.csv).
# Per trial: the elbow and the hottest servo temperature at the first reading and the highest
# during the trial, from servo_temperatures.csv. Per estimator: Spearman rank correlation of
# each metric with the elbow temperature at the start. Also the mean start temperature of
# each estimator, to check the interleaved order kept them even, and for the pairs the
# temperature difference against the primary metric difference.
# Writes data/derived/sequences/<order name>_thermal.csv and figures/<order name>_thermal.pdf
# and .png.
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
MARKERS = {'broyden': 'o', 'kalman': 's'}
METRICS = [('eps_median_mm', 'median prediction error (mm, rotation x L)'),
           ('hold_pos_median_mm', 'hold position error (mm)'),
           ('leg_time_median_s', 'median leg time (s)'),
           ('j_err_probe_median', 'J error against probe J (relative)')]


def temps(trial):
    """Elbow and hottest servo temperature at the first reading and the highest, in C."""
    with open(os.path.join(trial, 'servo_temperatures.csv')) as f:
        rows = list(csv.DictReader(f))
    names = [n for n in rows[0] if n != 'recv']
    t = np.array([[float(r[n]) for n in names] for r in rows])
    elbow = t[:, names.index('elbow_flex')]
    return {'elbow_start_c': elbow[0], 'elbow_max_c': elbow.max(),
            'hottest_start_c': t[0].max(), 'hottest_max_c': t.max()}


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='servo temperature against the batch metrics')
    ap.add_argument('order_csv')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    derived = os.path.join(repo, 'data', 'derived', 'sequences')
    with open(os.path.join(derived, f'{name}_trials.csv')) as f:
        trials = list(csv.DictReader(f))
    rows = []
    for tr in trials:
        r = {'trial_id': tr['trial_id'], 'estimator': tr['estimator'], 'order': tr['order']}
        r.update(temps(os.path.join(args.trials_dir, tr['trial_id'])))
        r.update({k: float(tr[k]) for k, _ in METRICS})
        rows.append(r)
    out = os.path.join(derived, f'{name}_thermal.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{name}: {len(rows)} trials')
    for kind in ('broyden', 'kalman'):
        mine = [r for r in rows if r['estimator'] == kind]
        e = np.array([r['elbow_start_c'] for r in mine])
        top = max(r['elbow_max_c'] for r in mine)
        print(f'  {kind}: elbow at start mean {e.mean():.2f} C (range {e.min():.0f} to '
              f'{e.max():.0f}), highest elbow in a trial {top:.0f} C')
        for k, _ in METRICS:
            rho, p = stats.spearmanr(e, [r[k] for r in mine])
            print(f'    {k:22s} Spearman rho {rho:+.3f}  p {p:.3f}  n {len(mine)}')
    # pairs (sequence, block): was the Kalman trial cooler or hotter than its Broyden pair,
    # and does that line up with the difference in the primary metric
    by = {(t['sequence'], t['block'], t['estimator']): r for t, r in zip(trials, rows)}
    dt, de = [], []
    for (s, b, kind), r in by.items():
        if kind == 'kalman' and (s, b, 'broyden') in by:
            o = by[(s, b, 'broyden')]
            dt.append(r['elbow_start_c'] - o['elbow_start_c'])
            de.append(r['eps_median_mm'] - o['eps_median_mm'])
    rho, p = stats.spearmanr(dt, de)
    print(f'  pairs: elbow at start kalman minus broyden {min(dt):+.0f} to {max(dt):+.0f} C '
          f'(median {np.median(dt):+.1f}), eps difference against it Spearman rho {rho:+.3f} '
          f'p {p:.3f} n {len(dt)}')
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.6))
    for ax, (k, label) in zip(axes, METRICS):
        for kind in ('broyden', 'kalman'):
            mine = [r for r in rows if r['estimator'] == kind]
            ax.plot([r['elbow_start_c'] for r in mine], [r[k] for r in mine], MARKERS[kind],
                    color=COLORS[kind], markeredgecolor='black', markeredgewidth=0.5,
                    label=kind)
        ax.set_xlabel('elbow servo temperature at trial start (C)')
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    stem = os.path.join(repo, 'figures', f'{name}_thermal')
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=300)
    print(f'saved {out} and {stem}.pdf/.png')


if __name__ == '__main__':
    main()
