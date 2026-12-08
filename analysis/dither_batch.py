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

r"""
Analysis of a dither batch: does dither on wrist roll keep the roll column from going stale.

Usage:
    /usr/bin/python3 analysis/dither_batch.py data/trial_orders/<order>.csv \
        --model config/calibrated_model.yaml

The order has two conditions, good (no dither) and one dither condition (for example
dither_roll1p5), both from the good J0, for Broyden and Kalman. A pair is the two conditions
with the same estimator in the same block.

Primary (fixed before the batch): the wrist_roll column error against the model J after the
last update, dither minus no dither, over all pairs of both estimators, Wilcoxon signed rank,
with the median difference and a bootstrap 95 percent CI. Secondary, described only: the same
per estimator, J error against the model at the end, median logged eps, median leg time, the
position and rotation error when each leg reached, how far wrist roll moved (sum of |dq| over
the updates) and the number of updates.

Writes data/derived/sequences/<order name>_dither_trials.csv and _dither_tests.csv, and
figures/<order name>_dither.pdf and .png.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from jacobian_online_estimator.dither_condition import is_dither  # noqa: E402
from null_space_plot import reached_errors  # noqa: E402
from sequence_batch import legs_of, load_trial, replay, write_csv  # noqa: E402
from wrong_j0_batch import fired_q  # noqa: E402

COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
MARKERS = {'broyden': 'o', 'kalman': '^'}
METRICS = ['roll_col_err_end', 'j_err_model_end', 'eps_median_mm', 'leg_time_median_s',
           'reached_pos_median_mm', 'reached_rot_median_deg', 'roll_sum_abs_dq_deg', 'updates']


def analyse_trial(trial, row, model):
    d = load_trial(trial)
    Js, J_last, eps, _, _ = replay(d)
    q = fired_q(trial, d['recv'])
    M = model.jacobian(q[-1])
    col = np.linalg.norm(J_last - M, axis=0) / np.linalg.norm(M, axis=0)
    legs, _ = legs_of(trial)
    times = [r - s for _, s, r, _ in legs if s is not None and r is not None]
    reached = reached_errors(trial)
    return {'trial_id': row['trial_id'], 'estimator': row['estimator'], 'block': row['block'],
            'condition': row['condition'], 'dither': int(is_dither(row['condition'])),
            'legs_reached': len(reached), 'legs': len(legs),
            'roll_col_err_end': round(float(col[4]), 4),
            'j_err_model_end': round(float(np.linalg.norm(J_last - M) / np.linalg.norm(M)), 4),
            'eps_median_mm': round(1000 * float(np.median(d['eps'])), 4),
            'leg_time_median_s': round(float(np.median(times)), 3) if times else np.nan,
            'reached_pos_median_mm': round(float(np.median([r[2] for r in reached])), 3),
            'reached_rot_median_deg': round(float(np.median([r[3] for r in reached])), 3),
            'roll_sum_abs_dq_deg': round(float(np.degrees(np.abs(d['dq'][:, 4]).sum())), 2),
            'updates': len(eps),
            'replay_max_diff_m': float(np.nanmax(np.abs(eps - d['eps'])))}


def boot_ci(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=float)
    meds = np.median(rng.choice(d, size=(n, len(d)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def pairs(trials, metric, kinds):
    """Dither minus no dither, per (estimator, block) pair, for the estimators in kinds."""
    by = {(t['estimator'], t['block'], t['dither']): t for t in trials}
    out = []
    for (kind, block, dither), t in by.items():
        if dither == 1 and kind in kinds and (kind, block, 0) in by:
            out.append(t[metric] - by[(kind, block, 0)][metric])
    return out


def tests(trials):
    rows = []
    for label, kinds in (('both', ('broyden', 'kalman')), ('broyden', ('broyden',)),
                         ('kalman', ('kalman',))):
        for metric in METRICS:
            d = pairs(trials, metric, kinds)
            if not d:
                continue
            off = [t[metric] for t in trials if t['estimator'] in kinds and not t['dither']]
            on = [t[metric] for t in trials if t['estimator'] in kinds and t['dither']]
            p = float(stats.wilcoxon(d).pvalue) if len(d) > 1 and np.any(d) else np.nan
            lo, hi = boot_ci(d)
            rows.append({'estimators': label, 'metric': metric, 'pairs': len(d),
                         'off_median': round(float(np.median(off)), 4),
                         'dither_median': round(float(np.median(on)), 4),
                         'median_diff_dither_minus_off': round(float(np.median(d)), 4),
                         'diff_ci95': f'{lo:.4f} to {hi:.4f}', 'wilcoxon_p': round(p, 5),
                         'dither_lower_in': f'{sum(x < 0 for x in d)} of {len(d)}',
                         'primary': int(label == 'both' and metric == 'roll_col_err_end')})
    return rows


def figure(stem, trials):
    panels = [('roll_col_err_end', 'wrist_roll column error vs model J at the end'),
              ('eps_median_mm', 'median prediction error (mm)'),
              ('reached_rot_median_deg', 'rotation error when a leg reached (deg)')]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    by = {(t['estimator'], t['block'], t['dither']): t for t in trials}
    for ax, (metric, label) in zip(axes, panels):
        for kind in ('broyden', 'kalman'):
            off = 0 if kind == 'broyden' else 2.5
            for (k, block, dither), t in by.items():
                if k != kind or dither:
                    continue
                o = by.get((k, block, 1))
                if o is not None:
                    ax.plot([off, off + 1], [t[metric], o[metric]], '-', color=COLORS[kind],
                            alpha=0.6, lw=1)
            for dither in (0, 1):
                v = [t[metric] for t in trials if t['estimator'] == kind
                     and t['dither'] == dither]
                ax.scatter([off + dither] * len(v), v, color=COLORS[kind],
                           marker=MARKERS[kind], edgecolors='black', linewidths=0.4, s=24,
                           zorder=3, label=kind if dither == 0 else None)
        ax.set_xticks([0, 1, 2.5, 3.5], ['off', 'dither', 'off', 'dither'])
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis='y')
    axes[0].legend(fontsize=8)
    fig.suptitle('Dither on wrist roll, pairs in the same block joined', fontsize=10)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='analysis of a dither batch')
    ap.add_argument('order_csv')
    ap.add_argument('--model', required=True)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    model = CalibratedModel.load(args.model)
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    trials = [analyse_trial(os.path.join(args.trials_dir, r['trial_id']), r, model)
              for r in order if os.path.isdir(os.path.join(args.trials_dir, r['trial_id']))]
    if not trials:
        sys.exit('no trials of this order found yet')
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    rows = tests(trials)
    write_csv(os.path.join(args.out_dir, f'{name}_dither_trials.csv'), trials)
    write_csv(os.path.join(args.out_dir, f'{name}_dither_tests.csv'), rows)
    figure(os.path.join(args.fig_dir, f'{name}_dither'), trials)
    print(f'{len(trials)} trials, legs reached {sum(t["legs_reached"] for t in trials)} of '
          f'{sum(t["legs"] for t in trials)}, replay max diff '
          f'{max(t["replay_max_diff_m"] for t in trials):.1e} m')
    for r in rows:
        star = '  <- primary' if r['primary'] else ''
        print(f'{r["estimators"]:8s} {r["metric"]:23s} n {r["pairs"]:2d}  off '
              f'{r["off_median"]:8.4f}  dither {r["dither_median"]:8.4f}  diff '
              f'{r["median_diff_dither_minus_off"]:+8.4f} ({r["diff_ci95"]})  p '
              f'{r["wilcoxon_p"]}{star}')


if __name__ == '__main__':
    main()
