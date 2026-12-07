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

# Analysis of the model J batch (option 3 test, DECISIONS.md 2026-12-06): servoing with J from
# the calibrated model (estimator kind model, never learns) against Broyden and Kalman, all
# from the same start and the same target sequence.
#
#   /usr/bin/python3 analysis/model_batch.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --model data/derived/model/20261206_cube1_pooled_model.yaml [--exclusions e.csv]
#
# Per trial, from the logs as they are (no replay):
# - legs reached, median leg time (s), final error of each reached leg (median e_pos_mm and
#   e_rot_deg of controller_step over the hold after reached)
# - prediction error eps of every fired update as logged (mm, rotation times L). For the model
#   kind it is the model J at the middle of the move, for Broyden and Kalman the J before the
#   update, so it says how well the J in use predicted the real motion
# - for Broyden and Kalman, the J error against the model J after the last update
#   (Frobenius, relative to the model J), and per column
# - how close to singular the J in use was while servoing: median and lowest smallest singular
#   value (controller_step sigma_min, m/rad) and the share of steps with damping on (mu > 0),
#   plus the model J's smallest singular value at the fired updates. The same script reads the
#   near singular batch, which runs the same sequence from a start pose close to the elbow
#   singularity
# The batch is small (a few blocks), so the numbers are described with medians and IQR per
# estimator and the per block differences (model minus each estimator) are listed. No test.
# Writes data/derived/sequences/<order name>_model_{trials,legs,summary}.csv and
# figures/<order name>_model.pdf and .png.
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from jacobian_online_estimator.estimators.gate import REASONS  # noqa: E402
from replay_trial import read_csv  # noqa: E402
from sequence_batch import legs_of, write_csv  # noqa: E402

KINDS = ['model', 'broyden', 'kalman']
COLORS = {'model': '#7A7A7A', 'broyden': '#F5A623', 'kalman': '#22D3EE'}
MARKERS = {'model': 's', 'broyden': 'o', 'kalman': '^'}


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def med(values):
    v = [float(x) for x in values if x != '' and np.isfinite(float(x))]
    return round(float(np.median(v)), 4) if v else ''


def iqr(values):
    v = [float(x) for x in values if x != '' and np.isfinite(float(x))]
    return f'{np.percentile(v, 25):.4f} to {np.percentile(v, 75):.4f}' if v else ''


def analyse_trial(trial, row, model):
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    start = np.flatnonzero(steps[:, col['reason']] == REASONS.index('start'))
    steps = steps[start[-1]:] if start.size else steps
    fired = steps[steps[:, col['fired']] == 1]
    eps = fired[:, col['eps']]
    q = fired[:, [col[f'q{i}'] for i in range(1, 6)]]
    hc, ctl = read_csv(os.path.join(trial, 'controller_step.csv'))
    cc = {n: i for i, n in enumerate(hc)}
    _, jac = read_csv(os.path.join(trial, 'jacobian.csv'))
    labels = row['targets'].split()
    legs, _ = legs_of(trial)
    tr = {'trial_id': row['trial_id'], 'estimator': row['estimator'], 'block': row['block'],
          'order': row['order'], 'updates': len(eps)}
    if len(eps):
        tr['eps_median_mm'] = round(1000 * float(np.median(eps)), 4)
        tr['eps_first10_mm'] = round(1000 * float(np.median(eps[:10])), 4)
    if row['estimator'] != 'model' and len(q):
        J_end, M = jac[-1, 1:].reshape(6, 5), model.jacobian(q[-1])
        tr['j_err_model_end'] = round(rel(J_end, M), 4)
        for j, c in enumerate(np.linalg.norm(J_end - M, axis=0) / np.linalg.norm(M, axis=0), 1):
            tr[f'col{j}_err_model_end'] = round(float(c), 4)
    leg_rows = []
    for i, (lab, (t, s, reached, end)) in enumerate(zip(labels, legs), 1):
        lr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
              'block': row['block'], 'leg': i, 'target': lab, 'reached': int(reached is not None)}
        if s is not None and reached is not None:
            lr['leg_time_s'] = round(reached - s, 3)
            hold = (ctl[:, cc['recv']] >= reached) & (ctl[:, cc['recv']] <= min(end, reached + 1))
            if hold.any():
                lr['final_pos_mm'] = round(float(np.nanmedian(ctl[hold, cc['e_pos_mm']])), 3)
                lr['final_rot_deg'] = round(float(np.nanmedian(ctl[hold, cc['e_rot_deg']])), 3)
        t0, t1 = (s if s is not None else t), (reached if reached is not None else end)
        mine = (fired[:, col['recv']] >= t0) & (fired[:, col['recv']] <= t1)
        if mine.any():
            lr['eps_median_mm'] = round(1000 * float(np.median(eps[mine])), 4)
        leg_rows.append(lr)
    serv = ctl[ctl[:, cc['state']] == 4]  # STATES[4] is servoing
    if len(serv):
        tr['sigma_min_median'] = round(float(np.nanmedian(serv[:, cc['sigma_min']])), 5)
        tr['sigma_min_low'] = round(float(np.nanmin(serv[:, cc['sigma_min']])), 5)
        tr['damped_share'] = round(float(np.mean(serv[:, cc['mu']] > 0)), 3)
    if len(q):
        tr['model_sigma_min_median'] = round(float(np.median(
            [np.linalg.svd(model.jacobian(qk), compute_uv=False)[-1] for qk in q])), 5)
    tr['legs_reached'] = sum(r['reached'] for r in leg_rows)
    tr['legs'] = len(labels)
    for k in ('leg_time_s', 'final_pos_mm', 'final_rot_deg'):
        tr[f'{k}_median'] = med([r.get(k, '') for r in leg_rows])
    return tr, leg_rows


def summary(trials, excluded):
    rows = []
    keys = ('legs_reached', 'leg_time_s_median', 'final_pos_mm_median', 'final_rot_deg_median',
            'eps_median_mm', 'eps_first10_mm', 'j_err_model_end', 'sigma_min_median',
            'sigma_min_low', 'damped_share', 'model_sigma_min_median')
    kept = [t for t in trials if t['trial_id'] not in excluded]
    for key in keys:
        out = {'metric': key}
        for kind in KINDS:
            v = [t.get(key, '') for t in kept if t['estimator'] == kind]
            out[f'{kind}_n'] = len([x for x in v if x != ''])
            out[f'{kind}_median'], out[f'{kind}_iqr'] = med(v), iqr(v)
        by = {}
        for t in kept:
            if t.get(key, '') != '':
                by.setdefault(t['block'], {})[t['estimator']] = float(t[key])
        for other in ('broyden', 'kalman'):
            d = [v['model'] - v[other] for v in by.values() if 'model' in v and other in v]
            out[f'model_minus_{other}'] = ' '.join(f'{x:.4f}' for x in d)
        rows.append(out)
    return rows


def figure(stem, trials, legs, excluded):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    panels = [('leg_time_s', 'leg time (s)', legs), ('final_pos_mm', 'final error (mm)', legs),
              ('eps_median_mm', 'median prediction error (mm)', trials)]
    for ax, (key, label, rows) in zip(axes, panels):
        for x, kind in enumerate(KINDS):
            v = [float(r[key]) for r in rows if r['estimator'] == kind and r.get(key, '') != ''
                 and r['trial_id'] not in excluded]
            jitter = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else [0]
            ax.scatter(x + np.asarray(jitter), v, color=COLORS[kind], marker=MARKERS[kind],
                       s=18, zorder=3)
            if v:
                ax.hlines(np.median(v), x - 0.25, x + 0.25, color='black', lw=1.5)
        ax.set_xticks(range(len(KINDS)), KINDS)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='analysis of the model J batch')
    ap.add_argument('order_csv')
    ap.add_argument('--model', required=True, help='model yaml from analysis/export_model.py')
    ap.add_argument('--exclusions', help='csv with trial_id,reason, decided with Abdullah')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    model = CalibratedModel.load(args.model)
    excluded = {}
    if args.exclusions:
        with open(args.exclusions) as f:
            excluded = {r['trial_id']: r['reason'] for r in csv.DictReader(f)}
    trials, legs = [], []
    for row in order:
        trial = os.path.join(args.trials_dir, row['trial_id'])
        if not os.path.isdir(trial):
            print(f'{row["trial_id"]}: missing')
            continue
        with open(os.path.join(trial, 'metadata.yaml')) as f:
            meta = yaml.safe_load(f)
        kind = meta['parameters']['/jacobian_estimator_node']['estimator']
        tr, lr = analyse_trial(trial, row, model)
        tr['flags'] = '' if kind == row['estimator'] else f'metadata estimator {kind}'
        tr['excluded'] = excluded.get(row['trial_id'], '')
        trials.append(tr)
        legs += lr
        print(f'{tr["trial_id"]:38s} legs {tr["legs_reached"]}/{tr["legs"]} time '
              f'{tr["leg_time_s_median"]!s:>6} final {tr["final_pos_mm_median"]!s:>6} mm eps '
              f'{tr.get("eps_median_mm", "")!s:>7} {tr["flags"]}')
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f'{name}_model')
    rows = summary(trials, excluded)
    write_csv(stem + '_trials.csv', trials)
    write_csv(stem + '_legs.csv', legs)
    write_csv(stem + '_summary.csv', rows)
    figure(os.path.join(args.fig_dir, f'{name}_model'), trials, legs, excluded)
    for r in rows:
        print(r['metric'], {k: r[f'{k}_median'] for k in KINDS},
              'model-broyden', r['model_minus_broyden'], 'model-kalman', r['model_minus_kalman'])


if __name__ == '__main__':
    main()
