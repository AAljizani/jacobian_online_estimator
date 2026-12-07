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

# Staleness by column: how far each column of the estimated J is from the model J, against how
# much that joint really moved, for every trial of a target sequence batch.
#
#   /usr/bin/python3 analysis/staleness.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --model data/derived/model/20261206_cube1_pooled_model.yaml
#
# J before each fired update comes from the replay in analysis/sequence_batch.py (checked
# against the logged eps), the model J from calibrated_model.py at the q logged with the
# update. Per trial and column (joint): the relative column error at the first and the last
# update, the sum of |dq| of that joint over the fired updates (deg), and the share of the
# update steps that joint made up (mean |dq_j| / |dq|). A column the arm hardly moves along
# should keep its starting error (staleness), while the others get corrected.
# Writes data/derived/sequences/<order name>_staleness.csv and figures/<order name>_staleness.pdf
# and .png: column error at the end per joint, and wrist_roll motion against the wrist_roll
# column error, Broyden and Kalman with different markers.
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from sequence_batch import load_trial, replay, write_csv  # noqa: E402
from wrong_j0_batch import fired_q  # noqa: E402

JOINTS = ['pan', 'lift', 'elbow', 'wflex', 'roll']
COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE', 'model': '#7A7A7A'}
MARKERS = {'broyden': 'o', 'kalman': '^', 'model': 's'}


def col_err(J, M):
    return np.linalg.norm(J - M, axis=0) / np.linalg.norm(M, axis=0)


def analyse_trial(trial, row, model):
    d = load_trial(trial)
    if d['params'].get('estimator') not in ('broyden', 'kalman') or not len(d['dq']):
        return []
    Js, J_last, eps, _, _ = replay(d)
    q = fired_q(trial, d['recv'])
    first, last = col_err(Js[0], model.jacobian(q[0])), col_err(J_last, model.jacobian(q[-1]))
    adq = np.degrees(np.abs(d['dq']))
    share = (np.abs(d['dq']) / np.linalg.norm(d['dq'], axis=1, keepdims=True)).mean(axis=0)
    out = []
    for j, name in enumerate(JOINTS):
        out.append({'trial_id': row['trial_id'], 'estimator': row['estimator'],
                    'block': row['block'], 'joint': name, 'updates': len(eps),
                    'col_err_first': round(float(first[j]), 4),
                    'col_err_last': round(float(last[j]), 4),
                    'col_err_change': round(float(last[j] - first[j]), 4),
                    'sum_abs_dq_deg': round(float(adq[:, j].sum()), 2),
                    'mean_share_of_dq': round(float(share[j]), 4),
                    'replay_max_diff_m': float(np.nanmax(np.abs(eps - d['eps'])))})
    return out


def figure(stem, rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for x, name in enumerate(JOINTS):
        for k, est in enumerate(('broyden', 'kalman')):
            v = [r['col_err_last'] for r in rows if r['joint'] == name and r['estimator'] == est]
            xs = x + (k - 0.5) * 0.3 + np.linspace(-0.06, 0.06, len(v))
            ax.scatter(xs, v, color=COLORS[est], marker=MARKERS[est], s=14,
                       label=est if x == 0 else None, zorder=3)
            if v:
                ax.hlines(np.median(v), x + (k - 0.5) * 0.3 - 0.12, x + (k - 0.5) * 0.3 + 0.12,
                          color='black', lw=1.2)
    ax.set_xticks(range(len(JOINTS)), JOINTS)
    ax.set_ylabel('column error vs model J at the end')
    ax.grid(alpha=0.3, axis='y')
    ax.legend(fontsize=8)
    ax = axes[1]
    for est in ('broyden', 'kalman'):
        r5 = [r for r in rows if r['joint'] == 'roll' and r['estimator'] == est]
        ax.scatter([r['mean_share_of_dq'] for r in r5], [r['col_err_last'] for r in r5],
                   color=COLORS[est], marker=MARKERS[est], s=18, label=est)
        o = [r for r in rows if r['joint'] != 'roll' and r['estimator'] == est]
        ax.scatter([r['mean_share_of_dq'] for r in o], [r['col_err_last'] for r in o],
                   facecolors='none', edgecolors=COLORS[est], marker=MARKERS[est], s=14)
    ax.set_xlabel('mean share of the update step |dq_j| / |dq|')
    ax.set_ylabel('column error vs model J at the end')
    ax.set_title('filled: wrist_roll column, open: the others', fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='staleness of each J column against the model J')
    ap.add_argument('order_csv')
    ap.add_argument('--model', required=True)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    model = CalibratedModel.load(args.model)
    rows = []
    for row in order:
        trial = os.path.join(args.trials_dir, row['trial_id'])
        if os.path.isdir(trial):
            rows += analyse_trial(trial, row, model)
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, f'{name}_staleness.csv'), rows)
    figure(os.path.join(args.fig_dir, f'{name}_staleness'), rows)
    print(f'{len({r["trial_id"] for r in rows})} trials, replay max diff '
          f'{max(r["replay_max_diff_m"] for r in rows):.1e} m')
    print('joint  estimator  col err first -> last (median)   sum |dq| deg   share of dq')
    for name_j in JOINTS:
        for est in ('broyden', 'kalman'):
            r = [x for x in rows if x['joint'] == name_j and x['estimator'] == est]
            if r:
                print(f'{name_j:6s} {est:9s} {np.median([x["col_err_first"] for x in r]):6.3f} -> '
                      f'{np.median([x["col_err_last"] for x in r]):6.3f}   '
                      f'{np.median([x["sum_abs_dq_deg"] for x in r]):8.1f}   '
                      f'{np.median([x["mean_share_of_dq"] for x in r]):6.3f}')


if __name__ == '__main__':
    main()
