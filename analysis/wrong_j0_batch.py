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

# Analysis of the wrong J0 batch (wj1), as fixed in its plan before the batch.
#
#   /usr/bin/python3 analysis/wrong_j0_batch.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml \
#       --handeye data/derived/handeye/20261206_cube1_pooled_solution.yaml \
#       [--exclusions exclusions.csv]
#
# Every trial runs the same target sequence from a J0 picked by its condition (good, or wrong
# on purpose, jacobian_online_estimator/wrong_j0.py). The reference J at every update is the
# model J: the URDF Jacobian with the hand-eye joint offsets, at the q logged with the update,
# for the ID 1 marker origin, turned into the camera frame with L on the rotation rows.
# Per trial (the fired updates are replayed with the trial's own settings, as in
# analysis/sequence_batch.py, and the replay has to match the logged eps):
# - recovery (primary 1): median eps of the first 10 fired updates (mm, rotation times L)
# - staleness (primary 2): J error against the model J after the last update (Frobenius,
#   relative to the model J)
# - secondary: legs reached, leg times, eps by leg, J error against the model J at the end of
#   each leg (whole J and per column, so the wrist_roll column shows), leg 1 path length over
#   the straight distance and the largest distance from the straight line (gripper position
#   in the camera frame, averaged in 0.1 s bins first), the smallest stability
#   margin min Re eig(pinv(J) J_model) over the trial and at the first update, updates fired,
#   the same flags as analysis/sequence_batch.py, and a guard stop from the batch log
# Tests: pairs are (condition, block). Wilcoxon signed-rank, two-sided, on the wrong J0 pairs
# pooled (kalman minus broyden), rank-biserial r and a bootstrap 95 percent CI of the median
# difference, as in analysis/sequence_batch.py. Each condition on its own is described only.
# Exploratory, open loop: Kalman replayed with P0 set to the size of the condition's J0 error
# (mean square entry difference from the good J0, at least the batch P0), on each trial's own
# recorded updates. The motion came from the live estimator, so this is not a closed loop test.
# Writes data/derived/sequences/<order name>_wrong_j0_trials.csv, _wrong_j0_legs.csv,
# _wrong_j0_tests.csv and figures/<order name>_wrong_j0.pdf and .png.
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
from jacobian_online_estimator.estimators import KalmanJacobianEstimator  # noqa: E402, I100
from jacobian_online_estimator.estimators.kalman import per_row  # noqa: E402
from jacobian_online_estimator.kinematics import Arm  # noqa: E402
from jacobian_online_estimator.wrong_j0 import condition_j0, stability_margin  # noqa: E402
from replay_trial import base_R, read_csv  # noqa: E402
from sequence_batch import (  # noqa: E402
    COLORS, j_at, legs_of, load_trial, MARKERS, paired_test, replay, STYLES, write_csv)

FIRST_N = 10


class ModelJ:
    """Model J in the camera frame from the hand-eye solution (rows dp and L dphi)."""

    def __init__(self, path, L):
        with open(path) as f:
            sol = yaml.safe_load(f)
        self.arm, self.L = Arm(), L
        self.X = np.array(sol['X_camera_from_base'])
        self.Y = np.array(sol['Y_gripper_link_to_marker'][1])
        self.off = np.radians(sol['offsets_deg'])

    def __call__(self, q):
        J = self.arm.jacobian(q, point=self.Y[:3, 3], offsets=self.off)
        R = self.X[:3, :3]
        return np.vstack([R @ J[:3], self.L * (R @ J[3:])])


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def fired_q(trial, recv):
    """Return q (rad) logged with each fired update, matched by receive time."""
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    rows = steps[steps[:, col['fired']] == 1]
    idx = {float(r): k for k, r in enumerate(rows[:, col['recv']])}
    qs = rows[:, [col[f'q{i}'] for i in range(1, 6)]]
    return np.array([qs[idx[float(t)]] for t in recv]).reshape(-1, 5)


def leg_path(trial, t0, t1, bin_s=0.1):
    """
    Return the path ratio and the largest distance from the straight line (mm).

    The path is the gripper position in the camera frame between t0 and t1. The ratio is its
    length over the straight distance. Positions are averaged in bin_s bins first, so the camera
    noise between frames doesn't add to the length.
    """
    _, gp = read_csv(os.path.join(trial, 'gripper_pose.csv'))
    w = gp[(gp[:, 1] >= t0) & (gp[:, 1] <= t1)]
    if len(w) < 2:
        return '', ''
    k = np.floor((w[:, 1] - t0) / bin_s)
    p = np.array([w[k == b, 2:5].mean(axis=0) for b in np.unique(k)])
    d = p[-1] - p[0]
    straight = np.linalg.norm(d)
    if len(p) < 2 or straight < 1e-4:
        return '', ''
    u = d / straight
    off = (p - p[0]) - np.outer((p - p[0]) @ u, u)
    ratio = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / straight
    return round(float(ratio), 3), round(1000 * float(np.linalg.norm(off, axis=1).max()), 2)


def analyse_trial(trial, row, good_j0, model, guard_note):
    d = load_trial(trial)
    Js, J_last, eps, pos, rot = replay(d)
    q = fired_q(trial, d['recv'])
    Jm = [model(qk) for qk in q]
    labels = row['targets'].split()
    legs, stalls = legs_of(trial)
    expected = condition_j0(good_j0, row['condition'])
    tr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
          'condition': row['condition'], 'block': row['block'], 'order': row['order'],
          'updates': len(eps), 'n_start': d['n_start'],
          'j0_matches_condition': bool(np.allclose(d['J0'], expected, atol=1e-9)),
          'j0_rel_error_from_good': round(rel(expected, good_j0), 4),
          'replay_max_diff_m': float(np.nanmax(np.abs(eps - d['eps']))) if len(eps) else ''}
    if len(eps):
        tr['eps_first10_mm'] = round(1000 * float(np.median(eps[:FIRST_N])), 4)
        tr['eps_median_mm'] = round(1000 * float(np.median(eps)), 4)
        tr['j_err_model_end'] = round(rel(J_last, Jm[-1]), 4)
        tr['j_err_model_start'] = round(rel(d['J0'], Jm[0]), 4)
        margins = [stability_margin(J, M) for J, M in zip(Js, Jm)]
        tr['margin_first'] = round(margins[0], 4)
        tr['margin_min'] = round(min(margins), 4)
    leg_rows = []
    for i, (lab, (t, start, reached, end)) in enumerate(zip(labels, legs), 1):
        lr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
              'condition': row['condition'], 'block': row['block'], 'leg': i, 'target': lab,
              'reached': int(reached is not None)}
        if start is not None and reached is not None:
            lr['leg_time_s'] = round(reached - start, 3)
        t0 = start if start is not None else t
        t_end = reached if reached is not None else end
        if i == 1 and start is not None:
            lr['path_ratio'], lr['path_off_line_mm'] = leg_path(trial, start, t_end)
        mine = (d['recv'] >= t0) & (d['recv'] <= t_end)
        lr['updates'] = int(mine.sum())
        if mine.any():
            lr['eps_median_mm'] = round(1000 * float(np.median(eps[mine])), 4)
        k = int(np.searchsorted(d['recv'], t_end, side='right')) - 1
        if k >= 0:
            Jb, M = j_at(d['recv'], Js, J_last, t_end), Jm[k]
            lr['j_err_model'] = round(rel(Jb, M), 4)
            for j, c in enumerate(np.linalg.norm(Jb - M, axis=0) / np.linalg.norm(M, axis=0), 1):
                lr[f'col{j}_err_model'] = round(float(c), 4)
        leg_rows.append(lr)
    tr['legs_reached'] = sum(r['reached'] for r in leg_rows)
    tr['legs'] = len(labels)
    times = [r['leg_time_s'] for r in leg_rows if 'leg_time_s' in r]
    tr['leg_time_median_s'] = round(float(np.median(times)), 3) if times else ''
    tr['leg1_path_ratio'] = leg_rows[0].get('path_ratio', '') if leg_rows else ''
    tr['leg1_off_line_mm'] = leg_rows[0].get('path_off_line_mm', '') if leg_rows else ''
    flags = []
    _, gq = read_csv(os.path.join(trial, 'gripper_pose_quality.csv'))
    seen = gq[gq[:, 1] >= legs[0][0], 0] if legs else gq[:, 0]
    if len(seen) > 1 and np.diff(seen).max() > 0.5:
        flags.append(f'camera gap {np.diff(seen).max():.2f} s')
    if stalls and max(stalls) > 0.5:
        flags.append(f'controller stall {max(stalls):.2f} s')
    if d['params'].get('estimator') != row['estimator']:
        flags.append(f'metadata estimator {d["params"].get("estimator")}')
    if not tr['j0_matches_condition']:
        flags.append('J0 does not match the condition')
    if guard_note:
        flags.append(guard_note)
    tr['flags'] = '; '.join(flags)
    # exploratory: Kalman with P0 sized to the condition's J0 error, open loop
    p0 = max(float(np.mean(per_row(d['params']['kalman_p0'], 5))),
             float(np.mean((expected - good_j0) ** 2)))
    est = KalmanJacobianEstimator(d['J0'], P0=p0, Q=per_row(d['params']['kalman_q'], 5),
                                  R=base_R(d['params']))
    e2 = []
    for a, b in zip(d['dq'], d['dx']):
        e2.append(est.prediction_error(a, b))
        est.update(a, b)
    if e2:
        tr['x_kalman_p0_matched'] = round(p0, 6)
        tr['x_kalman_matched_eps_first10_mm'] = round(1000 * float(np.median(e2[:FIRST_N])), 4)
        tr['x_kalman_matched_j_err_model_end'] = round(rel(est.J, Jm[-1]), 4)
    return tr, leg_rows


def pairs_test(trials, key, excluded, conditions):
    """paired_test from sequence_batch with (condition, block) as the pair."""
    keyed = [dict(t, sequence=t['condition']) for t in trials if t['condition'] in conditions]
    out = paired_test(keyed, key, excluded)
    out['conditions'] = ' '.join(conditions)
    return out


def figure(stem, trials, legs, conditions, excluded):
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.2 * len(conditions), 3.2),
                             sharey=True)
    for ax, cond in zip(np.atleast_1d(axes), conditions):
        for est in ('broyden', 'kalman'):
            ids = [t['trial_id'] for t in trials if t['condition'] == cond
                   and t['estimator'] == est and t['trial_id'] not in excluded]
            for tid in ids:
                lr = [r for r in legs if r['trial_id'] == tid and 'j_err_model' in r]
                ax.plot([r['leg'] for r in lr], [r['j_err_model'] for r in lr],
                        color=COLORS[est], linestyle=STYLES[est], marker=MARKERS[est],
                        markersize=3, linewidth=1, alpha=0.8,
                        label=est if tid == ids[0] else None)
        ax.set_title(cond)
        ax.set_xlabel('leg')
        ax.set_xticks(range(1, 7))
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel('J error vs model J (relative)')
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(stem + '.pdf')
    fig.savefig(stem + '.png', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='analysis of a wrong J0 batch')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True)
    ap.add_argument('--handeye', required=True)
    ap.add_argument('--exclusions', help='csv with trial_id,reason, decided with Abdullah')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--log-dir', default=os.path.join(repo, 'data', 'raw', 'batches'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    good = np.reshape(prep['j0']['jacobian'], (6, 5))
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    guard = {}
    log_path = os.path.join(args.log_dir, f'{name}_log.csv')
    if os.path.exists(log_path):
        with open(log_path) as f:
            for r in csv.DictReader(f):
                if 'guard:' in r.get('legs', ''):
                    guard[r['trial_id']] = 'guard stop'
    excluded = {}
    if args.exclusions:
        with open(args.exclusions) as f:
            excluded = {r['trial_id']: r['reason'] for r in csv.DictReader(f)}
    model, trials, legs = None, [], []
    for row in order:
        trial = os.path.join(args.trials_dir, row['trial_id'])
        if not os.path.isdir(trial):
            print(f'{row["trial_id"]}: missing')
            continue
        if model is None:
            with open(os.path.join(trial, 'metadata.yaml')) as f:
                L = yaml.safe_load(f)['parameters']['/jacobian_estimator_node'][
                    'rotation_length_m']
            model = ModelJ(args.handeye, L)
        tr, lr = analyse_trial(trial, row, good, model, guard.get(row['trial_id']))
        tr['excluded'] = excluded.get(row['trial_id'], '')
        trials.append(tr)
        legs += lr
        print(f'{tr["trial_id"]:38s} eps10 {tr.get("eps_first10_mm", "")!s:>8} '
              f'Jend {tr.get("j_err_model_end", "")!s:>7} legs {tr["legs_reached"]}/'
              f'{tr["legs"]} replay {tr["replay_max_diff_m"]:.1e} {tr["flags"]}')
    conditions = list(dict.fromkeys(r['condition'] for r in order))
    conditions.sort(key=lambda c: c != 'good')  # the good J0 first, as the baseline
    wrong = [c for c in conditions if c != 'good']
    tests = []
    for key in ('eps_first10_mm', 'j_err_model_end'):
        tests.append(pairs_test(trials, key, excluded, wrong))
    for key in ('legs_reached', 'leg_time_median_s', 'leg1_path_ratio', 'leg1_off_line_mm',
                'margin_min',
                'eps_median_mm', 'x_kalman_matched_eps_first10_mm',
                'x_kalman_matched_j_err_model_end'):
        tests.append(dict(pairs_test(trials, key, excluded, wrong), described_only=True))
    for cond in conditions:
        for key in ('eps_first10_mm', 'j_err_model_end'):
            tests.append(dict(pairs_test(trials, key, excluded, [cond]), described_only=True))
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f'{name}_wrong_j0')
    write_csv(stem + '_trials.csv', trials)
    write_csv(stem + '_legs.csv', legs)
    write_csv(stem + '_tests.csv', tests)
    figure(os.path.join(args.fig_dir, f'{name}_wrong_j0'), trials, legs, conditions, excluded)
    show = ('metric', 'conditions', 'pairs', 'broyden_median', 'kalman_median',
            'median_diff_kalman_minus_broyden', 'diff_ci95', 'wilcoxon_p')
    for t in tests:
        print({k: v for k, v in t.items() if k in show})


if __name__ == '__main__':
    main()
