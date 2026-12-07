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

# How much the wrist_roll column of J (column 5) changes in each leg of a target sequence
# batch, split by whether the target's wrist_roll offset changes in that leg, and how much
# wrist_roll really moved.
#
#   /usr/bin/python3 analysis/roll_column.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml
#
# Leg types: first (from the start pose to the first target), switch (the target's roll
# offset changes sign from the last target) and same (it doesn't). Per leg: column 5 change
# from the start to the end of the leg, relative to the J0 column 5 norm and in m/rad (and
# the other columns in m/rad to compare), the
# range of wrist_roll from joint_states.csv (deg), the sum of |dq_cmd5| from
# controller_step.csv (deg), and over the fired updates |dq5| / |dq| and |dq5| (deg).
# J before and after each update comes from the replay in analysis/sequence_batch.py.
# Writes data/derived/sequences/<order name>_roll_column.csv (one row per leg).
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sequence_batch import legs_of, load_trial, replay  # noqa: E402, I100


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def num(v):
    return float(v) if v not in ('', 'nan') else 0.0


def legs_of_trial(trial, labels, roll_offset, c5n):
    d = load_trial(trial)
    Js, J_last, _, _, _ = replay(d)
    Jseq = list(Js) + [J_last]
    legs, _ = legs_of(trial)
    fired = [r for r in read(os.path.join(trial, 'estimator_step.csv')) if num(r['fired']) == 1]
    t = np.array([num(r['recv']) for r in fired])
    dq = np.array([[num(r[f'dq{j}']) for j in range(1, 6)] for r in fired])
    js = read(os.path.join(trial, 'joint_states.csv'))
    jt = np.array([num(r['recv']) for r in js])
    roll = np.array([num(r['wrist_roll']) for r in js])
    cs = read(os.path.join(trial, 'controller_step.csv'))
    ct = np.array([num(r['recv']) for r in cs])
    cmd5 = np.array([num(r['dq_cmd5']) for r in cs])
    out = []
    for i, (lab, (t0, _, _, end)) in enumerate(zip(labels, legs)):
        if i == 0:
            kind = 'first'
        elif np.sign(roll_offset[labels[i - 1]]) != np.sign(roll_offset[lab]):
            kind = 'switch'
        else:
            kind = 'same'
        k = np.where((t >= t0) & (t < end))[0]
        jm = (jt >= t0) & (jt < end)
        cm = (ct >= t0) & (ct < end)
        r = {'leg': i + 1, 'target': lab, 'leg_type': kind, 'updates': len(k),
             'roll_range_deg': round(float(np.degrees(np.ptp(roll[jm]))) if jm.any() else 0.0, 3),
             'roll_cmd_sum_deg': round(float(np.degrees(np.sum(np.abs(cmd5[cm])))), 3)}
        if len(k):
            cols = np.linalg.norm(Jseq[k[-1] + 1] - Jseq[k[0]], axis=0)
            change = cols[4]
            r.update({f'col{j}_change_m_per_rad': round(float(cols[j - 1]), 5)
                      for j in range(1, 5)})
            frac = np.abs(dq[k, 4]) / np.linalg.norm(dq[k], axis=1)
            r.update({'col5_change_m_per_rad': round(float(change), 5),
                      'col5_change_rel': round(float(change / c5n), 4),
                      'dq5_frac_median': round(float(np.median(frac)), 4),
                      'dq5_frac_max': round(float(frac.max()), 4),
                      'dq5_median_deg': round(float(np.degrees(np.median(np.abs(dq[k, 4])))), 3)})
        else:
            r.update({f'col{j}_change_m_per_rad': 0.0 for j in range(1, 5)})
            r.update({'col5_change_m_per_rad': 0.0, 'col5_change_rel': 0.0,
                      'dq5_frac_median': 0.0, 'dq5_frac_max': 0.0, 'dq5_median_deg': 0.0})
        out.append(r)
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='wrist_roll column change per leg')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    J0 = np.reshape(prep['j0']['jacobian'], (6, 5))
    norms = np.linalg.norm(J0, axis=0)
    c5n = norms[4]
    roll_offset = {k: t['offsets_deg'][4] for k, t in prep['targets'].items()}
    print(f'{name}: J0 column norms ' + ', '.join(f'{v:.3f}' for v in norms) + ' m/rad, '
          f'column 5 position part {np.linalg.norm(J0[:3, 4]):.3f}, '
          f'rotation part {np.linalg.norm(J0[3:, 4]):.3f}')
    rows = []
    for o in read(args.order_csv):
        trial = os.path.join(args.trials_dir, o['trial_id'])
        if not os.path.isdir(trial):
            continue
        for r in legs_of_trial(trial, o['targets'].split(), roll_offset, c5n):
            rows.append({'trial_id': o['trial_id'], 'estimator': o['estimator'], **r})
    out = os.path.join(repo, 'data', 'derived', 'sequences', f'{name}_roll_column.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = ['col5_change_rel'] + [f'col{j}_change_m_per_rad' for j in range(1, 5)] + [
            'col5_change_m_per_rad', 'roll_range_deg', 'roll_cmd_sum_deg',
            'dq5_frac_median', 'dq5_frac_max', 'dq5_median_deg', 'updates']
    for kind in ('broyden', 'kalman'):
        for lt in ('first', 'switch', 'same'):
            a = [r for r in rows if r['estimator'] == kind and r['leg_type'] == lt]
            med = {k: np.median([r[k] for r in a]) for k in keys}
            print(f'  {kind:8s} {lt:6s} legs {len(a):3d}  ' +
                  '  '.join(f'{k} {med[k]:.4g}' for k in keys))
    print(f'saved {out}')


if __name__ == '__main__':
    main()
