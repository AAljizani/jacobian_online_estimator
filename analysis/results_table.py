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

"""
Gather the headline numbers of every batch into one table for the paper.

Usage:
    /usr/bin/python3 analysis/results_table.py

It only reads tables the batch scripts already made in data/derived/sequences (it computes
nothing new), and writes data/derived/sequences/results_table.csv with one row per batch and
metric: n, the median (and IQR where there is one) for each estimator, the paired difference,
its 95 percent CI and the Wilcoxon p where the batch has a test, and the file each row came
from. Rows from batches with only a few trials are marked described only.

Run the batch scripts first: sequence_batch.py (main1), wrong_j0_batch.py (wj1),
model_batch.py (mj1), robustness_batch.py (rb1), dither_batch.py (dt1), gate_replay.py and
null_space_plot.py.
"""
import csv
import os

import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DERIVED = os.path.join(REPO, 'data', 'derived', 'sequences')
FILES = {
    'main1': '20261205_main1_seed1377608560_tests.csv',
    'wj1': '20261207_wj1_seed1360113858_wrong_j0_tests.csv',
    'mj1': '20261207_mj1_seed428633563_model_summary.csv',
    'rb1': '20261207_rb1_seed443275929_robustness_summary.csv',
    'dt1': '20261207_dt1_seed512482972_dither_tests.csv',
    'gate': '20261207_gate_replay.csv',
    'null': '20261207_null_space.csv',
}
FIELDS = ['batch', 'metric', 'n', 'broyden', 'broyden_iqr', 'kalman', 'kalman_iqr', 'model',
          'model_iqr', 'diff', 'diff_ci95', 'wilcoxon_p', 'note', 'source']


def read(name):
    with open(os.path.join(DERIVED, FILES[name])) as f:
        return list(csv.DictReader(f))


def tests_rows(batch, rows):
    """Rows of a paired Broyden and Kalman tests table (main1, wj1)."""
    out = []
    for r in rows:
        cond = r.get('conditions', '')
        out.append({'batch': batch, 'metric': r['metric'] + (f' [{cond}]' if cond else ''),
                    'n': r['pairs'], 'broyden': r['broyden_median'],
                    'broyden_iqr': r['broyden_iqr'], 'kalman': r['kalman_median'],
                    'kalman_iqr': r['kalman_iqr'],
                    'diff': r['median_diff_kalman_minus_broyden'], 'diff_ci95': r['diff_ci95'],
                    'wilcoxon_p': r['wilcoxon_p'],
                    'note': 'pairs, Kalman minus Broyden'
                    + ('; described only' if r.get('described_only') else ''),
                    'source': FILES[batch]})
    return out


def model_rows(rows):
    out = []
    for r in rows:
        out.append({'batch': 'mj1', 'metric': r['metric'], 'n': r['model_n'],
                    'broyden': r['broyden_median'], 'broyden_iqr': r['broyden_iqr'],
                    'kalman': r['kalman_median'], 'kalman_iqr': r['kalman_iqr'],
                    'model': r['model_median'], 'model_iqr': r['model_iqr'],
                    'note': 'per block model minus Broyden ' + r['model_minus_broyden']
                    + '; described only', 'source': FILES['mj1']})
    return out


def robustness_rows(rows):
    out = []
    for r in rows:
        out.append({'batch': 'rb1', 'metric': f'{r["kind"]} {r["metric"]}', 'n': r['model_n'],
                    'broyden': r['broyden_median'], 'kalman': r['kalman_median'],
                    'model': r['model_median'],
                    'note': f'values B {r["broyden_values"]}, K {r["kalman_values"]}, '
                    f'M {r["model_values"]}; described only', 'source': FILES['rb1']})
    return out


def dither_rows(rows):
    """Rows of the dt1 table: dither minus no dither, pairs within an estimator and block."""
    out = []
    for r in rows:
        primary = r['primary'] == '1'
        out.append({'batch': 'dt1', 'metric': f'{r["metric"]} [{r["estimators"]}]',
                    'n': r['pairs'], 'diff': r['median_diff_dither_minus_off'],
                    'diff_ci95': r['diff_ci95'], 'wilcoxon_p': r['wilcoxon_p'],
                    'note': f'no dither {r["off_median"]}, dither {r["dither_median"]}, '
                    f'pairs, dither minus no dither, dither lower in {r["dither_lower_in"]}'
                    + ('; primary' if primary else '')
                    + ('' if primary else '; secondary, described only'),
                    'source': FILES['dt1']})
    return out


def gate_rows(rows):
    out = []
    gates = sorted({float(r['gate_deg']) for r in rows})
    for key in ('eval_eps_median_mm', 'J_err_end', 'roll_col_err_end', 'max_update_change'):
        for g in gates:
            row = {'batch': 'gate replay', 'metric': f'{key} at gate {g:g} deg',
                   'note': 'offline open loop replay, both estimators on every trial',
                   'source': FILES['gate']}
            for kind in ('broyden', 'kalman'):
                v = [float(r[key]) for r in rows
                     if r['replay_estimator'] == kind and float(r['gate_deg']) == g]
                row['n'] = len(v)
                row[kind] = f'{np.median(v):.4f}'
                row[f'{kind}_iqr'] = f'{np.percentile(v, 25):.4f} to {np.percentile(v, 75):.4f}'
            out.append(row)
    return out


def null_rows(rows):
    out = []
    for when in ('first', 'last'):
        row = {'batch': 'null space', 'metric': f'roll column error at the {when} update',
               'note': 'good J0 trials of main1, wj1, mj1', 'source': FILES['null']}
        for kind in ('broyden', 'kalman'):
            ids = sorted({r['trial_id'] for r in rows if r['estimator'] == kind})
            v = []
            for t in ids:
                mine = [r for r in rows if r['trial_id'] == t]
                pick = min if when == 'first' else max
                v.append(float(pick(mine, key=lambda r: int(r['update']))['col_err_roll']))
            row['n'] = len(v)
            row[kind] = f'{np.median(v):.4f}'
            row[f'{kind}_iqr'] = f'{np.percentile(v, 25):.4f} to {np.percentile(v, 75):.4f}'
        out.append(row)
    return out


def main():
    rows = (tests_rows('main1', read('main1')) + tests_rows('wj1', read('wj1'))
            + model_rows(read('mj1')) + robustness_rows(read('rb1')) + dither_rows(read('dt1'))
            + gate_rows(read('gate')) + null_rows(read('null')))
    out = os.path.join(DERIVED, 'results_table.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows written to {os.path.relpath(out, REPO)}')
    for b in dict.fromkeys(r['batch'] for r in rows):
        print(f'  {b}: {sum(r["batch"] == b for r in rows)} rows')


if __name__ == '__main__':
    main()
