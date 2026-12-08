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
Per trial checks for any batch: gate counts, servo temperature and joint shortfall.

Usage:
    /usr/bin/python3 analysis/trial_checks.py data/trial_orders/<order>.csv [more orders]

For every trial, from its raw files only:
- gate counts: how many camera frames after the last start ended in each gate reason
  (an update, below the gate, no marker, and so on), from estimator_step.csv
- temperature: the elbow and the hottest servo at the first reading and the highest during the
  trial, from servo_temperatures.csv
- logged prediction error: the median eps of the fired updates
- shortfall: 1 s after every leg reached its target, the measured joints minus the last
  joint command, per joint (deg). Gravity holds some joints off their command.

Per batch and estimator it prints the gate counts, the Spearman rank correlation of the
trial's median eps with the elbow temperature at the start, and the median shortfall per
joint. Described only.

Writes data/derived/sequences/<name>.csv and figures/<name>.pdf and .png (eps against the
elbow temperature at the start, and the shortfall per joint).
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
from jacobian_online_estimator.estimators.gate import REASONS  # noqa: E402, I100
from replay_trial import read_csv  # noqa: E402
from sequence_batch import legs_of, load_trial, write_csv  # noqa: E402

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
SHORT = ['pan', 'lift', 'elbow', 'wflex', 'roll']
COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE', 'model': '#7A7A7A'}
MARKERS = {'broyden': 'o', 'kalman': '^', 'model': 's'}
HOLD_S = 1.0


def gate_counts(trial):
    """Count of frames per gate reason after the last start."""
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    starts = np.flatnonzero(steps[:, col['reason']] == REASONS.index('start'))
    reasons = steps[starts[-1] if starts.size else 0:, col['reason']]
    return {f'n_{name}': int(np.sum(reasons == i)) for i, name in enumerate(REASONS)}


def temps(trial):
    """Elbow and hottest servo temperature at the first reading and the highest, in C."""
    with open(os.path.join(trial, 'servo_temperatures.csv')) as f:
        rows = list(csv.DictReader(f))
    names = [n for n in rows[0] if n != 'recv']
    t = np.array([[float(r[n]) for n in names] for r in rows])
    elbow = t[:, names.index('elbow_flex')]
    return {'elbow_start_c': elbow[0], 'elbow_max_c': elbow.max(),
            'hottest_start_c': t[0].max(), 'hottest_max_c': t.max()}


def series(trial, name, cols):
    with open(os.path.join(trial, name)) as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r['recv']) for r in rows]),
            np.array([[float(r[c]) for c in cols] for r in rows]))


def shortfall(trial):
    """
    Measured minus commanded joints (deg) at the end of every reached leg.

    Every leg is read at the same moment, HOLD_S after it reached (the runner holds 1 s
    before the next target), or earlier if the leg ended first. Returns (leg index,
    shortfall) pairs.
    """
    legs, _ = legs_of(trial)
    tc, cmd = series(trial, 'joint_commands.csv', JOINTS)
    ts, state = series(trial, 'joint_states.csv', JOINTS)
    out = []
    for i, (_, start, reached, end) in enumerate(legs):
        if reached is None:
            continue
        end = min(end, reached + HOLD_S, tc[-1], ts[-1])
        kc = np.searchsorted(tc, end, side='right') - 1
        ks = np.searchsorted(ts, end, side='right') - 1
        if kc >= 0 and ks >= 0:
            out.append((i, np.degrees(state[ks] - cmd[kc])))
    return out


def analyse_trial(trial, row, leg_rows):
    d = load_trial(trial)
    r = {'trial_id': row['trial_id'], 'batch': row['batch'], 'estimator': row['estimator'],
         'condition': row['condition'], 'order': int(row['order'])}
    r.update(gate_counts(trial))
    r['fired_after_start'] = len(d['eps'])
    r['eps_median_mm'] = round(1000 * float(np.nanmedian(d['eps'])), 4) if len(d['eps']) \
        else float('nan')
    r.update(temps(trial))
    labels = row['targets'].split()
    pairs = shortfall(trial)
    for i, v in pairs:
        leg_rows.append({'trial_id': row['trial_id'], 'batch': row['batch'],
                         'estimator': row['estimator'], 'leg': i + 1,
                         'target': labels[i] if i < len(labels) else '',
                         **{f'short_{n}_deg': round(float(v[j]), 3)
                            for j, n in enumerate(SHORT)}})
    sf = np.array([v for _, v in pairs]).reshape(-1, 5)
    r['legs_checked'] = len(sf)
    for j, name in enumerate(SHORT):
        r[f'short_{name}_deg'] = round(float(np.median(sf[:, j])), 3) if len(sf) else np.nan
        r[f'short_{name}_absmax_deg'] = round(float(np.abs(sf[:, j]).max()), 3) if len(sf) \
            else np.nan
    return r


def figure(stem, rows):
    batches = sorted({r['batch'] for r in rows})
    fig, axes = plt.subplots(1, len(batches) + 1, figsize=(3.6 * (len(batches) + 1), 3.4))
    for ax, b in zip(axes, batches):
        for kind in ('broyden', 'kalman', 'model'):
            m = [r for r in rows if r['batch'] == b and r['estimator'] == kind]
            if m:
                ax.scatter([r['elbow_start_c'] for r in m], [r['eps_median_mm'] for r in m],
                           color=COLORS[kind], marker=MARKERS[kind], edgecolors='black',
                           linewidths=0.4, s=22, label=kind)
        ax.set_title(b, fontsize=9)
        ax.set_xlabel('elbow temperature at trial start (C)')
        ax.set_ylabel('median logged eps (mm)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    ax = axes[-1]
    for j, name in enumerate(SHORT):
        v = [r[f'short_{name}_deg'] for r in rows if np.isfinite(r[f'short_{name}_deg'])]
        ax.scatter(j + np.linspace(-0.2, 0.2, len(v)), v, s=6, color='#555555')
        ax.hlines(np.median(v), j - 0.3, j + 0.3, color='black')
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xticks(range(5), SHORT)
    ax.set_ylabel('measured minus command at leg end (deg)')
    ax.set_title('per trial median, all batches', fontsize=9)
    ax.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='gate counts, temperature and shortfall per trial')
    ap.add_argument('order_csv', nargs='+')
    ap.add_argument('--name', default='trial_checks')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    rows, legs = [], []
    for path in args.order_csv:
        with open(path) as f:
            for row in csv.DictReader(f):
                trial = os.path.join(args.trials_dir, row['trial_id'])
                if os.path.isdir(trial):
                    rows.append(analyse_trial(trial, row, legs))
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, f'{args.name}.csv'), rows)
    write_csv(os.path.join(args.out_dir, f'{args.name}_legs.csv'), legs)
    figure(os.path.join(args.fig_dir, args.name), rows)
    print(f'{len(rows)} trials')
    print('batch  estimator  n  fired  below_gate  no_marker  bad  switch  jump  no_joints'
          '  eps-elbow rho (p)  elbow start C  eps mm')
    for b in sorted({r['batch'] for r in rows}):
        for kind in ('broyden', 'kalman', 'model'):
            m = [r for r in rows if r['batch'] == b and r['estimator'] == kind]
            if not m:
                continue
            med = {k: np.median([r[k] for r in m]) for k in
                   ('n_none', 'n_below_gate', 'n_no_marker', 'n_bad_marker',
                    'n_source_switch', 'n_pose_jump', 'n_no_joints')}
            e = [r['elbow_start_c'] for r in m]
            rho, p = stats.spearmanr(e, [r['eps_median_mm'] for r in m])
            print(f'{b:6s} {kind:8s} {len(m):2d} {med["n_none"]:6.0f} {med["n_below_gate"]:10.0f}'
                  f' {med["n_no_marker"]:9.0f} {med["n_bad_marker"]:4.0f}'
                  f' {med["n_source_switch"]:6.0f} {med["n_pose_jump"]:5.0f}'
                  f' {med["n_no_joints"]:9.0f}   {rho:+.2f} ({p:.2f})'
                  f'       {min(e):.0f} to {max(e):.0f}'
                  f'      {np.median([r["eps_median_mm"] for r in m]):.3f}')
    print('\nshortfall at leg end, measured minus command (deg), median over trials '
          '[largest single leg]')
    for b in sorted({r['batch'] for r in rows}):
        m = [r for r in rows if r['batch'] == b]
        print(f'{b:6s} ' + '  '.join(
            f'{n} {np.nanmedian([r[f"short_{n}_deg"] for r in m]):+.2f} '
            f'[{np.nanmax([r[f"short_{n}_absmax_deg"] for r in m]):.2f}]' for n in SHORT))
    print('\nelbow shortfall by target, median over legs (deg) [n legs]')
    for b in sorted({r['batch'] for r in legs}):
        m = [r for r in legs if r['batch'] == b and r['target']]
        print(f'{b:6s} ' + '  '.join(
            f'{t} {np.median([r["short_elbow_deg"] for r in m if r["target"] == t]):+.2f} '
            f'[{sum(r["target"] == t for r in m)}]' for t in sorted({r['target'] for r in m})))


if __name__ == '__main__':
    main()
