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
The null space plot: the wrist roll column drifts while the task error stays low.

Usage:
    /usr/bin/python3 analysis/null_space_plot.py data/trial_orders/<order>.csv [more orders] \\
        --model config/calibrated_model.yaml

Uses the Broyden and Kalman trials that started from the good J0 (condition good, or
sequence in main1, which had no wrong J0). For each one it replays the logged updates (the
replay matches the logged eps, checked here), and at every update compares each column of J
with the model J at that q. It also reads the position error each time a leg reached its
target, from controller_step.csv.

Writes data/derived/sequences/<name>.csv (one row per update) and _legs.csv (one row per leg),
and figures/<name>.pdf and .png.
"""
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
from jacobian_online_estimator.visual_servo_controller_node import STATES  # noqa: E402
from sequence_batch import legs_of, load_trial, replay, write_csv  # noqa: E402
from wrong_j0_batch import fired_q  # noqa: E402

JOINTS = ['pan', 'lift', 'elbow', 'wflex', 'roll']
COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
TOL_MM = 5.0
REACHED = STATES.index('reached')


def reached_errors(trial):
    """Position and rotation error (mm, deg) at each reached leg, in leg order."""
    with open(os.path.join(trial, 'controller_step.csv')) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r['recv']) for r in rows])
    out = []
    legs, _ = legs_of(trial)
    for i, (_, start, reached, _) in enumerate(legs):
        if reached is None:
            continue
        # the step with the reached state is logged just after the event
        k = int(np.searchsorted(t, reached - 0.05))
        while k < len(rows) - 1 and int(float(rows[k]['state'])) != REACHED:
            k += 1
        out.append((i + 1, reached, float(rows[k]['e_pos_mm']), float(rows[k]['e_rot_deg'])))
    return out


def analyse_trial(trial, row, model, upd_rows, leg_rows):
    d = load_trial(trial)
    Js, J_last, eps, _, _ = replay(d)
    check = float(np.nanmax(np.abs(eps - d['eps'])))
    q = fired_q(trial, d['recv'])
    for k, J in enumerate(Js + [J_last]):
        qk = q[min(k, len(q) - 1)]
        M = model.jacobian(qk)
        c = np.linalg.norm(J - M, axis=0) / np.linalg.norm(M, axis=0)
        upd_rows.append({'trial_id': row['trial_id'], 'batch': row['batch'],
                         'estimator': row['estimator'], 'update': k,
                         't_s': round(float(d['recv'][min(k, len(q) - 1)] - d['recv'][0]), 3),
                         **{f'col_err_{n}': round(float(c[j]), 4)
                            for j, n in enumerate(JOINTS)},
                         'abs_dq_roll_deg': round(float(np.degrees(abs(d['dq'][k, 4]))), 3)
                         if k < len(q) else ''})
    for leg, t, e_pos, e_rot in reached_errors(trial):
        leg_rows.append({'trial_id': row['trial_id'], 'batch': row['batch'],
                         'estimator': row['estimator'], 'leg': leg,
                         'updates_before': int(np.sum(d['recv'] <= t)),
                         'e_pos_mm': round(e_pos, 3), 'e_rot_deg': round(e_rot, 3)})
    return check


def others(r):
    """Median column error of the four columns other than wrist roll."""
    return np.median([r[f'col_err_{j}'] for j in JOINTS[:4]])


def figure(stem, upd, legs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    ax = axes[0]
    for kind, ls in (('broyden', '-'), ('kalman', '--')):
        mine = [r for r in upd if r['estimator'] == kind]
        n = int(np.percentile([max(r['update'] for r in mine if r['trial_id'] == t)
                               for t in {r['trial_id'] for r in mine}], 25))
        ks = np.arange(n + 1)
        for name, lw, alpha in (('roll', 2.2, 1.0), ('others', 1.0, 0.8)):
            med, lo, hi = [], [], []
            for k in ks:
                at = [r for r in mine if r['update'] == k]
                if name == 'roll':
                    v = [r['col_err_roll'] for r in at]
                else:
                    v = [np.median([r[f'col_err_{j}'] for j in JOINTS[:4]]) for r in at]
                med.append(np.median(v))
                lo.append(np.percentile(v, 25))
                hi.append(np.percentile(v, 75))
            label = f'{kind}, wrist_roll column' if name == 'roll' else \
                f'{kind}, median of the other 4'
            ax.plot(ks, med, ls, color=COLORS[kind], lw=lw, alpha=alpha, label=label)
            if name == 'roll':
                ax.fill_between(ks, lo, hi, color=COLORS[kind], alpha=0.18)
    ax.set_xlabel('update number in the trial')
    ax.set_ylabel('column error vs model J (relative)')
    ax.set_title('J columns over a trial, median and IQR (roll)', fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax = axes[1]
    for kind, m in (('broyden', 'o'), ('kalman', '^')):
        mine = [r for r in legs if r['estimator'] == kind]
        off = -0.12 if kind == 'broyden' else 0.12
        ax.scatter([r['leg'] + off for r in mine], [r['e_pos_mm'] for r in mine], s=10,
                   marker=m, color=COLORS[kind], edgecolors='black', linewidths=0.3,
                   label=kind)
    ax.axhline(TOL_MM, color='black', lw=0.8, ls=':')
    ax.set_xlabel('leg in the trial (dotted: 5 mm reach tolerance)')
    ax.set_ylabel('position error when the leg reached (mm)')
    ax.set_title('task error stays inside the tolerance', fontsize=9)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='wrist roll column drift against task error')
    ap.add_argument('order_csv', nargs='+')
    ap.add_argument('--model', required=True)
    ap.add_argument('--name', default='null_space')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    model = CalibratedModel.load(args.model)
    upd, legs, checks = [], [], []
    for path in args.order_csv:
        with open(path) as f:
            for row in csv.DictReader(f):
                trial = os.path.join(args.trials_dir, row['trial_id'])
                if (row['estimator'] in ('broyden', 'kalman')
                        and row.get('condition', 'good') in ('good', 'sequence', '')
                        and os.path.isdir(trial)):
                    checks.append(analyse_trial(trial, row, model, upd, legs))
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, f'{args.name}.csv'), upd)
    write_csv(os.path.join(args.out_dir, f'{args.name}_legs.csv'), legs)
    figure(os.path.join(args.fig_dir, args.name), upd, legs)
    print(f'{len(checks)} trials, replay max diff {max(checks):.1e} m')
    for kind in ('broyden', 'kalman'):
        mine = [r for r in upd if r['estimator'] == kind]
        ids = sorted({r['trial_id'] for r in mine})
        first = [next(r for r in mine if r['trial_id'] == t and r['update'] == 0) for t in ids]
        last = [max((r for r in mine if r['trial_id'] == t), key=lambda r: r['update'])
                for t in ids]
        lg = [r for r in legs if r['estimator'] == kind]
        roll0 = np.median([r['col_err_roll'] for r in first])
        roll1 = np.median([r['col_err_roll'] for r in last])
        oth0 = np.median([others(r) for r in first])
        oth1 = np.median([others(r) for r in last])
        e = [r['e_pos_mm'] for r in lg]
        e1 = np.median([r['e_pos_mm'] for r in lg if r['leg'] == 1])
        e6 = np.median([r['e_pos_mm'] for r in lg if r['leg'] == 6])
        print(f'{kind}: {len(ids)} trials. Roll column {roll0:.3f} -> {roll1:.3f}, other '
              f'columns {oth0:.3f} -> {oth1:.3f} (median over trials). Position error at '
              f'reached: median {np.median(e):.2f} mm, max {max(e):.2f} mm, {len(lg)} legs, '
              f'leg 1 {e1:.2f} and leg 6 {e6:.2f} mm')


if __name__ == '__main__':
    main()
