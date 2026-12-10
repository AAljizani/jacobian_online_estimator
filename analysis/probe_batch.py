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
Analysis of a probe batch: does a wrist roll probe between legs keep the roll column right.

Usage:
    /usr/bin/python3 analysis/probe_batch.py data/trial_orders/<order>.csv \
        --model config/calibrated_model.yaml

The order has two conditions, good (no probe) and probe_roll, both from the good J0, for
Broyden and Kalman. In a probe_roll trial the controller moves wrist roll alone 10 deg out and
back after every leg but the last, and the estimator learns from those two moves read at rest
(logged with reason probe). A pair is the two conditions with the same estimator in the same
block.

Primary (fixed before the batch): the wrist_roll column error against the model J after the
last update, probe minus no probe, over all pairs of both estimators, Wilcoxon signed rank,
with the median difference and a bootstrap 95 percent CI. The last leg has no probe, so this
is the J after a whole leg of servoing since the last probe. Secondary, described only: the
same per estimator, the roll column error when each leg reached (median over legs 2 to 6,
before that leg's probe), J error against the model at the end, median eps of the servoing
updates only (probe moves left out), median leg time, the position and rotation error when
each leg reached, servoing updates per trial, and in probe trials the median eps of the probe
moves and the time each probe took.

Writes data/derived/sequences/<order name>_probe_trials.csv and _probe_tests.csv, and
figures/<order name>_probe.pdf and .png.
"""
import argparse
import csv
import json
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
from jacobian_online_estimator.dither_condition import probe_joint  # noqa: E402
from jacobian_online_estimator.estimators import REASONS  # noqa: E402
from null_space_plot import reached_errors  # noqa: E402
from replay_trial import read_csv  # noqa: E402
from sequence_batch import legs_of, load_trial, replay, write_csv  # noqa: E402
from wrong_j0_batch import fired_q  # noqa: E402

COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
MARKERS = {'broyden': 'o', 'kalman': '^'}
METRICS = ['roll_col_err_end', 'roll_col_err_at_reached', 'j_err_model_end',
           'eps_median_mm', 'leg_time_median_s', 'reached_pos_median_mm',
           'reached_rot_median_deg', 'updates']


def fired_reasons(trial, recv):
    """Return the reason of each fired update, matched by receive time."""
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    rows = steps[steps[:, col['fired']] == 1]
    by = {float(r[col['recv']]): REASONS[int(r[col['reason']])] for r in rows}
    return np.array([by[float(t)] for t in recv])


def probe_times(trial):
    """Seconds from each probing state to the state after it."""
    ev = [json.loads(line) for line in open(os.path.join(trial, 'events.jsonl'))]
    st = [e for e in ev if e.get('source') == 'controller' and e.get('event') == 'state']
    return [b['recv'] - a['recv'] for a, b in zip(st, st[1:]) if a['state'] == 'probing']


def roll_err(J, M):
    return float(np.linalg.norm(J[:, 4] - M[:, 4]) / np.linalg.norm(M[:, 4]))


def analyse_trial(trial, row, model):
    d = load_trial(trial)
    Js, J_last, eps, _, _ = replay(d)
    q = fired_q(trial, d['recv'])
    why = fired_reasons(trial, d['recv'])
    servo = why == 'none'
    M = model.jacobian(q[-1])
    legs, _ = legs_of(trial)
    times = [r - s for _, s, r, _ in legs if s is not None and r is not None]
    reached = reached_errors(trial)
    # roll column error at each reached, with J and q of the last update before it
    at_reached = []
    for _, _, r, _ in legs[1:]:
        k = int(np.searchsorted(d['recv'], r, side='right'))
        if r is None or k == 0:
            continue
        J = J_last if k >= len(Js) else Js[k]
        at_reached.append(roll_err(J, model.jacobian(q[k - 1])))
    probe = probe_joint(row['condition']) is not None
    pt = probe_times(trial)
    return {'trial_id': row['trial_id'], 'estimator': row['estimator'], 'block': row['block'],
            'condition': row['condition'], 'probe': int(probe),
            'legs_reached': len(reached), 'legs': len(legs),
            'roll_col_err_end': round(roll_err(J_last, M), 4),
            'roll_col_err_at_reached': round(float(np.median(at_reached)), 4)
            if at_reached else np.nan,
            'j_err_model_end': round(float(np.linalg.norm(J_last - M) / np.linalg.norm(M)), 4),
            'eps_median_mm': round(1000 * float(np.median(d['eps'][servo])), 4),
            'leg_time_median_s': round(float(np.median(times)), 3) if times else np.nan,
            'reached_pos_median_mm': round(float(np.median([r[2] for r in reached])), 3),
            'reached_rot_median_deg': round(float(np.median([r[3] for r in reached])), 3),
            'updates': int(servo.sum()),
            'probe_moves': int(np.sum(why == 'probe')),
            'probe_eps_median_mm': round(1000 * float(np.median(d['eps'][why == 'probe'])), 4)
            if np.any(why == 'probe') else np.nan,
            'probe_s_median': round(float(np.median(pt)), 2) if pt else np.nan,
            'replay_max_diff_m': float(np.nanmax(np.abs(eps - d['eps'])))}


def boot_ci(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, dtype=float)
    meds = np.median(rng.choice(d, size=(n, len(d)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def pairs(trials, metric, kinds):
    """Probe minus no probe, per (estimator, block) pair, for the estimators in kinds."""
    by = {(t['estimator'], t['block'], t['probe']): t for t in trials}
    out = []
    for (kind, block, probe), t in by.items():
        if probe == 1 and kind in kinds and (kind, block, 0) in by:
            out.append(t[metric] - by[(kind, block, 0)][metric])
    return [x for x in out if np.isfinite(x)]


def tests(trials):
    rows = []
    for label, kinds in (('both', ('broyden', 'kalman')), ('broyden', ('broyden',)),
                         ('kalman', ('kalman',))):
        for metric in METRICS:
            d = pairs(trials, metric, kinds)
            if not d:
                continue
            off = [t[metric] for t in trials if t['estimator'] in kinds and not t['probe']]
            on = [t[metric] for t in trials if t['estimator'] in kinds and t['probe']]
            p = float(stats.wilcoxon(d).pvalue) if len(d) > 1 and np.any(d) else np.nan
            lo, hi = boot_ci(d)
            rows.append({'estimators': label, 'metric': metric, 'pairs': len(d),
                         'off_median': round(float(np.nanmedian(off)), 4),
                         'probe_median': round(float(np.nanmedian(on)), 4),
                         'median_diff_probe_minus_off': round(float(np.median(d)), 4),
                         'diff_ci95': f'{lo:.4f} to {hi:.4f}', 'wilcoxon_p': round(p, 5),
                         'probe_lower_in': f'{sum(x < 0 for x in d)} of {len(d)}',
                         'primary': int(label == 'both' and metric == 'roll_col_err_end')})
    return rows


def figure(stem, trials):
    panels = [('roll_col_err_end', 'wrist_roll column error vs model J at the end'),
              ('eps_median_mm', 'median prediction error, servoing (mm)'),
              ('reached_rot_median_deg', 'rotation error when a leg reached (deg)')]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    by = {(t['estimator'], t['block'], t['probe']): t for t in trials}
    for ax, (metric, label) in zip(axes, panels):
        for kind in ('broyden', 'kalman'):
            off = 0 if kind == 'broyden' else 2.5
            for (k, block, probe), t in by.items():
                if k != kind or probe:
                    continue
                o = by.get((k, block, 1))
                if o is not None:
                    ax.plot([off, off + 1], [t[metric], o[metric]], '-', color=COLORS[kind],
                            alpha=0.6, lw=1)
            for probe in (0, 1):
                v = [t[metric] for t in trials if t['estimator'] == kind
                     and t['probe'] == probe]
                ax.scatter([off + probe] * len(v), v, color=COLORS[kind],
                           marker=MARKERS[kind], edgecolors='black', linewidths=0.4, s=24,
                           zorder=3, label=kind if probe == 0 else None)
        ax.set_xticks([0, 1, 2.5, 3.5], ['off', 'probe', 'off', 'probe'])
        ax.set_xlim(-0.5, 4.0)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3, axis='y')
    axes[0].legend(fontsize=8)
    fig.suptitle('Wrist roll probe between legs, pairs in the same block joined', fontsize=10)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='analysis of a probe batch')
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
    write_csv(os.path.join(args.out_dir, f'{name}_probe_trials.csv'), trials)
    write_csv(os.path.join(args.out_dir, f'{name}_probe_tests.csv'), rows)
    figure(os.path.join(args.fig_dir, f'{name}_probe'), trials)
    probe = [t for t in trials if t['probe']]
    print(f'{len(trials)} trials, legs reached {sum(t["legs_reached"] for t in trials)} of '
          f'{sum(t["legs"] for t in trials)}, replay max diff '
          f'{max(t["replay_max_diff_m"] for t in trials):.1e} m')
    if probe:
        print(f'probe trials: {sum(t["probe_moves"] for t in probe)} probe moves in '
              f'{len(probe)} trials, probe eps median '
              f'{np.nanmedian([t["probe_eps_median_mm"] for t in probe]):.3f} mm, probe time '
              f'median {np.nanmedian([t["probe_s_median"] for t in probe]):.1f} s')
    for r in rows:
        star = '  <- primary' if r['primary'] else ''
        print(f'{r["estimators"]:8s} {r["metric"]:23s} n {r["pairs"]:2d}  off '
              f'{r["off_median"]:8.4f}  probe {r["probe_median"]:8.4f}  diff '
              f'{r["median_diff_probe_minus_off"]:+8.4f} ({r["diff_ci95"]})  p '
              f'{r["wilcoxon_p"]}{star}')


if __name__ == '__main__':
    main()
