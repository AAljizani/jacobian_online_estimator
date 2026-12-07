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

# Analysis of a robustness batch (stretch 2, scripts/run_robustness.py).
#
#   /usr/bin/python3 analysis/robustness_batch.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --model data/derived/model/20261206_cube1_pooled_model.yaml [--exclusions e.csv]
#
# target_change trials: the switch is the second target event. From it: time to reached (s),
# the error at the switch (distance to the new target, mm and deg), the final error (median over
# the hold after reached), the path after the switch (path ratio and largest distance from the
# straight line, gripper position in 0.1 s bins as in analysis/wrong_j0_batch.py), and the
# updates and median eps from the switch to reached.
# disturbance trials: the knock is the controller's moving state after the first reached. From
# the servo start after it: recovery time (s), the error the knock left (first controller step,
# mm and deg), final error, path ratio, the updates fired during the knock itself and their
# median eps (a fast large motion the estimator sees), and the updates and eps in recovery.
# Broyden and Kalman also get the J error against the model J (calibrated_model.py) at the
# switch or knock and at the end. Small batch: medians per estimator and kind, no test.
# Writes data/derived/sequences/<order name>_robustness_{trials,summary}.csv and
# figures/<order name>_robustness.pdf and .png (error against time from the switch or the
# knock, every trial, line style and colour by estimator).
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from replay_trial import read_csv  # noqa: E402
from sequence_batch import write_csv  # noqa: E402
from wrong_j0_batch import leg_path  # noqa: E402

KINDS = ['model', 'broyden', 'kalman']
COLORS = {'model': '#7A7A7A', 'broyden': '#F5A623', 'kalman': '#22D3EE'}
STYLES = {'model': ':', 'broyden': '-', 'kalman': '--'}


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def states(trial):
    """Return (recv, state) of controller states and the recv of every target event."""
    out, targets = [], []
    with open(os.path.join(trial, 'events.jsonl')) as f:
        for line in f:
            e = json.loads(line)
            if e.get('source') == 'controller' and e.get('event') == 'state':
                out.append((e['recv'], e['state']))
            elif e.get('source') == 'topic' and e.get('event') == 'target':
                targets.append(e['recv'])
    return out, targets


def first(st, name, after):
    return next((t for t, s in st if s == name and t > after), None)


def j_error(trial, t, model):
    """J in use at time t against the model J at the joints then (rel, wrist roll column)."""
    _, jac = read_csv(os.path.join(trial, 'jacobian.csv'))
    _, js = read_csv(os.path.join(trial, 'joint_states.csv'))
    k = int(np.searchsorted(jac[:, 0], t, side='right')) - 1
    m = int(np.searchsorted(js[:, 1], t, side='right')) - 1  # recv, the 5 arm joints next
    if k < 0 or m < 0:
        return '', ''
    J, M = jac[k, 1:].reshape(6, 5), model.jacobian(js[m, 2:7])
    return round(rel(J, M), 4), round(float(np.linalg.norm(J[:, 4] - M[:, 4])
                                            / np.linalg.norm(M[:, 4])), 4)


def analyse_trial(trial, row, model):
    st, targets = states(trial)
    hc, ctl = read_csv(os.path.join(trial, 'controller_step.csv'))
    cc = {n: i for i, n in enumerate(hc)}
    he, est = read_csv(os.path.join(trial, 'estimator_step.csv'))
    ec = {n: i for i, n in enumerate(he)}
    fired = est[est[:, ec['fired']] == 1]
    tr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
          'kind': row['condition'], 'block': row['block'], 'order': row['order']}
    t_ev = t_start = None
    if row['condition'] == 'target_change' and len(targets) >= 2:
        t_ev = t_start = targets[1]
    elif row['condition'] == 'disturbance':
        r1 = first(st, 'reached', 0)
        t_ev = first(st, 'moving', r1) if r1 else None
        t_start = first(st, 'servoing', t_ev) if t_ev else None
        if r1:
            s1 = first(st, 'servoing', 0)
            tr['first_reach_s'] = round(r1 - s1, 3)
    if t_start is None:
        tr['flags'] = 'no switch or knock found'
        return tr, None
    reached = first(st, 'reached', t_start)
    stop = next((t for t, s in st if t > t_start and s in ('idle', 'stopped')), None)
    t_end = reached if reached is not None else (stop or ctl[-1, cc['recv']])
    tr['reached'] = int(reached is not None)
    if reached is not None:
        tr['time_s'] = round(reached - t_start, 3)
        hold = (ctl[:, cc['recv']] >= reached) & (ctl[:, cc['recv']] <= reached + 1.0)
        if hold.any():
            tr['final_pos_mm'] = round(float(np.nanmedian(ctl[hold, cc['e_pos_mm']])), 3)
            tr['final_rot_deg'] = round(float(np.nanmedian(ctl[hold, cc['e_rot_deg']])), 3)
    after = ctl[ctl[:, cc['recv']] >= t_start]
    if len(after):
        tr['start_pos_mm'] = round(float(after[0, cc['e_pos_mm']]), 2)
        tr['start_rot_deg'] = round(float(after[0, cc['e_rot_deg']]), 2)
    tr['path_ratio'], tr['path_off_line_mm'] = leg_path(trial, t_start, t_end)
    mine = (fired[:, ec['recv']] >= t_start) & (fired[:, ec['recv']] <= t_end)
    tr['updates'] = int(mine.sum())
    if mine.any() and np.isfinite(fired[mine, ec['eps']]).any():
        tr['eps_median_mm'] = round(1000 * float(np.nanmedian(fired[mine, ec['eps']])), 4)
    if row['condition'] == 'disturbance':
        knock = (fired[:, ec['recv']] >= t_ev) & (fired[:, ec['recv']] < t_start)
        tr['knock_updates'] = int(knock.sum())
        if knock.any():
            tr['knock_eps_median_mm'] = round(1000 * float(np.nanmedian(fired[knock, ec['eps']])),
                                              4)
    if row['estimator'] != 'model':
        tr['j_err_model_event'], tr['col5_err_model_event'] = j_error(trial, t_ev, model)
        tr['j_err_model_end'], tr['col5_err_model_end'] = j_error(trial, t_end, model)
    tr['flags'] = ''
    trace = ctl[(ctl[:, cc['recv']] >= t_ev) & (ctl[:, cc['recv']] <= t_end + 1.0)]
    return tr, (trace[:, cc['recv']] - t_ev, trace[:, cc['e_pos_mm']])


def summary(trials, excluded):
    rows = []
    keys = ('reached', 'time_s', 'start_pos_mm', 'final_pos_mm', 'final_rot_deg', 'path_ratio',
            'path_off_line_mm', 'updates', 'eps_median_mm', 'knock_updates',
            'knock_eps_median_mm', 'j_err_model_event', 'j_err_model_end', 'col5_err_model_end')
    for kind in ('target_change', 'disturbance'):
        for key in keys:
            out = {'kind': kind, 'metric': key}
            for est in KINDS:
                v = [float(t[key]) for t in trials if t['kind'] == kind and t['estimator'] == est
                     and t.get(key, '') != '' and t['trial_id'] not in excluded]
                out[f'{est}_n'] = len(v)
                out[f'{est}_median'] = round(float(np.median(v)), 4) if v else ''
                out[f'{est}_values'] = ' '.join(f'{x:g}' for x in v)
            if any(out[f'{e}_n'] for e in KINDS):
                rows.append(out)
    return rows


def figure(stem, traces):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, kind, label in zip(axes, ('target_change', 'disturbance'),
                               ('time from the target switch (s)', 'time from the knock (s)')):
        seen = set()
        for (k, est), (t, e) in traces:
            if k != kind:
                continue
            ax.plot(t, e, color=COLORS[est], ls=STYLES[est], lw=1.2,
                    label=None if est in seen else est)
            seen.add(est)
        ax.set_xlabel(label)
        ax.set_title(kind.replace('_', ' '))
        ax.grid(alpha=0.3)
        handles, names = ax.get_legend_handles_labels()
        order = sorted(range(len(names)), key=lambda i: KINDS.index(names[i]))
        ax.legend([handles[i] for i in order], [names[i] for i in order], fontsize=8)
    axes[0].set_ylabel('position error (mm)')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='analysis of a robustness batch')
    ap.add_argument('order_csv')
    ap.add_argument('--model', required=True)
    ap.add_argument('--exclusions')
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
    trials, traces = [], []
    for row in order:
        trial = os.path.join(args.trials_dir, row['trial_id'])
        if not os.path.isdir(trial):
            print(f'{row["trial_id"]}: missing')
            continue
        tr, trace = analyse_trial(trial, row, model)
        tr['excluded'] = excluded.get(row['trial_id'], '')
        trials.append(tr)
        if trace is not None and row['trial_id'] not in excluded:
            traces.append(((row['condition'], row['estimator']), trace))
        print(f'{tr["trial_id"]:44s} reached {tr.get("reached", "")} time '
              f'{tr.get("time_s", "")!s:>6} start {tr.get("start_pos_mm", "")!s:>6} mm final '
              f'{tr.get("final_pos_mm", "")!s:>6} mm path {tr.get("path_ratio", "")!s:>5} '
              f'{tr["flags"]}')
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f'{name}_robustness')
    rows = summary(trials, excluded)
    write_csv(stem + '_trials.csv', trials)
    write_csv(stem + '_summary.csv', rows)
    figure(os.path.join(args.fig_dir, f'{name}_robustness'), traces)
    for r in rows:
        print(r['kind'], r['metric'], {e: r[f'{e}_median'] for e in KINDS})


if __name__ == '__main__':
    main()
