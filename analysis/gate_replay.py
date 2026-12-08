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
Replay recorded trials with a different update gate, offline.

Every trial logs the joints at every camera frame (estimator_step.csv) and the gripper pose
and marker quality of every frame (gripper_pose.csv, gripper_pose_quality.csv). This script
rebuilds the frames after the trial's last start, puts them through the same UpdateGate the
node uses with a different gate size, and runs Broyden and Kalman from the trial's own J0.

Usage:
    /usr/bin/python3 analysis/gate_replay.py data/trial_orders/<order>.csv [more orders] \\
        --model config/calibrated_model.yaml

The arm moved the way it did because of the live estimator and the live 1.5 deg gate, so this
is an open loop replay: it shows what each gate would have done to J with the same motion, not
how the arm would have moved with it.

Gates are compared on the same evaluation moves: the logged updates of the live gate (each
about 1.5 deg of measured joint motion). For each one the prediction error uses the replayed J
as it was at the start of that move, so a smaller gate can't use the move it is predicting.
With the live gate this is the same as the logged eps, which the script checks.

Both estimators are replayed on every trial (Broyden, Kalman and model trials), since the
measured dq and dx don't depend on which estimator was live.
"""
import argparse
import csv
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from jacobian_online_estimator.estimators.gate import REASONS, UpdateGate  # noqa: E402
from jacobian_online_estimator.pose_math import matrix_from_quat  # noqa: E402
from replay_trial import make, read_csv  # noqa: E402
from sequence_batch import load_trial, write_csv  # noqa: E402

GATES_DEG = [0.05, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
MARKERS = {'broyden': 'o', 'kalman': '^'}
STYLES = {'broyden': '-', 'kalman': '--'}


def optional(value):
    """Return None for a limit that is off (0 or less), as the node does."""
    return None if value is None or value <= 0 else float(value)


def frames(trial):
    """Frames after the last start: (recv, q, p, R, ids, reproj, ambiguity, no_joints, fired)."""
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    starts = np.flatnonzero(steps[:, col['reason']] == REASONS.index('start'))
    steps = steps[starts[-1] if starts.size else 0:]
    poses, quality = {}, {}
    with open(os.path.join(trial, 'gripper_pose.csv')) as f:
        for r in csv.DictReader(f):
            poses[r['stamp']] = r
    with open(os.path.join(trial, 'gripper_pose_quality.csv')) as f:
        for r in csv.DictReader(f):
            quality[r['stamp']] = r
    # stamps are written with the same float repr in all three files
    with open(os.path.join(trial, 'estimator_step.csv')) as f:
        stamps = [r['stamp'] for r in csv.DictReader(f)]
    stamps = stamps[len(stamps) - len(steps):]
    out = []
    for s, row in zip(stamps, steps):
        q = row[[col[f'q{i}'] for i in range(1, 6)]]
        no_joints = row[col['reason']] == REASONS.index('no_joints')
        p = R = None
        ids, reproj, amb = (), None, None
        if s in poses:
            r = poses[s]
            p = np.array([float(r[k]) for k in ('x', 'y', 'z')])
            R = matrix_from_quat([float(r[k]) for k in ('qx', 'qy', 'qz', 'qw')])
        if s in quality:
            r = quality[s]
            ids = tuple(int(v) for v in re.findall(r'\d+', r['ids']))
            reproj, amb = float(r['reproj_px']), float(r['ambiguity'])
        out.append((row[col['recv']], q, p, R, ids, reproj, amb, no_joints,
                    row[col['fired']] == 1))
    return out


def gate_updates(fr, params, delta):
    """Run the node's gate over the frames. Returns (recv, q, dq, dx) of every update."""
    gate = UpdateGate(delta=delta, L=params['rotation_length_m'],
                      max_reproj_px=optional(params.get('max_reproj_px')),
                      max_ambiguity=optional(params.get('max_ambiguity')),
                      max_jump_m=optional(params.get('max_jump_m')),
                      max_jump_rad=optional(params.get('max_jump_rad')))
    ups = []
    for recv, q, p, R, ids, reproj, amb, no_joints, _ in fr:
        if no_joints:
            gate.skip('no_joints')
            continue
        r = gate.step(q, p, R, ids, reproj, amb)
        if r.fired:
            ups.append((recv, q, r.dq, r.dx))
    return ups, gate.counts


def replay_gate(kind, J0, params, ups, evals, model):
    """Replay one estimator over the updates. Returns the metrics for this gate."""
    est = make(kind, J0, params)
    J_at = []          # (recv, J after every update up to recv)
    J_at.append((-np.inf, est.J.copy()))
    J0n = np.linalg.norm(J0)
    max_step = 0.0
    for recv, q, dq, dx in ups:
        before = est.J.copy()
        est.update(dq, dx)
        max_step = max(max_step, float(np.linalg.norm(est.J - before) / J0n))
        J_at.append((recv, est.J.copy()))
    times = np.array([t for t, _ in J_at])
    # evaluation: each live update predicted with J as it was at the previous live update
    errs, prev = [], -np.inf
    for recv, dq, dx in evals:
        k = np.searchsorted(times, prev, side='right') - 1
        errs.append(float(np.linalg.norm(dx - J_at[k][1] @ dq)))
        prev = recv
    q_end = ups[-1][1] if ups else None
    out = {'updates': len(ups), 'eval_eps_median_mm': 1000 * float(np.median(errs)),
           'max_update_change': max_step}
    if model is not None and q_end is not None:
        M = model.jacobian(q_end)
        out['J_err_end'] = float(np.linalg.norm(est.J - M) / np.linalg.norm(M))
        c = np.linalg.norm(est.J - M, axis=0) / np.linalg.norm(M, axis=0)
        out['roll_col_err_end'] = float(c[4])
        out['worst_col_err_end'] = float(c.max())
    small = [np.degrees(np.linalg.norm(dq)) for _, _, dq, _ in ups]
    out['share_updates_under_0p5deg'] = float(np.mean(np.array(small) < 0.5)) if small else 0.0
    return out, errs


def analyse_trial(trial, row, model, gates_deg):
    d = load_trial(trial)
    params = d['params']
    fr = frames(trial)
    live, counts = gate_updates(fr, params, params['gate_delta_rad'])
    # the live gate has to give back exactly the logged updates
    if len(live) != len(d['dq']) or not np.allclose([u[2] for u in live], d['dq'], atol=1e-9) \
            or not np.allclose([u[3] for u in live], d['dx'], atol=1e-9):
        raise RuntimeError(f'{trial}: rebuilt frames do not give the logged updates '
                           f'({len(live)} against {len(d["dq"])})')
    evals = [(u[0], u[2], u[3]) for u in live]
    out = []
    for kind in ('broyden', 'kalman'):
        check = None
        for g in gates_deg:
            delta = params['gate_delta_rad'] if g == 1.5 else np.radians(g)
            ups = live if g == 1.5 else gate_updates(fr, params, delta)[0]
            m, errs = replay_gate(kind, d['J0'], params, ups, evals, model)
            if g == 1.5 and kind == params['estimator']:
                check = float(np.nanmax(np.abs(np.array(errs) - d['eps'])))
            out.append({'trial_id': row['trial_id'], 'batch': row['batch'],
                        'live_estimator': row['estimator'], 'condition': row['condition'],
                        'replay_estimator': kind, 'gate_deg': g,
                        **{k: round(v, 5) for k, v in m.items()},
                        'below_gate_frames_live': counts['below_gate'],
                        'eval_moves': len(evals)})
        if check is not None:
            for r in out:
                if r['replay_estimator'] == kind:
                    r['live_eps_check_m'] = check
    return out


def group(row):
    """Batch name, with wj1 split into its good and wrong J0 trials."""
    if row['batch'] == 'wj1':
        return 'wj1 good' if row['condition'] == 'good' else 'wj1 wrong'
    return row['batch']


def figure(stem, rows, gates):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [('eval_eps_median_mm', 'prediction error on the 1.5 deg moves (mm)', axes[0]),
              ('J_err_end', 'J error vs model J at the end', axes[1]),
              ('roll_col_err_end', 'wrist_roll column error at the end', axes[2])]
    for key, label, ax in panels:
        for kind in ('broyden', 'kalman'):
            med, q1, q3 = [], [], []
            for g in gates:
                v = [r[key] for r in rows if r['replay_estimator'] == kind
                     and r['gate_deg'] == g and key in r]
                med.append(np.median(v))
                q1.append(np.percentile(v, 25))
                q3.append(np.percentile(v, 75))
            ax.plot(gates, med, STYLES[kind], marker=MARKERS[kind], color=COLORS[kind],
                    label=kind)
            ax.fill_between(gates, q1, q3, color=COLORS[kind], alpha=0.2)
        ax.axvline(1.5, color='black', lw=0.8, ls=':')
        ax.set_xscale('log')
        ax.set_xticks(gates, [f'{g:g}' for g in gates])
        ax.set_xlabel('gate on measured |dq| (deg), dotted: live gate')
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[1].set_yscale('log')
    axes[2].set_yscale('log')
    axes[0].legend(fontsize=8)
    fig.suptitle('Offline replay of recorded trials, median and IQR over trials', fontsize=10)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def main():
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description='replay recorded trials with other update gates')
    ap.add_argument('order_csv', nargs='+')
    ap.add_argument('--model', required=True)
    ap.add_argument('--gates-deg', type=float, nargs='+', default=GATES_DEG)
    ap.add_argument('--name', default='gate_replay')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    if 1.5 not in args.gates_deg:
        sys.exit('the gate list has to include the live gate, 1.5 deg')
    model = CalibratedModel.load(args.model)
    rows = []
    for path in args.order_csv:
        with open(path) as f:
            for row in csv.DictReader(f):
                trial = os.path.join(args.trials_dir, row['trial_id'])
                if os.path.isdir(trial):
                    rows += analyse_trial(trial, row, model, args.gates_deg)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, f'{args.name}.csv'), rows)
    gates = sorted(args.gates_deg)
    figure(os.path.join(args.fig_dir, args.name), rows, gates)
    n = len({r['trial_id'] for r in rows})
    chk = [r['live_eps_check_m'] for r in rows if 'live_eps_check_m' in r]
    print(f'{n} trials, live gate eps check max diff {max(chk):.1e} m')
    print('estimator  gate  updates  eval eps mm  J err end  roll col end  max step  <0.5 deg')
    for kind in ('broyden', 'kalman'):
        for g in gates:
            r = [x for x in rows if x['replay_estimator'] == kind and x['gate_deg'] == g]
            print(f'{kind:9s} {g:5.2f} {np.median([x["updates"] for x in r]):7.0f} '
                  f'{np.median([x["eval_eps_median_mm"] for x in r]):11.3f} '
                  f'{np.median([x["J_err_end"] for x in r]):10.3f} '
                  f'{np.median([x["roll_col_err_end"] for x in r]):12.3f} '
                  f'{np.median([x["max_update_change"] for x in r]):9.3f} '
                  f'{np.median([x["share_updates_under_0p5deg"] for x in r]):8.2f}')
    print('\nmedian eval eps (mm) by group, gates', ' '.join(f'{g:g}' for g in gates))
    for grp in sorted({group(x) for x in rows}):
        for kind in ('broyden', 'kalman'):
            v = [np.median([x['eval_eps_median_mm'] for x in rows if group(x) == grp
                            and x['replay_estimator'] == kind and x['gate_deg'] == g])
                 for g in gates]
            n = len({x['trial_id'] for x in rows if group(x) == grp})
            print(f'{grp:10s} {kind:8s} n={n:2d} ' + ' '.join(f'{e:5.2f}' for e in v))
    by = {(x['replay_estimator'], x['gate_deg'], x['trial_id']): x['eval_eps_median_mm']
          for x in rows}
    ids = sorted({x['trial_id'] for x in rows})
    for kind in ('broyden', 'kalman'):
        for g in gates:
            if g != 1.5:
                worse = sum(by[(kind, g, t)] > by[(kind, 1.5, t)] for t in ids)
                print(f'{kind:8s} gate {g:4g}: eval eps above the live gate in {worse} of '
                      f'{len(ids)} trials')


if __name__ == '__main__':
    main()
