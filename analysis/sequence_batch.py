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

# Analysis of a target sequence batch, as fixed in the analysis plan before the main batch
# (notebook entry 2026-12-05 main batch plan).
#
#   /usr/bin/python3 analysis/sequence_batch.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml [--exclusions exclusions.csv]
#
# Per trial, from the trial folders in data/raw/trials/:
# - the fired updates after the J0 start in estimator_step.csv are replayed with the trial's
#   own settings (analysis/replay_trial.py does the same). The replayed eps has to match the
#   logged eps, which is printed as a check. The replay gives J before and after every update.
# - primary metric: median eps of the fired updates (m, with L on rotation), and the median
#   position part (mm) and rotation part (deg) of dx - J dq.
# - per leg (from the target, servoing and reached events): leg time from the start of
#   servoing to reached, the mean error over the hold after reached (controller_step rows in
#   the reached state), updates fired, how far each J column moved during the leg (relative to
#   its J0 norm), and the J error against the probe J of that target at the end of the leg
#   (Frobenius, relative to the probe J).
# - flags for the exclusion rules: a gap over 0.5 s in the gripper pose quality camera stamps
#   from the first leg on (camera drop),
#   a controller_stall over 0.5 s, the wrong estimator kind in the metadata. A flag is only a
#   flag: a trial is left out only if it is listed in --exclusions (trial_id,reason), which is
#   decided with Abdullah.
# Tests: pairs are (sequence, block). Wilcoxon signed-rank, two-sided, on the primary metric,
# matched pairs rank-biserial r, median paired difference (kalman - broyden) with a bootstrap
# 95 percent CI (seed 20261205, 10000 resamples). Secondary metrics get the same numbers, for
# description only. A pair with an excluded or missing trial is left out.
# Writes data/derived/sequences/<order name>_trials.csv, _legs.csv and _tests.csv, and
# figures/<order name>_sequence.pdf and .png.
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
import yaml  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.estimators.gate import REASONS  # noqa: E402, I100
from replay_trial import make, read_csv  # noqa: E402

COLORS = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
STYLES = {'broyden': '-', 'kalman': '--'}
MARKERS = {'broyden': 'o', 'kalman': 's'}
REACHED = 5.0  # index of 'reached' in visual_servo_controller_node.STATES
BOOT_SEED, BOOT_N = 20261205, 10000
SECONDARY = ['eps_pos_median_mm', 'eps_rot_median_deg', 'leg_time_median_s',
             'hold_pos_median_mm', 'hold_rot_median_deg', 'j_err_probe_median', 'updates']


def load_trial(trial):
    """Load settings, J0 and the fired updates (recv, dq, dx, logged eps) after the last start."""
    with open(os.path.join(trial, 'metadata.yaml')) as f:
        meta = yaml.safe_load(f)
    params = meta['parameters']['/jacobian_estimator_node']
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    starts = np.flatnonzero(steps[:, col['reason']] == REASONS.index('start'))
    first = starts[-1] if starts.size else 0
    _, jac = read_csv(os.path.join(trial, 'jacobian.csv'))
    before = np.flatnonzero(jac[:, 0] <= steps[first, col['recv']])
    J0 = jac[before[-1] if before.size else 0, 1:].reshape(6, 5)
    rows = steps[first:]
    fired = rows[rows[:, col['fired']] == 1]
    return {'meta': meta, 'params': params, 'J0': J0, 'recv': fired[:, col['recv']],
            'dq': fired[:, [col[f'dq{i}'] for i in range(1, 6)]],
            'dx': fired[:, [col[f'dx{i}'] for i in range(1, 7)]],
            'eps': fired[:, col['eps']], 'n_start': int(starts.size)}


def replay(d):
    """J before each update, J after the last one, and the split prediction errors."""
    est = make(d['params']['estimator'], d['J0'], d['params'])
    L = d['params']['rotation_length_m']
    Js, eps, pos, rot = [], [], [], []
    for a, b in zip(d['dq'], d['dx']):
        J = est.J.copy()
        r = b - J @ a
        Js.append(J)
        eps.append(np.linalg.norm(r))
        pos.append(1000 * np.linalg.norm(r[:3]))
        rot.append(np.degrees(np.linalg.norm(r[3:]) / L))
        est.update(a, b)
    return Js, est.J.copy(), np.array(eps), np.array(pos), np.array(rot)


def legs_of(trial):
    """(target time, servo start, reached or None, end) per leg, from events.jsonl."""
    ev = [json.loads(line) for line in open(os.path.join(trial, 'events.jsonl'))]
    ctl = [e for e in ev if e.get('source') == 'controller']
    targets = [e['recv'] for e in ev if e.get('source') == 'topic' and e.get('event') == 'target']
    out = []
    for i, t in enumerate(targets):
        end = targets[i + 1] if i + 1 < len(targets) else float('inf')
        mine = [e for e in ctl if e.get('event') == 'state' and t <= e['recv'] < end]
        start = next((e['recv'] for e in mine if e['state'] == 'servoing'), None)
        reached = next((e['recv'] for e in mine if e['state'] == 'reached'), None)
        stop = next((e['recv'] for e in mine if e['state'] in ('idle', 'stopped')
                     and start and e['recv'] > start), None)
        out.append((t, start, reached, min(end, stop or end)))
    stalls = [e.get('gap_s', 0) for e in ctl if e.get('event') == 'controller_stall']
    return out, stalls


def j_at(recv, Js, J_last, t):
    """J after every update received before t."""
    k = int(np.searchsorted(recv, t, side='right'))
    return J_last if k >= len(Js) else Js[k]


def analyse_trial(trial, row, prep):
    d = load_trial(trial)
    Js, J_last, eps, pos, rot = replay(d)
    labels = row['targets'].split()
    legs, stalls = legs_of(trial)
    h, cs = read_csv(os.path.join(trial, 'controller_step.csv'))
    cc = {n: i for i, n in enumerate(h)}
    _, gq = read_csv(os.path.join(trial, 'gripper_pose_quality.csv'))
    J0n = np.linalg.norm(d['J0'], axis=0)
    leg_rows = []
    for i, (lab, (t, start, reached, end)) in enumerate(zip(labels, legs), 1):
        lr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
              'sequence': row['sequence'], 'block': row['block'], 'leg': i, 'target': lab,
              'reached': int(reached is not None)}
        if start is not None and reached is not None:
            lr['leg_time_s'] = round(reached - start, 3)
            hold = cs[(cs[:, cc['recv']] >= reached) & (cs[:, cc['recv']] < end)
                      & (cs[:, cc['state']] == REACHED)]
            if len(hold):
                lr['hold_pos_mm'] = round(float(hold[:, cc['e_pos_mm']].mean()), 3)
                lr['hold_rot_deg'] = round(float(hold[:, cc['e_rot_deg']].mean()), 3)
        t_end = reached if reached is not None else end
        Ja = j_at(d['recv'], Js, J_last, start if start is not None else t)
        Jb = j_at(d['recv'], Js, J_last, t_end)
        lr['updates'] = int(np.sum((d['recv'] >= (start or t)) & (d['recv'] <= t_end)))
        for j, c in enumerate(np.linalg.norm(Jb - Ja, axis=0) / J0n, 1):
            lr[f'col{j}_change'] = round(float(c), 4)
        probe = prep['targets'][lab].get('probe_jacobian')
        if probe is not None:
            P = np.reshape(probe, (6, 5))
            lr['j_err_probe'] = round(float(np.linalg.norm(Jb - P) / np.linalg.norm(P)), 4)
        leg_rows.append(lr)
    kind = d['params'].get('estimator')
    # camera stamps from the first leg on. Receive times aren't used, because the first
    # frames after the logger subscribes come in late as a burst (main1, 2026-12-05).
    seen = gq[gq[:, 1] >= legs[0][0], 0] if legs else gq[:, 0]
    gaps = np.diff(seen) if len(seen) > 1 else np.array([0.0])
    flags = []
    if gaps.max() > 0.5:
        flags.append(f'camera gap {gaps.max():.2f} s')
    if stalls and max(stalls) > 0.5:
        flags.append(f'controller stall {max(stalls):.2f} s')
    if kind != row['estimator']:
        flags.append(f'metadata estimator {kind}')

    def med(key):
        v = [r[key] for r in leg_rows if key in r]
        return round(float(np.median(v)), 4) if v else ''
    tr = {'trial_id': row['trial_id'], 'estimator': row['estimator'],
          'sequence': row['sequence'], 'block': row['block'], 'order': row['order'],
          'updates': len(eps), 'replay_max_diff_m': float(np.nanmax(np.abs(eps - d['eps'])))
          if len(eps) else '', 'n_start': d['n_start'],
          'eps_median_mm': round(1000 * float(np.median(eps)), 4) if len(eps) else '',
          'eps_pos_median_mm': round(float(np.median(pos)), 4) if len(eps) else '',
          'eps_rot_median_deg': round(float(np.median(rot)), 4) if len(eps) else '',
          'legs_reached': sum(r['reached'] for r in leg_rows), 'legs': len(labels),
          'leg_time_median_s': med('leg_time_s'), 'hold_pos_median_mm': med('hold_pos_mm'),
          'hold_rot_median_deg': med('hold_rot_deg'), 'j_err_probe_median': med('j_err_probe'),
          'flags': '; '.join(flags)}
    return tr, leg_rows, eps


def paired_test(trials, key, excluded):
    by = {}
    for t in trials:
        if t['trial_id'] in excluded or t.get(key, '') == '':
            continue
        by.setdefault((t['sequence'], t['block']), {})[t['estimator']] = float(t[key])
    diffs = np.array([v['kalman'] - v['broyden'] for v in by.values()
                      if 'kalman' in v and 'broyden' in v])
    out = {'metric': key, 'pairs': len(diffs)}
    if len(diffs) == 0:
        return out
    b = [v['broyden'] for v in by.values() if 'kalman' in v and 'broyden' in v]
    k = [v['kalman'] for v in by.values() if 'kalman' in v and 'broyden' in v]
    out.update({'broyden_median': round(float(np.median(b)), 4),
                'broyden_iqr': f'{np.percentile(b, 25):.4f} to {np.percentile(b, 75):.4f}',
                'kalman_median': round(float(np.median(k)), 4),
                'kalman_iqr': f'{np.percentile(k, 25):.4f} to {np.percentile(k, 75):.4f}',
                'median_diff_kalman_minus_broyden': round(float(np.median(diffs)), 4)})
    nz = diffs[diffs != 0]
    if len(nz):
        ranks = stats.rankdata(np.abs(nz))
        out['rank_biserial_r'] = round(float((ranks[nz > 0].sum() - ranks[nz < 0].sum())
                                             / ranks.sum()), 4)
    if len(nz) >= 1 and len(diffs) >= 2:
        out['wilcoxon_p'] = round(float(stats.wilcoxon(diffs).pvalue), 5)
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.median(rng.choice(diffs, size=(BOOT_N, len(diffs)), replace=True), axis=1)
    out['diff_ci95'] = f'{np.percentile(boot, 2.5):.4f} to {np.percentile(boot, 97.5):.4f}'
    return out


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def figure(path_stem, trials, legs, excluded):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    pairs = {}
    for t in trials:
        if t['trial_id'] not in excluded and t['eps_median_mm'] != '':
            pairs.setdefault((t['sequence'], t['block']), {})[t['estimator']] = \
                t['eps_median_mm']
    for v in pairs.values():
        if len(v) == 2:
            ax[0].plot([0, 1], [v['broyden'], v['kalman']], color='#999999', lw=0.8)
    for x, est in enumerate(('broyden', 'kalman')):
        ys = [v[est] for v in pairs.values() if est in v]
        ax[0].plot([x] * len(ys), ys, MARKERS[est], color=COLORS[est], mec='k', mew=0.5,
                   label=est)
    ax[0].set_xticks([0, 1], ['Broyden', 'Kalman'])
    ax[0].set_xlim(-0.4, 1.4)
    ax[0].set_ylabel('median prediction error per trial (mm, rotation x L)')
    ax[0].set_title('primary metric, lines join pairs')
    for k, key, label in ((1, 'leg_time_s', 'leg time (s)'),
                          (2, 'j_err_probe', 'J error against probe J (relative)')):
        for est in ('broyden', 'kalman'):
            by_leg = {}
            for r in legs:
                if r['estimator'] == est and r['trial_id'] not in excluded and key in r:
                    by_leg.setdefault(r['leg'], []).append(r[key])
            xs = sorted(by_leg)
            if not xs:
                continue
            med = [np.median(by_leg[x]) for x in xs]
            lo = [np.percentile(by_leg[x], 25) for x in xs]
            hi = [np.percentile(by_leg[x], 75) for x in xs]
            ax[k].plot(xs, med, STYLES[est], marker=MARKERS[est], color=COLORS[est],
                       mec='k', mew=0.5, label=f'{est} median')
            ax[k].fill_between(xs, lo, hi, color=COLORS[est], alpha=0.2, lw=0)
        ax[k].set_xlabel('leg in the sequence')
        ax[k].set_ylabel(label)
        ax[k].legend(fontsize=7)
    ax[1].set_title('median and IQR over trials')
    ax[2].set_title('median and IQR over trials')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path_stem}.{ext}', dpi=300)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='analysis of a target sequence batch')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True)
    ap.add_argument('--exclusions', help='csv with trial_id,reason (decided with Abdullah)')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'sequences'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    excluded = {}
    if args.exclusions:
        with open(args.exclusions) as f:
            excluded = {r['trial_id']: r['reason'] for r in csv.DictReader(f)}
    trials, legs = [], []
    for row in order:
        path = os.path.join(args.trials_dir, row['trial_id'])
        if not os.path.isdir(path):
            print(f'  missing: {row["trial_id"]}')
            continue
        tr, lr, _ = analyse_trial(path, row, prep)
        tr['excluded'] = excluded.get(row['trial_id'], '')
        trials.append(tr)
        legs += lr
    tests = [paired_test(trials, 'eps_median_mm', excluded)]
    tests += [paired_test(trials, k, excluded) for k in SECONDARY]
    os.makedirs(args.out_dir, exist_ok=True)
    for suffix, rows in (('trials', trials), ('legs', legs), ('tests', tests)):
        write_csv(os.path.join(args.out_dir, f'{name}_{suffix}.csv'), rows)
    os.makedirs(args.fig_dir, exist_ok=True)
    figure(os.path.join(args.fig_dir, f'{name}_sequence'), trials, legs, excluded)

    print(f'{name}: {len(trials)} of {len(order)} trials, {len(excluded)} excluded')
    worst = max((t['replay_max_diff_m'] for t in trials if t['replay_max_diff_m'] != ''),
                default=0.0)
    print(f'replay check: largest eps difference from the log {worst:.2e} m'
          + ('' if worst < 1e-9 else '  (DOES NOT MATCH)'))
    for t in trials:
        if t['flags'] or t['n_start'] != 1:
            print(f'  FLAG {t["trial_id"]}: {t["flags"]} (J0 starts {t["n_start"]})')
    for r in tests:
        diff = r.get('median_diff_kalman_minus_broyden')
        print(f'  {r["metric"]:22s} pairs {r["pairs"]:2d}  broyden {r.get("broyden_median")}'
              f'  kalman {r.get("kalman_median")}  diff {diff}'
              f' ({r.get("diff_ci95")})  r {r.get("rank_biserial_r")}  p {r.get("wilcoxon_p")}')
    print(f'saved {args.out_dir}/{name}_trials.csv, _legs.csv, _tests.csv and '
          f'{args.fig_dir}/{name}_sequence.pdf/.png')


if __name__ == '__main__':
    main()
