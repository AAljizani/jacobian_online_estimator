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

# Replays the fired updates of a target sequence batch with J held at J0 (no updates), and
# with J held at the probe J of the leg's target, and compares their prediction error with
# the online estimator's on the same motion. Not part of the analysis plan fixed before the
# batch: it was added after main1 (2026-12-06), so it is exploratory.
#
#   /usr/bin/python3 analysis/fixed_j0_replay.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml
#
# The motion came from the controller using the online J, so this compares how well each J
# predicts the motion that happened. It is not a closed loop test of servoing with J0.
# eps = |dx - J dq| before each fired update (m, rotation x L), the same as the online eps.
# Per trial: median eps (and its position and rotation parts) for online, fixed J0 and the
# probe J of the leg's target, and the median over legs of the J error against the probe J
# (relative Frobenius) for J0. Per estimator: online minus fixed J0 per trial, Wilcoxon
# signed-rank, rank-biserial r and a bootstrap 95 percent CI (seed 20261205, 10000).
# Writes data/derived/sequences/<order name>_fixed_j0.csv (one row per trial) and
# _fixed_j0_legs.csv (one row per leg).
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sequence_batch import legs_of, load_trial, replay  # noqa: E402, I100

BOOT_SEED, BOOT_N = 20261205, 10000


def parts(r, L):
    """Return eps (m), its position part (mm) and rotation part (deg) for residual rows."""
    return (np.linalg.norm(r, axis=1), 1000 * np.linalg.norm(r[:, :3], axis=1),
            np.degrees(np.linalg.norm(r[:, 3:], axis=1) / L))


def paired(online, fixed):
    d = np.asarray(online) - np.asarray(fixed)
    out = {'n': len(d), 'online_median': np.median(online), 'fixed_median': np.median(fixed),
           'diff_median': np.median(d), 'online_lower': int(np.sum(d < 0))}
    nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz))
    out['r'] = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum() if len(nz) else 0.0
    out['p'] = stats.wilcoxon(d).pvalue if len(nz) else 1.0
    boot = np.median(np.random.default_rng(BOOT_SEED).choice(d, (BOOT_N, len(d))), axis=1)
    out['ci'] = (np.percentile(boot, 2.5), np.percentile(boot, 97.5))
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='prediction error with J held at J0')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    J0p = np.reshape(prep['j0']['jacobian'], (6, 5))
    probe = {k: np.reshape(t['probe_jacobian'], (6, 5)) for k, t in prep['targets'].items()}
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    trials, legs_out = [], []
    for o in order:
        trial = os.path.join(args.trials_dir, o['trial_id'])
        if not os.path.isdir(trial):
            continue
        d = load_trial(trial)
        if not np.allclose(d['J0'], J0p):
            raise SystemExit(f'{o["trial_id"]}: its J0 is not the prep J0')
        L = d['params']['rotation_length_m']
        _, _, eps_on, pos_on, rot_on = replay(d)
        e_fix, p_fix, r_fix = parts(d['dx'] - d['dq'] @ J0p.T, L)
        labels = o['targets'].split()
        legs, _ = legs_of(trial)
        leg_of = np.full(len(d['recv']), -1)
        for i, (t0, _, _, end) in enumerate(legs):
            leg_of[(d['recv'] >= t0) & (d['recv'] < end)] = i
        P = np.array([probe[labels[i]] if i >= 0 else J0p for i in leg_of])
        e_pr, _, _ = parts(d['dx'] - np.einsum('kij,kj->ki', P, d['dq']), L)
        jerr = [np.linalg.norm(J0p - probe[lab]) / np.linalg.norm(probe[lab]) for lab in labels]
        trials.append({
            'trial_id': o['trial_id'], 'estimator': o['estimator'], 'updates': len(eps_on),
            'eps_online_mm': 1000 * np.median(eps_on), 'eps_fixed_j0_mm': 1000 * np.median(e_fix),
            'eps_probe_mm': 1000 * np.median(e_pr[leg_of >= 0]),
            'pos_online_mm': np.median(pos_on), 'pos_fixed_j0_mm': np.median(p_fix),
            'rot_online_deg': np.median(rot_on), 'rot_fixed_j0_deg': np.median(r_fix),
            'j0_err_probe_median': np.median(jerr)})
        for i, lab in enumerate(labels):
            m = leg_of == i
            if not m.any():
                continue
            legs_out.append({
                'trial_id': o['trial_id'], 'estimator': o['estimator'], 'leg': i + 1,
                'target': lab, 'updates': int(m.sum()),
                'eps_online_mm': 1000 * np.median(eps_on[m]),
                'eps_fixed_j0_mm': 1000 * np.median(e_fix[m]),
                'eps_probe_mm': 1000 * np.median(e_pr[m]), 'j0_err_probe': jerr[i]})
    out_dir = os.path.join(repo, 'data', 'derived', 'sequences')
    for suffix, rows in (('fixed_j0', trials), ('fixed_j0_legs', legs_out)):
        with open(os.path.join(out_dir, f'{name}_{suffix}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f'{name}: {len(trials)} trials, exploratory (not in the analysis plan)')
    for kind in ('broyden', 'kalman'):
        a = [t for t in trials if t['estimator'] == kind]
        print(f'  {kind}, n {len(a)}, median over trials of the per trial median:')
        for on, fx, unit in (('eps_online_mm', 'eps_fixed_j0_mm', 'mm'),
                             ('pos_online_mm', 'pos_fixed_j0_mm', 'mm'),
                             ('rot_online_deg', 'rot_fixed_j0_deg', 'deg')):
            s = paired([t[on] for t in a], [t[fx] for t in a])
            print(f'    {on[:3]:4s} online {s["online_median"]:.3f}  fixed J0 '
                  f'{s["fixed_median"]:.3f} {unit}  online minus J0 {s["diff_median"]:+.3f} '
                  f'(CI {s["ci"][0]:+.3f} to {s["ci"][1]:+.3f}), online lower in '
                  f'{s["online_lower"]}/{s["n"]}, r {s["r"]:+.2f}, p {s["p"]:.5f}')
        pr = np.median([t['eps_probe_mm'] for t in a])
        print(f'    eps with the probe J of the target: {pr:.3f} mm')
    print('  J0 error against the probe J, per target: ' + ', '.join(
        f'{k} {np.linalg.norm(J0p - P) / np.linalg.norm(P):.3f}' for k, P in probe.items()))
    for kind in ('broyden', 'kalman'):
        print(f'  {kind} eps by leg (median over trials), online / fixed J0 / probe J, mm:')
        for leg in range(1, 7):
            a = [r for r in legs_out if r['estimator'] == kind and r['leg'] == leg]
            print(f'    leg {leg}: ' + ' / '.join(
                f'{np.median([r[k] for r in a]):.3f}'
                for k in ('eps_online_mm', 'eps_fixed_j0_mm', 'eps_probe_mm')))
    print(f'saved {out_dir}/{name}_fixed_j0.csv and _fixed_j0_legs.csv')


if __name__ == '__main__':
    main()
