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


# Works out R for the Kalman estimator from recorded trials, and checks P0, Q and the Broyden
# step size on the same updates.
#
#   /usr/bin/python3 analysis/tune_kalman_noise.py --name pilot1 \
#       data/raw/trials/20261205_pilot1_*
#
# R: all fired updates of the trials (dq and dx from estimator_step.csv, as analysis/
# replay_trial.py loads them) get one least squares J. The spread of what that J can't explain,
# per dx axis (divided by n - 5), is the noise on dx during real motion: camera noise, joint
# and frame timing, stick-slip in the middle of an update, and J changing over the targets.
# That is what R stands for in the filter. The script also fits one J per target (the last part
# of the trial id) to show how much of it is J changing between targets.
#
# Check: every trial is replayed from its own J0 with Kalman for each P0 and Q in the grid,
# once with R from all trials (in sample) and once with R from the other trials only (leave one
# trial out). The mean NIS should land in the 95 percent band for a filter whose Q and R fit
# (chi-square with 6 x N degrees of freedom, divided by N). Prediction error eps (before each
# update) is printed for each run and for Broyden at each --alphas value.
#
# Writes data/derived/kalman_tuning/<name>_grid.csv and <name>_r.csv, and prints the
# dx_noise_std values (m and rad, rotation without L) for config/params.yaml.
import argparse
import contextlib
import csv
import io
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.estimators import (  # noqa: E402, I100
    BroydenEstimator, KalmanJacobianEstimator)
from jacobian_online_estimator.estimators.kalman import per_row  # noqa: E402
from replay_trial import load, run  # noqa: E402

AXES = ['x', 'y', 'z', 'rx', 'ry', 'rz']


def residual_var(dq, dx):
    """Per axis variance of dx - J dq for the least squares J (m^2, rotation times L)."""
    X = np.linalg.lstsq(dq, dx, rcond=None)[0]
    r = dx - dq @ X
    return (r ** 2).sum(axis=0) / (len(dq) - dq.shape[1])


def kalman_run(trials, R_of, p0, q):
    nis, eps = [], []
    for name, (J0, dq, dx) in trials.items():
        est = KalmanJacobianEstimator(J0, P0=per_row([p0] * 6, 5), Q=per_row([q] * 6, 5),
                                      R=R_of(name))
        e, n = run(est, dq, dx)
        nis += list(n)
        eps += list(e)
    return np.array(nis), np.array(eps)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='R from recorded trials, with a NIS check')
    ap.add_argument('trials', nargs='+')
    ap.add_argument('--name', required=True)
    ap.add_argument('--p0', type=float, nargs='+', default=[1e-2, 1e-3, 1e-4])
    ap.add_argument('--q', type=float, nargs='+', default=[1e-5, 1e-6, 1e-7])
    ap.add_argument('--alphas', type=float, nargs='+', default=[1.0, 0.7, 0.5])
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'kalman_tuning'))
    args = ap.parse_args()

    trials, L, now_std = {}, None, None
    for t in sorted(args.trials):
        with contextlib.redirect_stdout(io.StringIO()):
            meta, params, J0, dq, dx, _, _ = load(t)
        if len(dq):
            trials[os.path.basename(t.rstrip('/'))] = (J0, dq, dx)
        L, now_std = params['rotation_length_m'], np.asarray(params['dx_noise_std'], float)
    scale = np.r_[1, 1, 1, L, L, L]
    DQ = np.vstack([v[1] for v in trials.values()])
    DX = np.vstack([v[2] for v in trials.values()])
    N = len(DQ)
    var = residual_var(DQ, DX)
    std = np.sqrt(var) / scale  # m and rad
    print(f'{len(trials)} trials, {N} fired updates, L {L} m, '
          f'|dq| median {np.degrees(np.median(np.linalg.norm(DQ, axis=1))):.2f} deg')
    print('dx noise std from one J over all trials:  pos mm ' + ' '.join(
        f'{1000 * s:.3f}' for s in std[:3]) + '   rot deg ' + ' '.join(
        f'{np.degrees(s):.3f}' for s in std[3:]))
    print('dx_noise_std in params.yaml now:           pos mm ' + ' '.join(
        f'{1000 * s:.3f}' for s in now_std[:3]) + '   rot deg ' + ' '.join(
        f'{np.degrees(s):.3f}' for s in now_std[3:]))
    groups = sorted({k.rsplit('_', 1)[-1] for k in trials})
    rows_r = [{'fit': 'all', 'n': N, **dict(zip(AXES, std))}]
    for g in groups:
        sel = [v for k, v in trials.items() if k.rsplit('_', 1)[-1] == g]
        gq, gx = np.vstack([v[1] for v in sel]), np.vstack([v[2] for v in sel])
        if len(gq) > 10:
            s = np.sqrt(residual_var(gq, gx)) / scale
            rows_r.append({'fit': g, 'n': len(gq), **dict(zip(AXES, s))})
            print(f'  one J for {g} only ({len(gq)} updates): pos mm ' + ' '.join(
                f'{1000 * v:.3f}' for v in s[:3]) + '   rot deg ' + ' '.join(
                f'{np.degrees(v):.3f}' for v in s[3:]))

    R_all = np.diag(var)
    loo = {}
    for k in trials:
        rest = [v for kk, v in trials.items() if kk != k]
        loo[k] = np.diag(residual_var(np.vstack([v[1] for v in rest]),
                                      np.vstack([v[2] for v in rest])))
    R_now = np.diag((now_std * scale) ** 2)
    lo, hi = stats.chi2.ppf([0.025, 0.975], 6 * N) / N
    print(f'mean NIS 95 percent band for a filter that fits, N {N}: {lo:.2f} to {hi:.2f}')
    grid = []
    for a in args.alphas:
        eps = np.concatenate([run(BroydenEstimator(J0, alpha=a), dq, dx)[0]
                              for J0, dq, dx in trials.values()])
        grid.append({'estimator': 'broyden', 'R': '', 'alpha': a, 'p0': '', 'q': '',
                     'mean_nis': '', 'eps_median_mm': round(1000 * np.median(eps), 4)})
    for rname, R_of in (('now', lambda k: R_now), ('in_sample', lambda k: R_all),
                        ('leave_one_out', lambda k: loo[k])):
        for p0 in args.p0:
            for q in args.q:
                nis, eps = kalman_run(trials, R_of, p0, q)
                grid.append({'estimator': 'kalman', 'R': rname, 'alpha': '', 'p0': p0, 'q': q,
                             'mean_nis': round(float(nis.mean()), 3),
                             'eps_median_mm': round(1000 * np.median(eps), 4)})
    for g in grid:
        if g['estimator'] == 'broyden':
            print(f"  broyden alpha {g['alpha']:<4g}                          eps median "
                  f"{g['eps_median_mm']:.3f} mm")
        else:
            flag = '' if lo <= g['mean_nis'] <= hi else '  (outside the band)'
            print(f"  kalman R {g['R']:13s} p0 {g['p0']:<6g} q {g['q']:<6g} mean NIS "
                  f"{g['mean_nis']:8.2f}, eps median {g['eps_median_mm']:.3f} mm{flag}")
    os.makedirs(args.out_dir, exist_ok=True)
    for suffix, fields, rows in (('grid', list(grid[0].keys()), grid),
                                 ('r', ['fit', 'n'] + AXES, rows_r)):
        with open(os.path.join(args.out_dir, f'{args.name}_{suffix}.csv'), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    print('dx_noise_std for params.yaml (m, m, m, rad, rad, rad): ['
          + ', '.join(f'{s:.4g}' for s in std) + ']')
    print(f'saved {args.out_dir}/{args.name}_grid.csv and {args.name}_r.csv')


if __name__ == '__main__':
    main()
