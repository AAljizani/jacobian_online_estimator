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


# Runs Broyden and Kalman offline on the updates of one recorded trial.
#
#   /usr/bin/python3 analysis/replay_trial.py data/raw/trials/<trial_id>
#   /usr/bin/python3 analysis/replay_trial.py data/raw/trials/<trial_id> --r-scales 1 100 1e4
#
# It takes the dq and dx of every update that fired in estimator_step.csv after the last
# estimator start (the test moves restart it), and J0 from jacobian.csv at that start. Then it
# runs both estimators on exactly those updates with the settings from metadata.yaml, and for
# Kalman with R scaled by each --r-scales value. For each run it prints the prediction error
# before each update and the mean NIS (about 6 when Q and R fit).
#
# The first line replays the estimator that ran live with its own settings. Its prediction
# errors have to match the logged ones, which checks the replay. The gate decisions are the
# live ones, and the arm's motion came from the live estimator, so this compares the updates
# on the same data, not the whole closed loop.

import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.estimators import (  # noqa: E402, I100
    BroydenEstimator, KalmanJacobianEstimator)
from jacobian_online_estimator.estimators.gate import REASONS  # noqa: E402
from jacobian_online_estimator.estimators.kalman import per_row  # noqa: E402


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    header = rows[0]
    return header, np.array([[float(v) if v not in ('', 'nan') else np.nan for v in r]
                             for r in rows[1:]], dtype=float).reshape(-1, len(header))


def load(trial):
    meta = yaml.safe_load(open(os.path.join(trial, 'metadata.yaml')))
    params = meta['parameters']['/jacobian_estimator_node']
    if not isinstance(params, dict):
        raise SystemExit('metadata.yaml has no estimator parameters, the node did not answer')
    h, steps = read_csv(os.path.join(trial, 'estimator_step.csv'))
    col = {n: i for i, n in enumerate(h)}
    starts = np.flatnonzero(steps[:, col['reason']] == REASONS.index('start'))
    if starts.size > 1:
        print(f'{starts.size} estimator starts in the trial, using the last one')
    # no start in the log means the estimator already had its J when the logger started. The
    # logger then got that J first, since the jacobian topic is latched
    first = starts[-1] if starts.size else 0
    hj, jac = read_csv(os.path.join(trial, 'jacobian.csv'))
    before = np.flatnonzero(jac[:, 0] <= steps[first, col['recv']])
    J0 = jac[before[-1] if before.size else 0, 1:].reshape(6, 5)
    rows = steps[first:]
    fired = rows[rows[:, col['fired']] == 1]
    dq = fired[:, [col[f'dq{i}'] for i in range(1, 6)]]
    dx = fired[:, [col[f'dx{i}'] for i in range(1, 7)]]
    reasons = {r: int(np.sum(rows[:, col['reason']] == k)) for k, r in enumerate(REASONS)}
    return meta, params, J0, dq, dx, fired[:, col['eps']], reasons


def base_R(params):
    L = params['rotation_length_m']
    std = np.asarray(params['dx_noise_std'], dtype=float)
    return np.diag((std * np.r_[1, 1, 1, L, L, L]) ** 2)


def make(kind, J0, params, r_scale=1.0, alpha=None):
    if kind == 'broyden':
        return BroydenEstimator(J0, alpha=params['broyden_alpha'] if alpha is None else alpha)
    return KalmanJacobianEstimator(J0, P0=per_row(params['kalman_p0'], 5),
                                   Q=per_row(params['kalman_q'], 5), R=base_R(params) * r_scale)


def run(est, dq, dx):
    eps, nis = [], []
    for a, b in zip(dq, dx):
        eps.append(est.prediction_error(a, b))
        est.update(a, b)
        if est.last_nis is not None:
            nis.append(est.last_nis)
    return np.array(eps), np.array(nis)


def summary(name, eps, nis):
    half = eps[len(eps) // 2:]
    text = (f'{name:28s} eps median {1000 * np.median(eps):7.3f} mm, second half median '
            f'{1000 * np.median(half):7.3f} mm')
    if nis.size:
        text += f', mean NIS {nis.mean():8.2f}'
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trial')
    ap.add_argument('--r-scales', type=float, nargs='+', default=[1, 10, 100, 1e3, 1e4])
    ap.add_argument('--alphas', type=float, nargs='+', default=[1.0, 0.5])
    args = ap.parse_args()
    meta, params, J0, dq, dx, eps_live, reasons = load(args.trial)
    live = params['estimator']
    print(f"trial {meta['trial_id']}, live estimator {live}, {len(dq)} updates fired")
    print('frames by gate reason: ' + ', '.join(f'{k} {v}' for k, v in reasons.items()))
    if len(dq) == 0:
        return
    eps, nis = run(make(live, J0, params), dq, dx)
    diff = np.nanmax(np.abs(eps - eps_live))
    print(f'replay of the live {live}: largest difference from the logged eps {diff:.2e} m'
          + ('' if diff < 1e-9 else '  (DOES NOT MATCH, check the settings in metadata.yaml)'))
    print('eps is the norm of dx - J dq before each update (m, rotation part times L)')
    for a in args.alphas:
        summary(f'broyden alpha {a:g}', *run(make('broyden', J0, params, alpha=a), dq, dx))
    for s in args.r_scales:
        summary(f'kalman R x {s:g}', *run(make('kalman', J0, params, r_scale=s), dq, dx))


if __name__ == '__main__':
    main()
