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
# Solves the cube calibration (ID 1 and the side markers together) from a cube capture.
#
#   /usr/bin/python3 analysis/cube_solve.py data/raw/handeye/<date>_<name>_capture.yaml
#
# Every usable marker at every fit pose is one observation. First guess: X, Y of ID 1 and the
# joint offsets from the he1 solution (--start-from), and for each other marker the mean of
# (X B_T_G)^-1 C_T_M over its fit observations. Then one least squares fit of X, the
# shoulder_lift, elbow_flex and wrist_flex offsets and one Y per marker
# (handeye.fit_multi). A marker needs at least --min-obs fit observations to be fitted. Test
# poses are never used in the fit: per marker their error under the new model is the held out
# check. The he1_test poses (the he1 test poses again) check ID 1 against both the he1 model
# and the new one, which shows whether ID 1 or the camera moved since he1. Also prints where
# every marker sits relative to ID 1 (turn angle and offset). Writes
# data/derived/handeye/<name>_solution.yaml and _residuals.csv (one row per pose, marker and
# model). Only the markers in --markers are used (default 1, 7 and 8, the ones glued to the
# gripper).
#
# With --pool-with <he1 capture yaml> the fit also uses the ID 1 poses of that earlier capture
# (its fit poses go in the fit, its test poses become role he1_capture_test), and the outputs
# are named <name>_pooled_*. The camera and ID 1 did not move between the two captures (the
# he1 model still predicts ID 1 at the he1 test poses), so both captures describe the same rig.
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.handeye import (  # noqa: E402, I100
    errors, fit_multi, marker_initial, multi_residuals, transform)
from jacobian_online_estimator.kinematics import Arm, JOINTS  # noqa: E402
from jacobian_online_estimator.pose_math import rotvec_from_matrix  # noqa: E402


def as_list(T):
    return [[round(float(v), 9) for v in row] for row in T]


def stats(pos, rot):
    if not len(pos):
        return None
    return {'n': int(len(pos)), 'pos_mm_median': round(float(np.median(pos)), 3),
            'pos_mm_max': round(float(np.max(pos)), 3),
            'rot_deg_median': round(float(np.median(rot)), 3),
            'rot_deg_max': round(float(np.max(rot)), 3)}


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='solve the cube calibration')
    ap.add_argument('capture_yaml')
    ap.add_argument('--start-from', default=os.path.join(
        repo, 'data', 'derived', 'handeye', '20261206_he1_solution.yaml'))
    ap.add_argument('--min-obs', type=int, default=4)
    ap.add_argument('--markers', type=int, nargs='+', default=[1, 7, 8],
                    help='markers fixed to gripper_link. ID 11 is on wrist_link (before '
                         'wrist roll), so it does not belong in this fit')
    ap.add_argument('--pool-with', help='an ID 1 hand-eye capture to fit together with this one')
    ap.add_argument('--rotation-length', type=float, default=0.05, help='L (m per rad)')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'handeye'))
    args = ap.parse_args()
    L = args.rotation_length
    with open(args.capture_yaml) as f:
        cap = yaml.safe_load(f)
    with open(args.start_from) as f:
        he1 = yaml.safe_load(f)['models']['with_offsets']
    X0 = np.array(he1['X_camera_from_base'])
    Y1 = np.array(he1['Y_gripper_link_to_marker'])
    off0 = np.radians(he1['offsets_deg'])
    arm = Arm(os.path.join(repo, 'urdf', 'so101_new_calib.urdf'))

    roles = ('fit', 'test', 'he1_test', 'he1_capture_test')
    obs = {k: [] for k in roles}
    where = {k: [] for k in roles}
    if args.pool_with:
        with open(args.pool_with) as f:
            pool = yaml.safe_load(f)
        for p in pool['poses']:
            if p.get('usable') and 1 in args.markers:
                role = 'fit' if p['role'] == 'fit' else 'he1_capture_test'
                obs[role].append((np.radians(p['joints_deg']), 1,
                                  transform(np.reshape(p['R'], (3, 3)), p['p'])))
                where[role].append(f'he1_{p["n"]}')
    for p in cap['poses']:
        if p['role'] not in obs or 'joints_deg' not in p:
            continue
        q = np.radians(p['joints_deg'])
        for i, m in p['markers'].items():
            if m['usable'] and int(i) in args.markers:
                T = transform(np.reshape(m['R'], (3, 3)), m['p'])
                obs[p['role']].append((q, int(i), T))
                where[p['role']].append(p['n'])
    count = {}
    for _, i, _ in obs['fit']:
        count[i] = count.get(i, 0) + 1
    ids = sorted(i for i, k in count.items() if k >= args.min_obs)
    print(f'fit observations per marker: {count}. Fitted: {ids}')
    if 1 not in ids:
        sys.exit('ID 1 needs fit observations, it ties the result to he1')
    fit_obs = [o for o in obs['fit'] if o[1] in ids]
    Y0s = {1: Y1}
    for i in ids:
        if i != 1:
            Y0s[i] = marker_initial(arm, X0, off0, [o for o in fit_obs if o[1] == i])
    r = fit_multi(arm, fit_obs, L, X0, Y0s)
    X, Ys, off = r['X'], r['Ys'], r['offsets']

    rows, report = [], {}
    label = 'pooled' if args.pool_with else 'cube'
    for role in roles:
        use = [(o, n) for o, n in zip(obs[role], where[role]) if o[1] in ids]
        if not use:
            continue
        res = multi_residuals(arm, X, Ys, off, [o for o, _ in use], L)
        pos, rot = errors(res, L)
        for (o, n), a, b in zip(use, pos, rot):
            rows.append({'model': label, 'pose': n, 'role': role, 'marker': o[1],
                         'pos_mm': round(float(a), 4), 'rot_deg': round(float(b), 4)})
        for i in ids:
            sel = np.array([o[1] == i for o, _ in use])
            if sel.any():
                report[f'{role}_ID{i}'] = stats(pos[sel], rot[sel])
    he1_use = [(o, n) for o, n in zip(obs['he1_test'], where['he1_test']) if o[1] == 1]
    if he1_use:
        res = multi_residuals(arm, X0, {1: Y1}, off0, [o for o, _ in he1_use], L)
        pos, rot = errors(res, L)
        for (o, n), a, b in zip(he1_use, pos, rot):
            rows.append({'model': 'he1', 'pose': n, 'role': 'he1_test', 'marker': 1,
                         'pos_mm': round(float(a), 4), 'rot_deg': round(float(b), 4)})
        report['he1_test_ID1_he1_model'] = stats(pos, rot)

    relative = {}
    for i in ids:
        rel = np.linalg.inv(Ys[1]) @ Ys[i]
        relative[i] = {'turn_deg': round(float(np.degrees(np.linalg.norm(
                           rotvec_from_matrix(rel[:3, :3])))), 3),
                       'turn_axis_in_ID1': [round(float(v), 4) for v in
                                            rotvec_from_matrix(rel[:3, :3])
                                            / max(np.linalg.norm(
                                                rotvec_from_matrix(rel[:3, :3])), 1e-12)],
                       'offset_mm_in_ID1': [round(float(v), 2) for v in 1000 * rel[:3, 3]]}
    std = dict(zip(r['names'], r['std']))
    dX = np.linalg.inv(X0) @ X
    print(f'condition number {r["cond"]:.0f}, {len(fit_obs)} fit observations, '
          f'{r["n_params"]} parameters')
    print('offsets (deg): ' + ', '.join(
        f'{JOINTS[j]} {np.degrees(off[j]):+.2f} +- {np.degrees(std["off_" + JOINTS[j]]):.2f} '
        f'(he1 {np.degrees(off0[j]):+.2f})' for j in (1, 2, 3)))
    print(f'X against he1: {1000 * np.linalg.norm(dX[:3, 3]):.2f} mm, '
          f'{np.degrees(np.linalg.norm(rotvec_from_matrix(dX[:3, :3]))):.2f} deg')
    for k, v in report.items():
        if v:
            print(f'  {k:26s} n {v["n"]:3d}  {v["pos_mm_median"]:.2f} mm '
                  f'(max {v["pos_mm_max"]:.2f}), {v["rot_deg_median"]:.2f} deg '
                  f'(max {v["rot_deg_max"]:.2f})')
    for i, v in relative.items():
        if i != 1:
            print(f'  ID {i} relative to ID 1: turned {v["turn_deg"]:.1f} deg about '
                  f'{v["turn_axis_in_ID1"]}, offset {v["offset_mm_in_ID1"]} mm')

    name = os.path.basename(args.capture_yaml).replace('_capture.yaml', '')
    if args.pool_with:
        name += '_pooled'
    os.makedirs(args.out_dir, exist_ok=True)
    sol_path = os.path.join(args.out_dir, f'{name}_solution.yaml')
    out = {'capture_file': os.path.relpath(args.capture_yaml, repo),
           'pooled_with': os.path.relpath(args.pool_with, repo) if args.pool_with else None,
           'start_from': os.path.relpath(args.start_from, repo), 'rotation_length_m': L,
           'joints': JOINTS, 'markers_used': args.markers, 'fitted_markers': ids,
           'fit_observations': count,
           'X_camera_from_base': as_list(X),
           'Y_gripper_link_to_marker': {int(i): as_list(Ys[i]) for i in ids},
           'offsets_deg': [round(float(v), 4) for v in np.degrees(off)],
           'std': {k: round(float(v), 6) for k, v in std.items()},
           'max_abs_corr_of_offsets': {
               n: round(float(np.max(np.abs(np.delete(r['corr'][r['names'].index(n)],
                                                      r['names'].index(n))))), 4)
               for n in r['names'] if n.startswith('off_')},
           'condition_number': float(r['cond']),
           'X_change_from_he1_mm_deg': [
               round(float(1000 * np.linalg.norm(dX[:3, 3])), 3),
               round(float(np.degrees(np.linalg.norm(rotvec_from_matrix(dX[:3, :3])))), 3)],
           'errors': report, 'relative_to_ID1': {int(k): v for k, v in relative.items()}}
    with open(sol_path, 'w') as f:
        f.write('# cube calibration, made by analysis/cube_solve.py. Transforms are 4x4 in m. '
                'X maps base_link to the camera frame, Y maps each marker frame to '
                'gripper_link. std in rad and m\n')
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    res_path = os.path.join(args.out_dir, f'{name}_residuals.csv')
    with open(res_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['model', 'pose', 'role', 'marker', 'pos_mm',
                                          'rot_deg'])
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {os.path.relpath(sol_path, repo)} and {os.path.relpath(res_path, repo)}')


if __name__ == '__main__':
    main()
