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

# Solves the hand-eye and kinematic calibration from a capture file.
#
#   /usr/bin/python3 analysis/handeye_solve.py data/raw/handeye/<date>_<name>_capture.yaml
#
# Uses the usable poses only. The fit poses give the first guess (cv2.calibrateRobotWorldHandEye,
# Shah) and then a least squares fit (jacobian_online_estimator/handeye.py), once with the
# shoulder_lift, elbow_flex and wrist_flex zero offsets and once without. The test poses are
# never used in a fit: the fitted model predicts them, and their error is the held out check.
# Prints per model the fit and test errors (median and max, mm and deg), the offsets with their
# std from the residual spread, the largest correlation between an offset and any other
# parameter, and the condition number. Writes data/derived/handeye/<name>_solution.yaml and
# _residuals.csv (one row per pose and model).
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.handeye import (  # noqa: E402, I100
    errors, fit, opencv_initial, pose_residuals, transform)
from jacobian_online_estimator.kinematics import Arm, JOINTS  # noqa: E402
from jacobian_online_estimator.pose_math import rotvec_from_matrix  # noqa: E402


def as_list(T):
    return [[round(float(v), 9) for v in row] for row in T]


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='solve the hand-eye and kinematic calibration')
    ap.add_argument('capture_yaml')
    ap.add_argument('--rotation-length', type=float, default=0.05, help='L (m per rad)')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'handeye'))
    args = ap.parse_args()
    L = args.rotation_length
    with open(args.capture_yaml) as f:
        cap = yaml.safe_load(f)
    arm = Arm()
    use = [p for p in cap['poses'] if p['usable']]
    sets = {role: [p for p in use if p['role'] == role] for role in ('fit', 'test')}
    print(f'{os.path.basename(args.capture_yaml)}: {len(use)} of {len(cap["poses"])} poses '
          f'usable ({len(sets["fit"])} fit, {len(sets["test"])} test)')
    for p in cap['poses']:
        if not p['usable']:
            print(f'  left out: pose {p["n"]} ({p["role"]}), {p["why"]}')

    def data(ps):
        return ([np.radians(p['joints_deg']) for p in ps],
                [transform(np.reshape(p['R'], (3, 3)), p['p']) for p in ps])

    qf, Tf = data(sets['fit'])
    qt, Tt = data(sets['test'])
    X0, Y0 = opencv_initial(arm, qf, Tf)
    out = {'capture_file': os.path.relpath(args.capture_yaml, repo), 'rotation_length_m': L,
           'joints': JOINTS, 'fit_poses': [p['n'] for p in sets['fit']],
           'test_poses': [p['n'] for p in sets['test']], 'models': {}}
    rows = []
    for label, with_off in (('with_offsets', True), ('without_offsets', False)):
        r = fit(arm, qf, Tf, L, X0, Y0, with_off)
        fp, fr = errors(r['residuals'], L)
        tp, tr = errors(pose_residuals(arm, r['X'], r['Y'], r['offsets'], qt, Tt, L), L) \
            if qt else (np.array([np.nan]), np.array([np.nan]))
        m = {'X_camera_from_base': as_list(r['X']), 'Y_gripper_link_to_marker': as_list(r['Y']),
             'offsets_deg': [round(float(v), 4) for v in np.degrees(r['offsets'])],
             'fit_pos_mm_median': float(np.median(fp)), 'fit_pos_mm_max': float(fp.max()),
             'fit_rot_deg_median': float(np.median(fr)), 'fit_rot_deg_max': float(fr.max()),
             'test_pos_mm_median': float(np.median(tp)), 'test_pos_mm_max': float(np.max(tp)),
             'test_rot_deg_median': float(np.median(tr)), 'test_rot_deg_max': float(np.max(tr)),
             'condition_number': float(r['cond'])}
        print(f'  {label}: fit {np.median(fp):.2f} mm (max {fp.max():.2f}), '
              f'{np.median(fr):.2f} deg (max {fr.max():.2f}). Test {np.median(tp):.2f} mm '
              f'(max {np.max(tp):.2f}), {np.median(tr):.2f} deg (max {np.max(tr):.2f}). '
              f'Condition number {r["cond"]:.0f}')
        if with_off:
            std = np.degrees(r['std'][12:15])
            corr = np.abs(r['corr'][12:15, :12]).max(axis=1)
            m['offsets_std_deg'] = [round(float(v), 4) for v in std]
            m['offsets_max_abs_corr'] = [round(float(v), 4) for v in corr]
            for j, i in enumerate((1, 2, 3)):
                print(f'    {JOINTS[i]:13s} offset {np.degrees(r["offsets"][i]):+.2f} '
                      f'+- {std[j]:.2f} deg, largest correlation with X or Y {corr[j]:.2f}')
        print(f'    camera to base_link {1000 * np.linalg.norm(r["X"][:3, 3]):.1f} mm, '
              f'rotation vector (deg) ' + ', '.join(
                  f'{v:.2f}' for v in np.degrees(rotvec_from_matrix(r['X'][:3, :3]))))
        print(f'    marker from gripper_link {1000 * np.linalg.norm(r["Y"][:3, 3]):.1f} mm at '
              + ', '.join(f'{1000 * v:.1f}' for v in r['Y'][:3, 3]) + ' mm')
        out['models'][label] = m
        for role, ps, e in (('fit', sets['fit'], (fp, fr)), ('test', sets['test'], (tp, tr))):
            for p, a, b in zip(ps, *e):
                rows.append({'model': label, 'pose': p['n'], 'role': role,
                             'pos_mm': round(float(a), 4), 'rot_deg': round(float(b), 4)})
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, os.path.basename(args.capture_yaml).replace(
        '_capture.yaml', ''))
    with open(stem + '_solution.yaml', 'w') as f:
        f.write('# hand-eye and kinematic calibration, made by analysis/handeye_solve.py. '
                'Transforms are 4x4 in m. X maps base_link to the camera frame, Y maps the '
                'marker frame to gripper_link\n')
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    with open(stem + '_residuals.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'saved {stem}_solution.yaml and _residuals.csv')


if __name__ == '__main__':
    main()
