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
# Compares a gripper board check (scripts/board_check.py) with the hand-eye model.
#
#   /usr/bin/python3 analysis/board_check.py data/raw/board/<date>_<name>_board.yaml
#
# For every step and every group of frames (frames solved from the same set of marker IDs),
# the gripper pose the pose node gave is compared with where the model says ID 1 is:
# X B_T_G(q + offsets) Y_1, with X, Y_1 and the offsets from --solution (default the pooled
# he1 and cube1 fit) and q the mean joint reading of the step. The board's frame is ID 1, so
# the two should match whatever markers were used. Also: at steps with two groups (the set
# changed while the arm was still) the difference between the two groups, which is the jump
# the gripper pose makes at a handoff, and per marker set the median error. Writes
# data/derived/board/<name>.csv, one row per step and group.
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.handeye import transform  # noqa: E402, I100
from jacobian_online_estimator.kinematics import Arm  # noqa: E402
from jacobian_online_estimator.pose_math import rotvec_from_matrix  # noqa: E402


def diff(Ta, Tb):
    """Position (mm) and rotation (deg) difference between two poses."""
    return (float(1000 * np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])),
            float(np.degrees(np.linalg.norm(rotvec_from_matrix(Ta[:3, :3] @ Tb[:3, :3].T)))))


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='compare a board check with the hand-eye model')
    ap.add_argument('board_yaml')
    ap.add_argument('--solution', default=os.path.join(
        repo, 'data', 'derived', 'handeye', '20261206_cube1_pooled_solution.yaml'))
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'board'))
    args = ap.parse_args()
    with open(args.board_yaml) as f:
        data = yaml.safe_load(f)
    with open(args.solution) as f:
        sol = yaml.safe_load(f)
    X = np.array(sol['X_camera_from_base'])
    Y1 = np.array(sol['Y_gripper_link_to_marker'][1])
    off = np.radians(sol['offsets_deg'])
    arm = Arm(os.path.join(repo, 'urdf', 'so101_new_calib.urdf'))

    rows, handoffs, missing = [], [], []
    for s in data['steps']:
        if 'joints_deg' not in s or not s['groups']:
            missing.append(s['pan_goal_deg'])
            continue
        model = X @ arm.fk(np.radians(s['joints_deg']), off) @ Y1
        Ts = []
        for g in s['groups']:
            T = transform(np.reshape(g['R'], (3, 3)), g['p'])
            Ts.append(T)
            e_pos, e_rot = diff(T, model)
            rows.append({'k': s['k'], 'pan_goal_deg': s['pan_goal_deg'],
                         'direction': s['direction'],
                         'pan_deg': round(s['joints_deg'][0], 3),
                         'ids': '+'.join(map(str, g['ids'])), 'n': g['n'], 'share': g['share'],
                         'pos_err_mm': round(e_pos, 3), 'rot_err_deg': round(e_rot, 3),
                         'p_std_mm_max': max(g['p_std_mm']),
                         'turn_max_deg': g['turn_from_mean_deg_max'],
                         'reproj_px': g['reproj_px_median'],
                         'ambiguity': g['ambiguity_median']})
        for a in range(1, len(Ts)):
            d_pos, d_rot = diff(Ts[a], Ts[0])
            handoffs.append((s['pan_goal_deg'], s['direction'],
                             '+'.join(map(str, s['groups'][0]['ids'])),
                             '+'.join(map(str, s['groups'][a]['ids'])), s['groups'][a]['n'],
                             d_pos, d_rot))

    print(f'{len(data["steps"])} steps, {len(missing)} without a gripper pose'
          + (f' (pan {missing})' if missing else ''))
    for r in rows:
        print(f'  pan {r["pan_goal_deg"]:+6.1f} {r["direction"]:4s} {r["ids"]:7s} '
              f'{100 * r["share"]:3.0f}%  {r["pos_err_mm"]:5.2f} mm {r["rot_err_deg"]:5.2f} deg'
              f'  reproj {r["reproj_px"]:.2f} px  ambiguity {r["ambiguity"]:.2f}')
    print('per marker set, error against the model, median (max):')
    for ids in sorted({r['ids'] for r in rows}):
        sel = [r for r in rows if r['ids'] == ids]
        pos = [r['pos_err_mm'] for r in sel]
        rot = [r['rot_err_deg'] for r in sel]
        print(f'  {ids:7s} n {len(sel):2d}  {np.median(pos):.2f} mm ({max(pos):.2f}), '
              f'{np.median(rot):.2f} deg ({max(rot):.2f})')
    print('handoffs inside one step (second group against the main one):')
    for pan, d, a, b, n, dp, dr in handoffs:
        print(f'  pan {pan:+6.1f} {d:4s} {b} ({n} frames) against {a}: {dp:.2f} mm, {dr:.2f} deg')
    if not handoffs:
        print('  none')

    name = os.path.basename(args.board_yaml).replace('_board.yaml', '')
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f'{name}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['k'])
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {os.path.relpath(path, repo)}')


if __name__ == '__main__':
    main()
