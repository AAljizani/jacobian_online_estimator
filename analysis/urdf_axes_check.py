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

# Checks the URDF against the arm without moving it. Every measured J (J0 and the probe J at
# each target of a batch prep file) holds the 5 joint axes in the camera frame in its rotation
# rows: column i of J[3:] / L is about the axis of joint i (rad of marker turn per rad of
# joint). The URDF gives the same axes in base_link from the measured joint angles. If the
# URDF and the servo zeros agree, the angles between axes match and one fixed rotation
# (camera from base) lines up every axis at every pose.
#
#   /usr/bin/python3 analysis/urdf_axes_check.py data/raw/sequences/<date>_<batch>_prep.yaml
#
# Prints the angles between joint axes at the start pose (measured and URDF), the measured
# axis lengths, and the residual angle per joint after the best rotation (Kabsch).
# Writes data/derived/kinematics/<prep name>_axes.csv (one row per pose and joint).
import argparse
import csv
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.kinematics import Arm, JOINTS  # noqa: E402, I100
from jacobian_online_estimator.pose_math import rotvec_from_matrix  # noqa: E402


def kabsch(B, A):
    """Rotation R that best maps rows of B onto rows of A (R b about a)."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='measured joint axes against the URDF')
    ap.add_argument('prep_yaml')
    ap.add_argument('--rotation-length', type=float, default=0.05, help='L (m per rad)')
    args = ap.parse_args()
    with open(args.prep_yaml) as f:
        prep = yaml.safe_load(f)
    arm = Arm()
    poses = [('start', prep['start_measured_deg'], prep['j0']['jacobian'])]
    poses += [(k, t['measured_deg'], t['probe_jacobian']) for k, t in prep['targets'].items()]
    A, B, rows = [], [], []
    for name, qd, J in poses:
        J = np.reshape(J, (6, 5))
        a = (J[3:] / args.rotation_length).T
        frames, _ = arm.frames(np.radians(qd))
        b = np.array([F[:3, :3] @ ax for F, ax in zip(frames, arm.axes)])
        A += list(a)
        B += list(b)
        rows += [{'pose': name, 'joint': n, 'axis_length': np.linalg.norm(a[i])}
                 for i, n in enumerate(JOINTS)]
    A, B = np.array(A), np.array(B)
    An = A / np.linalg.norm(A, axis=1, keepdims=True)
    print(f'{os.path.basename(args.prep_yaml)}: {len(poses)} poses')
    print('angles between joint axes at the start pose, measured / URDF (deg):')
    for i in range(5):
        for k in range(i + 1, 5):
            m = np.degrees(np.arccos(np.clip(An[i] @ An[k], -1, 1)))
            u = np.degrees(np.arccos(np.clip(B[i] @ B[k], -1, 1)))
            print(f'  {JOINTS[i]:13s} {JOINTS[k]:13s} {m:6.1f} / {u:6.1f}')
    R = kabsch(B, An)
    res = np.degrees(np.arccos(np.clip(np.sum(An * (B @ R.T), axis=1), -1, 1)))
    for r, v in zip(rows, res):
        r['residual_deg'] = v
    print('measured axis length (1 if the joint turns the marker as much as the encoder says), '
          'and residual angle after one rotation for every axis (deg):')
    for i, n in enumerate(JOINTS):
        ln, rs = [r['axis_length'] for r in rows[i::5]], res[i::5]
        print(f'  {n:13s} length median {np.median(ln):.3f} ({min(ln):.3f} to {max(ln):.3f})  '
              f'residual median {np.median(rs):.2f} max {rs.max():.2f}')
    print('camera from base rotation (rotation vector, deg): ' +
          ', '.join(f'{v:.1f}' for v in np.degrees(rotvec_from_matrix(R))))
    out_dir = os.path.join(repo, 'data', 'derived', 'kinematics')
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.prep_yaml))[0]
    out = os.path.join(out_dir, f'{name}_axes.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f'saved {out}')


if __name__ == '__main__':
    main()
