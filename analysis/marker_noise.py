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


# Marker pose noise at rest, from a csv written by scripts/record_marker_poses.py, or from a
# trial folder written by the trial logger (gripper_pose.csv and gripper_pose_quality.csv).
#
#   /usr/bin/python3 analysis/marker_noise.py data/raw/2026-12-04_marker_noise/rest_30s.csv
#   /usr/bin/python3 analysis/marker_noise.py data/raw/trials/<trial_id>
#
# Position noise is the std of x, y, z in mm (camera frame). Rotation noise is the std of the
# rotation vector of each frame relative to the mean rotation, in degrees, per camera axis.
# Frames whose rotation is more than 5 degrees from the mean are counted as flips and left out
# of the rotation std (the count is printed, so nothing is hidden).

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.pose_math import (  # noqa: E402, I100
    matrix_from_quat, matrix_from_rotvec, rotvec_from_matrix)

FLIP_DEG = 5.0


def mean_rotation(Rs):
    """Rotation closest to the average of the matrices (projected back with an SVD)."""
    U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))
    R = U @ Vt
    return R if np.linalg.det(R) > 0 else U @ np.diag([1, 1, -1]) @ Vt


def load(path):
    """Pose and quality per frame as one structured array."""
    if not os.path.isdir(path):
        # files from before 2026-12-04 22:40 have a marker_id column, newer ones an ids
        # column with the markers used separated by spaces
        return np.genfromtxt(path, delimiter=',', names=True, comments='#', dtype=None,
                             encoding='utf-8')
    pose = np.genfromtxt(os.path.join(path, 'gripper_pose.csv'), delimiter=',', names=True)
    qual = np.genfromtxt(os.path.join(path, 'gripper_pose_quality.csv'), delimiter=',',
                         names=True, dtype=None, encoding='utf-8')
    # the quality message has the same stamp as the pose of that frame
    by_stamp = {round(float(q['stamp']), 6): q for q in qual}
    rows = []
    for p in pose:
        q = by_stamp.get(round(float(p['stamp']), 6))
        if q is not None:
            rows.append((p['stamp'], p['x'], p['y'], p['z'], p['qx'], p['qy'], p['qz'],
                         p['qw'], str(q['ids']), q['reproj_px'], q['ambiguity']))
    return np.array(rows, dtype=[('stamp', float), ('x', float), ('y', float), ('z', float),
                                 ('qx', float), ('qy', float), ('qz', float), ('qw', float),
                                 ('ids', 'U16'), ('reproj_px', float),
                                 ('ambiguity', float)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', help='a record_marker_poses.py csv or a trial folder')
    args = ap.parse_args()
    d = load(args.csv)
    ids = d['marker_id'] if 'marker_id' in d.dtype.names else d['ids']
    n = len(d)
    stamps = d['stamp']
    gaps = np.diff(stamps)
    P = np.c_[d['x'], d['y'], d['z']]
    Rs = np.array([matrix_from_quat(q) for q in np.c_[d['qx'], d['qy'], d['qz'], d['qw']]])
    Rm = mean_rotation(Rs)
    W = np.array([rotvec_from_matrix(R @ Rm.T) for R in Rs])
    ang = np.degrees(np.linalg.norm(W, axis=1))
    flips = ang > FLIP_DEG
    Wk = W[~flips]
    # one more pass with the mean of the frames that weren't flips
    Rm = matrix_from_rotvec(Wk.mean(0)) @ Rm
    Wk = np.array([rotvec_from_matrix(R @ Rm.T) for R in Rs[~flips]])

    print(f'{args.csv}')
    print(f'{n} frames over {stamps[-1] - stamps[0]:.2f} s, {n / (stamps[-1] - stamps[0]):.1f} '
          f'per s, longest gap {1000 * gaps.max():.1f} ms, gaps over 20 ms: '
          f'{int((gaps > 0.02).sum())}')
    print(f'marker ids used: {sorted({str(i) for i in ids})}')
    print(f'mean position {1000 * P.mean(0)} mm, '
          f'distance {1000 * np.linalg.norm(P.mean(0)):.1f} mm')
    print('position std (mm):  x {:.4f}  y {:.4f}  z {:.4f}'.format(*(1000 * P.std(0, ddof=1))))
    print(f'flips (rotation over {FLIP_DEG:g} deg from the mean): {int(flips.sum())} of {n}')
    print('rotation std (deg): x {:.4f}  y {:.4f}  z {:.4f}'.format(
        *np.degrees(Wk.std(0, ddof=1))))
    print(f'reprojection error px: median {np.median(d["reproj_px"]):.3f}, '
          f'max {d["reproj_px"].max():.3f}')
    print(f'ambiguity: median {np.median(d["ambiguity"]):.3f}, max {d["ambiguity"].max():.3f}, '
          f'over 0.5: {int((d["ambiguity"] > 0.5).sum())}')


if __name__ == '__main__':
    main()
