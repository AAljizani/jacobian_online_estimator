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


# Camera intrinsics from the ChArUco images saved by scripts/capture_charuco.py.
#
# Uses the standard OpenCV pinhole model with 5 distortion terms (k1, k2, p1, p2, k3).
# The images are already rotated 180 like the rest of the pipeline, so the result is for
# rotated images and the detector has to rotate the same way before using it.
#
#   /usr/bin/python3 analysis/calibrate_intrinsics.py \
#       --images data/raw/2026-12-03_intrinsics/mjpg --out data/derived/intrinsics_mjpg.yaml
#
# --first and --last limit which images are used (by index), so an earlier result can be
# rebuilt after more images were added to the same folder, or one part of a set calibrated alone.
#
# Writes the yaml (camera matrix, distortion, image size, error, image count, file list with
# sha256) and a per_image.csv next to it with the error of each image.

import argparse
import csv
from datetime import datetime
import hashlib
import os

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 9, 7  # same board as scripts/make_charuco.py
SQUARE_M, MARKER_M = 0.025, 0.018
N_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--first', type=int, default=0, help='only use images from this index on')
    ap.add_argument('--last', type=int, default=None,
                    help='only use images up to this index, to rebuild an earlier result')
    args = ap.parse_args()

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_M, MARKER_M, aruco)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02

    names = sorted(f for f in os.listdir(args.images) if f.startswith('img_')
                   and int(f[4:7]) >= args.first
                   and (args.last is None or int(f[4:7]) <= args.last))
    all_corners, all_ids, used, size = [], [], [], None
    for name in names:
        g = cv2.imread(os.path.join(args.images, name), cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        corners, ids, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
        n = 0
        if ids is not None and len(ids):
            n, ch_c, ch_i = cv2.aruco.interpolateCornersCharuco(corners, ids, g, board)
        if n != N_CORNERS:
            print(f'{name}: {n} corners, skipped')
            continue
        # sharpen the corners to sub pixel, same window for every image
        ch_c = cv2.cornerSubPix(g, ch_c, (5, 5), (-1, -1),
                                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        all_corners.append(ch_c)
        all_ids.append(ch_i)
        used.append(name)

    rms, K, dist, rvecs, tvecs, std_int, _, per_view = cv2.aruco.calibrateCameraCharucoExtended(
        all_corners, all_ids, board, size, None, None)
    per_view = per_view.flatten()

    # per image error recomputed by hand as a check on what OpenCV reports
    rows = []
    for name, c, i, r, t, pv in zip(used, all_corners, all_ids, rvecs, tvecs, per_view):
        obj = board.chessboardCorners[i.flatten()]
        proj, _ = cv2.projectPoints(obj, r, t, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1)
        tilt = np.degrees(np.arccos(abs(cv2.Rodrigues(r)[0][2, 2])))
        rows.append([name, f'{pv:.4f}', f'{np.sqrt((err ** 2).mean()):.4f}', f'{err.max():.4f}',
                     f'{float(t[2, 0]):.3f}', f'{tilt:.1f}'])

    all_pts = np.concatenate([c.reshape(-1, 2) for c in all_corners])
    std_int = std_int.flatten()
    names_int = ['fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3']

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as f:
        f.write(f'# camera intrinsics, made by analysis/calibrate_intrinsics.py on '
                f'{datetime.now():%Y-%m-%d %H:%M}\n')
        f.write('# images rotated 180 before calibration (same as the detector)\n')
        f.write(f'image_width: {size[0]}\nimage_height: {size[1]}\n')
        f.write('camera_matrix: [' + ', '.join(f'{v:.6f}' for v in K.flatten()) + ']\n')
        f.write('distortion_model: plumb_bob\n')
        f.write('distortion: [' + ', '.join(f'{v:.8f}' for v in dist.flatten()) + ']\n')
        f.write('std_dev: {' + ', '.join(f'{n}: {s:.6g}' for n, s in zip(names_int, std_int))
                + '}\n')
        f.write(f'rms_reprojection_error_px: {rms:.4f}\n')
        f.write(f'images_used: {len(used)}\nimages_in_folder: {len(names)}\n')
        f.write(f'image_folder: {args.images}\n')
        f.write('board: ChArUco 9x7, 25 mm squares, 18 mm markers, DICT_5X5_100\n')
        f.write('images:\n')
        for name in used:
            f.write(f'  - {{file: {name}, sha256: {sha256(os.path.join(args.images, name))}}}\n')

    per_path = os.path.splitext(args.out)[0] + '_per_image.csv'
    with open(per_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'opencv_rms_px', 'rms_px', 'max_px', 'distance_m', 'tilt_deg'])
        w.writerows(rows)

    print(f'{len(used)} of {len(names)} images used, size {size[0]}x{size[1]}')
    print(f'RMS reprojection error {rms:.4f} px')
    for n, v, s in zip(names_int, list(K[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(dist.flatten()),
                       std_int):
        print(f'  {n:3s} {v:12.5f}  std {s:.5f}')
    pv = per_view
    print(f'per image RMS: median {np.median(pv):.4f}, min {pv.min():.4f}, max {pv.max():.4f} px')
    worst = np.argsort(pv)[::-1][:5]
    print('worst 5:', ', '.join(f'{used[i]} {pv[i]:.3f}' for i in worst))
    d = np.array([float(r[4]) for r in rows])
    tl = np.array([float(r[5]) for r in rows])
    print(f'board distance {d.min():.2f} to {d.max():.2f} m, '
          f'tilt {tl.min():.0f} to {tl.max():.0f} deg')
    # coverage: share of a 4 x 4 grid over the image with at least one corner in it
    gx = np.clip((all_pts[:, 0] / size[0] * 4).astype(int), 0, 3)
    gy = np.clip((all_pts[:, 1] / size[1] * 4).astype(int), 0, 3)
    grid = np.zeros((4, 4), int)
    np.add.at(grid, (gy, gx), 1)
    print('corners per cell, 4 x 4 grid over the image (top row first):')
    for row in grid:
        print('  ' + ' '.join(f'{v:5d}' for v in row))
    print(f'wrote {args.out} and {per_path}')


if __name__ == '__main__':
    main()
