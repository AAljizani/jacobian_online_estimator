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


# Test intrinsics files on ChArUco images. For each image the board pose is solved with the
# intrinsics held fixed (solvePnP), and the reprojection error of the 48 corners is reported.
# Images that weren't used to make an intrinsics file are a fair test of it.
#
#   /usr/bin/python3 analysis/check_intrinsics.py --images data/raw/2026-12-03_intrinsics/mjpg \
#       --intrinsics data/derived/intrinsics_mjpg_40img.yaml \
#                    data/derived/intrinsics_mjpg_65img.yaml \
#       --groups 0-39 40-64

import argparse
import os

import cv2
import numpy as np

SQUARES_X, SQUARES_Y = 9, 7  # same board as scripts/make_charuco.py
SQUARE_M, MARKER_M = 0.025, 0.018
N_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)


def load(path):
    vals = {}
    for line in open(path):
        k, _, v = line.partition(':')
        if k in ('camera_matrix', 'distortion'):
            vals[k] = np.array([float(x) for x in v.strip(' []\n').split(',')])
    return vals['camera_matrix'].reshape(3, 3), vals['distortion']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True)
    ap.add_argument('--intrinsics', nargs='+', required=True)
    ap.add_argument('--groups', nargs='+', required=True, help='index ranges like 0-39')
    args = ap.parse_args()

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_M, MARKER_M, aruco)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02
    cams = [load(p) for p in args.intrinsics]

    errs = {}  # (intrinsics index, image index) -> rms px
    for name in sorted(f for f in os.listdir(args.images) if f.startswith('img_')):
        k = int(name[4:7])
        g = cv2.imread(os.path.join(args.images, name), cv2.IMREAD_GRAYSCALE)
        corners, ids, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
        n, c, i = cv2.aruco.interpolateCornersCharuco(corners, ids, g, board)
        if n != N_CORNERS:
            continue
        c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4))
        obj = board.chessboardCorners[i.flatten()]
        for j, (K, dist) in enumerate(cams):
            _, r, t = cv2.solvePnP(obj, c, K, dist)
            proj, _ = cv2.projectPoints(obj, r, t, K, dist)
            e = np.linalg.norm(proj.reshape(-1, 2) - c.reshape(-1, 2), axis=1)
            errs[j, k] = np.sqrt((e ** 2).mean())

    for grp in args.groups:
        a, b = (int(x) for x in grp.split('-'))
        print(f'images {grp}:')
        for j, p in enumerate(args.intrinsics):
            v = np.array([e for (jj, k), e in errs.items() if jj == j and a <= k <= b])
            print(f'  {os.path.basename(p):32s} n {len(v):3d}  rms median {np.median(v):.3f}  '
                  f'mean {v.mean():.3f}  max {v.max():.3f} px')


if __name__ == '__main__':
    main()
