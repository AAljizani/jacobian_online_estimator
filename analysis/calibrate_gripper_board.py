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
# Writes the gripper board file the pose node reads (config/gripper_board.yaml).
#
#   /usr/bin/python3 analysis/calibrate_gripper_board.py
#
#   /usr/bin/python3 analysis/calibrate_gripper_board.py --corners data/raw/trials/<trial>
#
# The board is the markers glued to the gripper (ID 1, 7 and 8), solved together as one rigid
# piece in the frame of ID 1. Two ways to get where each marker sits:
#
# From the hand-eye solution (default, --solution, the he1 and cube1 pooled fit):
# T_1_M = Y_1^-1 Y_M (board_calibration.set_from_handeye). This goes through the arm model.
#
# From image corners (--corners, one or more trial folders with gripper_marker_corners.csv):
# board_calibration.calibrate_set fits the layout so that all corners of all markers in all
# views line up, the same thing the pose node's board solve minimizes, with no arm model in
# it. A view is one stretch where the arm was still: consecutive frames with the same markers
# in view and no corner moving more than --max-move px from the frame before, at least
# --min-frames long, with the corners averaged over the stretch (frames of one still pose
# aren't independent, and the average has less noise). Only stretches with ID 1 and a side
# marker count. A marker seen close to edge on (shortest side under --min-side-ratio of the
# longest) is left out of that view, because its corners are badly placed. After the first
# fit, views off by more than 3 times the median (and over 1 px) are dropped and the layout
# fitted again. The
# file records the hand-eye layout difference for comparison.
#
# The black square sizes come from the aruco_pose_node marker list in config/params.yaml, so
# the board and the detector can't disagree. The file records where the layout came from and
# the sha256 of those files.
import argparse
import csv
import hashlib
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.board_calibration import (  # noqa: E402, I100
    calibrate_set, set_from_handeye, set_to_dict)
from jacobian_online_estimator.marker_pose import load_intrinsics, MarkerSet  # noqa: E402
from jacobian_online_estimator.pose_math import rotvec_from_matrix  # noqa: E402


def sha256_file(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def side_ratio(c):
    """Shortest over longest side of a marker's 4 image corners (1 facing, 0 edge on)."""
    sides = [np.linalg.norm(c[(k + 1) % 4] - c[k]) for k in range(4)]
    return min(sides) / max(sides)


def still_runs(frames, max_move, min_frames):
    """Split time ordered frames ({id: corners}) into still stretches, return their means."""
    runs, run = [], []
    for v in frames:
        if run and (set(v) != set(run[-1]) or max(
                np.abs(v[i] - run[-1][i]).max() for i in v) > max_move):
            runs.append(run)
            run = []
        run.append(v)
    runs.append(run)
    return [({i: np.mean([f[i] for f in r], axis=0) for i in r[0]}, len(r))
            for r in runs if len(r) >= min_frames]


def read_views(paths, ids, max_move, min_frames, min_ratio):
    """Read one averaged view ({id: 4x2 corners}) per still stretch with ID 1 and a side marker."""
    views = []
    for path in paths:
        frames = {}
        with open(path) as f:
            for row in csv.DictReader(f):
                i = int(float(row['id']))
                if i in ids:
                    frames.setdefault(float(row['stamp']), {})[i] = np.array(
                        [[float(row[f'x{k}']), float(row[f'y{k}'])] for k in range(4)])
        for v, n in still_runs([frames[t] for t in sorted(frames)], max_move, min_frames):
            v = {i: c for i, c in v.items() if side_ratio(c) >= min_ratio}
            if ids[0] in v and len(v) >= 2:
                views.append(v)
    return views


def layout_from_corners(args, repo, sizes):
    K, dist, _ = load_intrinsics(args.intrinsics)
    paths = [os.path.join(d, 'gripper_marker_corners.csv') for d in args.corners]
    views = read_views(paths, args.markers, args.max_move, args.min_frames, args.min_side_ratio)
    use = {i: sizes[i] for i in args.markers}
    counts = {i: sum(i in v for v in views) for i in args.markers}
    print(f'{len(views)} still views with ID {args.markers[0]} and a side marker, markers in '
          f'them {counts}', flush=True)
    r = calibrate_set(views, args.markers[0], use, K, dist)
    px = np.array([v for v in r['per_view_px'] if v is not None])
    limit = max(1.0, 3 * float(np.median(px)))
    keep = [v for v, e in zip(views, r['per_view_px']) if e is not None and e <= limit]
    print(f'first fit: {r["rms_px"]:.3f} px RMS over {r["views_used"]} views, median '
          f'{np.median(px):.3f}, max {px.max():.3f}. Dropping {len(views) - len(keep)} '
          f'views over {limit:.2f} px', flush=True)
    r = calibrate_set(keep, args.markers[0], use, K, dist)
    px = np.array([v for v in r['per_view_px'] if v is not None])
    print(f'final fit: {r["rms_px"]:.3f} px RMS over {r["views_used"]} views, median '
          f'{np.median(px):.3f}, max {px.max():.3f}')
    board = MarkerSet({i: (use[i], r['offsets'][i]) for i in args.markers})
    info = {'source': [os.path.relpath(p, repo) for p in paths],
            'source_sha256': [sha256_file(p) for p in paths],
            'views': len(views), 'views_used': int(r['views_used']),
            'rms_px': round(float(r['rms_px']), 4),
            'view_px_median': round(float(np.median(px)), 4),
            'view_px_max': round(float(px.max()), 4),
            'max_move_px': args.max_move, 'min_frames': args.min_frames,
            'min_side_ratio': args.min_side_ratio}
    return board, info


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='write the gripper board file')
    ap.add_argument('--solution', default=os.path.join(
        repo, 'data', 'derived', 'handeye', '20261206_cube1_pooled_solution.yaml'))
    ap.add_argument('--corners', nargs='+', help='trial folders with gripper_marker_corners.csv')
    ap.add_argument('--intrinsics', default=os.path.join(repo, 'config', 'camera_intrinsics.yaml'))
    ap.add_argument('--max-move', type=float, default=0.5)
    ap.add_argument('--min-frames', type=int, default=30)
    ap.add_argument('--min-side-ratio', type=float, default=0.3)
    ap.add_argument('--markers', type=int, nargs='+', default=[1, 7, 8])
    ap.add_argument('--params', default=os.path.join(repo, 'config', 'params.yaml'))
    ap.add_argument('--out', default=os.path.join(repo, 'config', 'gripper_board.yaml'))
    args = ap.parse_args()
    with open(args.solution, 'rb') as f:
        raw = f.read()
    sol = yaml.safe_load(raw)
    with open(args.params) as f:
        aruco = yaml.safe_load(f)['aruco_pose_node']['ros__parameters']
    sizes = dict(zip(aruco['marker_ids'], aruco['marker_sizes_m']))
    Ys = {int(i): np.array(Y) for i, Y in sol['Y_gripper_link_to_marker'].items()
          if int(i) in args.markers}
    missing = sorted(set(args.markers) - set(Ys))
    if missing:
        sys.exit(f'{args.solution} has no transform for {missing}')
    handeye = set_from_handeye(Ys, sizes, ref_id=args.markers[0])
    if args.corners:
        board, info = layout_from_corners(args, repo, sizes)
        out = {'method': 'image corners (board_calibration.calibrate_set)', **info}
        out['against_handeye_layout'] = {}
        for i in args.markers[1:]:
            d = np.linalg.inv(handeye.markers[i][1]) @ board.markers[i][1]
            out['against_handeye_layout'][i] = [
                round(float(1000 * np.linalg.norm(d[:3, 3])), 3),
                round(float(np.degrees(np.linalg.norm(rotvec_from_matrix(d[:3, :3])))), 3)]
            print(f'ID {i} against the hand-eye layout: {out["against_handeye_layout"][i][0]:.2f}'
                  f' mm, {out["against_handeye_layout"][i][1]:.2f} deg')
    else:
        board = handeye
        out = {'method': 'hand-eye solution (board_calibration.set_from_handeye)',
               'source': os.path.relpath(args.solution, repo),
               'source_sha256': hashlib.sha256(raw).hexdigest()}
    out.update({'frame': f'marker {args.markers[0]}', 'markers': set_to_dict(board)})
    with open(args.out, 'w') as f:
        f.write('# gripper board, made by analysis/calibrate_gripper_board.py. Pose of each '
                f'marker in the frame of marker {args.markers[0]}: rotvec (rad) and t (m). '
                'size_m is the black square side\n')
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
    for i, (s, T) in sorted(board.markers.items()):
        print(f'ID {i}: {1000 * s:.0f} mm, turned '
              f'{np.degrees(np.linalg.norm(rotvec_from_matrix(T[:3, :3]))):.1f} deg, '
              f'at {np.round(1000 * T[:3, 3], 2)} mm')
    print(f'wrote {os.path.relpath(args.out, repo)} ({out["method"]})')


if __name__ == '__main__':
    main()
