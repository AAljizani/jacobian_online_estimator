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

# Where the arm gets close to singular, from the calibrated model. No hardware.
#
# The smallest singular value sigma_min of J tells how close the arm is to losing a direction.
# J here is the model J in the estimators' form (6x5, camera frame, rows dp and L dphi, m/rad),
# for marker ID 1, so the numbers match the sigma_min the estimator and controller log.
#
# What it does:
# 1. sigma_min at the main start pose and every main1 target, with the probe moves.
# 2. A local search around the main start: random poses within --local-deg of it, inside the
#    joint limits minus --margin-deg (the 3 deg limit margin plus room for the 10 deg probe
#    moves), with ID 1 in view.
# 3. The whole joint range: random poses inside the limits with ID 1 in view. Percentiles of
#    sigma_min and the joints of the most singular poses.
# 4. A proposed start pose (--start-deg), the main1 target offsets times --target-scale from it
#    with the probe moves at each, and the lowest point and closest approach to the camera of the
#    goto path from the main start through --via-deg.
#
# On Dec 7 the first version of this search compared the facing angle without its sign, so a
# marker facing away from the camera passed as facing it. The facing angle here is between the
# marker's z axis and the line from the marker to the camera, 0 when it faces the camera
# straight on (5 deg at the main start, where ID 1 is seen).
#
# In view means: the marker origin projects inside the image with --edge-px to spare, ID 1 faces
# the camera within --max-facing-deg, and the marker is --min-height-mm above the base plane.
#
# Outputs data/derived/model/singularity_map.csv (one row per named pose) and prints a summary.
# Run with /usr/bin/python3 analysis/singularity_map.py
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.calibrated_model import CalibratedModel  # noqa: E402, I100
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402
from jacobian_online_estimator.marker_pose import load_intrinsics  # noqa: E402

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
MAIN_START = [3.6, -92.0, 78.0, 33.0, 3.6]
TARGETS = {'A': [8, -6, 5, 7, 8], 'B': [-6, 4, -5, -6, 8], 'C': [5, 5, -5, 8, 8],
           'D': [-8, -4, 6, -4, -8], 'E': [4, -6, 6, -6, -8], 'F': [-4, 6, -6, 4, -8]}
PROBE_DEG = 10.0


def sigma_min(model, q):
    return float(np.linalg.svd(model.jacobian(q), compute_uv=False)[-1])


def view(model, K, size, q):
    """Height above the base (m), reach (m), facing angle (deg), pixel (u, v), distance (m)."""
    T = model.marker_pose(q)
    p = T[:3, 3]
    base = np.linalg.inv(model.X) @ T
    facing = math.degrees(math.acos(np.clip(T[:3, 2] @ (-p / np.linalg.norm(p)), -1, 1)))
    uv = K @ p
    return (float(base[2, 3]), float(np.hypot(base[0, 3], base[1, 3])), facing,
            float(uv[0] / uv[2]), float(uv[1] / uv[2]), float(np.linalg.norm(p)))


def in_view(v, size, a):
    h, _, facing, u, w, dist = v
    return (h >= a.min_height_mm / 1000 and facing <= a.max_facing_deg and dist > 0
            and a.edge_px <= u <= size[0] - a.edge_px and a.edge_px <= w <= size[1] - a.edge_px)


def row(name, model, K, size, q_deg):
    q = np.radians(q_deg)
    h, r, facing, u, w, dist = view(model, K, size, q)
    return {'pose': name, **{n: round(float(d), 2) for n, d in zip(NAMES, q_deg)},
            'sigma_min': round(sigma_min(model, q), 5), 'height_mm': round(1000 * h, 1),
            'reach_mm': round(1000 * r, 1), 'facing_deg': round(facing, 1),
            'u_px': round(u, 1), 'v_px': round(w, 1), 'distance_mm': round(1000 * dist, 1)}


def probe_rows(name, model, K, size, q_deg):
    """Return the 10 deg probe moves the prep makes at a pose, one joint at a time."""
    out = []
    for j in range(5):
        q = np.array(q_deg, float)
        q[j] += PROBE_DEG
        out.append(row(f'{name}+{NAMES[j]}', model, K, size, q))
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='near singular poses from the calibrated model')
    ap.add_argument('--model', default=os.path.join(repo, 'config', 'calibrated_model.yaml'))
    ap.add_argument('--calibration', default=os.path.join(repo, 'config', 'observo_follower.json'))
    ap.add_argument('--intrinsics', default=os.path.join(repo, 'config', 'camera_intrinsics.yaml'))
    ap.add_argument('--start-deg', type=float, nargs=5, default=[3.6, 24.1, -66.8, 82.4, 3.6])
    ap.add_argument('--via-deg', type=float, nargs=5, default=[3.6, -34, 6, 58, 3.6])
    ap.add_argument('--target-scale', type=float, default=0.5)
    ap.add_argument('--local-deg', type=float, default=35.0)
    ap.add_argument('--margin-deg', type=float, default=13.0)
    ap.add_argument('--local-samples', type=int, default=20000)
    ap.add_argument('--global-samples', type=int, default=200000)
    ap.add_argument('--min-height-mm', type=float, default=90.0)
    ap.add_argument('--max-facing-deg', type=float, default=45.0)
    ap.add_argument('--edge-px', type=float, default=60.0)
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--out', default=os.path.join(repo, 'data', 'derived', 'model',
                                                  'singularity_map.csv'))
    a = ap.parse_args()

    model = CalibratedModel.load(a.model)
    K, _, size = load_intrinsics(a.intrinsics)
    cal = load_calibration(a.calibration)
    lim = np.array([cal[n].limits_rad(math.radians(3.0)) for n in NAMES])
    lim_m = np.array([cal[n].limits_rad(math.radians(a.margin_deg)) for n in NAMES])
    rng = np.random.default_rng(a.seed)
    print('joint limits minus 3 deg (deg):',
          ', '.join(f'{n} {lo:.1f} to {hi:.1f}' for n, (lo, hi) in zip(NAMES, np.degrees(lim))))

    rows = [row('main_start', model, K, size, MAIN_START)]
    rows += probe_rows('main_start', model, K, size, MAIN_START)
    for t, off in TARGETS.items():
        rows.append(row(f'main_{t}', model, K, size, np.add(MAIN_START, off)))

    # 2. local search around the main start
    q0 = np.radians(MAIN_START)
    lo = np.maximum(q0 - math.radians(a.local_deg), lim_m[:, 0])
    hi = np.minimum(q0 + math.radians(a.local_deg), lim_m[:, 1])
    qs = rng.uniform(lo, hi, size=(a.local_samples, 5))
    local = [(sigma_min(model, q), q) for q in qs if in_view(view(model, K, size, q), size, a)]
    best_s, best_q = min(local, key=lambda x: x[0])
    rows.append(row('local_lowest', model, K, size, np.degrees(best_q)))
    print(f'main start sigma_min {rows[0]["sigma_min"]:.4f} m/rad')
    print(f'local search: {len(local)} of {a.local_samples} poses in view, lowest sigma_min '
          f'{best_s:.4f} at {np.round(np.degrees(best_q), 1)} deg')

    # 3. whole joint range
    qs = rng.uniform(lim[:, 0], lim[:, 1], size=(a.global_samples, 5))
    seen = [(sigma_min(model, q), q) for q in qs if in_view(view(model, K, size, q), size, a)]
    s = np.array([x[0] for x in seen])
    print(f'whole range: {len(seen)} of {a.global_samples} poses in view, sigma_min 1st '
          f'percentile {np.percentile(s, 1):.4f}, 5th {np.percentile(s, 5):.4f}, median '
          f'{np.median(s):.4f}')
    low = np.array([x[1] for x in seen])[s <= np.percentile(s, 1)]
    print('joints of the lowest 1 percent (deg), median and range:')
    for j, n in enumerate(NAMES):
        d = np.degrees(low[:, j])
        print(f'  {n:14s} {np.median(d):7.1f}  ({d.min():.1f} to {d.max():.1f})')

    # 4. proposed start, its targets and probe moves, and the goto path
    rows.append(row('sg_start', model, K, size, a.start_deg))
    rows += probe_rows('sg_start', model, K, size, a.start_deg)
    for t, off in TARGETS.items():
        q = np.add(a.start_deg, a.target_scale * np.array(off, float))
        rows.append(row(f'sg_{t}', model, K, size, q))
        rows += probe_rows(f'sg_{t}', model, K, size, q)
    ok = all(lim[j, 0] <= math.radians(r[n]) <= lim[j, 1]
             for r in rows if r['pose'].startswith('sg_') for j, n in enumerate(NAMES))
    sg = [r for r in rows if r['pose'].startswith('sg_') and '+' not in r['pose']]
    sgp = [r for r in rows if r['pose'].startswith('sg_')]
    print(f'proposed start {a.start_deg}: sigma_min {sg[0]["sigma_min"]:.4f}, height '
          f'{sg[0]["height_mm"]} mm, reach {sg[0]["reach_mm"]} mm, facing {sg[0]["facing_deg"]} '
          f'deg, pixel {sg[0]["u_px"]:.0f} {sg[0]["v_px"]:.0f}, {sg[0]["distance_mm"]} mm from '
          f'the camera')
    print(f'  targets: sigma_min {min(r["sigma_min"] for r in sg[1:]):.4f} to '
          f'{max(r["sigma_min"] for r in sg[1:]):.4f}, facing at most '
          f'{max(r["facing_deg"] for r in sgp):.1f} deg with the probe moves, all inside the '
          f'limits minus 3 deg: {ok}')
    path = []
    for p0, p1 in ((MAIN_START, a.via_deg), (a.via_deg, a.start_deg)):
        for f in np.linspace(0, 1, 101):
            v = view(model, K, size, np.radians(np.add(p0, f * np.subtract(p1, p0))))
            path.append((v[0], v[5]))
    path = np.array(path)
    print(f'  goto path through {a.via_deg}: lowest marker height {1000 * path[:, 0].min():.0f} '
          f'mm, closest marker to camera {1000 * path[:, 1].min():.0f} mm')

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
