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

# Plans the poses for the hand-eye and kinematic calibration (no arm motion, no ROS).
#
#   /usr/bin/python3 scripts/plan_handeye_poses.py --name he1 \
#       --guess data/raw/sequences/20261205_main1_prep.yaml
#
# Candidates are the start pose plus random offsets (seeded) up to --range deg per joint. A
# candidate is kept only if every joint is 3 deg inside the calibrated range, the gripper tip
# (gripper_frame_link) stays --min-tip-z above base_link and no more than --max-extra-reach
# further from the pan axis than at the start pose, and, with a rough X and Y fitted
# from the target captures in --guess, marker ID 1 faces the camera within --max-tilt deg and
# its corners land --margin-px inside the image. From the kept candidates, --n-fit poses are
# picked to make the calibration best conditioned (greedy D-optimal on the identification
# Jacobian, handeye.select_poses), and --n-test poses at random from the rest, for the held out
# check. The poses are put in a nearest neighbour order from the start pose, so the test
# poses are spread through the run. Writes data/handeye/<date>_<name>_plan.yaml, read-only,
# never replaced.
import argparse
from datetime import datetime
import os
import stat
import sys

import numpy as np
import yaml

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
from jacobian_online_estimator.handeye import (  # noqa: E402, I100
    errors, fit, opencv_initial, select_poses, transform)
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402
from jacobian_online_estimator.kinematics import Arm, JOINTS  # noqa: E402

TIP = np.array([-0.0079, -0.000218121, -0.0981274])  # gripper_frame_joint origin in the URDF
MARKER_HALF = 0.025  # ID 1 black square is 50 mm (params.yaml)


def rough_guess(arm, path, L):
    with open(path) as f:
        prep = yaml.safe_load(f)
    qs = [np.radians(t['measured_deg']) for t in prep['targets'].values()]
    Ts = [transform(np.reshape(t['R'], (3, 3)), t['p']) for t in prep['targets'].values()]
    X0, Y0 = opencv_initial(arm, qs, Ts)
    r = fit(arm, qs, Ts, L, X0, Y0, fit_offsets=False)
    return r['X'], r['Y'], errors(r['residuals'], L), np.radians(prep['start_measured_deg'])


def project(K, dist, P):
    import cv2
    pts, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), np.zeros(3),
                               np.zeros(3), K, dist)
    return pts.reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser(description='plan the hand-eye calibration poses')
    ap.add_argument('--name', required=True)
    ap.add_argument('--guess', required=True, help='a batch prep yaml with target captures')
    ap.add_argument('--seed', type=int, help='drawn and recorded if not given')
    ap.add_argument('--n-fit', type=int, default=30)
    ap.add_argument('--n-test', type=int, default=5)
    ap.add_argument('--candidates', type=int, default=3000)
    ap.add_argument('--range', type=float, nargs=5, default=[25, 25, 25, 30, 30],
                    help='largest offset from the start pose per joint (deg)')
    ap.add_argument('--max-tilt', type=float, default=40.0)
    ap.add_argument('--margin-px', type=float, default=80.0)
    ap.add_argument('--min-tip-z', type=float, default=0.05, help='m above base_link')
    ap.add_argument('--max-extra-reach', type=float, default=0.03,
                    help='m the tip may reach further from the pan axis than at the start '
                    'pose, until the shoulder reach limit is measured')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'handeye'))
    ap.add_argument('--rotation-length', type=float, default=0.05)
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)
    arm = Arm()
    L = args.rotation_length
    X, Y, (gpos, grot), start = rough_guess(arm, args.guess, L)
    with open(os.path.join(repo, 'config', 'camera_intrinsics.yaml')) as f:
        intr = yaml.safe_load(f)
    K = np.reshape(intr['camera_matrix'], (3, 3))
    dist = np.array(intr['distortion'])
    W, H = intr['image_width'], intr['image_height']
    cal = load_calibration(os.path.join(repo, 'config', 'observo_follower.json'))
    lim = np.array([cal[n].limits_rad(np.radians(3.0)) for n in JOINTS])
    corners = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * MARKER_HALF
    kept, why = [], {'limits': 0, 'table': 0, 'reach': 0, 'tilt': 0, 'image': 0}
    st = arm.fk(start) @ np.append(TIP, 1)
    start_tip, start_reach = st[2], np.hypot(st[0], st[1])
    for _ in range(args.candidates):
        q = start + np.radians(rng.uniform(-1, 1, 5) * args.range)
        if np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
            why['limits'] += 1
            continue
        G = arm.fk(q)
        tip = G @ np.append(TIP, 1)
        if tip[2] < args.min_tip_z:
            why['table'] += 1
            continue
        if np.hypot(tip[0], tip[1]) > start_reach + args.max_extra_reach:
            why['reach'] += 1
            continue
        M = X @ G @ Y
        view = M[:3, 3] / np.linalg.norm(M[:3, 3])
        tilt = np.degrees(np.arccos(np.clip(-M[:3, 2] @ view, -1, 1)))
        if tilt > args.max_tilt:
            why['tilt'] += 1
            continue
        px = project(K, dist, (M[:3, :3] @ corners.T).T + M[:3, 3])
        if (px.min(axis=0) < args.margin_px).any() or px[:, 0].max() > W - args.margin_px \
                or px[:, 1].max() > H - args.margin_px:
            why['image'] += 1
            continue
        kept.append((q, tilt))
    qs = [k[0] for k in kept]
    print(f'seed {seed}: {len(kept)} of {args.candidates} candidates kept, left out: {why}')
    print(f'rough guess from {os.path.basename(args.guess)}: residual {np.median(gpos):.2f} mm '
          f'and {np.median(grot):.2f} deg median. Start pose tip {1000 * start_tip:.0f} mm '
          f'above base_link, {1000 * start_reach:.0f} mm from the pan axis')
    fit_i = select_poses(arm, qs, X, Y, L, args.n_fit)
    rest = [i for i in range(len(qs)) if i not in fit_i]
    test_i = list(rng.choice(rest, size=args.n_test, replace=False))
    roles = {i: 'fit' for i in fit_i} | {int(i): 'test' for i in test_i}
    todo, order, here = list(roles), [], start
    while todo:
        k = min(todo, key=lambda i: np.max(np.abs(qs[i] - here)))
        order.append(k)
        todo.remove(k)
        here = qs[k]
    poses = []
    for n, i in enumerate(order, 1):
        q = qs[i]
        poses.append({'n': n, 'role': roles[i], 'goal_deg': [round(float(v), 2)
                                                             for v in np.degrees(q)],
                      'offset_deg': [round(float(v), 2) for v in np.degrees(q - start)],
                      'predicted_tilt_deg': round(float(kept[i][1]), 1)})
    steps = [np.max(np.abs(np.subtract(a['goal_deg'], b['goal_deg'])))
             for a, b in zip(poses[1:], poses[:-1])]
    span = np.degrees(np.ptp([qs[i] for i in order], axis=0))
    print(f'{args.n_fit} fit and {args.n_test} test poses. Joint span over the poses (deg): '
          + ', '.join(f'{n} {v:.0f}' for n, v in zip(JOINTS, span))
          + f'. Largest joint move between poses {max(steps):.0f} deg')
    name = f'{datetime.now():%Y%m%d}_{args.name}_plan'
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{name}.yaml')
    if os.path.exists(path):
        sys.exit(f'{path} already exists, it is never replaced')
    plan = {'name': args.name, 'made': datetime.now().isoformat(timespec='seconds'),
            'seed': seed, 'guess_file': os.path.relpath(args.guess, repo),
            'start_deg': [round(float(v), 2) for v in np.degrees(start)],
            'settings': {k: v for k, v in vars(args).items()
                         if k not in ('name', 'guess', 'out_dir')},
            'rough_X': X.tolist(), 'rough_Y': Y.tolist(), 'left_out': why,
            'kept_candidates': len(kept), 'poses': poses}
    with open(path, 'x') as f:
        f.write('# hand-eye calibration pose plan, made by scripts/plan_handeye_poses.py. '
                'Angles in deg, joints in the order ' + ', '.join(JOINTS) + '\n')
        yaml.safe_dump(plan, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f'saved {os.path.relpath(path, repo)}')


if __name__ == '__main__':
    main()
