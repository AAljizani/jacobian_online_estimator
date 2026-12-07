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
# Plans the poses for the cube capture: ID 1 and the side markers ID 7 and ID 8 (and ID 11 if
# it shows up) in one calibration (no arm motion, no ROS).
#
#   /usr/bin/python3 scripts/plan_cube_poses.py --name cube1
#
# Starts from the he1 result (--solution: X, Y of ID 1 and the joint offsets). The side
# markers sit on the +x and -x edges of ID 1's plate, turned 90 deg, so the planner guesses a
# "plus" face and a "minus" face from Y of ID 1 (--side-offset) and doesn't need to know which
# of ID 7 or ID 8 is on which side. Candidates: shoulder_pan anywhere in +-(--pan-range) deg,
# the other joints the start pose plus random offsets up to --range deg (seeded). A candidate
# is kept if every joint is 3 deg inside the calibrated range, the tip stays --min-tip-z above
# base_link and within --max-reach of the pan axis (ID 1 was lost past 366 mm in reach1), and
# at least one face is predicted to face the camera within --max-tilt deg (--overlap-tilt for
# poses where ID 1 and a side face both show) with its corners --margin-px inside the image.
# Picked from the kept ones: --n-overlap poses per side where ID 1 and that side face are
# both expected (seeded random), then up to --n-fit in total by the
# greedy D-optimal pick for the shared X and offsets plus one Y per face
# (handeye.select_poses_multi), then --n-test-side test poses per side face at random. The he1
# test poses where ID 1 was usable are added as he1_test, to check ID 1 against the he1 model.
# Nearest neighbour order from the start pose. Writes data/handeye/<date>_<name>_plan.yaml,
# read-only, never replaced.
import argparse
from datetime import datetime
import os
import stat
import sys

import numpy as np
import yaml

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, repo)
sys.path.insert(0, os.path.join(repo, 'scripts'))
from jacobian_online_estimator.handeye import (  # noqa: E402, I100
    select_poses_multi, transform)
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402
from jacobian_online_estimator.kinematics import Arm, JOINTS  # noqa: E402
from jacobian_online_estimator.pose_math import matrix_from_rotvec  # noqa: E402
from plan_handeye_poses import project, TIP  # noqa: E402

HALF = {'id1': 0.025, 'plus': 0.015, 'minus': 0.015}  # half the black square, m


def faces(Y1, side, back):
    """Guessed marker poses in gripper_link: ID 1 and the faces on its +x and -x edges."""
    out = {'id1': Y1}
    for key, s in (('plus', 1), ('minus', -1)):
        turn = matrix_from_rotvec(np.radians([0.0, 90.0 * s, 0.0]))
        out[key] = Y1 @ transform(turn, [side * s, 0.0, -back])
    return out


def main():
    ap = argparse.ArgumentParser(description='plan the cube capture poses')
    ap.add_argument('--name', required=True)
    ap.add_argument('--solution', default=os.path.join(
        repo, 'data', 'derived', 'handeye', '20261206_he1_solution.yaml'))
    ap.add_argument('--he1-plan', default=os.path.join(
        repo, 'data', 'handeye', '20261206_he1_plan.yaml'))
    ap.add_argument('--he1-capture', default=os.path.join(
        repo, 'data', 'raw', 'handeye', '20261206_he1_capture.yaml'))
    ap.add_argument('--seed', type=int, help='drawn and recorded if not given')
    ap.add_argument('--n-fit', type=int, default=36)
    ap.add_argument('--n-overlap', type=int, default=3)
    ap.add_argument('--n-test-side', type=int, default=2)
    ap.add_argument('--candidates', type=int, default=4000)
    ap.add_argument('--pan-range', type=float, default=90.0)
    ap.add_argument('--range', type=float, nargs=4, default=[25, 25, 25, 30],
                    help='largest offset from the start pose for lift, elbow, wrist_flex, '
                    'wrist_roll (deg)')
    ap.add_argument('--side-offset', type=float, default=0.03,
                    help='m from the middle of ID 1 to a side face (guess)')
    ap.add_argument('--side-back', type=float, default=0.015,
                    help='m a side face sits behind ID 1 (guess)')
    ap.add_argument('--max-tilt', type=float, default=45.0)
    ap.add_argument('--overlap-tilt', type=float, default=55.0,
                    help='tilt allowed for both faces in an overlap pose (deg)')
    ap.add_argument('--margin-px', type=float, default=60.0)
    ap.add_argument('--min-tip-z', type=float, default=0.05)
    ap.add_argument('--max-reach', type=float, default=0.33)
    ap.add_argument('--rotation-length', type=float, default=0.05)
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'handeye'))
    args = ap.parse_args()
    seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % 2**31)
    rng = np.random.default_rng(seed)
    arm, L = Arm(), args.rotation_length
    with open(args.solution) as f:
        sol = yaml.safe_load(f)['models']['with_offsets']
    X, Y1 = np.array(sol['X_camera_from_base']), np.array(sol['Y_gripper_link_to_marker'])
    off = np.radians(sol['offsets_deg'])
    Ys = faces(Y1, args.side_offset, args.side_back)
    with open(args.he1_plan) as f:
        he1 = yaml.safe_load(f)
    with open(args.he1_capture) as f:
        cap = yaml.safe_load(f)
    usable = {p['n'] for p in cap['poses'] if p['usable']}
    start = np.radians(he1['start_deg'])
    he1_tests = [p for p in he1['poses'] if p['role'] == 'test' and p['n'] in usable]
    with open(os.path.join(repo, 'config', 'camera_intrinsics.yaml')) as f:
        intr = yaml.safe_load(f)
    K, dist = np.reshape(intr['camera_matrix'], (3, 3)), np.array(intr['distortion'])
    W, H = intr['image_width'], intr['image_height']
    cal = load_calibration(os.path.join(repo, 'config', 'observo_follower.json'))
    lim = np.array([cal[n].limits_rad(np.radians(3.0)) for n in JOINTS])
    axis = arm.origins[0][:2, 3]
    unit = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float)

    def seen(q, max_tilt):
        G = X @ arm.fk(q, off)
        out = {}
        for key, Y in Ys.items():
            M = G @ Y
            view = M[:3, 3] / np.linalg.norm(M[:3, 3])
            tilt = np.degrees(np.arccos(np.clip(-M[:3, 2] @ view, -1, 1)))
            if tilt > max_tilt:
                continue
            px = project(K, dist, (M[:3, :3] @ (unit * HALF[key]).T).T + M[:3, 3])
            if (px.min(axis=0) < args.margin_px).any() or px[:, 0].max() > W - args.margin_px \
                    or px[:, 1].max() > H - args.margin_px:
                continue
            out[key] = round(float(tilt), 1)
        return out

    kept, why = [], {'limits': 0, 'table': 0, 'reach': 0, 'nothing seen': 0}
    for _ in range(args.candidates):
        q = start.copy()
        q[0] = np.radians(rng.uniform(-args.pan_range, args.pan_range))
        q[1:] += np.radians(rng.uniform(-1, 1, 4) * args.range)
        if np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
            why['limits'] += 1
            continue
        tip = arm.fk(q, off) @ np.append(TIP, 1)
        if tip[2] < args.min_tip_z:
            why['table'] += 1
            continue
        if np.linalg.norm(tip[:2] - axis) > args.max_reach:
            why['reach'] += 1
            continue
        vis = seen(q, max(args.max_tilt, args.overlap_tilt))
        if not vis:
            why['nothing seen'] += 1
            continue
        kept.append((q, vis))
    qs = [k[0] for k in kept]
    vis = [sorted(f for f, t in k[1].items() if t <= args.max_tilt) for k in kept]
    loose = [sorted(k[1]) for k in kept]
    count = {key: sum(key in v for v in vis) for key in Ys}
    print(f'seed {seed}: {len(kept)} of {args.candidates} candidates kept, left out: {why}. '
          f'Expected to see: {count}')
    seeds = []
    for side in ('plus', 'minus'):
        both = [i for i, v in enumerate(loose) if 'id1' in v and side in v]
        print(f'  ID 1 and {side} together: {len(both)} candidates')
        if both:
            seeds += [int(i) for i in rng.choice(both, size=min(args.n_overlap, len(both)),
                                                 replace=False)]
    for i in seeds:  # overlap poses count both faces in the pick
        vis[i] = loose[i]
    fit_i = select_poses_multi(arm, qs, vis, X, Ys, L, args.n_fit, seed_set=seeds)
    roles = {i: 'fit' for i in fit_i}
    for side in ('plus', 'minus'):
        rest = [i for i, v in enumerate(vis) if side in v and i not in roles]
        for i in rng.choice(rest, size=min(args.n_test_side, len(rest)), replace=False):
            roles[int(i)] = 'test'
    entries = [(qs[i], roles[i], kept[i][1]) for i in roles]
    entries += [(np.radians(p['goal_deg']), 'he1_test',
                 seen(np.radians(p['goal_deg']), args.overlap_tilt))
                for p in he1_tests]
    todo, order, here = list(range(len(entries))), [], start
    while todo:
        k = min(todo, key=lambda i: np.max(np.abs(entries[i][0] - here)))
        order.append(k)
        todo.remove(k)
        here = entries[k][0]
    poses = []
    for n, k in enumerate(order, 1):
        q, role, v = entries[k]
        poses.append({'n': n, 'role': role,
                      'goal_deg': [round(float(a), 2) for a in np.degrees(q)],
                      'expected_faces_tilt_deg': v})
    steps = [np.max(np.abs(np.subtract(a['goal_deg'], b['goal_deg'])))
             for a, b in zip(poses[1:], poses[:-1])]
    nf = {key: sum(key in p['expected_faces_tilt_deg'] for p in poses if p['role'] == 'fit')
          for key in Ys}
    print(f'{sum(p["role"] == "fit" for p in poses)} fit, '
          f'{sum(p["role"] == "test" for p in poses)} side test and {len(he1_tests)} he1 test '
          f'poses. Faces expected in the fit poses: {nf}. Largest joint move between poses '
          f'{max(steps):.0f} deg')
    name = f'{datetime.now():%Y%m%d}_{args.name}_plan'
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f'{name}.yaml')
    if os.path.exists(path):
        sys.exit(f'{path} already exists, it is never replaced')
    plan = {'name': args.name, 'made': datetime.now().isoformat(timespec='seconds'),
            'seed': seed, 'solution_file': os.path.relpath(args.solution, repo),
            'he1_plan_file': os.path.relpath(args.he1_plan, repo),
            'start_deg': [round(float(v), 2) for v in np.degrees(start)],
            'settings': {k: v for k, v in vars(args).items()
                         if k not in ('name', 'solution', 'he1_plan', 'he1_capture',
                                      'out_dir')},
            'face_guess': {k: v.tolist() for k, v in Ys.items()}, 'left_out': why,
            'kept_candidates': len(kept), 'poses': poses}
    with open(path, 'x') as f:
        f.write('# cube capture pose plan, made by scripts/plan_cube_poses.py. Angles in deg, '
                'joints in the order ' + ', '.join(JOINTS) + '\n')
        yaml.safe_dump(plan, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f'saved {os.path.relpath(path, repo)}')


if __name__ == '__main__':
    main()
