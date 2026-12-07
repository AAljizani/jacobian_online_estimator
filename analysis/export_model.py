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

# Saves the calibrated model of the arm (DECISIONS.md, Dec 6, "The package also saves a
# calibrated model of the arm") from a hand-eye solution, in two forms:
#   data/derived/model/<name>_model.yaml       X, Y for each marker, joint offsets, L, where it
#                                              came from, and the checks below. Loads with
#                                              CalibratedModel.load().
#   data/derived/model/<name>_calibrated.urdf  the URDF with the offsets folded into the joint
#                                              origins, plus fixed camera and marker links
#
#   /usr/bin/python3 analysis/export_model.py [--solution S] [--prep P] [--name N] [--config]
#
# --config also copies the model yaml to config/calibrated_model.yaml, the file the estimator
# node's model kind loads once the package is built (like config/gripper_board.yaml).
#
# Checks, all printed and saved in the yaml:
# - the calibrated URDF read back gives the same gripper_link pose as the URDF with offsets,
#   and the same camera to marker pose as the model, at 200 seeded random poses in the limits
# - the model J (ID 1) against the J0 and the probe J at each target from a batch prep file,
#   as relative Frobenius error. These are measured J from test moves, so this is the first
#   look at whether the model J is good enough to use without the camera. It is not the test
#   itself, that needs trials.
import argparse
import hashlib
import os
import shutil
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, REPO)

from jacobian_online_estimator.calibrated_model import CalibratedModel, fixed_joint  # noqa: E402, I100, E501
from jacobian_online_estimator.kinematics import Arm, DEFAULT_URDF  # noqa: E402

SOLUTION = os.path.join('data', 'derived', 'handeye', '20261206_cube1_pooled_solution.yaml')
PREP = os.path.join('data', 'raw', 'sequences', '20261205_main1_prep.yaml')
OUT = os.path.join('data', 'derived', 'model')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def urdf_check(model, path, n=200, seed=20261207):
    """Largest difference between the written URDF and the model, at n random poses."""
    arm, back = model.arm, Arm(path)
    rng = np.random.default_rng(seed)
    lo = np.array([lim[0] for lim in arm.limits])
    hi = np.array([lim[1] for lim in arm.limits])
    cam = np.linalg.inv(fixed_joint(path, 'camera'))
    Ys = {k: fixed_joint(path, f'marker_{k}') for k in model.Y}
    d_grip, d_marker = 0.0, 0.0
    for q in lo + (hi - lo) * rng.random((n, 5)):
        T = back.fk(q)
        d_grip = max(d_grip, np.abs(T - arm.fk(q, model.offsets)).max())
        for k, Y in Ys.items():
            d_marker = max(d_marker, np.abs(cam @ T @ Y - model.marker_pose(q, k)).max())
    return {'poses': n, 'seed': seed, 'gripper_link_max_abs': float(d_grip),
            'camera_to_marker_max_abs': float(d_marker)}


def j_check(model, prep_path):
    with open(prep_path) as f:
        prep = yaml.safe_load(f)
    J0 = np.reshape(prep['j0']['jacobian'], (6, 5))
    out = {'prep_file': prep_path, 'prep_sha256': sha256(os.path.join(REPO, prep_path)),
           'model_vs_j0_at_start': round(rel(model.jacobian(np.radians(
               prep['start_measured_deg'])), J0), 4),
           'targets': {}}
    for k, t in prep['targets'].items():
        P = np.reshape(t['probe_jacobian'], (6, 5))
        out['targets'][k] = {
            'model_vs_probe': round(rel(model.jacobian(np.radians(t['measured_deg'])), P), 4),
            'j0_vs_probe': round(rel(J0, P), 4)}
    return out


def main():
    ap = argparse.ArgumentParser(description='Save the calibrated model of the arm')
    ap.add_argument('--solution', default=SOLUTION, help='hand-eye solution yaml, repo relative')
    ap.add_argument('--prep', default=PREP, help='batch prep yaml with J0 and probe J')
    ap.add_argument('--name', default=None, help='output name, from the solution if not given')
    ap.add_argument('--config', action='store_true',
                    help='also copy the model yaml to config/calibrated_model.yaml')
    args = ap.parse_args()
    name = args.name or os.path.basename(args.solution).replace('_solution.yaml', '')
    model = CalibratedModel.from_solution(os.path.join(REPO, args.solution))
    os.makedirs(os.path.join(REPO, OUT), exist_ok=True)
    urdf_rel = os.path.join(OUT, f'{name}_calibrated.urdf')
    yaml_rel = os.path.join(OUT, f'{name}_model.yaml')
    urdf_src = os.path.relpath(DEFAULT_URDF, REPO)
    model.write_urdf(os.path.join(REPO, urdf_rel), comment=(
        f'Calibrated SO-101, made by analysis/export_model.py from {urdf_src} and '
        f'{args.solution}. The joint zero offsets are folded into the arm joint origins, so '
        'servo angles (rad) go in as they are. Added fixed links: camera (OpenCV optical '
        'frame) and one per arm marker. Mesh paths point to assets/ of the SO-ARM100 '
        'repository, which is not copied here. Apache License 2.0, see urdf/LICENSE-SO-ARM100.'))
    checks = {'urdf': urdf_check(model, os.path.join(REPO, urdf_rel)),
              'jacobian': j_check(model, args.prep)}
    extra = {'name': name,
             'sources': {'solution': args.solution,
                         'solution_sha256': sha256(os.path.join(REPO, args.solution)),
                         'urdf': urdf_src, 'urdf_sha256': sha256(DEFAULT_URDF)},
             'calibrated_urdf': urdf_rel,
             'calibrated_urdf_sha256': sha256(os.path.join(REPO, urdf_rel)),
             'checks': checks}
    model.save(os.path.join(REPO, yaml_rel), extra=extra, header=(
        'Calibrated model of the arm, made by analysis/export_model.py. Load it with\n'
        'jacobian_online_estimator.calibrated_model.CalibratedModel.load(). X maps base_link to\n'
        'the camera frame, Y maps each marker frame to gripper_link, 4x4 in m. Offsets are\n'
        'added to the servo angles before the URDF. rotation_length_m is L in the J rows.'))
    u = checks['urdf']
    print(f'URDF read back at {u["poses"]} poses: gripper_link {u["gripper_link_max_abs"]:.2e}, '
          f'camera to marker {u["camera_to_marker_max_abs"]:.2e} (largest entry difference)')
    j = checks['jacobian']
    print(f'model J vs main1 J0 at the start pose: {j["model_vs_j0_at_start"]:.3f}')
    for k, t in j['targets'].items():
        print(f'  target {k}: model J vs probe J {t["model_vs_probe"]:.3f}, '
              f'J0 vs probe J {t["j0_vs_probe"]:.3f}')
    print(f'wrote {yaml_rel} and {urdf_rel}')
    if args.config:
        shutil.copyfile(os.path.join(REPO, yaml_rel),
                        os.path.join(REPO, 'config', 'calibrated_model.yaml'))
        print('copied it to config/calibrated_model.yaml, rebuild the package to use it')


if __name__ == '__main__':
    main()
