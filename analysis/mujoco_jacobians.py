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

# MuJoCo's Jacobian at the poses from analysis/sim_validation.py, so that script can compare
# it with KDL and the package. Needs MuJoCo (the September sim's environment has it) and the
# SO-101 MJCF from the SO-ARM100 repository (Simulation/SO101/scene.xml, made from the same
# so101_new_calib.urdf as urdf/ here). Uses only numpy and mujoco.
#
#   <python with mujoco> analysis/mujoco_jacobians.py \
#       --model <SO-ARM100>/Simulation/SO101/scene.xml \
#       --marker-point X Y Z
#
# --marker-point is the ID 1 marker origin in gripper_link coordinates (m), the translation of
# Y_gripper_link_to_marker[1] in the pooled hand-eye solution. For each pose it writes the 6x5
# Jacobian (point velocity and angular velocity, world frame, which is base_link here) of the
# gripper body origin and of the marker point to data/derived/sim/mujoco_jacobians.csv.
import argparse
import csv
import os

import mujoco
import numpy as np

JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(HERE, '..', 'data', 'derived', 'sim')


def main():
    ap = argparse.ArgumentParser(description='MuJoCo Jacobians at the validation poses')
    ap.add_argument('--model', required=True)
    ap.add_argument('--marker-point', type=float, nargs=3, required=True)
    ap.add_argument('--body', default='gripper')
    args = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(args.model)
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINTS]
    qadr = [m.jnt_qposadr[i] for i in ids]
    dadr = [m.jnt_dofadr[i] for i in ids]
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, args.body)
    with open(os.path.join(SIM, 'validation_poses.csv')) as f:
        poses = [(int(r['pose']), np.array([float(r[f'q{i}']) for i in range(1, 6)]))
                 for r in csv.DictReader(f)]
    out = os.path.join(SIM, 'mujoco_jacobians.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pose', 'point'] + [f'J{i}{j}' for i in range(1, 7) for j in range(1, 6)])
        for k, q in poses:
            d.qpos[:] = 0
            d.qpos[qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[bid].reshape(3, 3)
            for name, local in (('gripper_link', np.zeros(3)),
                                ('marker1', np.array(args.marker_point))):
                point = d.xpos[bid] + R @ local
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jp, jr, point, bid)
                J = np.vstack([jp[:, dadr], jr[:, dadr]])
                w.writerow([k, name] + [repr(float(v)) for v in J.reshape(-1)])
    print(f'wrote {len(poses)} poses to {os.path.relpath(out)}')


if __name__ == '__main__':
    main()
