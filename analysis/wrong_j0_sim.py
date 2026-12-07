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

# Desk study for the wrong J0 batch plan. Synthetic, it shows how the code behaves, not how
# the real arm behaves. Fixed seeds, so it prints the same numbers every time.
#
#   /usr/bin/python3 analysis/wrong_j0_sim.py
#
# Part 1, from the main1 J0 (data/raw/sequences/20261205_main1_prep.yaml) and the pooled
# hand-eye solution: how far the model J is from the measured J0 and from the probe J at each
# target, the stability margin min Re eig(pinv(J0 wrong) J0) of each candidate condition
# (jacobian_online_estimator/wrong_j0.py), and the share of random J0 errors of 25, 50 and 75
# percent (Frobenius, relative) that are already unstable (200 draws each, seed 1).
# Part 2, closed loop on a simulated arm built from the calibrated model (URDF, hand-eye joint
# offsets, camera to base, ID 1 marker): the measured deadband and encoder steps from
# test/fake_hardware.py, 0.05 deg of play, and white pose noise with the std of the measured dx
# noise during motion over sqrt(2). J0 from 10 deg test moves, then the condition applied.
# main1 settings: gain 0.2, 1 deg step, integrate, gate 1.5 deg, Broyden alpha 1, Kalman P0
# 1e-4, Q 1e-5, the measured R. Plus Kalman with P0 sized to the J0 error (mean square entry
# difference from the good J0, at least 1e-4). Targets A C B E D F of main1, a leg ends 1 s
# after reached or at 15 s. 5 seeds per cell.
# Writes data/derived/sim/wrong_j0_sim.csv (one row per run).
import csv
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'test'))
from fake_hardware import DEADBAND, QuirkyArm  # noqa: E402, I100
from jacobian_online_estimator.control import control_step, next_goal  # noqa: E402
from jacobian_online_estimator.estimators import (  # noqa: E402
    BroydenEstimator, KalmanJacobianEstimator, UpdateGate)
from jacobian_online_estimator.exploration import Exploration  # noqa: E402
from jacobian_online_estimator.kinematics import Arm  # noqa: E402
from jacobian_online_estimator.pose_math import matrix_from_rotvec  # noqa: E402
from jacobian_online_estimator.wrong_j0 import condition_j0, stability_margin  # noqa: E402

PREP = os.path.join(REPO, 'data', 'raw', 'sequences', '20261205_main1_prep.yaml')
HANDEYE = os.path.join(REPO, 'data', 'derived', 'handeye', '20261206_cube1_pooled_solution.yaml')
OUT = os.path.join(REPO, 'data', 'derived', 'sim', 'wrong_j0_sim.csv')
L = 0.05
DX_STD = np.array([4.893e-4, 6.451e-4, 4.310e-4, 8.108e-3, 7.707e-3, 1.325e-3])
R_MEAS = np.diag(np.r_[DX_STD[:3], L * DX_STD[3:]] ** 2)
STEP, DT = np.radians([1.0] * 5), 0.01
CANDIDATES = ['good', 'rot_z30', 'rot_z45', 'rot_z60', 'rot_z80', 'rot_z100', 'rot_y60',
              'pos_x0.5', 'pos_x2', 'pos_x3', 'scale_x0.5', 'scale_x2', 'flip_pan',
              'flip_lift', 'flip_elbow', 'flip_wflex', 'flip_roll']
SIM_CONDITIONS = ['good', 'rot_z45', 'rot_z60', 'rot_z80', 'pos_x0.5', 'pos_x2', 'scale_x2',
                  'flip_pan', 'flip_roll']
ESTIMATORS = ['broyden', 'kalman', 'kalman_p0_matched']
SEEDS = range(1, 6)

with open(PREP) as f:
    PREP_DATA = yaml.safe_load(f)
with open(HANDEYE) as f:
    SOL = yaml.safe_load(f)
ARM = Arm()
X = np.array(SOL['X_camera_from_base'])
Y1 = np.array(SOL['Y_gripper_link_to_marker'][1])
OFF = np.radians(SOL['offsets_deg'])
Q0 = np.radians(PREP_DATA['start_deg'])
TARGETS = [np.radians(PREP_DATA['targets'][k]['offsets_deg']) for k in 'ACBEDF']


def model_pose(q):
    T = X @ ARM.fk(q, OFF) @ Y1
    return T[:3, 3].copy(), T[:3, :3].copy()


def model_J(q):
    J = ARM.jacobian(q, point=Y1[:3, 3], offsets=OFF)
    return np.vstack([X[:3, :3] @ J[:3], L * (X[:3, :3] @ J[3:])])


def rel(A, B):
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


class ModelArm(QuirkyArm):
    """Quirky arm whose pose comes from the calibrated model, with motion sized noise."""

    def true_pose(self):
        return model_pose(self.link)

    def camera_pose(self):
        p, R = model_pose(self.link)
        s = DX_STD / np.sqrt(2)
        p = p + self.rng.normal(0, 1, 3) * s[:3]
        return p, matrix_from_rotvec(self.rng.normal(0, 1, 3) * s[3:]) @ R


def part1():
    J0 = np.reshape(PREP_DATA['j0']['jacobian'], (6, 5))
    print('Part 1, main1 J0 and the model J')
    Jm = model_J(np.radians(PREP_DATA['start_measured_deg']))
    print(f'  model J vs J0 at the start pose: {rel(Jm, J0):.3f}')
    for k, t in PREP_DATA['targets'].items():
        P = np.reshape(t['probe_jacobian'], (6, 5))
        print(f'  target {k}: probe J vs J0 {rel(P, J0):.3f}, model J vs probe J '
              f'{rel(model_J(np.radians(t["measured_deg"])), P):.3f}')
    print('  condition        rel error  margin')
    for c in CANDIDATES:
        Jc = condition_j0(J0, c)
        print(f'  {c:15s} {rel(Jc, J0):9.2f} {stability_margin(Jc, J0):7.2f}')
    rng = np.random.default_rng(1)
    for level in (0.25, 0.5, 0.75):
        m = []
        for _ in range(200):
            E = rng.standard_normal((6, 5))
            m.append(stability_margin(J0 + E * level * np.linalg.norm(J0) / np.linalg.norm(E),
                                      J0))
        print(f'  random {level:.2f}: unstable in {np.mean(np.array(m) <= 0):.2f} of draws')


def explore(arm):
    ex = Exploration(arm.measured_q(), np.radians(10), np.radians([2.0] * 5), L, n_frames=20)
    t, k = 0.0, 0
    while not (ex.done or ex.failed):
        if k % 10 == 0:
            arm.command(ex.tick(t, arm.measured_q(), *arm.camera_pose()))
        arm.step(DT)
        t, k = t + DT, k + 1
    return ex.jacobian()


def run(cond, kind, seed):
    arm = ModelArm(Q0, np.random.default_rng(seed), backlash=np.radians(0.05))
    good = explore(arm)
    J0 = condition_j0(good, cond)
    if kind == 'broyden':
        est = BroydenEstimator(J0)
    else:
        p0 = 1e-4 if kind == 'kalman' else max(1e-4, float(np.mean((J0 - good) ** 2)))
        est = KalmanJacobianEstimator(J0, [p0] * 30, [1e-5] * 30, R_MEAS)
    gate = UpdateGate(np.radians(1.5), L)
    arm.command(Q0)
    for _ in range(300):
        arm.step(DT)
    eps, legs, jerr, goal, path, last = [], [], [], None, 0.0, None
    for i, tq in enumerate(TARGETS):
        pg, Rg = model_pose(Q0 + tq)
        t, k, reached = 0.0, 0, None
        while t < 15.0:
            p, R = arm.camera_pose()
            q = arm.measured_q()
            r = gate.step(q, p, R, (1,))
            if r.fired:
                eps.append(float(np.linalg.norm(r.dx - est.J @ r.dq)))
                est.update(r.dq, r.dx)
            if k % 10 == 0:
                c = control_step(est.J, p, R, pg, Rg, L, 0.2, STEP, 0.02, 0.02)
                if reached is None and c['e_pos_m'] <= 0.005 and c['e_rot_rad'] <= np.radians(3):
                    reached = t
                if reached is not None and t - reached >= 1.0:
                    break
                goal = next_goal('integrate', q, c['dq_cmd'], goal, np.radians(5), DEADBAND)
                arm.command(goal)
            if i == 0:
                pt = arm.true_pose()[0]
                if last is not None:
                    path += float(np.linalg.norm(pt - last))
                last = pt
            arm.step(DT)
            t, k = t + DT, k + 1
        legs.append(reached)
        jerr.append(rel(est.J, model_J(arm.link)))
    straight = np.linalg.norm(model_pose(Q0 + TARGETS[0])[0] - model_pose(Q0)[0])
    e = 1000 * np.array(eps)
    return {'condition': cond, 'estimator': kind, 'seed': seed,
            'j0_rel_error': round(rel(J0, good), 4),
            'legs_reached': sum(x is not None for x in legs),
            'leg1_s': round(legs[0], 2) if legs[0] is not None else '',
            'j_err_leg1': round(jerr[0], 4), 'j_err_leg3': round(jerr[2], 4),
            'j_err_leg6': round(jerr[5], 4), 'eps_first10_mm': round(float(np.median(e[:10])), 4),
            'eps_last20_mm': round(float(np.median(e[-20:])), 4), 'updates': len(e),
            'leg1_path_ratio': round(path / straight, 3)}


def part2():
    print('\nPart 2, closed loop on the model arm (synthetic), median of 5 seeds')
    print('  condition    estimator          legs  Jleg1  Jleg6  eps10  path1')
    rows = []
    for cond in SIM_CONDITIONS:
        for kind in ESTIMATORS:
            rs = [run(cond, kind, s) for s in SEEDS]
            rows += rs

            def med(k):
                return float(np.median([r[k] for r in rs]))
            print(f'  {cond:12s} {kind:18s} {med("legs_reached"):4.1f} {med("j_err_leg1"):6.2f} '
                  f'{med("j_err_leg6"):6.2f} {med("eps_first10_mm"):6.2f} '
                  f'{med("leg1_path_ratio"):6.2f}')
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'  wrote {os.path.relpath(OUT, REPO)}')


if __name__ == '__main__':
    part1()
    part2()
