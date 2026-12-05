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


# The estimators, test moves and controller on the made up arm with the real arm's quirks
# (test/fake_hardware.py: measured deadband per joint, encoder steps, 0.7 deg backlash which is
# assumed, camera noise measured at rest). Synthetic only, it shows how the code behaves with
# quirks of about this size, not how the real arm behaves. Fixed seeds, so it prints the same
# numbers every time.
#
#   /usr/bin/python3 analysis/fake_arm_study.py
#
# Four parts:
#   1. J0 error from test moves of 4 and 10 deg (5 seeds)
#   2. servoing to a pose the arm has been at, for each command mode, gain 0.2 and 0.5, both
#      estimators, 3 seeds each: final true error and when it got within 5 mm and 3 deg
#   3. updating on every frame vs the 1.5 deg gate during slow motion
#   4. mean NIS of the Kalman filter for R = the at rest noise times 1, 1e2, 1e3, 1e4

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', 'test'))
from arm_model import fk, L, Q0, rel_err, true_J  # noqa: E402, I100
from fake_hardware import DEADBAND, QuirkyArm  # noqa: E402
from jacobian_online_estimator.control import control_step, next_goal  # noqa: E402
from jacobian_online_estimator.estimators import (  # noqa: E402
    BroydenEstimator, KalmanJacobianEstimator, UpdateGate)
from jacobian_online_estimator.exploration import Exploration  # noqa: E402
from jacobian_online_estimator.pose_math import pose_error  # noqa: E402

STEP = np.radians([2.0] * 5)
DT = 0.01
R_REST = np.diag((np.r_[[7.6e-6, 1.3e-5, 7.14e-5],
                        L * np.array([1.456e-3, 1.217e-3, 2.25e-4])]) ** 2)
OFFSET = np.radians([8.0, -6, 5, 7, 10])


def explore(arm, deg):
    ex = Exploration(arm.measured_q(), np.radians(deg), STEP, L, n_frames=20)
    t, k = 0.0, 0
    while not (ex.done or ex.failed):
        if k % 10 == 0:
            arm.command(ex.tick(t, arm.measured_q(), *arm.camera_pose()))
        arm.step(DT)
        t, k = t + DT, k + 1
    return ex.jacobian()


def make(kind, J0, r_scale=1e3):
    if kind == 'broyden':
        return BroydenEstimator(J0)
    return KalmanJacobianEstimator(J0, 1e-2, 1e-5, R_REST * r_scale)


def servo(kind, mode, gain, seed, seconds=15.0):
    arm = QuirkyArm(Q0, np.random.default_rng(seed))
    est = make(kind, explore(arm, 10))
    gate = UpdateGate(np.radians(1.5), L)
    p_goal, R_goal = fk(Q0 + OFFSET)
    goal, reached, updates = None, None, 0
    for k in range(int(seconds / DT)):
        p, R = arm.camera_pose()
        q = arm.measured_q()
        r = gate.step(q, p, R, (1,))
        if r.fired:
            est.update(r.dq, r.dx)
            updates += 1
        if k % 10 == 0 and reached is None:
            c = control_step(est.J, p, R, p_goal, R_goal, L, gain, STEP, 0.02, 0.02)
            if c['e_pos_m'] <= 0.005 and c['e_rot_rad'] <= np.radians(3):
                reached = k * DT
            else:
                goal = next_goal(mode, q, c['dq_cmd'], goal, np.radians(5), DEADBAND)
                arm.command(goal)
        arm.step(DT)
    p, R = arm.true_pose()
    e = pose_error(p, R, p_goal, R_goal, L)
    return 1000 * np.linalg.norm(e[:3]), reached, updates


def wiggle(kind, delta, seed, r_scale=1e3, frames=4000):
    rng = np.random.default_rng(seed)
    arm = QuirkyArm(Q0, rng)
    est = make(kind, true_J(Q0) * (1 + rng.normal(0, 0.1, (6, 5))), r_scale)
    gate = UpdateGate(delta, L)
    amp, phase = np.radians(6), rng.uniform(0, 2 * np.pi, 5)
    w = np.radians(3.0) / amp  # slow sine, 3 deg/s at most
    nis, updates = [], 0
    for k in range(frames):
        if k % 10 == 0:
            arm.command(Q0 + amp * np.sin(w * k * DT + phase))
        arm.step(DT)
        r = gate.step(arm.measured_q(), *arm.camera_pose(), (1,))
        if r.fired:
            est.update(r.dq, r.dx)
            updates += 1
            if est.last_nis is not None:
                nis.append(est.last_nis)
    return rel_err(est.J, true_J(Q0)), updates, (np.mean(nis) if nis else float('nan'))


def fmt(values, digits=1):
    return '[' + ', '.join('-' if v is None else f'{v:.{digits}f}' for v in values) + ']'


def main():
    print('1. J0 error from test moves (fraction of |J|), 5 seeds')
    for deg in (4, 10):
        errs = [rel_err(explore(QuirkyArm(Q0, np.random.default_rng(s)), deg), true_J(Q0))
                for s in range(5)]
        print(f'   {deg:2d} deg: {fmt(errs, 3)}')
    print('2. servo to a pose the arm has been at: final error mm, reached at s, updates')
    for mode in ('measured', 'integrate', 'deadband_comp'):
        for gain in (0.2, 0.5):
            for kind in ('broyden', 'kalman'):
                res = [servo(kind, mode, gain, s) for s in range(3)]
                print(f'   {mode:13s} gain {gain} {kind:7s}: final {fmt([r[0] for r in res])}'
                      f' reached {fmt([r[1] for r in res])} updates {[r[2] for r in res]}')
    print('3. slow motion, every frame vs 1.5 deg gate: J error, updates')
    for kind in ('broyden', 'kalman'):
        for delta, name in ((1e-9, 'every frame'), (np.radians(1.5), '1.5 deg gate')):
            res = [wiggle(kind, delta, s) for s in range(3)]
            print(f'   {kind:7s} {name:12s}: J error {fmt([r[0] for r in res], 3)} '
                  f'updates {[r[1] for r in res]}')
    print('4. Kalman mean NIS (6 if Q and R fit) and J error, R = at rest noise times')
    for scale in (1, 1e2, 1e3, 1e4):
        res = [wiggle('kalman', np.radians(1.5), s, r_scale=scale) for s in range(3)]
        print(f'   {scale:7g}: NIS {fmt([r[2] for r in res])} J error '
              f'{fmt([r[0] for r in res], 3)}')


if __name__ == '__main__':
    main()
