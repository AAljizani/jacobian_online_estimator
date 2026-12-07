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

# Simulation check of the analytical Jacobian and of the estimators against it (the sim
# validation in the minimum scope). Synthetic, no hardware. Fixed seeds.
#
#   /usr/bin/python3 analysis/sim_validation.py [--mujoco data/derived/sim/mujoco_jacobians.csv]
#
# Part 1, the analytical Jacobian three or four ways, at 200 seeded poses inside the URDF
# joint limits (seed 20261207), for two points: the gripper_link origin and the ID 1 marker
# origin (from the pooled hand-eye fit, no joint offsets here, so it is the plain URDF):
# - KDL (PyKDL), a chain built from the URDF joint origins and axes, ChainJntToJacSolver
# - jacobian_online_estimator/kinematics.py (what the package uses)
# - central finite differences of the forward kinematics (h 1e-6 rad)
# - MuJoCo (mj_jac on the SO-101 MJCF from the same SO-ARM100 repo), if --mujoco is given.
#   That file comes from analysis/mujoco_jacobians.py, run with MuJoCo on the poses this
#   script writes to data/derived/sim/validation_poses.csv
# Part 2, the package's own estimators and update gate (the classes the ROS node runs) on the
# calibrated model in the camera frame (hand-eye offsets, X, ID 1 marker, rows dp and L dphi),
# with the KDL Jacobian as the truth. The joints follow a sinusoid each (0.11, 0.17, 0.23,
# 0.29, 0.37 Hz, the same as the September sim), 50 Hz for 40 s, measured dq equal to
# commanded, around the start pose moved 10 deg up on shoulder_lift and 10 deg down on
# elbow_flex so the motion stays inside the limits. Settings as in the main batches (gate
# 1.5 deg, Broyden alpha 1, Kalman P0 1e-4, Q 1e-5, the measured R). Cases:
# - linear: dx = J_true(center) dq exactly (the gate only decides when to update and gives
#   dq), J held fixed. Both should find J.
# - small: amplitude 3 deg on every joint, so J barely changes.
# - wide: amplitude 15 deg (30 deg wrist_roll), so J changes along the way.
# - wide_noise: wide plus white dx noise with the measured std.
# - low_roll: wide but wrist_roll only 1 deg, so its column is hardly excited.
# Each case starts from J0 = J_true(center) times (1 + 0.5 N(0,1)) per entry (seed 0, like
# the September sim), and once from J_true(center) (init_true).
# Writes data/derived/sim/sim_validation_jacobian.csv, sim_validation_estimators.csv and
# figures/sim_validation.pdf and .png.
import argparse
import csv
import os
import re
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import PyKDL as kdl  # noqa: E402
import yaml  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, '..')
sys.path.insert(0, REPO)
from jacobian_online_estimator.estimators import (  # noqa: E402, I100
    BroydenEstimator, KalmanJacobianEstimator, UpdateGate)
from jacobian_online_estimator.kinematics import Arm, DEFAULT_URDF  # noqa: E402
from jacobian_online_estimator.pose_math import matrix_from_rotvec, rotvec_from_matrix  # noqa: E402, E501

HANDEYE = os.path.join(REPO, 'data', 'derived', 'handeye', '20261206_cube1_pooled_solution.yaml')
SIM = os.path.join(REPO, 'data', 'derived', 'sim')
FIG = os.path.join(REPO, 'figures', 'sim_validation')
L = 0.05
DX_STD = np.array([4.893e-4, 6.451e-4, 4.310e-4, 8.108e-3, 7.707e-3, 1.325e-3])
R_MEAS = np.diag(np.r_[DX_STD[:3], L * DX_STD[3:]] ** 2)
START_DEG = np.array([3.6, -92.0, 78.0, 33.0, 3.6])
CENTER = np.radians(START_DEG + [0, 10, -10, 0, 0])
FREQ = np.array([0.11, 0.17, 0.23, 0.29, 0.37])
DT, STEPS = 0.02, 2000
CASES = {'linear': [15, 15, 15, 15, 30], 'small': [3] * 5, 'wide': [15, 15, 15, 15, 30],
         'wide_noise': [15, 15, 15, 15, 30], 'low_roll': [15, 15, 15, 15, 1]}


class KdlArm:
    """The URDF arm as a KDL chain, ending at a point fixed to the tip link."""

    def __init__(self, arm, point=(0, 0, 0)):
        self.chain = kdl.Chain()
        for i, (T, a) in enumerate(zip(arm.origins, arm.axes)):
            R = kdl.Rotation(*[float(v) for v in T[:3, :3].reshape(-1)])
            self.chain.addSegment(kdl.Segment(f'origin{i}', kdl.Joint(kdl.Joint.Fixed),
                                              kdl.Frame(R, kdl.Vector(*T[:3, 3]))))
            self.chain.addSegment(kdl.Segment(
                f'joint{i}', kdl.Joint(f'j{i}', kdl.Vector(0, 0, 0), kdl.Vector(*a),
                                       kdl.Joint.RotAxis), kdl.Frame()))
        self.chain.addSegment(kdl.Segment('point', kdl.Joint(kdl.Joint.Fixed),
                                          kdl.Frame(kdl.Vector(*[float(v) for v in point]))))
        self.solver = kdl.ChainJntToJacSolver(self.chain)
        self.fk = kdl.ChainFkSolverPos_recursive(self.chain)

    def jacobian(self, q, offsets=None):
        q = np.asarray(q, float) + (0.0 if offsets is None else np.asarray(offsets, float))
        jq = kdl.JntArray(5)
        for i, v in enumerate(q):
            jq[i] = float(v)
        J = kdl.Jacobian(5)
        self.solver.JntToJac(jq, J)
        return np.array([[J[r, c] for c in range(5)] for r in range(6)])


def fd_jacobian(arm, q, point, h=1e-6):
    """Central differences of the forward kinematics: point velocity and tip angular velocity."""
    J = np.zeros((6, 5))
    for i in range(5):
        e = np.zeros(5)
        e[i] = h
        Tp, Tm = arm.fk(q + e), arm.fk(q - e)
        pp = (Tp @ np.append(point, 1))[:3]
        pm = (Tm @ np.append(point, 1))[:3]
        J[:3, i] = (pp - pm) / (2 * h)
        J[3:, i] = rotvec_from_matrix(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
    return J


def exact_angle_arm():
    """
    Return the URDF arm with its rounded rpy angles 1.5708 and 3.14159 set to pi/2 and pi.

    The MJCF stores the same frames as quaternions that normalize to exact right angles, so
    this version is the one MuJoCo should match to rounding error.
    """
    with open(DEFAULT_URDF) as f:
        text = f.read()
    text = re.sub(r'(?<![\d.])(-?)1\.5708(?!\d)', lambda m: m.group(1) + repr(np.pi / 2), text)
    text = re.sub(r'(?<![\d.])(-?)3\.14159(?!\d)', lambda m: m.group(1) + repr(np.pi), text)
    with tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False) as f:
        f.write(text)
    try:
        return Arm(f.name)
    finally:
        os.remove(f.name)


def part1(arm, y1, mujoco_csv):
    rng = np.random.default_rng(20261207)
    lo = np.array([lim[0] for lim in arm.limits])
    hi = np.array([lim[1] for lim in arm.limits])
    poses = lo + (hi - lo) * rng.random((200, 5))
    os.makedirs(SIM, exist_ok=True)
    with open(os.path.join(SIM, 'validation_poses.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['pose'] + [f'q{i}' for i in range(1, 6)])
        for k, q in enumerate(poses):
            w.writerow([k] + [repr(float(v)) for v in q])
    muj = {}
    if mujoco_csv:
        with open(mujoco_csv) as f:
            for r in csv.DictReader(f):
                muj[(int(r['pose']), r['point'])] = np.array(
                    [float(r[f'J{i}{j}']) for i in range(1, 7) for j in range(1, 6)]).reshape(6, 5)
    exact = exact_angle_arm()
    rows = []
    print('Part 1, analytical Jacobian at 200 poses, largest difference (m/rad and rad/rad)')
    for name, point in (('gripper_link', np.zeros(3)), ('marker1', y1)):
        k = KdlArm(arm, point)
        d = {'kdl_vs_package': 0.0, 'fd_vs_package': 0.0, 'mujoco_vs_package': None,
             'mujoco_vs_exact_angles': None}
        for i, q in enumerate(poses):
            Jp = arm.jacobian(q, point=point)
            d['kdl_vs_package'] = max(d['kdl_vs_package'], np.abs(k.jacobian(q) - Jp).max())
            d['fd_vs_package'] = max(d['fd_vs_package'],
                                     np.abs(fd_jacobian(arm, q, point) - Jp).max())
            if (i, name) in muj:
                m = np.abs(muj[(i, name)] - Jp).max()
                d['mujoco_vs_package'] = max(d['mujoco_vs_package'] or 0.0, m)
                m = np.abs(muj[(i, name)] - exact.jacobian(q, point=point)).max()
                d['mujoco_vs_exact_angles'] = max(d['mujoco_vs_exact_angles'] or 0.0, m)
        n_muj = sum(1 for key in muj if key[1] == name)
        m = d['mujoco_vs_package']
        mtext = 'not run' if m is None else (
            f'{m:.2e} ({n_muj} poses), {d["mujoco_vs_exact_angles"]:.2e} with exact right angles')
        print(f'  {name:12s} KDL {d["kdl_vs_package"]:.2e}  finite differences '
              f'{d["fd_vs_package"]:.2e}  MuJoCo {mtext}')
        rows.append({'point': name, 'poses': len(poses), 'mujoco_poses': n_muj,
                     **{key: ('' if v is None else float(v)) for key, v in d.items()}})
    return rows


class ModelArm:
    """Calibrated model in the camera frame, Jacobian from KDL."""

    def __init__(self, arm, sol):
        self.arm = arm
        self.X = np.array(sol['X_camera_from_base'])
        self.Y = np.array(sol['Y_gripper_link_to_marker'][1])
        self.off = np.radians(sol['offsets_deg'])
        self.kdl = KdlArm(arm, self.Y[:3, 3])

    def pose(self, q):
        T = self.X @ self.arm.fk(q, self.off) @ self.Y
        return T[:3, 3], T[:3, :3]

    def J(self, q):
        Jb = self.kdl.jacobian(q, self.off)
        R = self.X[:3, :3]
        return np.vstack([R @ Jb[:3], L * (R @ Jb[3:])])


def run_case(model, case, kind, init, seed=0):
    amp = np.radians(CASES[case])
    Jc = model.J(CENTER)
    rng = np.random.default_rng(seed)
    J0 = Jc.copy() if init == 'true' else Jc * (1 + 0.5 * rng.standard_normal(Jc.shape))
    est = (BroydenEstimator(J0) if kind == 'broyden'
           else KalmanJacobianEstimator(J0, [1e-4] * 30, [1e-5] * 30, R_MEAS))
    gate = UpdateGate(np.radians(1.5), L)
    noise = np.random.default_rng(1)
    t_ser, err_ser, cols, fired, pe = [], [], None, 0, []
    for k in range(STEPS + 1):
        q = CENTER + amp * np.sin(2 * np.pi * FREQ * k * DT)
        if case == 'linear':
            # only the gate's dq is used, dx is then exactly Jc dq
            p, R = Jc[:3] @ (q - CENTER), np.eye(3)
        else:
            p, R = model.pose(q)
        if case == 'wide_noise':
            p = p + noise.normal(0, 1, 3) * DX_STD[:3] / np.sqrt(2)
            R = matrix_from_rotvec(noise.normal(0, 1, 3) * DX_STD[3:] / np.sqrt(2)) @ R
        r = gate.step(q, p, R, (1,))
        if r.fired:
            dx = Jc @ r.dq if case == 'linear' else r.dx
            pe.append(float(np.linalg.norm(dx - est.J @ r.dq)))
            est.update(r.dq, dx)
            fired += 1
        Jt = Jc if case == 'linear' else model.J(q)
        if k % 10 == 0:
            t_ser.append(k * DT)
            err_ser.append(float(np.linalg.norm(est.J - Jt) / np.linalg.norm(Jt)))
        cols = np.linalg.norm(est.J - Jt, axis=0) / np.linalg.norm(Jt, axis=0)
    err = np.array(err_ser)
    half = err[len(err) // 2:]
    return {'case': case, 'estimator': kind, 'init': init, 'updates': fired,
            'j_err_start': round(float(err[0]), 4), 'j_err_end': round(float(err[-1]), 4),
            'j_err_second_half_median': round(float(np.median(half)), 4),
            'pred_err_median_mm': round(1000 * float(np.median(pe)), 4) if pe else '',
            **{f'col{j}_err_end': round(float(c), 4) for j, c in enumerate(cols, 1)}}, \
        (np.array(t_ser), err)


def part2(model):
    print('\nPart 2, the package estimators on the calibrated model, KDL J as the truth')
    print('  case        estimator init       updates  start   end  2nd half  col5 end')
    rows, series = [], {}
    for case in CASES:
        for kind in ('broyden', 'kalman'):
            for init in ('perturbed', 'true'):
                r, s = run_case(model, case, kind, init)
                rows.append(r)
                series[(case, kind, init)] = s
                print(f'  {case:11s} {kind:9s} {init:10s} {r["updates"]:7d} '
                      f'{r["j_err_start"]:6.3f} {r["j_err_end"]:6.3f} '
                      f'{r["j_err_second_half_median"]:8.3f}'
                      f' {r["col5_err_end"]:8.3f}')
    return rows, series


def figure(series):
    cases = ['linear', 'small', 'wide', 'low_roll']
    fig, axes = plt.subplots(1, len(cases), figsize=(3.2 * len(cases), 3.0), sharey=True)
    colors = {'broyden': '#F5A623', 'kalman': '#22D3EE'}
    styles = {'broyden': '-', 'kalman': '--'}
    for ax, case in zip(axes, cases):
        for kind in ('broyden', 'kalman'):
            t, e = series[(case, kind, 'perturbed')]
            ax.plot(t, e, color=colors[kind], linestyle=styles[kind], label=kind)
        ax.set_yscale('log')
        ax.set_title(case)
        ax.set_xlabel('time (s)')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('J error vs KDL J (relative)')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG + '.pdf')
    fig.savefig(FIG + '.png', dpi=300)
    plt.close(fig)


def write(path, rows):
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description='sim check of the Jacobian and the estimators')
    ap.add_argument('--mujoco', help='csv from analysis/mujoco_jacobians.py')
    args = ap.parse_args()
    arm = Arm()
    with open(HANDEYE) as f:
        sol = yaml.safe_load(f)
    y1 = np.array(sol['Y_gripper_link_to_marker'][1])[:3, 3]
    jac_rows = part1(arm, y1, args.mujoco)
    est_rows, series = part2(ModelArm(arm, sol))
    write(os.path.join(SIM, 'sim_validation_jacobian.csv'), jac_rows)
    write(os.path.join(SIM, 'sim_validation_estimators.csv'), est_rows)
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    figure(series)
    print('\nwrote data/derived/sim/sim_validation_jacobian.csv, sim_validation_estimators.csv,'
          ' validation_poses.csv and figures/sim_validation.pdf and .png')


if __name__ == '__main__':
    main()
