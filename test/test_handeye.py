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

"""Trial order: same seed same order, every pair once per block, no long runs, no replacing."""
from jacobian_online_estimator.handeye import (
    errors, fit, fit_multi, marker_initial, mean_pose, opencv_initial, select_poses,
    select_poses_multi, transform)
from jacobian_online_estimator.kinematics import Arm
from jacobian_online_estimator.pose_math import matrix_from_rotvec, rotvec_from_matrix
import numpy as np
import pytest

pytest.importorskip('cv2')
pytest.importorskip('scipy')
ARM = Arm()
L = 0.05
START = np.radians([3.6, -92.0, 78.0, 33.0, 3.6])
TRUE_X = transform(matrix_from_rotvec(np.radians([65.9, 65.4, -71.1])), [0.02, 0.06, 0.45])
TRUE_Y = transform(matrix_from_rotvec(np.radians([90.0, 0.0, 10.0])), [0.0, -0.03, 0.02])
TRUE_OFF = np.radians([0.0, 2.0, -1.5, 1.0, 0.0])


def make_data(n, rng, pos_std=0.0, rot_std=0.0):
    qs = [START + np.radians(rng.uniform(-25, 25, 5)) for _ in range(n)]
    Ts = []
    for q in qs:
        T = TRUE_X @ ARM.fk(q, TRUE_OFF) @ TRUE_Y
        R = matrix_from_rotvec(rng.normal(0, rot_std, 3)) @ T[:3, :3]
        Ts.append(transform(R, T[:3, 3] + rng.normal(0, pos_std, 3)))
    return qs, Ts


def angle(R1, R2):
    return np.degrees(np.linalg.norm(rotvec_from_matrix(R1 @ R2.T)))


def test_opencv_initial_without_offsets_is_exact():
    rng = np.random.default_rng(0)
    qs = [START + np.radians(rng.uniform(-25, 25, 5)) for _ in range(15)]
    Ts = [TRUE_X @ ARM.fk(q) @ TRUE_Y for q in qs]
    X, Y = opencv_initial(ARM, qs, Ts)
    assert np.allclose(X, TRUE_X, atol=1e-6) and np.allclose(Y, TRUE_Y, atol=1e-6)


def test_fit_recovers_offsets_without_noise():
    qs, Ts = make_data(25, np.random.default_rng(1))
    X0, Y0 = opencv_initial(ARM, qs, Ts)
    r = fit(ARM, qs, Ts, L, X0, Y0)
    assert np.allclose(np.degrees(r['offsets'][1:4]), np.degrees(TRUE_OFF[1:4]), atol=1e-4)
    assert np.max(np.abs(r['residuals'])) < 1e-8


def test_fit_with_noise_is_close():
    qs, Ts = make_data(25, np.random.default_rng(2), pos_std=1e-4, rot_std=np.radians(0.1))
    X0, Y0 = opencv_initial(ARM, qs, Ts)
    r = fit(ARM, qs, Ts, L, X0, Y0)
    assert np.allclose(np.degrees(r['offsets'][1:4]), np.degrees(TRUE_OFF[1:4]), atol=0.3)
    assert angle(r['X'][:3, :3], TRUE_X[:3, :3]) < 0.5
    assert np.linalg.norm(r['X'][:3, 3] - TRUE_X[:3, 3]) < 2e-3
    pos, rot = errors(r['residuals'], L)
    assert np.median(pos) < 0.3 and np.median(rot) < 0.3
    assert len(r['std']) == 15 and np.all(np.isfinite(r['std']))


def test_offsets_left_out_leave_a_bigger_residual():
    qs, Ts = make_data(25, np.random.default_rng(3), pos_std=1e-4, rot_std=np.radians(0.1))
    X0, Y0 = opencv_initial(ARM, qs, Ts)
    with_off = errors(fit(ARM, qs, Ts, L, X0, Y0, True)['residuals'], L)[0]
    without = errors(fit(ARM, qs, Ts, L, X0, Y0, False)['residuals'], L)[0]
    assert np.median(without) > 2 * np.median(with_off)


def test_mean_pose():
    rng = np.random.default_rng(4)
    R0 = matrix_from_rotvec([0.3, -0.2, 0.1])
    Rs = [matrix_from_rotvec(rng.normal(0, 0.01, 3)) @ R0 for _ in range(200)]
    p, R = mean_pose([[1, 2, 3]] * 200, Rs)
    assert np.allclose(p, [1, 2, 3]) and angle(R, R0) < 0.1
    assert np.isclose(np.linalg.det(R), 1.0)


def test_select_poses_picks_distinct_poses():
    rng = np.random.default_rng(5)
    cands = [START + np.radians(rng.uniform(-25, 25, 5)) for _ in range(40)]
    chosen = select_poses(ARM, cands, TRUE_X, TRUE_Y, L, 10)
    assert len(set(chosen)) == 10


def side_marker(sign):
    """Make a marker on the +x or -x edge of ID 1, turned 90 deg to face sideways."""
    turn = matrix_from_rotvec(np.radians([0.0, 90.0 * sign, 0.0]))
    return TRUE_Y @ transform(turn, [0.03 * sign, 0.0, -0.015])


def make_multi(n, rng, pos_std=0.0, rot_std=0.0):
    Ys = {1: TRUE_Y, 7: side_marker(1), 8: side_marker(-1)}
    obs = []
    for _ in range(n):
        q = START + np.radians(np.r_[rng.uniform(-90, 90), rng.uniform(-25, 25, 4)])
        for i in rng.choice([1, 7, 8], size=rng.integers(1, 3), replace=False):
            T = TRUE_X @ ARM.fk(q, TRUE_OFF) @ Ys[int(i)]
            R = matrix_from_rotvec(rng.normal(0, rot_std, 3)) @ T[:3, :3]
            obs.append((q, int(i), transform(R, T[:3, 3] + rng.normal(0, pos_std, 3))))
    return obs, Ys


def test_fit_multi_recovers_every_marker():
    rng = np.random.default_rng(3)
    obs, Ys = make_multi(40, rng)
    X0 = TRUE_X @ transform(matrix_from_rotvec(np.radians([1.0, -1.0, 0.5])), [0.003, 0, 0])
    Y0s = {1: TRUE_Y}
    for i in (7, 8):  # first guesses from the data, with the slightly wrong X
        Y0s[i] = marker_initial(ARM, X0, np.zeros(5), [o for o in obs if o[1] == i])
    out = fit_multi(ARM, obs, L, X0, Y0s)
    assert out['ids'] == [1, 7, 8]
    assert np.allclose(out['offsets'], TRUE_OFF, atol=1e-6)
    for i in (1, 7, 8):
        rel_true = np.linalg.inv(Ys[1]) @ Ys[i]
        rel_fit = np.linalg.inv(out['Ys'][1]) @ out['Ys'][i]
        assert np.allclose(rel_fit, rel_true, atol=1e-6)
    pos, rot = errors(out['residuals'], L)
    assert pos.max() < 1e-6 and rot.max() < 1e-4


def test_fit_multi_with_noise_is_close():
    rng = np.random.default_rng(4)
    obs, Ys = make_multi(60, rng, pos_std=0.0005, rot_std=np.radians(0.3))
    Y0s = {i: marker_initial(ARM, TRUE_X, np.zeros(5), [o for o in obs if o[1] == i])
           for i in (1, 7, 8)}
    out = fit_multi(ARM, obs, L, TRUE_X, Y0s)
    assert np.degrees(np.abs(out['offsets'] - TRUE_OFF)).max() < 0.5
    rel = np.linalg.inv(out['Ys'][1]) @ out['Ys'][7]
    rel_true = np.linalg.inv(Ys[1]) @ Ys[7]
    assert 1000 * np.linalg.norm(rel[:3, 3] - rel_true[:3, 3]) < 1.0


def test_select_poses_multi_covers_each_marker():
    rng = np.random.default_rng(5)
    cands = [START + np.radians(np.r_[rng.uniform(-90, 90), rng.uniform(-20, 20, 4)])
             for _ in range(40)]
    vis = [[1] if abs(q[0]) < 0.6 else ([7] if q[0] > 0 else [8]) for q in cands]
    Y0s = {1: TRUE_Y, 7: side_marker(1), 8: side_marker(-1)}
    chosen = select_poses_multi(ARM, cands, vis, TRUE_X, Y0s, L, 12)
    assert len(set(chosen)) == 12
    seen = {k for i in chosen for k in vis[i]}
    assert seen == {1, 7, 8}
