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


"""
Tests for the Broyden and Kalman estimators, the update gate and the starting Jacobian.

Three kinds of checks:
1. The math: Kalman with P = I and R = 0 is one Broyden step with alpha = 1, Kalman with
   R = I and P / lambda is Piepmeier's recursive least squares, row-major state order, P stays
   symmetric and positive definite, tiny dq never makes a NaN.
2. A linear system with a known J: both estimators find it from noise free moves, and stay
   close with noise.
3. A made up 5 joint arm (rough SO-101 sizes, not the real model) run through the gate: the
   estimates get close to the true J near a pose, and if wrist roll never moves its column
   never gets corrected (staleness) while Kalman's uncertainty for it keeps growing.
"""
from arm_model import fk, L, Q0, rel_err, rot, true_J
from jacobian_online_estimator.estimators import (
    as_covariance, BroydenEstimator, jacobian_from_moves, KalmanJacobianEstimator, per_row,
    UpdateGate)
from jacobian_online_estimator.pose_math import pose_delta
import numpy as np
import pytest


def random_J(rng):
    return rng.normal(0, 0.2, (6, 5))


# 1. the math

def test_kalman_with_unit_P_and_no_noise_is_broyden():
    rng = np.random.default_rng(0)
    for _ in range(20):
        J0, dq, dx = random_J(rng), rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
        b = BroydenEstimator(J0, alpha=1.0).update(dq, dx)
        k = KalmanJacobianEstimator(J0, P0=1.0, Q=0.0, R=0.0).update(dq, dx)
        np.testing.assert_allclose(k, b, atol=1e-12)


def test_broyden_alpha_one_explains_last_move_and_keeps_other_directions():
    rng = np.random.default_rng(1)
    J0, dq, dx = random_J(rng), rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
    J1 = BroydenEstimator(J0, alpha=1.0).update(dq, dx)
    np.testing.assert_allclose(J1 @ dq, dx, atol=1e-12)
    v = rng.normal(size=5)
    v -= (v @ dq) / (dq @ dq) * dq  # at right angles to dq
    np.testing.assert_allclose(J1 @ v, J0 @ v, atol=1e-12)


def test_broyden_alpha_scales_the_correction():
    rng = np.random.default_rng(2)
    J0, dq, dx = random_J(rng), rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
    J1 = BroydenEstimator(J0, alpha=0.3).update(dq, dx)
    np.testing.assert_allclose(J1 @ dq - J0 @ dq, 0.3 * (dx - J0 @ dq), atol=1e-12)
    for bad in (0.0, 2.0, -1.0):
        with pytest.raises(ValueError):
            BroydenEstimator(J0, alpha=bad)


def test_kalman_is_piepmeier_rls_with_unit_R_and_forgetting():
    # Piepmeier, McMurray and Lipkin (2004), static target, eq. (10) and (11) as printed in
    # their paper: J += (de - J h) h^T P / (lam + h^T P h),
    # P = (P - P h h^T P / (lam + h^T P h)) / lam
    rng = np.random.default_rng(3)
    lam = 0.95
    J_rls, P_rls = random_J(rng), np.eye(5) * 0.5
    kf = KalmanJacobianEstimator(J_rls, P0=np.kron(np.eye(6), P_rls), Q=0.0, R=1.0)
    for _ in range(50):
        h, de = rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
        g = lam + h @ P_rls @ h
        J_rls = J_rls + np.outer(de - J_rls @ h, h @ P_rls) / g
        P_rls = (P_rls - np.outer(P_rls @ h, h @ P_rls) / g) / lam
        kf.P = kf.P / lam  # forgetting in place of adding Q
        kf.update(h, de)
    np.testing.assert_allclose(kf.J, J_rls, atol=1e-10)
    np.testing.assert_allclose(kf.P, np.kron(np.eye(6), P_rls), atol=1e-8)


def test_state_is_row_major():
    J = np.arange(30.0).reshape(6, 5)
    kf = KalmanJacobianEstimator(J, P0=1.0, Q=0.0, R=1.0)
    np.testing.assert_array_equal(kf.theta[0:5], J[0])
    np.testing.assert_array_equal(kf.theta[25:30], J[5])
    dq = np.array([1.0, 2, 3, 4, 5])
    np.testing.assert_allclose(kf.measurement_matrix(dq) @ kf.theta, J @ dq)


def test_kalman_P_stays_symmetric_and_positive():
    rng = np.random.default_rng(4)
    kf = KalmanJacobianEstimator(random_J(rng), P0=1e-2, Q=1e-6,
                                 R=np.diag([1e-6] * 3 + [1e-5] * 3))
    for k in range(3000):
        # mostly the same direction, now and then a different one: a badly conditioned run
        dq = np.array([0.03, 0.001, 0, 0, 0]) if k % 50 else rng.normal(0, 0.03, 5)
        kf.update(dq, rng.normal(0, 0.01, 6))
    assert np.array_equal(kf.P, kf.P.T)
    assert np.min(np.linalg.eigvalsh(kf.P)) > 0
    assert np.all(np.isfinite(kf.J))


@pytest.mark.parametrize('make', [
    lambda J: BroydenEstimator(J),
    lambda J: KalmanJacobianEstimator(J, P0=1.0, Q=1e-6, R=0.0),
    lambda J: KalmanJacobianEstimator(J, P0=1.0, Q=1e-6, R=1e-4)])
def test_tiny_dq_leaves_J_alone(make):
    J0 = np.random.default_rng(5).normal(size=(6, 5))
    est = make(J0)
    for dq in (np.zeros(5), np.full(5, 1e-9)):
        J = est.update(dq, np.full(6, 0.01))
        np.testing.assert_array_equal(J, J0)


def test_wrong_sizes_are_rejected():
    for est in (BroydenEstimator(np.zeros((6, 5))),
                KalmanJacobianEstimator(np.zeros((6, 5)), 1.0, 0.0, 1.0)):
        with pytest.raises(ValueError):
            est.update(np.zeros(6), np.zeros(6))
        with pytest.raises(ValueError):
            est.update(np.zeros(5), np.zeros(3))
    with pytest.raises(ValueError):
        as_covariance(np.ones(29), 30, 'Q')
    with pytest.raises(ValueError):
        as_covariance(-1.0, 6, 'R')


def test_per_row_matches_row_major_order():
    v = per_row([1, 1, 1, 2, 2, 2], 5)
    assert v.shape == (30,)
    assert np.all(v[:15] == 1) and np.all(v[15:] == 2)


def test_prediction_error_is_before_the_update():
    rng = np.random.default_rng(6)
    J0, dq, dx = random_J(rng), rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
    est = BroydenEstimator(J0)
    eps = est.prediction_error(dq, dx)
    assert eps == pytest.approx(np.linalg.norm(dx - J0 @ dq))
    est.update(dq, dx)
    assert est.prediction_error(dq, dx) < 1e-12


# 2. linear system with a known J

def run_linear(est, J_true, rng, n, noise):
    for _ in range(n):
        dq = rng.normal(0, 0.05, 5)
        est.update(dq, J_true @ dq + rng.normal(0, noise, 6))
    return est.J


def test_both_find_a_known_J_without_noise():
    rng = np.random.default_rng(7)
    J_true = random_J(rng)
    J0 = J_true + rng.normal(0, 0.2, (6, 5))
    Jb = run_linear(BroydenEstimator(J0), J_true, rng, 300, 0.0)
    Jk = run_linear(KalmanJacobianEstimator(J0, P0=1.0, Q=0.0, R=1e-12), J_true, rng, 300, 0.0)
    assert rel_err(Jb, J_true) < 1e-6
    assert rel_err(Jk, J_true) < 1e-6


def test_both_stay_close_with_noise():
    # noise of 1 mm on moves of about 0.05 rad per joint
    rng = np.random.default_rng(8)
    J_true = random_J(rng)
    J0 = J_true + rng.normal(0, 0.2, (6, 5))
    noise = 0.001
    Jb = run_linear(BroydenEstimator(J0, alpha=0.5), J_true, rng, 500, noise)
    Jk = run_linear(KalmanJacobianEstimator(J0, P0=1.0, Q=1e-7, R=noise ** 2), J_true, rng,
                    500, noise)
    assert rel_err(Jb, J_true) < 0.05
    assert rel_err(Jk, J_true) < 0.02


def run_nis(r_assumed, rng, n=3000):
    # J really is fixed (so Q = 0 is right), noise really has std 1 mm on every axis, and P0
    # matches how wrong J0 really is. Returns the mean NIS
    J_true, s0, noise = random_J(rng), 0.05, 0.001
    J0 = J_true + rng.normal(0, s0, (6, 5))
    kf = KalmanJacobianEstimator(J0, P0=s0 ** 2, Q=0.0, R=r_assumed)
    nis = []
    for _ in range(n):
        dq = rng.normal(0, 0.05, 5)
        kf.update(dq, J_true @ dq + rng.normal(0, noise, 6))
        nis.append(kf.last_nis)
    return np.mean(nis)


def test_nis_averages_6_when_q_and_r_are_right():
    # chi-square with 6 degrees of freedom: mean 6, std of the mean sqrt(12 / 3000) = 0.06
    assert 5.7 < run_nis(1e-6, np.random.default_rng(12)) < 6.3
    # R 100 times too small: the filter is too sure of itself and NIS shows it
    assert run_nis(1e-8, np.random.default_rng(12)) > 60


def test_innovation_is_kept_and_cleared():
    rng = np.random.default_rng(13)
    J0, dq, dx = random_J(rng), rng.normal(0, 0.05, 5), rng.normal(0, 0.01, 6)
    for est in (BroydenEstimator(J0), KalmanJacobianEstimator(J0, 1.0, 0.0, 1e-4)):
        est.update(dq, dx)
        np.testing.assert_allclose(est.last_innovation, dx - J0 @ dq)
        est.update(np.zeros(5), dx)  # skipped by the guard
        assert est.last_innovation is None and est.last_nis is None


def test_jacobian_from_moves():
    rng = np.random.default_rng(9)
    J_true = random_J(rng)
    dQ = np.diag(np.radians([10.0] * 5))  # one joint at a time
    np.testing.assert_allclose(jacobian_from_moves(dQ, dQ @ J_true.T), J_true, atol=1e-12)
    dQ = rng.normal(0, 0.1, (12, 5))
    np.testing.assert_allclose(jacobian_from_moves(dQ, dQ @ J_true.T), J_true, atol=1e-12)
    with pytest.raises(ValueError):
        jacobian_from_moves(dQ[:, :4] @ np.ones((4, 5)), dQ @ J_true.T)  # rank 4


# 3. a made up 5 joint arm through the gate

def run_arm(est, q0, rng, steps, move_mask, delta=np.radians(1.5)):
    """Small random joint wiggles around q0, sampled finely, through the gate."""
    gate = UpdateGate(delta=delta, L=L)
    q = q0.copy()
    for _ in range(steps):
        target = q0 + move_mask * rng.uniform(-np.radians(4), np.radians(4), 5)
        for s in np.linspace(0, 1, 10)[1:]:
            qs = q + s * (target - q)
            p, R = fk(qs)
            r = gate.step(qs, p, R, source=(1,))
            if r.fired:
                est.update(r.dq, r.dx)
        q = target
    return gate


def test_estimates_get_close_to_the_true_J_of_the_arm():
    rng = np.random.default_rng(10)
    J_true = true_J(Q0)
    J0 = J_true * (1 + rng.normal(0, 0.3, J_true.shape))
    for est in (BroydenEstimator(J0), KalmanJacobianEstimator(J0, P0=1e-2, Q=1e-7, R=1e-8)):
        gate = run_arm(est, Q0, rng, 200, np.ones(5))
        assert gate.counts['none'] > 50
        # linearization error only, since the moves are a few degrees around Q0
        assert rel_err(est.J, J_true) < 0.05, est.name


def test_wrist_roll_column_goes_stale_and_kalman_knows():
    rng = np.random.default_rng(11)
    J_true = true_J(Q0)
    J0 = J_true.copy()
    J0[:, 4] += 0.05  # wrong start for the wrist roll column
    mask = np.array([1.0, 1, 1, 1, 0])  # wrist roll never moves
    b = BroydenEstimator(J0)
    k = KalmanJacobianEstimator(J0, P0=1e-2, Q=1e-7, R=1e-8)
    run_arm(b, Q0, rng, 100, mask)
    run_arm(k, Q0, rng, 100, mask)
    # the other columns got better, the wrist roll column didn't change at all
    np.testing.assert_allclose(b.J[:, 4], J0[:, 4], atol=1e-12)
    np.testing.assert_allclose(k.J[:, 4], J0[:, 4], atol=1e-12)
    # Kalman's variance on the wrist roll entries only grew, the others shrank
    var = np.diag(k.P).reshape(6, 5)
    assert np.all(var[:, 4] > 1e-2) and np.all(var[:, :4] < 1e-2)


# the gate on its own

def pose(x=0.0, angle=0.0):
    return np.array([x, 0, 0.4]), rot('z', angle)


def test_gate_adds_up_small_moves():
    gate = UpdateGate(delta=np.radians(1.5), L=L)
    p, R = pose()
    assert gate.step(np.zeros(5), p, R, (1,)).reason == 'start'
    step = np.radians([0.5, 0, 0, 0, 0])
    reasons = []
    for k in range(1, 5):
        p, R = pose(0.001 * k)
        reasons.append(gate.step(k * step, p, R, (1,)))
    assert [r.reason for r in reasons[:2]] == ['below_gate', 'below_gate']
    r = reasons[2]
    assert r.fired
    # dq and dx span the anchor to now, all three small steps
    np.testing.assert_allclose(r.dq, 3 * step)
    np.testing.assert_allclose(r.dx[:3], [0.003, 0, 0], atol=1e-12)
    assert reasons[3].reason == 'below_gate'  # the anchor moved to step 3


def test_gate_held_during_a_probe_and_anchored_again_after():
    gate = UpdateGate(delta=np.radians(1.5), L=L)
    p, R = pose()
    assert gate.step(np.zeros(5), p, R, (1,)).reason == 'start'
    gate.hold()
    # the probe moves roll 10 deg: no update may span it
    for k in range(1, 6):
        r = gate.step(np.radians([0, 0, 0, 0, 2.0 * k]), *pose(0.0, np.radians(2.0 * k)), (1,))
        assert r.reason == 'probing' and not r.fired
    gate.release()
    q_after = np.radians([0, 0, 0, 0, 0.3])  # roll back near where it was
    r = gate.step(q_after, *pose(0.0, np.radians(0.3)), (1,))
    assert r.reason == 'probing'  # the new anchor, not a start
    assert gate.counts['start'] == 1
    r = gate.step(q_after + np.radians([1.0, 0, 0, 0, 0]), *pose(0.001, np.radians(0.3)), (1,))
    assert r.reason == 'below_gate'  # measured from the new anchor, not from before the probe
    r = gate.step(q_after + np.radians([2.0, 0, 0, 0, 0]), *pose(0.002, np.radians(0.3)), (1,))
    assert r.fired
    np.testing.assert_allclose(r.dq, np.radians([2.0, 0, 0, 0, 0]), atol=1e-12)
    gate.release()  # releasing when not held changes nothing
    assert not gate.reanchor


def test_gate_keeps_anchor_through_missing_and_bad_frames():
    gate = UpdateGate(delta=np.radians(1.5), L=L, max_reproj_px=2.0, max_ambiguity=0.5)
    p, R = pose()
    gate.step(np.zeros(5), p, R, (1,), reproj_px=0.3, ambiguity=0.1)
    q = np.radians([2.0, 0, 0, 0, 0])
    assert gate.step(q).reason == 'no_marker'
    p1, R1 = pose(0.004)
    assert gate.step(q, p1, R1, (1,), reproj_px=5.0).reason == 'bad_marker'
    assert gate.step(q, p1, R1, (1,), ambiguity=0.9).reason == 'bad_marker'
    r = gate.step(q, p1, R1, (1,), reproj_px=0.3, ambiguity=0.1)
    assert r.fired
    np.testing.assert_allclose(r.dx[:3], [0.004, 0, 0], atol=1e-12)


def test_gate_restarts_on_source_switch():
    gate = UpdateGate(delta=np.radians(1.5), L=L)
    p, R = pose()
    gate.step(np.zeros(5), p, R, (1,))
    q = np.radians([3.0, 0, 0, 0, 0])
    assert gate.step(q, p, R, (1, 11)).reason == 'source_switch'
    assert gate.step(q, p, R, (1, 11)).reason == 'below_gate'  # anchored at the switch


def test_gate_never_updates_across_a_flipped_frame():
    gate = UpdateGate(delta=np.radians(1.5), L=L, max_jump_m=0.02,
                      max_jump_rad=np.radians(15))
    p, R = pose()
    gate.step(np.zeros(5), p, R, (1,))
    q1 = np.radians([2.0, 0, 0, 0, 0])
    p1, R1 = pose(0.002, np.radians(1))
    flipped = pose(0.002, np.radians(60))
    assert gate.step(q1, *flipped, (1,)).reason == 'pose_jump'
    assert gate.step(q1, p1, R1, (1,)).reason == 'pose_jump'  # flipping back is a jump too
    q2 = np.radians([4.0, 0, 0, 0, 0])
    p2, R2 = pose(0.004, np.radians(2))
    r = gate.step(q2, p2, R2, (1,))
    assert r.fired
    # the update only spans the good frames
    np.testing.assert_allclose(r.dq, q2 - q1)
    np.testing.assert_allclose(r.dx, pose_delta(p1, R1, p2, R2, L))


def test_gate_counts_every_reason():
    gate = UpdateGate(delta=np.radians(1.5), L=L)
    gate.step(np.zeros(5))
    p, R = pose()
    gate.step(np.zeros(5), p, R, (1,))
    gate.step(np.zeros(5), p, R, (1,))
    assert gate.counts['no_marker'] == 1 and gate.counts['start'] == 1
    assert gate.counts['below_gate'] == 1 and sum(gate.counts.values()) == 3
