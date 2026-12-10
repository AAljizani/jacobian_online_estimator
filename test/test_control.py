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
Tests for the control law and the test moves, on the made up 5 joint arm (no ROS).

The arm here is ideal (goes exactly where it is told), so these check the math: damping,
the step limit, dither, the test moves giving a good J0, and the closed loop reaching a pose
the arm has been at, with the true J and with the estimators.
"""
from arm_model import fk, L, Q0, rel_err, true_J
from jacobian_online_estimator.control import (control_step, damped_pinv, Dither, limit_step,
                                               ramp)
from jacobian_online_estimator.estimators import BroydenEstimator, KalmanJacobianEstimator
from jacobian_online_estimator.exploration import Exploration, Settle
from jacobian_online_estimator.pose_math import pose_delta
import numpy as np
import pytest

STEP = np.radians([2.0] * 5)


def test_no_damping_above_threshold():
    J = true_J(Q0)
    s_min = np.linalg.svd(J, compute_uv=False)[-1]
    Jp, mu, sigma = damped_pinv(J, sigma_threshold=s_min / 2, mu_max=0.05)
    assert mu == 0.0 and sigma == pytest.approx(s_min)
    np.testing.assert_allclose(Jp, np.linalg.pinv(J), atol=1e-10)


def test_damping_turns_on_smoothly():
    J = true_J(Q0)
    s_min = np.linalg.svd(J, compute_uv=False)[-1]
    just_above = damped_pinv(J, s_min * 0.999999, 0.05)[0]
    just_below = damped_pinv(J, s_min * 1.000001, 0.05)[0]
    np.testing.assert_allclose(just_below, just_above, atol=1e-3 * np.abs(just_above).max())
    # deep under the threshold the damping caps the size of J+
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    S[-1] = 1e-6
    Js = U @ np.diag(S) @ Vt
    Jp, mu, _ = damped_pinv(Js, 0.05, 0.05)
    assert mu == pytest.approx(0.05, rel=1e-6)
    assert np.linalg.norm(Jp, 2) <= 1 / (2 * 0.05) + 1e-9  # max of s / (s^2 + mu^2)


def test_limit_step_keeps_direction():
    dq = np.radians([4.0, -1, 0.5, 0, 6])
    out, scale = limit_step(dq, STEP)
    assert np.all(np.abs(out) <= STEP + 1e-15)
    assert scale == pytest.approx(2 / 6)
    np.testing.assert_allclose(out / scale, dq)
    small = np.radians([1.0, 0, 0, 0, 0])
    assert limit_step(small, STEP)[1] == 1.0


def test_dither_adds_up_to_the_sine():
    dith = Dither(np.radians([2.0, 0, 0, 0, 1]), period_s=4.0)
    ts = np.arange(0, 8, 0.1)
    total = sum(dith.step(t) for t in ts)
    np.testing.assert_allclose(total, dith.offset(ts[-1]) - dith.offset(ts[0]), atol=1e-12)
    assert np.all(Dither(np.zeros(5), 4.0).step(1.0) == 0)


def test_ramp_moves_each_joint_by_at_most_its_step():
    out = ramp(np.zeros(5), np.radians([10.0, -1, 0, 3, -5]), STEP)
    np.testing.assert_allclose(out, np.radians([2.0, -1, 0, 2, -2]))


def run_loop(J_source, q_start, q_goal, steps=300, gain=0.5, estimator=None):
    """Ideal arm: the joints go exactly to the goal every step."""
    p_goal, R_goal = fk(q_goal)
    q = q_start.copy()
    for _ in range(steps):
        p, R = fk(q)
        J = J_source(q)
        r = control_step(J, p, R, p_goal, R_goal, L, gain, STEP, 0.01, 0.01)
        q_new = q + r['dq_cmd']
        if estimator is not None:
            p1, R1 = fk(q_new)
            estimator.update(q_new - q, pose_delta(p, R, p1, R1, L))
        q = q_new
    return r, q


def test_closed_loop_with_true_J_reaches_a_pose_the_arm_has_been_at():
    q_goal = Q0 + np.radians([8.0, -6, 5, 7, 10])
    r, q = run_loop(true_J, Q0, q_goal)
    assert r['e_pos_m'] < 1e-4 and r['e_rot_rad'] < np.radians(0.05)
    np.testing.assert_allclose(q, q_goal, atol=np.radians(0.1))


@pytest.mark.parametrize('make', [
    lambda J: BroydenEstimator(J),
    lambda J: KalmanJacobianEstimator(J, P0=1e-2, Q=1e-6, R=1e-8)])
def test_closed_loop_with_estimator_from_test_moves(make):
    # J0 from test moves on the ideal arm, then the loop runs on the estimate
    ex = Exploration(Q0, np.radians(10), STEP, L, n_frames=3, still_s=0.0)
    q, t = Q0.copy(), 0.0
    while not ex.done:
        p, R = fk(q)
        q = ex.tick(t, q, p, R)
        t += 0.1
        assert t < 100 and not ex.failed
    J0 = ex.jacobian()
    assert rel_err(J0, true_J(Q0)) < 0.15  # 10 deg moves on a curved arm, not exact
    est = make(J0)
    q_goal = Q0 + np.radians([8.0, -6, 5, 7, 10])
    r, q = run_loop(lambda _: est.J, Q0, q_goal, estimator=est)
    assert r['e_pos_m'] < 1e-3 and r['e_rot_rad'] < np.radians(0.5)


def test_exploration_visits_every_joint_out_and_back():
    ex = Exploration(Q0, np.radians(10), STEP, L, n_frames=2, still_s=0.0)
    q, t = Q0.copy(), 0.0
    while not ex.done:
        q = ex.tick(t, q, *fk(q))
        t += 0.1
    dQ, dX = ex.moves()
    assert dQ.shape == (10, 5) and dX.shape == (10, 6)
    expected = np.zeros((10, 5))
    for i in range(5):
        expected[2 * i, i], expected[2 * i + 1, i] = np.radians(10), -np.radians(10)
    np.testing.assert_allclose(dQ, expected, atol=1e-12)


def test_exploration_fails_without_the_marker():
    ex = Exploration(Q0, np.radians(10), STEP, L, n_frames=2, still_s=0.0, timeout_s=1.0)
    q, t = Q0.copy(), 0.0
    for _ in range(100):
        q = ex.tick(t, q, None, None)
        t += 0.1
    assert ex.failed and not ex.done


def test_settle_waits_until_the_joints_stop():
    s = Settle(n_frames=3, still_rad=np.radians(0.2), still_s=0.3, timeout_s=5)
    p, R = fk(Q0)
    t = 0.0
    for k in range(10):  # moving 0.5 deg per frame
        assert s.add(t, Q0 + np.radians(0.5 * k), p, R) is None
        t += 0.01
    q_still = Q0 + np.radians(5)
    got = None
    while got is None:
        got = s.add(t, q_still, p, R)
        t += 0.01
    assert t > 0.09 + 0.3  # only after 0.3 s of no motion
    np.testing.assert_allclose(got[0], q_still)


def test_exploration_refuses_a_joint_that_did_not_move():
    # joint 2 is stuck (at a limit, or stalled): its out move never happens
    ex = Exploration(Q0, np.radians(10), STEP, L, n_frames=2, still_s=0.0)
    q, t = Q0.copy(), 0.0
    while not ex.done:
        goal = ex.tick(t, q, *fk(q))
        q = goal.copy()
        q[1] = Q0[1]
        t += 0.1
    with pytest.raises(ValueError, match='joint 2 moved 0.00 deg'):
        ex.jacobian()


def test_probe_moves_one_joint_out_and_back():
    # the roll probe between legs: wrist roll alone, so 2 moves and nothing on the others
    ex = Exploration(Q0, np.radians(10), STEP, L, n_frames=2, still_s=0.0, joints=[4])
    q, t = Q0.copy(), 0.0
    while not ex.done:
        q = ex.tick(t, q, *fk(q))
        t += 0.1
    dQ, dX = ex.moves()
    assert dQ.shape == (2, 5) and dX.shape == (2, 6)
    np.testing.assert_allclose(dQ[:, :4], 0, atol=1e-12)
    np.testing.assert_allclose(dQ[:, 4], [np.radians(10), -np.radians(10)], atol=1e-12)
    assert ex.short_moves() == []
    with pytest.raises(ValueError, match='all 5 joints'):
        ex.jacobian()  # 2 moves can't give a whole J
    with pytest.raises(ValueError):
        Exploration(Q0, np.radians(10), STEP, L, joints=[5])
