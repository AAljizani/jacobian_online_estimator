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
Tests on the made up arm with deadband, encoder steps, backlash and camera noise.

The estimators, test moves and controller run on fake_hardware.py, with no ROS and simulated
time.

These check behavior the ideal arm can't show: steps smaller than the deadband never move a
joint with the plain goal = q + dq but add up with integrate, integrate and deadband_comp reach
the target, bigger test moves give a better J0 once there is play and deadband, and NIS shows
when R is far too small. analysis/fake_arm_study.py prints the numbers behind these.
"""
from arm_model import fk, L, Q0, rel_err, true_J
from fake_hardware import COUNT, DEADBAND, QuirkyArm
from jacobian_online_estimator.control import control_step, next_goal
from jacobian_online_estimator.estimators import (BroydenEstimator, KalmanJacobianEstimator,
                                                  UpdateGate)
from jacobian_online_estimator.exploration import Exploration
from jacobian_online_estimator.pose_math import pose_error
import numpy as np
import pytest

STEP = np.radians([2.0] * 5)
DT = 0.01  # camera frame, the controller runs every 10 frames (10 Hz)
# R from the at rest noise (sqrt(2) times the std, see params.yaml), with L applied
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
    assert not ex.failed, ex.failed
    return ex.jacobian()


def servo(kind, mode, gain, seed, seconds=10.0):
    """Test moves, then servo to a pose the arm has been at. Returns final true error."""
    arm = QuirkyArm(Q0, np.random.default_rng(seed))
    J0 = explore(arm, 10)
    est = (BroydenEstimator(J0) if kind == 'broyden'
           else KalmanJacobianEstimator(J0, 1e-2, 1e-5, R_REST * 1e3))
    gate = UpdateGate(np.radians(1.5), L)
    p_goal, R_goal = fk(Q0 + OFFSET)
    goal, reached = None, False
    for k in range(int(seconds / DT)):
        p, R = arm.camera_pose()
        q = arm.measured_q()
        r = gate.step(q, p, R, (1,))
        if r.fired:
            est.update(r.dq, r.dx)
        if k % 10 == 0 and not reached:
            c = control_step(est.J, p, R, p_goal, R_goal, L, gain, STEP, 0.02, 0.02)
            if c['e_pos_m'] <= 0.005 and c['e_rot_rad'] <= np.radians(3):
                reached = True
            else:
                goal = next_goal(mode, q, c['dq_cmd'], goal, np.radians(5), DEADBAND)
                arm.command(goal)
        arm.step(DT)
    p, R = arm.true_pose()
    e = pose_error(p, R, p_goal, R_goal, L)
    return 1000 * np.linalg.norm(e[:3]), np.degrees(np.linalg.norm(e[3:]) / L), reached


# the model itself

def test_quirky_arm_has_deadband_steps_and_backlash():
    arm = QuirkyArm(Q0, np.random.default_rng(0))
    arm.command(Q0 + 2 * COUNT)  # inside the deadband of every joint: nothing moves
    for _ in range(50):
        arm.step(DT)
    np.testing.assert_allclose(arm.shaft, Q0)
    arm.command(Q0 + np.radians(3))  # outside: moves, stops up to the deadband short
    for _ in range(100):
        arm.step(DT)
    short = Q0 + np.radians(3) - arm.shaft
    assert np.all(short >= 0) and np.all(short <= DEADBAND + 1e-12)
    q = arm.measured_q()
    np.testing.assert_allclose(q / COUNT, np.round(q / COUNT), atol=1e-9)
    # the link lags the shaft by half the play after moving up, the other way after moving down
    np.testing.assert_allclose(arm.shaft - arm.link, arm.backlash / 2, atol=1e-12)


# command modes

def test_next_goal_modes():
    q, dq = np.zeros(5), np.radians([0.5, -0.5, 0.01, 0, 3])
    np.testing.assert_allclose(next_goal('measured', q, dq, None, 0.1, DEADBAND), dq)
    g = next_goal('integrate', q, dq, np.radians([0.6, 0, 0, 0, 4]), np.radians(5), DEADBAND)
    np.testing.assert_allclose(g, np.radians([1.1, -0.5, 0.01, 0, 5]))  # last one kept at 5
    g = next_goal('deadband_comp', q, dq, None, 0.1, DEADBAND)
    # joints 3 and 4 asked for less than a tenth of the deadband get no compensation
    np.testing.assert_allclose(g, dq + np.array([1, -1, 0, 0, 1]) * DEADBAND)
    with pytest.raises(ValueError):
        next_goal('other', q, dq, None, 0.1, DEADBAND)


def test_small_steps_never_move_a_joint_with_the_plain_goal():
    # near the target the controller asks for steps under the deadband. With goal = q + dq
    # each one is inside the deadband and nothing moves. integrate keeps adding them up.
    small = 0.8 * DEADBAND  # per tick, every joint
    moved = {}
    for mode in ('measured', 'integrate'):
        arm = QuirkyArm(Q0, np.random.default_rng(0))
        goal = None
        for _ in range(10):
            goal = next_goal(mode, arm.measured_q(), small, goal, np.radians(5), DEADBAND)
            arm.command(goal)
            for _ in range(10):
                arm.step(DT)
        moved[mode] = arm.shaft - Q0
    np.testing.assert_allclose(moved['measured'], 0.0)
    assert np.all(moved['integrate'] > 5 * DEADBAND)


@pytest.mark.parametrize('kind', ['broyden', 'kalman'])
@pytest.mark.parametrize('mode', ['integrate', 'deadband_comp'])
def test_integrate_and_deadband_comp_reach_the_target(kind, mode):
    e_mm, e_deg, reached = servo(kind, mode, 0.2, 0)
    assert reached and e_mm < 6.0 and e_deg < 3.5  # tolerance plus camera noise


# estimators with quirks

def test_bigger_test_moves_give_a_better_start_with_quirks():
    errs = {deg: rel_err(explore(QuirkyArm(Q0, np.random.default_rng(1)), deg), true_J(Q0))
            for deg in (4, 10)}
    assert errs[10] < errs[4]


def nis_mean(r_scale, seed=0, frames=4000):
    rng = np.random.default_rng(seed)
    arm = QuirkyArm(Q0, rng)
    est = KalmanJacobianEstimator(true_J(Q0) * (1 + rng.normal(0, 0.1, (6, 5))), 1e-2, 1e-5,
                                  R_REST * r_scale)
    gate = UpdateGate(np.radians(1.5), L)
    amp, phase = np.radians(6), rng.uniform(0, 2 * np.pi, 5)
    w = np.radians(3.0) / amp  # slow sine, 3 deg/s at most
    nis = []
    for k in range(frames):
        if k % 10 == 0:
            arm.command(Q0 + amp * np.sin(w * k * DT + phase))
        arm.step(DT)
        r = gate.step(arm.measured_q(), *arm.camera_pose(), (1,))
        if r.fired:
            est.update(r.dq, r.dx)
            nis.append(est.last_nis)
    return np.mean(nis)


def test_nis_shows_the_at_rest_R_is_far_too_small_with_quirks():
    # at rest noise leaves out backlash, stick-slip and J changing over a move
    assert nis_mean(1.0) > 50
    assert nis_mean(1e4) < 6
