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

"""ModelJacobian: J from the calibrated model, prediction at the middle of a move."""
from jacobian_online_estimator.calibrated_model import CalibratedModel
from jacobian_online_estimator.estimators import ModelJacobian
from jacobian_online_estimator.kinematics import transform
from jacobian_online_estimator.pose_math import matrix_from_rotvec, rotvec_from_matrix
import numpy as np

MODEL = CalibratedModel(transform(matrix_from_rotvec([1.2, -1.1, 1.3]), [0.02, 0.2, 0.58]),
                        {1: transform(matrix_from_rotvec([2.0, 0.3, -0.4]), [0.01, 0.0, -0.12])},
                        np.radians([0, 0.4, -7.0, -1.2, 0]), 0.05)
Q0 = np.radians([3.6, -92.0, 78.0, 33.0, 3.6])


def dx_of(q_a, q_b):
    Ta, Tb = MODEL.marker_pose(q_a), MODEL.marker_pose(q_b)
    return np.r_[Tb[:3, 3] - Ta[:3, 3], 0.05 * rotvec_from_matrix(Tb[:3, :3] @ Ta[:3, :3].T)]


def test_starts_at_the_given_J_then_follows_q():
    J0 = np.ones((6, 5))
    m = ModelJacobian(MODEL, J0)
    assert np.array_equal(m.J, J0)
    assert np.array_equal(m.set_q(Q0), MODEL.jacobian(Q0))


def test_update_never_changes_J():
    m = ModelJacobian(MODEL, MODEL.jacobian(Q0))
    J = m.J.copy()
    dq = np.radians([2, -1, 1, 0.5, 3])
    m.update(dq, np.ones(6), Q0 + dq)
    assert np.array_equal(m.J, J)
    assert m.last_nis is None and m.last_innovation.shape == (6,)


def test_midpoint_prediction_beats_the_end_point():
    dq = np.radians([3, -2, 2, 1, 4])
    dx = dx_of(Q0, Q0 + dq)
    m = ModelJacobian(MODEL, MODEL.jacobian(Q0 + dq))
    mid = m.prediction_error(dq, dx, Q0 + dq)
    end = m.prediction_error(dq, dx)
    assert mid < end and mid < 0.01 * np.linalg.norm(dx)
    m.update(dq, dx, Q0 + dq)
    assert np.isclose(np.linalg.norm(m.last_innovation), mid)
