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
from jacobian_online_estimator.kinematics import Arm, JOINTS, rpy_matrix
from jacobian_online_estimator.pose_math import rotvec_from_matrix
import numpy as np
import pytest

ARM = Arm()


def random_q(rng):
    lo, hi = np.array(ARM.limits).T
    return rng.uniform(lo, hi)


def test_urdf_chain():
    assert len(ARM.origins) == len(JOINTS) == 5
    assert ARM.tip == 'gripper_link'


def test_rpy_matches_scipy():
    Rotation = pytest.importorskip('scipy.spatial.transform').Rotation
    rng = np.random.default_rng(1)
    for _ in range(20):
        rpy = rng.uniform(-np.pi, np.pi, 3)
        assert np.allclose(rpy_matrix(*rpy), Rotation.from_euler('xyz', rpy).as_matrix())


def test_zero_pose_is_the_product_of_the_origins():
    T = np.eye(4)
    for orig in ARM.origins:
        T = T @ orig
    assert np.allclose(ARM.fk(np.zeros(5)), T)


def test_offsets_add_to_the_joint_angles():
    rng = np.random.default_rng(2)
    q, off = random_q(rng), rng.normal(0, 0.05, 5)
    assert np.allclose(ARM.fk(q, off), ARM.fk(q + off))


def test_fk_matches_kdl():
    kdl = pytest.importorskip('PyKDL')
    chain = kdl.Chain()
    for orig in ARM.origins:
        R, p = orig[:3, :3], orig[:3, 3]
        frame = kdl.Frame(kdl.Rotation(*R.reshape(-1)), kdl.Vector(*p))
        chain.addSegment(kdl.Segment(kdl.Joint(kdl.Joint.Fixed), frame))
        chain.addSegment(kdl.Segment(kdl.Joint(kdl.Joint.RotZ), kdl.Frame()))
    solver = kdl.ChainFkSolverPos_recursive(chain)
    jac_solver = kdl.ChainJntToJacSolver(chain)
    rng = np.random.default_rng(3)
    for _ in range(10):
        q = random_q(rng)
        jq = kdl.JntArray(5)
        for i, v in enumerate(q):
            jq[i] = v
        f = kdl.Frame()
        solver.JntToCart(jq, f)
        T = np.eye(4)
        T[:3, :3] = [[f.M[r, c] for c in range(3)] for r in range(3)]
        T[:3, 3] = [f.p[i] for i in range(3)]
        assert np.allclose(ARM.fk(q), T, atol=1e-9)
        Jk = kdl.Jacobian(5)
        jac_solver.JntToJac(jq, Jk)
        Jk = np.array([[Jk[r, c] for c in range(5)] for r in range(6)])
        assert np.allclose(ARM.jacobian(q), Jk, atol=1e-9)


def test_jacobian_matches_finite_differences():
    rng = np.random.default_rng(4)
    point = np.array([0.01, -0.02, 0.03])
    h = 1e-6
    for _ in range(5):
        q = random_q(rng)
        T0 = ARM.fk(q)
        p0 = (T0 @ np.append(point, 1))[:3]
        J = ARM.jacobian(q, point)
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = h
            T1 = ARM.fk(q + dq)
            assert np.allclose(((T1 @ np.append(point, 1))[:3] - p0) / h, J[:3, i], atol=1e-5)
            w = rotvec_from_matrix(T1[:3, :3] @ T0[:3, :3].T) / h
            assert np.allclose(w, J[3:, i], atol=1e-5)
