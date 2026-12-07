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


"""The calibrated model: J against finite differences, the URDF it writes, save and load."""
from jacobian_online_estimator.calibrated_model import (CalibratedModel, fixed_joint,
                                                        rpy_from_matrix)
from jacobian_online_estimator.kinematics import Arm, rpy_matrix, transform
from jacobian_online_estimator.pose_math import matrix_from_rotvec, rotvec_from_matrix
import numpy as np
import pytest
import yaml

RNG = np.random.default_rng(11)


def random_pose(scale=0.3):
    return transform(matrix_from_rotvec(RNG.normal(0, 1.5, 3)), RNG.normal(0, scale, 3))


def make_model():
    Y = {1: random_pose(0.1), 7: random_pose(0.1)}
    return CalibratedModel(random_pose(), Y, np.radians([1.0, 0.4, -7.0, -1.2, 2.0]), 0.05)


def random_q(arm, n):
    lo = np.array([lim[0] for lim in arm.limits])
    hi = np.array([lim[1] for lim in arm.limits])
    return lo + (hi - lo) * RNG.random((n, 5))


def test_rpy_round_trip_including_pitch_90():
    special = [[0.3, np.pi / 2, -0.2], [1.0, -np.pi / 2, 0.5]]
    for rpy in list(RNG.uniform(-3, 3, (50, 3))) + special:
        R = rpy_matrix(*rpy)
        assert np.allclose(rpy_matrix(*rpy_from_matrix(R)), R, atol=1e-12)


def test_jacobian_matches_finite_differences():
    m = make_model()
    h = 1e-6
    for q in random_q(m.arm, 10):
        for marker in (1, 7):
            T0 = m.marker_pose(q, marker)
            J = np.zeros((6, 5))
            for i in range(5):
                dq = np.zeros(5)
                dq[i] = h
                Tp, Tm = m.marker_pose(q + dq, marker), m.marker_pose(q - dq, marker)
                J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
                J[3:, i] = m.L * (rotvec_from_matrix(Tp[:3, :3] @ T0[:3, :3].T)
                                  - rotvec_from_matrix(Tm[:3, :3] @ T0[:3, :3].T)) / (2 * h)
            assert np.allclose(m.jacobian(q, marker), J, atol=1e-8)


def test_base_jacobian_is_the_arm_jacobian_with_offsets():
    m = make_model()
    q = random_q(m.arm, 1)[0]
    J = Arm().jacobian(q, point=m.Y[1][:3, 3], offsets=m.offsets)
    assert np.array_equal(m.base_jacobian(q), J)


def test_written_urdf_matches_the_model(tmp_path):
    m = make_model()
    path = str(tmp_path / 'calibrated.urdf')
    m.write_urdf(path, comment='test')
    back = Arm(path)
    assert back.limits == m.arm.limits
    cam = np.linalg.inv(fixed_joint(path, 'camera'))
    for q in random_q(m.arm, 20):
        T = back.fk(q)
        assert np.allclose(T, m.arm.fk(q, m.offsets), atol=1e-12)
        for k in (1, 7):
            assert np.allclose(cam @ T @ fixed_joint(path, f'marker_{k}'), m.marker_pose(q, k),
                               atol=1e-12)
        assert np.allclose(back.jacobian(q, point=m.Y[1][:3, 3]), m.base_jacobian(q),
                           atol=1e-12)


def test_urdf_comment_cannot_break_the_xml(tmp_path):
    with pytest.raises(ValueError):
        make_model().write_urdf(str(tmp_path / 'x.urdf'), comment='a -- b')


def test_save_and_load(tmp_path):
    m = make_model()
    path = str(tmp_path / 'model.yaml')
    m.save(path, header='line one\nline two', extra={'name': 'test'})
    with open(path) as f:
        assert f.readline() == '# line one\n'
    back = CalibratedModel.load(path)
    assert sorted(back.Y) == [1, 7]
    assert np.array_equal(back.offsets, m.offsets)
    for q in random_q(m.arm, 5):
        # X and Y are saved to 9 decimals
        assert np.allclose(back.jacobian(q, 7), m.jacobian(q, 7), atol=1e-8)


def test_load_refuses_other_joints(tmp_path):
    m = make_model()
    d = m.to_dict()
    d['joints'] = d['joints'][::-1]
    path = str(tmp_path / 'model.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(d, f)
    with pytest.raises(ValueError):
        CalibratedModel.load(path)


def test_from_solution_reads_degrees(tmp_path):
    m = make_model()
    sol = {'X_camera_from_base': m.X.tolist(),
           'Y_gripper_link_to_marker': {k: v.tolist() for k, v in m.Y.items()},
           'offsets_deg': np.degrees(m.offsets).tolist(), 'rotation_length_m': 0.05}
    path = str(tmp_path / 'solution.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(sol, f)
    back = CalibratedModel.from_solution(path)
    assert np.allclose(back.offsets, m.offsets, atol=1e-15)
    assert np.array_equal(back.X, m.X)
