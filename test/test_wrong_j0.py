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


"""Wrong J0 conditions: what each one does to J0 and how it shows in the stability margin."""
from jacobian_online_estimator.wrong_j0 import condition_j0, rotation, stability_margin
import numpy as np
import pytest

RNG = np.random.default_rng(3)
J0 = RNG.normal(0, 0.1, (6, 5))


def test_good_is_unchanged_and_a_copy():
    for name in ('good', 'sequence', 'static_target'):
        J = condition_j0(J0, name)
        assert np.array_equal(J, J0)
        J[0, 0] += 1
        assert not np.array_equal(J, J0)


def test_rotation_turns_both_blocks():
    J = condition_j0(J0, 'rot_z60')
    R = rotation('z', 60)
    assert np.allclose(J[:3], R @ J0[:3])
    assert np.allclose(J[3:], R @ J0[3:])
    assert np.allclose(R @ [1, 0, 0], [0.5, np.sqrt(3) / 2, 0])
    assert np.allclose(rotation('x', 90) @ [0, 1, 0], [0, 0, 1])


@pytest.mark.parametrize('deg', [0, 30, 60, 80])
def test_rotation_margin_is_cos(deg):
    assert stability_margin(condition_j0(J0, f'rot_y{deg}'), J0) == pytest.approx(
        np.cos(np.radians(deg)), abs=1e-9)


def test_rotation_past_90_is_unstable():
    assert stability_margin(condition_j0(J0, 'rot_x100'), J0) < 0


def test_position_rows_and_whole_scale():
    J = condition_j0(J0, 'pos_x2')
    assert np.allclose(J[:3], 2 * J0[:3]) and np.allclose(J[3:], J0[3:])
    assert np.allclose(condition_j0(J0, 'scale_x0.5'), 0.5 * J0)
    assert stability_margin(condition_j0(J0, 'scale_x2'), J0) == pytest.approx(0.5)


@pytest.mark.parametrize('joint,col', [('pan', 0), ('lift', 1), ('elbow', 2), ('wflex', 3),
                                       ('roll', 4)])
def test_flip_one_column_is_unstable(joint, col):
    J = condition_j0(J0, f'flip_{joint}')
    assert np.allclose(J[:, col], -J0[:, col])
    others = [c for c in range(5) if c != col]
    assert np.allclose(J[:, others], J0[:, others])
    assert stability_margin(J, J0) == pytest.approx(-1.0)


@pytest.mark.parametrize('name', ['bad', 'rot_w30', 'pos_x0', 'flip_gripper', 'scale_x', ''])
def test_unknown_names_are_refused(name):
    with pytest.raises(ValueError):
        condition_j0(J0, name)
