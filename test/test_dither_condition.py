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

"""Dither condition names: amplitude per joint, the J0 they start from, and bad names."""
from jacobian_online_estimator.dither_condition import (
    dither_amplitude, is_dither, j0_condition, probe_joint)
import numpy as np
import pytest


def test_dither_names():
    a = dither_amplitude('dither_roll1p5')
    np.testing.assert_allclose(a, [0, 0, 0, 0, np.radians(1.5)])
    assert is_dither('dither_roll1p5') and is_dither('dither_elbow2')
    assert j0_condition('dither_roll1p5') == 'good'
    for name in ('good', 'rot_z60', 'sequence'):
        assert not is_dither(name)
        assert not np.any(dither_amplitude(name))
        assert j0_condition(name) == name


def test_dither_limits():
    with pytest.raises(ValueError):
        dither_amplitude('dither_roll0')
    with pytest.raises(ValueError):
        dither_amplitude('dither_roll5')
    # a dot can't go in a trial id, so it isn't a dither name
    assert not is_dither('dither_roll1.5')


def test_probe_names():
    assert probe_joint('probe_roll') == 4 and probe_joint('probe_pan') == 0
    assert j0_condition('probe_roll') == 'good'
    assert not np.any(dither_amplitude('probe_roll'))  # a probe trial has no dither
    for name in ('good', 'rot_z60', 'dither_roll1p5', 'probe_roll2', 'probe'):
        assert probe_joint(name) is None
