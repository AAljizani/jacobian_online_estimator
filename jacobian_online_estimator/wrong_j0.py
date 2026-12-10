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
Starting Jacobians that are wrong on purpose, for the wrong J0 batch.

Each condition is one mistake someone could really make, applied to the batch's good J0 the
same way every time (nothing random), so a trial can always be rebuilt from the prep file and
the condition name:

- good: the J0 as measured.
- rot_<axis><deg>, for example rot_z60: the task frame turned by deg about the camera's x, y
  or z axis (z is the optical axis), position and rotation rows alike. Like a camera turned
  on its mount, or a hand-eye rotation that is off. The loop still converges below 90 deg,
  more slowly the closer it gets.
- pos_x<scale>, for example pos_x2: the position rows times scale. Like a marker size entered
  wrong, which scales the measured translation but not the rotation.
- scale_x<scale>: the whole J0 times scale.
- flip_<joint>, for example flip_pan: one joint's column with the wrong sign. Like a joint
  whose direction is set backwards. The first moves of that joint go the wrong way until the
  estimator corrects the column.

J is 6x5: rows are camera frame dx (3 position in m, 3 rotation times L), columns are the 5
arm joints.
"""
import re

import numpy as np

JOINTS = {'pan': 0, 'lift': 1, 'elbow': 2, 'wflex': 3, 'roll': 4}


def rotation(axis, deg):
    """3x3 rotation about the camera's x, y or z axis."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    i = 'xyz'.index(axis)
    j, k = (i + 1) % 3, (i + 2) % 3
    R = np.eye(3)
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
    return R


def condition_j0(J0, name):
    """Return the J0 for a condition name (see above). Raises ValueError for an unknown name."""
    J = np.array(J0, dtype=float).reshape(6, 5)
    if name in ('good', 'sequence', 'static_target'):
        return J
    m = re.fullmatch(r'rot_([xyz])(-?\d+(?:\.\d+)?)', name)
    if m:
        R = rotation(m.group(1), float(m.group(2)))
        return np.vstack([R @ J[:3], R @ J[3:]])
    m = re.fullmatch(r'(pos|scale)_x(\d+(?:\.\d+)?)', name)
    if m:
        s = float(m.group(2))
        if s <= 0:
            raise ValueError(f'{name}: the scale has to be above 0')
        if m.group(1) == 'pos':
            J[:3] *= s
        else:
            J *= s
        return J
    m = re.fullmatch(r'flip_(\w+)', name)
    if m and m.group(1) in JOINTS:
        J[:, JOINTS[m.group(1)]] *= -1
        return J
    raise ValueError(f'unknown J0 condition {name!r}')


def stability_margin(J_hat, J_true):
    """
    Smallest real part of the eigenvalues of pinv(J_hat) J_true.

    Linearized, the servo error goes e -> (I - gain J_true pinv(J_hat)) e each step, so with a
    small gain it shrinks only if this is above 0. 1 means J_hat is right.
    """
    ev = np.linalg.eigvals(np.linalg.pinv(np.asarray(J_hat, float)) @ np.asarray(J_true, float))
    return float(ev.real.min())
