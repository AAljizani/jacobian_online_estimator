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
J from the calibrated model instead of an estimate (option 3, DECISIONS.md 2026-12-06).

It has the same interface as the two estimators so the node can run it in their place, but it
never learns. J is the model J (calibrated_model.CalibratedModel.jacobian) at the joint
angles it is given. update() only records the innovation. The prediction error for a gated
move uses the model J at the middle of the move, q - dq / 2, so it measures how well the
model predicts the real motion. No ROS in here.
"""
import numpy as np


class ModelJacobian:
    """The model J at the current joint angles, never updated from the camera."""

    def __init__(self, model, initial_jacobian, marker=1):
        self.model = model
        self.marker = marker
        self.J = np.array(initial_jacobian, dtype=float).reshape(6, 5)
        self.last_innovation = None
        self.last_nis = None  # no noise model, so no NIS

    def at(self, q):
        """Return the model J (6x5) at joint angles q (rad)."""
        return self.model.jacobian(np.asarray(q, dtype=float), self.marker)

    def set_q(self, q):
        """Move J to the model J at q and return it."""
        self.J = self.at(q)
        return self.J

    def prediction_error(self, dq, dx, q=None):
        """Return norm(dx - J dq), with J at the middle of the move if q (the end) is given."""
        dq, dx = np.asarray(dq, dtype=float), np.asarray(dx, dtype=float)
        J = self.J if q is None else self.at(np.asarray(q, dtype=float) - dq / 2)
        return float(np.linalg.norm(dx - J @ dq))

    def update(self, dq, dx, q=None):
        """Record the innovation (with J as in prediction_error) and return J unchanged."""
        dq, dx = np.asarray(dq, dtype=float), np.asarray(dx, dtype=float)
        J = self.J if q is None else self.at(np.asarray(q, dtype=float) - dq / 2)
        self.last_innovation = dx - J @ dq
        return self.J
