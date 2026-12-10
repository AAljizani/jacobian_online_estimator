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
Broyden rank-1 update for estimating the Jacobian while the arm runs.

    J_k = J_(k-1) + alpha * (dx - J_(k-1) dq) dq^T / (dq^T dq)

dq (5) is how much the joints moved and dx (6) is how much the gripper pose moved over the
same time, [dp ; L * dphi] from pose_math.pose_delta. The part in parentheses is the
innovation: what was measured minus what the current estimate predicted.

What the update does: after it, J_k dq = J_(k-1) dq + alpha * innovation. With alpha = 1 the
new estimate explains the last move exactly. Only the part of J that acts along dq changes.
For any direction v at right angles to dq, J_k v = J_(k-1) v, so directions the arm doesn't
move in never get corrected. That is the staleness this project studies (wrist roll most of
all). alpha has to stay between 0 and 2, because the error along dq gets multiplied by
(1 - alpha) every update.

The update divides by dq^T dq, so a tiny dq blows up any noise in dx. The real protection is
the gate in gate.py (update only after the measured joints moved at least delta since the
last update). min_dq_sq here is a second guard so the math never divides by about zero even
if something calls update without the gate.

References: Broyden (1965) for the update, Hosoda and Asada (1994) and Jagersand, Fuentes and
Nelson (1997) for using it to estimate a visual servoing Jacobian online.
"""
import numpy as np


class BroydenEstimator:
    name = 'broyden'

    def __init__(self, initial_jacobian, alpha=1.0, min_dq_sq=1e-10):
        self.J = np.array(initial_jacobian, dtype=float)
        if self.J.ndim != 2:
            raise ValueError('initial_jacobian has to be a 2D matrix')
        if not 0.0 < alpha < 2.0:
            raise ValueError(f'alpha has to be between 0 and 2, got {alpha}')
        self.alpha = float(alpha)
        self.min_dq_sq = float(min_dq_sq)
        self.last_innovation = None
        self.last_nis = None  # Broyden has no noise model, so no NIS

    def _check(self, dq, dx):
        dq = np.asarray(dq, dtype=float).reshape(-1)
        dx = np.asarray(dx, dtype=float).reshape(-1)
        m, n = self.J.shape
        if dq.shape != (n,) or dx.shape != (m,):
            raise ValueError(f'expected dq ({n}) and dx ({m}), got {dq.shape} and {dx.shape}')
        return dq, dx

    def prediction_error(self, dq, dx):
        """Norm of dx - J dq with the current J. Call this before update."""
        dq, dx = self._check(dq, dx)
        return float(np.linalg.norm(dx - self.J @ dq))

    def update(self, dq, dx):
        """Apply one update and return the new J. Returns J unchanged if dq is about zero."""
        dq, dx = self._check(dq, dx)
        self.last_innovation = None
        denom = float(dq @ dq)
        if denom < self.min_dq_sq:
            return self.J
        innovation = dx - self.J @ dq
        self.last_innovation = innovation
        self.J = self.J + self.alpha * np.outer(innovation, dq) / denom
        return self.J
