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
Kalman filter for estimating the Jacobian while the arm runs.

The state theta is J flattened row by row. For our 6x5 J that is 30 values: theta[0:5] is
row 1 (x), theta[5:10] is row 2 (y), and so on down to theta[25:30], row 6 (L times rotation
about z). The model is that J does a slow random walk (it changes as the arm moves to a new
pose and as the servos warm up), and every accepted move gives a noisy look at J dq:

    theta_k = theta_(k-1) + w,   w ~ N(0, Q)        (30x30)
    dx_k    = H_k theta_k + v,   v ~ N(0, R)        (6x6)
    H_k     = I_6 kron dq_k^T                       (6x30), so H theta = J dq

One update:
    P_minus = P + Q
    S = H P_minus H^T + R
    K = P_minus H^T S^-1
    theta = theta + K (dx - H theta)
    P = (I - K H) P_minus (I - K H)^T + K R K^T,  then P = (P + P^T) / 2

The P update is the Joseph form. For the optimal K it is the same as (I - K H) P_minus, but
it keeps P symmetric and positive definite when rounding error builds up over thousands of
updates. Leite, Araujo and Martins (2023) use it for the same kind of filter.

How it relates to Broyden: with P_minus = I and R = 0, H H^T = (dq^T dq) I_6, so
K = H^T / (dq^T dq) and the update is exactly Broyden with alpha = 1. Broyden is the special
case with no record of how sure it is and no noise model. test_estimators.py checks this.

Checking Q and R against the data: before each update the filter predicts how big the
innovation nu = dx - J dq should be, with covariance S. The normalized innovation squared
    NIS = nu^T S^-1 nu
has a chi-square distribution with 6 degrees of freedom if Q and R fit the data, so its
average should be about 6 (Bar-Shalom and Fortmann 1988). A much bigger average means the
filter is too sure of itself (Q or R too small), a much smaller one means it is too unsure.
update() keeps the last innovation and NIS in last_innovation and last_nis. The gate drops
some frames, which changes the distribution a little, so this is a check, not an exact test.

What P does that Broyden can't: P keeps track of how unsure the filter is about each entry.
The parts of J the arm doesn't move along don't get corrected (same as Broyden), but their
P keeps growing by Q every update, so the next time the arm does move that way the filter
trusts the new measurement more. The flip side is that a direction that sat still for a long
time has a big P, so a small noisy move along it gets a big gain. That is why the gate on
measured dq matters for this filter too.

Reference for the Kalman filter on Jacobian entries: Qian and Su (2002). Piepmeier,
McMurray and Lipkin (2004) use recursive least squares with a forgetting factor instead,
which test_estimators.py shows is the same filter with R = I and P_minus = P / lambda.
"""
import numpy as np


def as_covariance(value, size, name):
    """
    Turn a number, a list of variances, or a full matrix into a size x size covariance.

    A number means that variance on every entry, a list means a diagonal.
    """
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        out = float(a) * np.eye(size)
    elif a.shape == (size,):
        out = np.diag(a)
    elif a.shape == (size, size):
        out = a.copy()
    else:
        raise ValueError(f'{name} has to be a number, {size} values, or {size}x{size}, '
                         f'got shape {a.shape}')
    if not np.allclose(out, out.T) or np.min(np.linalg.eigvalsh(out)) < 0:
        raise ValueError(f'{name} has to be symmetric and not negative')
    return out


def per_row(values, n_cols):
    """
    Variances for theta from one value per row of J (row-major order).

    For our 6x5 J, per_row([a, a, a, b, b, b], 5) gives 30 values: a for the 15 position
    entries and b for the 15 rotation entries.
    """
    return np.repeat(np.asarray(values, dtype=float), n_cols)


class KalmanJacobianEstimator:
    name = 'kalman'

    def __init__(self, initial_jacobian, P0, Q, R, min_dq_sq=1e-10):
        self.J = np.array(initial_jacobian, dtype=float)
        if self.J.ndim != 2:
            raise ValueError('initial_jacobian has to be a 2D matrix')
        m, n = self.J.shape
        self.P = as_covariance(P0, m * n, 'P0')
        self.Q = as_covariance(Q, m * n, 'Q')
        self.R = as_covariance(R, m, 'R')
        self.min_dq_sq = float(min_dq_sq)
        self.last_innovation = None
        self.last_nis = None

    @property
    def theta(self):
        return self.J.reshape(-1)  # row by row (numpy's default C order)

    def _check(self, dq, dx):
        dq = np.asarray(dq, dtype=float).reshape(-1)
        dx = np.asarray(dx, dtype=float).reshape(-1)
        m, n = self.J.shape
        if dq.shape != (n,) or dx.shape != (m,):
            raise ValueError(f'expected dq ({n}) and dx ({m}), got {dq.shape} and {dx.shape}')
        return dq, dx

    def measurement_matrix(self, dq):
        m = self.J.shape[0]
        return np.kron(np.eye(m), np.asarray(dq, dtype=float).reshape(1, -1))

    def prediction_error(self, dq, dx):
        """Norm of dx - J dq with the current J. Call this before update."""
        dq, dx = self._check(dq, dx)
        return float(np.linalg.norm(dx - self.J @ dq))

    def update(self, dq, dx):
        """Predict then correct with one move. Returns the new J (unchanged if dq is about 0)."""
        dq, dx = self._check(dq, dx)
        self.last_innovation = self.last_nis = None
        if float(dq @ dq) < self.min_dq_sq:
            return self.J
        H = self.measurement_matrix(dq)
        P_minus = self.P + self.Q
        S = H @ P_minus @ H.T + self.R
        nu = dx - H @ self.theta
        # K = P_minus H^T S^-1, solved instead of inverting S
        K = np.linalg.solve(S, H @ P_minus).T
        self.last_innovation = nu
        self.last_nis = float(nu @ np.linalg.solve(S, nu))
        theta = self.theta + K @ nu
        A = np.eye(len(theta)) - K @ H
        P = A @ P_minus @ A.T + K @ self.R @ K.T
        self.P = (P + P.T) / 2
        self.J = theta.reshape(self.J.shape)
        return self.J
