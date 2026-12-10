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
The two Jacobian estimators and the gate that decides when they update.

Both estimators have the same interface: prediction_error(dq, dx) and update(dq, dx), which
returns the new J (6x5). ModelJacobian has the same interface but takes J from the calibrated
model and never learns, for comparing against them. No ROS in here.
"""
from .broyden import BroydenEstimator
from .gate import GateResult, REASONS, UpdateGate
from .initial import jacobian_from_moves
from .kalman import as_covariance, KalmanJacobianEstimator, per_row
from .model import ModelJacobian

__all__ = ['BroydenEstimator', 'GateResult', 'REASONS', 'UpdateGate', 'jacobian_from_moves',
           'as_covariance', 'KalmanJacobianEstimator', 'per_row', 'ModelJacobian']
