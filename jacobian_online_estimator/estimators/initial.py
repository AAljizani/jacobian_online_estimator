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
The starting Jacobian, from a few test moves.

Before closed loop control starts, each joint is moved a little (out and back, or one joint at
a time) and the measured joint change and pose change are recorded for every move. With N
moves, dQ is N x 5 and dX is N x 6, and J0 is the least squares fit of dX = dQ J^T. With 5
moves, one per joint, that is just each column of J being the pose change divided by the joint
change. This is the same idea as Jagersand, Fuentes and Nelson (1997), who start from test
moves instead of a model. In the September sim, 10 degree test moves gave a much better start
than 4 degree ones (initial error 62% instead of 128%).
"""
import numpy as np


def jacobian_from_moves(dQ, dX):
    """
    Least squares J (6x5) from N moves: dQ is N x 5 (rad), dX is N x 6.

    Raises ValueError if the moves don't cover all the joints (dQ has rank under 5), because
    then some columns of J can't be found from them.
    """
    dQ = np.asarray(dQ, dtype=float)
    dX = np.asarray(dX, dtype=float)
    if dQ.ndim != 2 or dX.ndim != 2 or dQ.shape[0] != dX.shape[0]:
        raise ValueError(f'dQ and dX need one row per move, got {dQ.shape} and {dX.shape}')
    rank = np.linalg.matrix_rank(dQ)
    if rank < dQ.shape[1]:
        raise ValueError(f'the moves only cover {rank} of {dQ.shape[1]} joint directions')
    sol, *_ = np.linalg.lstsq(dQ, dX, rcond=None)
    return sol.T
