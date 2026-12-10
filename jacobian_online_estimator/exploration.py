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
Test moves for the starting Jacobian, and holding still to read a pose. No ROS in here.

Each joint in turn goes out by step_rad and back, one joint at a time:
    rest, joint 1 out, rest, joint 2 out, rest, ... joint 5 out, rest
At every stop the arm waits until the joints have settled, then the measured joints and the
gripper pose are averaged over a number of frames. Each out move and each back move is one
row of dQ and dX (so 10 rows), all from measured values, and J0 comes from
estimators.jacobian_from_moves. Going out and back also shows how much the back move differs
from the out move, which is backlash and stick-slip showing up in the data.

The September sim found 10 degree test moves gave a much better start than 4 degree ones.

joints picks which joints move (all 5 by default). The roll probe between legs (2026-12-08)
uses only wrist roll: rest, roll out, rest, so 2 moves. Roll barely moves the gripper while
servoing (its part of each update is under the camera noise), but a 10 deg roll move on its
own, read at rest, gives its column of J to within about 0.06 to 0.11 of the model.
"""
import numpy as np

from .board_calibration import average_rotation
from .control import ramp
from .estimators import jacobian_from_moves
from .pose_math import pose_delta


class Settle:
    """Wait for the joints to stop, then average q and the pose over n frames."""

    def __init__(self, n_frames, still_rad, still_s, timeout_s):
        self.n, self.still_rad = n_frames, still_rad
        self.still_s, self.timeout = still_s, timeout_s
        self.reset(None)

    def reset(self, t):
        self.t0, self.ref, self.ref_t, self.frames = t, None, None, []

    def add(self, t, q, p, R):
        """Feed one frame (p None if no marker). Returns (q, p, R) averages when done."""
        if self.t0 is None:
            self.t0 = t
        q = np.asarray(q, dtype=float)
        if self.ref is None or np.max(np.abs(q - self.ref)) > self.still_rad:
            # still moving: restart the clock and throw away frames collected so far
            self.ref, self.ref_t, self.frames = q, t, []
            return None
        if t - self.ref_t < self.still_s or p is None:
            return None
        self.frames.append((q, np.asarray(p, dtype=float), np.asarray(R, dtype=float)))
        if len(self.frames) < self.n:
            return None
        qs, ps, Rs = zip(*self.frames)
        return np.mean(qs, axis=0), np.mean(ps, axis=0), average_rotation(np.array(Rs))

    def timed_out(self, t):
        return self.t0 is not None and t - self.t0 > self.timeout


class Exploration:
    """
    Runs the test moves. Call tick() every control step.

    tick() returns the joint goal to send (5) and keeps the averaged stops. done is True when
    the last stop is in, failed holds a reason if a stop timed out.
    """

    def __init__(self, q_rest, step_rad, max_step, L, n_frames=20, still_rad=np.radians(0.2),
                 still_s=0.3, timeout_s=5.0, signs=None, joints=None):
        self.q_rest = np.asarray(q_rest, dtype=float)
        signs = np.ones(5) if signs is None else np.asarray(signs, dtype=float)
        steps = np.broadcast_to(np.asarray(step_rad, dtype=float), (5,)) * signs
        self.joints = list(range(5)) if joints is None else [int(i) for i in joints]
        if not self.joints or any(i < 0 or i > 4 for i in self.joints):
            raise ValueError(f'joints has to be a list of joint indices 0 to 4, got {joints}')
        self.targets = [self.q_rest]
        for i in self.joints:
            out = self.q_rest.copy()
            out[i] += steps[i]
            self.targets += [out, self.q_rest]
        self.steps = steps
        self.max_step, self.L = max_step, L
        self.settle = Settle(n_frames, still_rad, still_s, timeout_s)
        self.stops = []
        self.k = 0
        self.goal = self.q_rest.copy()
        self.done, self.failed = False, None

    def tick(self, t, q, p, R):
        if self.done or self.failed:
            return self.goal
        target = self.targets[self.k]
        self.goal = ramp(self.goal, target, self.max_step)
        if not np.allclose(self.goal, target):
            self.settle.reset(t)
            return self.goal
        got = self.settle.add(t, q, p, R)
        if got is not None:
            self.stops.append(got)
            self.k += 1
            self.settle.reset(t)
            if self.k == len(self.targets):
                self.done = True
        elif self.settle.timed_out(t):
            self.failed = (f'stop {self.k} of {len(self.targets)} did not settle with the '
                           f'marker in view within {self.settle.timeout} s')
        return self.goal

    def moves(self):
        """Return dQ (N x 5) and dX (N x 6) between consecutive stops, all measured."""
        dQ, dX = [], []
        for (q0, p0, R0), (q1, p1, R1) in zip(self.stops, self.stops[1:]):
            dQ.append(q1 - q0)
            dX.append(pose_delta(p0, R0, p1, R1, self.L))
        return np.array(dQ), np.array(dX)

    def short_moves(self, min_fraction=0.5):
        """Joints whose out move was under min_fraction of the step or the wrong way."""
        dQ, _ = self.moves()
        short = []
        for k, i in enumerate(self.joints):
            moved = dQ[2 * k, i]
            if abs(moved) < min_fraction * abs(self.steps[i]) or np.sign(moved) != np.sign(
                    self.steps[i]):
                short.append(f'joint {i + 1} moved {np.degrees(moved):.2f} deg of '
                             f'{np.degrees(self.steps[i]):.2f}')
        return short

    def jacobian(self, min_fraction=0.5):
        """
        J0 from the moves.

        Raises ValueError if a joint's out move was less than min_fraction of the step asked
        for, for example because the joint is at its limit (the joint interface keeps goals
        inside the calibrated range) or stalled under load. A column of J from a move that
        small would be mostly noise.
        """
        if self.joints != list(range(5)):
            raise ValueError('a Jacobian needs test moves on all 5 joints')
        dQ, dX = self.moves()
        short = self.short_moves(min_fraction)
        if short:
            raise ValueError('test move too small: ' + ', '.join(short)
                             + '. Start from a pose further from the joint limits')
        return jacobian_from_moves(dQ, dX)
