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
Deciding when the estimator is allowed to update, and what dq and dx it gets.

Both estimators learn from pairs (dq, dx). The gate keeps an anchor: the measured joints and
the gripper pose at the last accepted update. Every new sample is compared to the anchor, not
to the sample before it. That way slow motion adds up until it is big enough, instead of every
small step failing the check on its own (the September sim fix, see DECISIONS.md 2026-09-28).
dq and dx always span the same two moments, the anchor and now.

A sample is one camera frame matched with the joint angles at that frame's capture time. For
each sample the gate gives one reason (logged every step):

    none           the update fired, the anchor moves to this sample
    start          first good sample, it becomes the anchor
    no_marker      no gripper pose in this frame, the anchor stays
    bad_marker     reprojection error or pose ambiguity over the limit, the anchor stays
    source_switch  the pose came from a different set of marker IDs than the anchor's, so
                   the two poses may have a small offset between them. The anchor moves here
    pose_jump      the pose moved more than max_jump from the last good sample (a single
                   marker flipping, for example). The anchor moves here so no update spans
                   the jump
    below_gate     the measured joints have not moved delta from the anchor yet
    no_joints      set by the node through skip(): no joint states around the frame's
                   capture time to match it with. The anchor stays
    probing        the controller is doing a roll probe (2026-12-08). The gate is held, so
                   no update spans the probe move. The first good frame after the probe
                   becomes the new anchor, also with this reason
    probe          not given by the gate: the node logs each of the probe's two moves with
                   this reason when it feeds them to the estimator (read at rest, averaged)

The two probe reasons are at the end of REASONS so the reason index of older logs stays the
same.

Measured joints, never commanded ones: with deadband and stick-slip a commanded move may not
happen at all, and the estimator would learn from camera noise.
"""
from dataclasses import dataclass

import numpy as np

from ..pose_math import pose_delta, rotvec_from_matrix

REASONS = ('none', 'start', 'no_marker', 'bad_marker', 'source_switch', 'pose_jump',
           'below_gate', 'no_joints', 'probing', 'probe')


@dataclass
class GateResult:
    fired: bool
    reason: str
    dq: np.ndarray = None       # (5) rad, measured, anchor to now
    dx: np.ndarray = None       # (6) [m ; L * rad], anchor to now
    dq_norm: float = 0.0        # norm of measured dq from the anchor, rad


class UpdateGate:
    def __init__(self, delta, L, max_reproj_px=None, max_ambiguity=None,
                 max_jump_m=None, max_jump_rad=None):
        """
        Set up the gate.

        delta: smallest norm of measured dq (rad) that lets an update through.
        L: length (m) that rotation is multiplied by in dx, same as everywhere else.
        The other limits are off when None.
        """
        self.delta = float(delta)
        self.L = float(L)
        self.max_reproj_px = max_reproj_px
        self.max_ambiguity = max_ambiguity
        self.max_jump_m = max_jump_m
        self.max_jump_rad = max_jump_rad
        self.anchor = None   # (q, p, R, source)
        self.last = None     # (p, R) of the last good sample
        self.counts = dict.fromkeys(REASONS, 0)
        self.held = False       # True while the controller probes
        self.reanchor = False   # True after a probe until the next good frame

    def reset(self):
        self.anchor = None
        self.last = None
        self.held = self.reanchor = False

    def hold(self):
        """Stop firing while the controller probes. The anchor stays where it was."""
        self.held, self.reanchor = True, False

    def release(self):
        """End a hold. The next good frame becomes the anchor (not counted as a start)."""
        if self.held:
            self.held, self.reanchor = False, True

    def skip(self, reason):
        """Count a frame that was skipped before reaching the gate. The anchor stays."""
        if reason not in REASONS or reason == 'none':
            raise ValueError(f'not a skip reason: {reason}')
        return self._result(reason)

    def _result(self, reason, **kw):
        self.counts[reason] += 1
        return GateResult(fired=reason == 'none', reason=reason, **kw)

    def step(self, q, p=None, R=None, source=None, reproj_px=None, ambiguity=None):
        """
        Check one sample.

        q: measured joints (5, rad) at the frame's capture time.
        p, R: gripper position (3, m) and rotation (3x3), or None if no pose this frame.
        source: something that says which markers the pose came from (a tuple of IDs).
        """
        q = np.asarray(q, dtype=float).reshape(-1)
        if p is None or R is None:
            return self._result('no_marker')
        p = np.asarray(p, dtype=float).reshape(3)
        R = np.asarray(R, dtype=float).reshape(3, 3)
        if ((self.max_reproj_px is not None and reproj_px is not None
             and reproj_px > self.max_reproj_px)
                or (self.max_ambiguity is not None and ambiguity is not None
                    and ambiguity > self.max_ambiguity)):
            return self._result('bad_marker')

        sample = (q, p, R, source)
        if self.held:
            self.last = (p, R)
            return self._result('probing')
        if self.reanchor and self.anchor is not None:
            self.anchor, self.last, self.reanchor = sample, (p, R), False
            return self._result('probing')
        self.reanchor = False
        if self.anchor is None:
            self.anchor, self.last = sample, (p, R)
            return self._result('start')
        jumped = False
        if self.last is not None:
            lp, lR = self.last
            jumped = ((self.max_jump_m is not None
                       and np.linalg.norm(p - lp) > self.max_jump_m)
                      or (self.max_jump_rad is not None
                          and np.linalg.norm(rotvec_from_matrix(R @ lR.T)) > self.max_jump_rad))
        self.last = (p, R)
        if source != self.anchor[3]:
            self.anchor = sample
            return self._result('source_switch')
        if jumped:
            self.anchor = sample
            return self._result('pose_jump')

        dq = q - self.anchor[0]
        dq_norm = float(np.linalg.norm(dq))
        if dq_norm < self.delta:
            return self._result('below_gate', dq_norm=dq_norm)
        dx = pose_delta(self.anchor[1], self.anchor[2], p, R, self.L)
        self.anchor = sample
        return self._result('none', dq=dq, dx=dx, dq_norm=dq_norm)
