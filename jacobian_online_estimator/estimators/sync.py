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
Matching each camera frame with the joint angles at the moment it was captured.

The camera and the servos run on their own clocks and rates: poses at about 100 per s,
stamped with the frame capture time, and joint states at 50 per s, stamped when the bus read
started. If a frame were paired with whatever joint state came last, dq and dx would cover
slightly different moments, which looks like noise in the update while the arm moves. So for
each frame, q is interpolated linearly between the two joint states on either side of its
stamp. A frame waits until a joint state newer than it has arrived.

The pose node sends two messages per frame: gripper_pose (only when the gripper was found)
and gripper_pose_quality (every frame, starting with the frame stamp). A frame is complete
when its quality message is in, and its pose too unless the quality says no pose. No ROS in
here, times are plain seconds.
"""
from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class Sample:
    t: float
    q: np.ndarray = None          # interpolated joints (rad), None if they couldn't be found
    p: np.ndarray = None          # gripper position (m), None if no pose
    R: np.ndarray = None
    ids: tuple = ()
    reproj_px: float = None
    ambiguity: float = None
    problem: str = None           # 'no_joints' or None
    _has_quality: bool = field(default=False, repr=False)


class SampleSync:
    def __init__(self, max_joint_gap=0.1, max_wait=0.3, history=2.0):
        """
        Set up the matcher.

        max_joint_gap: longest time (s) between the two joint states used for interpolation.
        max_wait: a frame that is still incomplete, or still has no newer joint state, this
            long after the newest frame is given out anyway (with no pose or no joints).
        history: how many seconds of joint states to keep.
        """
        self.max_joint_gap = max_joint_gap
        self.max_wait = max_wait
        self.history = history
        self.joints = deque()
        self.frames = {}
        self.newest = -math.inf

    @staticmethod
    def _key(t):
        return int(round(t * 1e6))  # both messages carry the same stamp, matched to 1 us

    def add_joints(self, t, q):
        if self.joints and t <= self.joints[-1][0]:
            return  # out of order or repeated
        self.joints.append((t, np.asarray(q, dtype=float)))
        while self.joints and self.joints[0][0] < t - self.history:
            self.joints.popleft()

    def _frame(self, t):
        self.newest = max(self.newest, t)
        return self.frames.setdefault(self._key(t), Sample(t=t))

    def add_pose(self, t, p, R):
        s = self._frame(t)
        s.p, s.R = np.asarray(p, dtype=float), np.asarray(R, dtype=float)

    def add_quality(self, t, reproj_px, ambiguity, ids):
        s = self._frame(t)
        s._has_quality = True
        if not math.isnan(reproj_px):
            s.reproj_px, s.ambiguity, s.ids = reproj_px, ambiguity, tuple(int(i) for i in ids)

    def joints_at(self, t):
        """Interpolated q at time t, or None if t isn't between two close joint states."""
        js = self.joints
        if not js or t < js[0][0] or t > js[-1][0]:
            return None
        for (t0, q0), (t1, q1) in zip(js, list(js)[1:]):
            if t0 <= t <= t1:
                if t1 - t0 > self.max_joint_gap:
                    return None
                w = (t - t0) / (t1 - t0)
                return (1 - w) * q0 + w * q1
        return js[-1][1] if t == js[-1][0] else None

    def pop_ready(self):
        """Frames that are ready, oldest first."""
        out = []
        last_joint = self.joints[-1][0] if self.joints else -math.inf
        for key in sorted(self.frames, key=lambda k: self.frames[k].t):
            s = self.frames[key]
            complete = s._has_quality and (s.reproj_px is None or s.p is not None)
            too_old = self.newest - s.t > self.max_wait
            if not complete and not too_old:
                break  # keep the order: later frames wait for this one
            if s.t > last_joint and not too_old:
                break
            if not complete:
                # quality or pose message never came: treat it as no pose
                s.p = s.R = None
                s.reproj_px = s.ambiguity = None
                s.ids = ()
            s.q = self.joints_at(s.t)
            if s.q is None:
                s.problem = 'no_joints'
            out.append(s)
            del self.frames[key]
        return out
