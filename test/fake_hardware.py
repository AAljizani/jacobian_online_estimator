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
A made up arm with the quirks of the real one, for tests only. Not a model of our arm.

Kinematics are the made up 5 joint arm in arm_model.py. On top of that:

  deadband   the servo only drives when |goal - position| is over the deadband, and stops as
             soon as it is back inside. Per joint 3, 5, 5, 3, 5 counts (0.26 to 0.44 deg), the
             smallest step that moved every time in the 2026-11-02 test, worse direction
             (analysis/deadband_per_joint.py). Small goals never move the joint, and every move
             stops up to the deadband short of its goal (stick-slip)
  speed      when it drives, the joint moves at a fixed speed (assumed 2 rad/s)
  encoder    the measured angle is the shaft angle rounded to 4096 counts per turn
  backlash   the link lags the shaft by up to half the play, depending on which way the
             shaft last moved. Assumed 0.7 deg of play (DECISIONS.md quotes 0.5 to 0.9 deg
             from another source, our arm's is not measured yet). The encoder can't see it,
             the camera can
  camera     the gripper pose gets noise with the std measured at rest on 2026-12-04 (0.3 m
             from the camera, one pose)

Everything that isn't measured on our arm is a guess, so results from this model only show
how the code behaves with quirks of about this size, not how the real arm will behave.
"""
from arm_model import fk
from jacobian_online_estimator.pose_math import matrix_from_rotvec
import numpy as np

COUNT = 2 * np.pi / 4096
DEADBAND = np.array([3, 5, 5, 3, 5]) * COUNT  # measured 2026-11-02, see above
SPEED = 2.0                  # rad/s, assumed
BACKLASH = np.radians(0.7)   # assumed
POS_STD = np.array([0.0054, 0.0092, 0.0505]) * 1e-3          # m, measured at rest
ROT_STD = np.radians([0.0590, 0.0493, 0.0091])               # rad, measured at rest


class QuirkyArm:
    def __init__(self, q0, rng, deadband=DEADBAND, backlash=BACKLASH, speed=SPEED,
                 pos_std=POS_STD, rot_std=ROT_STD, quantize=True):
        self.shaft = np.array(q0, dtype=float)
        self.link = self.shaft.copy()
        self.goal = self.shaft.copy()
        self.rng, self.deadband, self.backlash, self.speed = rng, deadband, backlash, speed
        self.pos_std, self.rot_std, self.quantize = pos_std, rot_std, quantize
        self.driving = np.zeros(len(self.shaft), dtype=bool)

    def command(self, goal):
        self.goal = np.array(goal, dtype=float)

    def step(self, dt):
        err = self.goal - self.shaft
        # start driving when the error leaves the deadband, stop when it is back inside
        self.driving = np.abs(err) > self.deadband
        move = np.clip(err, -self.speed * dt, self.speed * dt) * self.driving
        self.shaft += move
        half = self.backlash / 2
        self.link = np.clip(self.link, self.shaft - half, self.shaft + half)

    def measured_q(self):
        if not self.quantize:
            return self.shaft.copy()
        return np.round(self.shaft / COUNT) * COUNT

    def true_pose(self):
        return fk(self.link)

    def camera_pose(self):
        p, R = fk(self.link)
        p = p + self.rng.normal(0, 1, 3) * self.pos_std
        R = matrix_from_rotvec(self.rng.normal(0, 1, 3) * self.rot_std) @ R
        return p, R
