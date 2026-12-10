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
The visual servo control law, with no ROS in here.

One control step:
    e      = [p* - p ; L * rotvec(R* R^T)]                  (6), pose_math.pose_error
    J+     = (J^T J + mu^2 I)^-1 J^T                         (5x6)
    dq_cmd = lambda * J+ e + d                               (5)
then dq_cmd is scaled down so no joint moves more than its step limit, and the goal sent to
the servos is the measured q plus dq_cmd.

Damping: mu is 0 while the smallest singular value of J is above sigma_threshold, so away from
singular poses J+ is the plain pseudo-inverse. Under the threshold it grows smoothly,
    mu^2 = mu_max^2 * (1 - (sigma_min / sigma_threshold)^2)
so the command doesn't jump when the damping switches on. This is the variable damping of
Nakamura and Hanafusa (1986) and Chiaverini (1997), on the estimated J instead of a model J.

The SO-101 has 5 joints and the pose has 6 numbers, so not every pose can be reached exactly.
J+ e gives the joint move that gets closest in the least squares sense, with rotation
weighted by L. Targets should be poses the arm has actually been at (see the controller node).

Step limit: the whole dq_cmd is scaled by one factor so the joint closest to its limit is
exactly at it. Clipping each joint on its own would change the direction of the move, and the
estimator would then learn from a move the control law didn't ask for.

Turning dq_cmd into a goal for the servos (command_mode). The STS3215 doesn't move for a goal
too close to where it is: on our arm the smallest step that moved every time was 3 to 5 counts
(0.26 to 0.44 deg) depending on the joint (2026-11-02, analysis/deadband_per_joint.py). Three
ways, all in next_goal():
  measured       goal = q + dq_cmd. The plain form. Once lambda J+ e is under the deadband on
                 every joint the servos stop and the loop can stall short of the target. On
                 the made up arm with the measured deadband (analysis/fake_arm_study.py) it
                 stopped 5 to 8 mm away with Broyden at gain 0.2, just outside the 5 mm
                 tolerance, and reached it with Kalman or at gain 0.5
  integrate      goal = last goal + dq_cmd, kept within max_lead of q. Small steps add up until
                 they get past the deadband, like integral action. Needs no deadband value
  deadband_comp  goal = q + dq_cmd + sign(dq_cmd) * deadband, for joints asked to move more
                 than a tenth of the deadband. The dead zone inverse of Tao and Kokotovic
                 (1994). Needs the deadband per joint
The estimator always gets the measured joints, so the mode only changes how the arm is asked
to move, the same way for Broyden and Kalman.

Dither d: a slow sine on each joint's position, a * sin(2 pi t / T + phase), added as the
change since the last step. Its peak to peak size (2a) has to be bigger than the backlash
floor or it just feeds noise into the update (DECISIONS.md). Off until the backlash floor is
measured.
"""
import numpy as np

from .pose_math import pose_error, rotvec_from_matrix


def damped_pinv(J, sigma_threshold, mu_max):
    """Return (J+, mu, sigma_min). mu is 0 unless sigma_min is under sigma_threshold."""
    J = np.asarray(J, dtype=float)
    sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
    mu = 0.0
    if sigma_threshold > 0 and sigma_min < sigma_threshold:
        mu = mu_max * np.sqrt(1.0 - (sigma_min / sigma_threshold) ** 2)
    n = J.shape[1]
    if mu > 0:
        Jp = np.linalg.solve(J.T @ J + mu ** 2 * np.eye(n), J.T)
    else:
        Jp = np.linalg.pinv(J)
    return Jp, float(mu), sigma_min


def limit_step(dq, max_step):
    """Scale dq by one factor so |dq_i| <= max_step_i for every joint. Returns (dq, scale)."""
    dq = np.asarray(dq, dtype=float)
    max_step = np.broadcast_to(np.asarray(max_step, dtype=float), dq.shape)
    ratio = np.max(np.abs(dq) / max_step)
    if ratio <= 1.0:
        return dq, 1.0
    return dq / ratio, float(1.0 / ratio)


class Dither:
    """Position sine on each joint, given out as the change since the last call."""

    def __init__(self, amplitude, period_s, phases=None):
        self.a = np.asarray(amplitude, dtype=float)
        self.period = float(period_s)
        n = len(self.a)
        # spread the phases so the joints don't all move together
        self.phases = (np.asarray(phases, dtype=float) if phases is not None
                       else 2 * np.pi * np.arange(n) / n)
        self.last = None

    def offset(self, t):
        return self.a * np.sin(2 * np.pi * t / self.period + self.phases)

    def step(self, t):
        if not np.any(self.a) or self.period <= 0:
            return np.zeros_like(self.a)
        now = self.offset(t)
        d = np.zeros_like(self.a) if self.last is None else now - self.last
        self.last = now
        return d

    def reset(self):
        self.last = None


def control_step(J, p, R, p_goal, R_goal, L, gain, max_step, sigma_threshold, mu_max,
                 dither=None):
    """
    One step of the control law. Returns a dict.

    e (6), e_pos_m, e_rot_rad, dq_cmd (5, after the limit), scale (1 if not limited), mu,
    sigma_min.
    """
    e = pose_error(p, R, p_goal, R_goal, L)
    Jp, mu, sigma_min = damped_pinv(J, sigma_threshold, mu_max)
    dq = gain * Jp @ e
    if dither is not None:
        dq = dq + dither
    dq, scale = limit_step(dq, max_step)
    return {'e': e, 'e_pos_m': float(np.linalg.norm(e[:3])),
            'e_rot_rad': float(np.linalg.norm(rotvec_from_matrix(
                np.asarray(R_goal) @ np.asarray(R).T))),
            'dq_cmd': dq, 'scale': scale, 'mu': mu, 'sigma_min': sigma_min}


def ramp(goal_now, target, max_step):
    """Move goal_now toward target by at most max_step per joint (each joint on its own)."""
    goal_now = np.asarray(goal_now, dtype=float)
    d = np.clip(np.asarray(target, dtype=float) - goal_now, -np.asarray(max_step),
                np.asarray(max_step))
    return goal_now + d


COMMAND_MODES = ('measured', 'integrate', 'deadband_comp')


def next_goal(mode, q, dq_cmd, last_goal, max_lead, deadband):
    """Joint goal for the servos from the measured q and dq_cmd (see command_mode above)."""
    q = np.asarray(q, dtype=float)
    dq_cmd = np.asarray(dq_cmd, dtype=float)
    if mode == 'measured':
        return q + dq_cmd
    if mode == 'integrate':
        base = q if last_goal is None else np.asarray(last_goal, dtype=float)
        return np.clip(base + dq_cmd, q - max_lead, q + max_lead)
    if mode == 'deadband_comp':
        deadband = np.broadcast_to(np.asarray(deadband, dtype=float), q.shape)
        comp = np.sign(dq_cmd) * deadband * (np.abs(dq_cmd) > 0.1 * deadband)
        return q + dq_cmd + comp
    raise ValueError(f'command_mode has to be one of {COMMAND_MODES}, got {mode}')
