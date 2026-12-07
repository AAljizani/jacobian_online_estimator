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


# Makes the trial order for a batch and saves it to data/trial_orders/. Moves nothing.
# Live view of a running bringup: where the gripper marker is, where the target is, the error
# and the arm's state. Only listens to topics, sends nothing, so it can run during a batch.
# Needs bringup running and install/setup.bash sourced.
#
#   /usr/bin/python3 scripts/live_view.py --prep data/raw/sequences/20261205_main1_prep.yaml
#
# Left: the camera seen from the front (x right, y down, mm), the gripper's last 10 s as a
# line, the target as a cross and the captured targets of the prep file as letters. Middle:
# the same seen from above (x right, z away from the camera). Right: position (mm) and rotation
# (deg) error for the last 30 s with the reach lines. The title has the controller state, the
# joint angles, the hottest servo and the marker ambiguity. Updates 5 times a second.
import argparse
from collections import deque
import json
import threading
import time

from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.visual_servo_controller_node import STEP_FIELDS
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.animation import FuncAnimation  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray, String  # noqa: E402
import yaml  # noqa: E402

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']


class Listener:
    def __init__(self):
        rclpy.init()
        n = self.node = rclpy.create_node('observo_live_view')
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.lock = threading.Lock()
        self.trail = deque()
        self.errors = deque()
        self.target = None
        self.state, self.q, self.temps, self.amb = '', None, None, float('nan')
        n.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 10)
        n.create_subscription(PoseStamped, 'target_pose', self.on_target, 10)
        n.create_subscription(String, 'controller_events', self.on_event, 10)
        n.create_subscription(String, 'controller_state',
                              lambda m: setattr(self, 'state', m.data), latched)
        n.create_subscription(Float64MultiArray, 'controller_step', self.on_step, 10)
        n.create_subscription(JointState, 'joint_states', self.on_joints, 10)
        n.create_subscription(Float64MultiArray, 'servo_temperatures',
                              lambda m: setattr(self, 'temps', list(m.data)), 10)
        n.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality, 10)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(n)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def on_pose(self, m):
        p = m.pose.position
        with self.lock:
            self.trail.append((time.time(), 1000 * p.x, 1000 * p.y, 1000 * p.z))
            while self.trail and self.trail[0][0] < time.time() - 10:
                self.trail.popleft()

    def on_target(self, m):
        p = m.pose.position
        self.target = (1000 * p.x, 1000 * p.y, 1000 * p.z)

    def on_event(self, m):
        # set_target_here captures the target inside the controller, it comes as an event
        if '"event": "target"' in m.data and 'set_target_here' in m.data:
            p = json.loads(m.data)['p']
            self.target = tuple(1000 * v for v in p)

    def on_step(self, m):
        d = dict(zip(STEP_FIELDS, m.data))
        with self.lock:
            self.errors.append((time.time(), d['e_pos_mm'], d['e_rot_deg']))
            while self.errors and self.errors[0][0] < time.time() - 30:
                self.errors.popleft()

    def on_joints(self, m):
        try:
            self.q = [m.position[list(m.name).index(j)] for j in NAMES]
        except ValueError:
            pass

    def on_quality(self, m):
        if len(m.data) >= 3:
            self.amb = m.data[2]


def main():
    ap = argparse.ArgumentParser(description='live view of the gripper, the target and errors')
    ap.add_argument('--prep', help='prep yaml, to show the captured targets')
    args = ap.parse_args()
    marks = {}
    if args.prep:
        with open(args.prep) as f:
            marks = {k: 1000 * np.array(t['p']) for k, t in yaml.safe_load(f)['targets'].items()}
    lis = Listener()
    fig, (a_front, a_top, a_err) = plt.subplots(1, 3, figsize=(14, 4.8))
    a_rot = a_err.twinx()

    def draw(_):
        with lis.lock:
            trail = np.array([t[1:] for t in lis.trail]) if lis.trail else np.zeros((0, 3))
            err = np.array(lis.errors) if lis.errors else np.zeros((0, 3))
        for ax, (i, j), lab in ((a_front, (0, 1), ('x (mm)', 'y (mm)')),
                                (a_top, (0, 2), ('x (mm)', 'z (mm), away from the camera'))):
            ax.cla()
            for k, p in marks.items():
                ax.text(p[i], p[j], k, color='#777777', ha='center', va='center')
            if len(trail):
                ax.plot(trail[:, i], trail[:, j], '-', color='#555555', lw=1)
                ax.plot(trail[-1, i], trail[-1, j], 'o', color='k', label='gripper')
            if lis.target is not None:
                ax.plot(lis.target[i], lis.target[j], 'x', color='#d62728', ms=12, mew=2,
                        label='target')
            ax.set_xlabel(lab[0])
            ax.set_ylabel(lab[1])
            ax.set_aspect('equal', adjustable='datalim')
            ax.legend(loc='upper right', fontsize=7)
        a_front.invert_yaxis()
        a_front.set_title('seen from the camera')
        a_top.set_title('seen from above')
        a_err.cla()
        a_rot.cla()
        if len(err):
            t = err[:, 0] - time.time()
            a_err.plot(t, err[:, 1], '-', color='k', label='position')
            a_rot.plot(t, err[:, 2], '--', color='#1f77b4', label='rotation')
        a_err.axhline(5, color='k', ls=':', lw=0.8)
        a_rot.axhline(3, color='#1f77b4', ls=':', lw=0.8)
        a_err.set_xlim(-30, 0)
        a_err.set_xlabel('time (s)')
        a_err.set_ylabel('position error (mm), solid')
        a_rot.set_ylabel('rotation error (deg), dashed')
        a_err.set_title('error, dotted lines are the reach limits')
        q = ', '.join(f'{v:.1f}' for v in np.degrees(lis.q)) if lis.q else 'no joints'
        hot = f'{max(lis.temps):.0f} C' if lis.temps else '?'
        fig.suptitle(f'{lis.state}\njoints (deg) {q}   hottest servo {hot}   '
                     f'ambiguity {lis.amb:.2f}', fontsize=9)

    _anim = FuncAnimation(fig, draw, interval=200, cache_frame_data=False)  # noqa: F841
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    plt.show()
    lis.ex.shutdown()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
