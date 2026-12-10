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
Talks to a running bringup from a script: gotos, controller services, estimator kind and J0.

Used by scripts/demo.py, scripts/make_j0.py, scripts/check_targets.py, scripts/run_batch.py,
scripts/prepare_batch.py and scripts/run_sequence_batch.py.
Moves the arm only through the controller (goto_joints and its services) and turns torque on
only through enable_torque. It never turns torque off, since that drops the arm.

rclpy is started without its own Ctrl-C handler, so after Ctrl-C the script can still call
the controller's stop service (with rclpy's handler, ROS is already shut down by then).
"""
import json
import math
import threading
import time

from geometry_msgs.msg import PoseStamped
import numpy as np
from rcl_interfaces.msg import Parameter as ParameterMsg, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool, Trigger

from .pose_math import quat_from_matrix
from .visual_servo_controller_node import STEP_FIELDS

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
BUSY = ('moving', 'exploring', 'capturing', 'servoing', 'probing')


class ControllerClient:
    def __init__(self, name='observo_client'):
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = n = rclpy.create_node(name)
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.states, self.events = [], []
        self.step = self.temps = self.J = self.q = None
        self.quality = []  # (receive time, reproj px, ambiguity), nan when no gripper pose
        n.create_subscription(String, 'controller_state', lambda m: self.states.append(m.data),
                              latched)
        n.create_subscription(String, 'controller_events',
                              lambda m: self.events.append(json.loads(m.data)), 100)
        n.create_subscription(Float64MultiArray, 'controller_step', self.on_step, 10)
        n.create_subscription(Float64MultiArray, 'servo_temperatures',
                              lambda m: setattr(self, 'temps', list(m.data)), 10)
        n.create_subscription(Float64MultiArray, 'jacobian',
                              lambda m: setattr(self, 'J', np.array(m.data)), latched)
        n.create_subscription(JointState, 'joint_states', self.on_joints, 10)
        n.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality, 100)
        self.goto_pub = n.create_publisher(JointState, 'goto_joints', 10)
        self.j0_pub = n.create_publisher(Float64MultiArray, 'initial_jacobian', 10)
        self.target_pub = n.create_publisher(PoseStamped, 'target_pose', 10)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(n)
        self.spin_thread = threading.Thread(target=self.ex.spin, daemon=True)
        self.spin_thread.start()

    def on_step(self, msg):
        self.step = dict(zip(STEP_FIELDS, msg.data))

    def on_joints(self, msg):
        try:
            self.q = np.array([msg.position[list(msg.name).index(j)] for j in NAMES])
        except ValueError:
            pass

    def on_quality(self, msg):
        d = list(msg.data)
        if len(d) >= 3:
            self.quality.append((time.time(), d[1], d[2]))
            del self.quality[:-2000]

    def close(self):
        self.ex.shutdown()
        self.spin_thread.join(timeout=2.0)
        self.node.destroy_node()
        rclpy.try_shutdown()

    def state(self):
        return self.states[-1] if self.states else ''

    def wait_for_bringup(self, timeout=5.0):
        """Wait for the latched controller state. Refuses if the controller is busy."""
        end = time.time() + timeout
        while not self.states and time.time() < end:
            time.sleep(0.05)
        if not self.states:
            raise RuntimeError('no controller_state, is bringup running?')
        if self.state().startswith(BUSY):
            raise RuntimeError(f'controller is busy: {self.state()}')
        return self.state()

    def call(self, srv_type, name, request, timeout=5.0):
        cli = self.node.create_client(srv_type, name)
        if not cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'no {name} service, is bringup running?')
        fut = cli.call_async(request)
        end = time.time() + timeout
        while not fut.done() and time.time() < end:
            time.sleep(0.02)
        if not fut.done():
            raise RuntimeError(f'{name} did not answer')
        return fut.result()

    def trigger(self, name):
        r = self.call(Trigger, name, Trigger.Request())
        if not r.success:
            raise RuntimeError(f'{name} refused: {r.message}')
        return r.message

    def torque_on(self):
        r = self.call(SetBool, 'enable_torque', SetBool.Request(data=True))
        if not r.success:
            raise RuntimeError(f'torque: {r.message}')
        return r.message

    def torque_off(self):
        r = self.call(SetBool, 'enable_torque', SetBool.Request(data=False))
        if not r.success:
            raise RuntimeError(f'torque: {r.message}')
        return r.message

    def wait_done(self, since, timeout, show_error=False, guard=None):
        """
        Wait for the controller to finish what it started after state number since.

        Returns the state it ended in, or 'timeout' after calling stop. While waiting, prints
        the task error twice a second if show_error is set. guard is an optional function that
        is called every 20 ms and returns a reason (text) to stop, or None. If it gives a
        reason, stop is called and 'guard: <reason>' is returned.
        """
        end, last_print = time.time() + timeout, 0.0
        while time.time() < end:
            new = self.states[since:]
            if new and not new[-1].startswith(BUSY):
                return new[-1]
            reason = guard() if guard is not None else None
            if reason:
                self.trigger('stop')
                return f'guard: {reason}'
            if show_error and self.step and time.time() - last_print > 0.5:
                last_print = time.time()
                print(f'    error {self.step["e_pos_mm"]:6.1f} mm  '
                      f'{self.step["e_rot_deg"]:5.1f} deg', flush=True)
            time.sleep(0.02)
        self.trigger('stop')
        return 'timeout'

    def goto(self, deg, timeout=25.0):
        """Send a joint goal in degrees (5 arm joints) and wait. Raises unless it ends idle."""
        # a new client's first goal can be lost if it goes out before the controller has
        # connected to this publisher (seen on Dec 7: the controller never got it, timeout)
        end = time.time() + 5.0
        while self.goto_pub.get_subscription_count() == 0 and time.time() < end:
            time.sleep(0.02)
        if self.goto_pub.get_subscription_count() == 0:
            raise RuntimeError('goto: the controller is not subscribed to goto_joints')
        since = len(self.states)
        self.goto_pub.publish(JointState(name=NAMES, position=[math.radians(v) for v in deg]))
        result = self.wait_done(since, timeout)
        if not result.startswith('idle'):
            raise RuntimeError(f'goto: {result}')
        return result

    def run_service(self, name, ok_prefix, timeout, show_error=False):
        """Call a controller service and wait. Raises unless it ends with ok_prefix."""
        since = len(self.states)
        self.trigger(name)
        result = self.wait_done(since, timeout, show_error)
        if not result.startswith(ok_prefix):
            raise RuntimeError(f'{name}: {result}')
        return result

    def probe(self, timeout=30.0):
        """Run the controller's roll probe and wait for it. Raises unless it ends in idle."""
        return self.run_service('probe', 'idle: probe done', timeout)

    def set_estimator(self, kind):
        """Change the estimator kind. It drops its J until the next initial_jacobian."""
        value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=kind)
        req = SetParameters.Request(parameters=[ParameterMsg(name='estimator', value=value)])
        r = self.call(SetParameters, '/jacobian_estimator_node/set_parameters', req)
        if not r.results[0].successful:
            raise RuntimeError(f'estimator {kind}: {r.results[0].reason}')

    def set_dither(self, amplitude_rad, period_s):
        """Set the controller's dither (5 amplitudes in rad, period in s) between trials."""
        amp = ParameterValue(type=ParameterType.PARAMETER_DOUBLE_ARRAY,
                             double_array_value=[float(v) for v in amplitude_rad])
        per = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(period_s))
        req = SetParameters.Request(parameters=[
            ParameterMsg(name='dither_amplitude_rad', value=amp),
            ParameterMsg(name='dither_period_s', value=per)])
        r = self.call(SetParameters, '/visual_servo_controller_node/set_parameters', req)
        for res in r.results:
            if not res.successful:
                raise RuntimeError(f'dither: {res.reason}')

    def send_j0(self, J0, timeout=3.0):
        """Start the estimator over from J0 and wait until the jacobian topic shows it."""
        J0 = np.asarray(J0, dtype=float).reshape(-1)
        self.J = None
        self.j0_pub.publish(Float64MultiArray(data=[float(v) for v in J0]))
        end = time.time() + timeout
        while time.time() < end:
            if self.J is not None and np.allclose(self.J, J0):
                return
            time.sleep(0.02)
        raise RuntimeError('the estimator did not publish the J0 that was sent')

    def set_target(self, p, R, timeout=2.0):
        """Send a target pose (camera frame, m and 3x3) and wait for the controller to take it."""
        since = len(self.events)
        m = PoseStamped()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        q = quat_from_matrix(np.asarray(R, dtype=float).reshape(3, 3))
        (m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z,
         m.pose.orientation.w) = (float(v) for v in q)
        self.target_pub.publish(m)
        end = time.time() + timeout
        while time.time() < end:
            new = [e for e in self.events[since:] if e.get('event') == 'target'
                   and e.get('source') == 'topic']
            if new and np.allclose(new[-1]['p'], p, atol=1e-6):
                return
            time.sleep(0.02)
        raise RuntimeError('the controller did not take the target pose')

    def gripper_seen(self, seconds):
        """Watch the gripper pose quality for some seconds: fraction seen, max ambiguity."""
        t0 = time.time()
        time.sleep(seconds)
        got = [(r, a) for t, r, a in self.quality if t >= t0]
        seen = [a for r, a in got if np.isfinite(r)]
        frac = len(seen) / len(got) if got else 0.0
        return frac, (max(seen) if seen else float('nan')), len(got)
