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
Connects the arm's servos to ROS 2.

Arm: SO-101 follower (5-DOF plus gripper) with 12V STS3215 servos.

It talks to the servos with our own small driver (feetech_bus.py) and turns
counts into radians with the LeRobot calibration file (joint_calibration.py),
so the angles match the locked calibration.

Publishes:
- joint_states (sensor_msgs/JointState): measured position of every joint in
  the calibration file, in radians. The estimator uses these, never the
  commanded angles (see DECISIONS.md, 2026-09-08).
- servo_temperatures (std_msgs/Float64MultiArray): temperature of each servo
  in C, same order as joint_states.
- servo_loads (std_msgs/Float64MultiArray): load of each servo in percent of
  its maximum torque, signed by direction, same order as joint_states. Only
  when load_rate_hz is over 0. Off by default, so trials read the bus the same
  way as before it was added (the reach limit test turns it on).

Subscribes:
- joint_commands (sensor_msgs/JointState): goal positions in radians, matched
  by joint name. Joints not named keep their last goal. Ignored while torque
  is off. With smooth_time_s over 0 the servos don't get the new goal in one
  jump. The goal slides there in a straight line over smooth_time_s, written
  every joint read (50 Hz), so a 1 deg step every 0.1 s becomes five 0.2 deg
  steps. With acceleration and speed left at 0 in the servos, every goal is a
  full speed start and a hard stop, and the 1 deg steps shook the arm at the
  10 Hz command rate (reach1, 2026-12-06).

Services:
- enable_torque (std_srvs/SetBool): true sets every goal to where the joint is
  right now and then turns torque on, so the arm doesn't jump. false turns
  torque off, and the arm drops, so someone has to hold it.

Safety:
- The node never turns torque on by itself. Only the service does.
- Goals are kept inside the calibrated range minus a margin, and can't be
  more than max_goal_lead_rad away from where the joint is.
- Torque goes off if a servo reaches temp_stop_c, if reads keep failing,
  and when the node shuts down (only if this node turned it on).
"""

import math
import os
import signal
import time

from ament_index_python.packages import get_package_share_directory
from jacobian_online_estimator.feetech_bus import BusError
from jacobian_online_estimator.feetech_bus import open_bus
from jacobian_online_estimator.joint_calibration import load_calibration
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from std_msgs.msg import MultiArrayDimension
from std_srvs.srv import SetBool


def ramp_goal(start, target, elapsed, duration):
    """Point on the straight line from start to target, elapsed s into a duration s slide."""
    if duration <= 0 or elapsed >= duration:
        return target
    return start + (target - start) * max(elapsed, 0.0) / duration


def clamp_goal(target, present, lo, hi, max_lead):
    """Keep a goal angle inside [lo, hi] and within max_lead of the present angle."""
    target = min(max(target, present - max_lead), present + max_lead)
    return min(max(target, lo), hi)


class JointInterfaceNode(Node):

    def __init__(self):
        super().__init__('joint_interface_node')
        self.declare_parameter('port', '/dev/ttyACM0')
        self.declare_parameter('baudrate', 1000000)
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('publish_rate_hz', 50.0)
        self.declare_parameter('temperature_rate_hz', 1.0)
        self.declare_parameter('load_rate_hz', 0.0)
        self.declare_parameter('smooth_time_s', 0.0)
        self.declare_parameter('temp_warn_c', 50.0)
        self.declare_parameter('temp_stop_c', 60.0)
        self.declare_parameter('limit_margin_rad', math.radians(3.0))
        self.declare_parameter('max_goal_lead_rad', math.radians(5.0))
        self.declare_parameter('max_read_failures', 10)
        self.declare_parameter('check_homing_offsets', True)
        p = self.get_parameter

        calib_path = p('calibration_file').value or os.path.join(
            get_package_share_directory('jacobian_online_estimator'),
            'config', 'observo_follower.json')
        self.joints = load_calibration(calib_path)
        self.names = list(self.joints)
        self.ids = [self.joints[n].id for n in self.names]
        margin = p('limit_margin_rad').value
        self.limits = {n: self.joints[n].limits_rad(margin) for n in self.names}
        self.max_lead = p('max_goal_lead_rad').value
        self.temp_warn = p('temp_warn_c').value
        self.temp_stop = p('temp_stop_c').value
        self.max_failures = p('max_read_failures').value
        self.smooth = float(p('smooth_time_s').value)

        self.bus = open_bus(p('port').value, p('baudrate').value)
        missing = [n for n in self.names if not self.bus.ping(self.joints[n].id)]
        if missing:
            raise RuntimeError(f'no answer from: {", ".join(missing)}. '
                               'Is the 12V supply on and every cable seated?')
        if p('check_homing_offsets').value:
            self._check_homing_offsets(calib_path)

        self.present = None  # last measured angles, {name: rad}
        self.goal = {}  # goal angles last written to the servos, {name: rad}
        self.target = {}  # where the goals are sliding to, {name: rad}
        self.ramp_from, self.ramp_t0 = {}, None  # start of the current slide
        self.torque_on = False  # True only after this node turned torque on
        self.too_hot = False
        self.failures = 0
        self.reads = 0
        self.failed_total = 0

        self.state_pub = self.create_publisher(JointState, 'joint_states', 10)
        self.temp_pub = self.create_publisher(Float64MultiArray, 'servo_temperatures', 10)
        self.create_subscription(JointState, 'joint_commands', self.on_command, 10)
        self.create_service(SetBool, 'enable_torque', self.on_enable_torque)
        self.create_timer(1.0 / p('publish_rate_hz').value, self.read_joints)
        self.create_timer(1.0 / p('temperature_rate_hz').value, self.read_temperatures)
        self.load_pub = None
        if p('load_rate_hz').value > 0:
            self.load_pub = self.create_publisher(Float64MultiArray, 'servo_loads', 10)
            self.create_timer(1.0 / p('load_rate_hz').value, self.read_loads)

        self.get_logger().info(
            f'connected to {len(self.ids)} servos on {p("port").value}, '
            f'calibration {calib_path}. Torque is left as it was until enable_torque is called.')

    def _check_homing_offsets(self, calib_path):
        stored = self.bus.sync_read('Homing_Offset', self.ids)
        wrong = [f'{n} (servo {stored[self.joints[n].id]}, file {self.joints[n].homing_offset})'
                 for n in self.names if stored[self.joints[n].id] != self.joints[n].homing_offset]
        if wrong:
            raise RuntimeError(
                f'homing offsets in the servos do not match {calib_path}: {", ".join(wrong)}. '
                'The arm may have been calibrated again, so the angles would not match '
                'the locked calibration.')

    def read_joints(self):
        stamp = self.get_clock().now()  # the servos sample right after the request goes out
        try:
            raw = self.bus.sync_read('Present_Position', self.ids)
        except BusError as e:
            self.failures += 1
            self.failed_total += 1
            self.get_logger().warn(f'joint read failed ({self.failures} in a row): {e}',
                                   throttle_duration_sec=1.0)
            if self.failures >= self.max_failures and self.torque_on:
                self.get_logger().error('too many failed reads in a row, cutting torque')
                self.set_torque(False)
            return
        self.failures = 0
        self.reads += 1
        self.present = {n: self.joints[n].raw_to_rad(raw[self.joints[n].id]) for n in self.names}
        msg = JointState()
        msg.header.stamp = stamp.to_msg()
        msg.name = self.names
        msg.position = [self.present[n] for n in self.names]
        self.state_pub.publish(msg)
        if self.torque_on and self.ramp_t0 is not None:
            self.advance_goals()

    def advance_goals(self):
        elapsed = time.monotonic() - self.ramp_t0
        done = elapsed >= self.smooth
        for n, tgt in self.target.items():
            lo, hi = self.limits[n]
            g = ramp_goal(self.ramp_from[n], tgt, elapsed, self.smooth)
            self.goal[n] = clamp_goal(g, self.present[n], lo, hi, self.max_lead)
            done = done and self.goal[n] == tgt
        try:
            self.write_goals()
        except BusError as e:
            self.get_logger().warn(f'goal write failed: {e}', throttle_duration_sec=1.0)
        if done:  # held back by the lead limit keeps it going, so the goal follows the joint
            self.ramp_t0 = None

    def read_loads(self):
        # Present_Load is in 0.1 percent of the maximum torque, with the sign for direction
        try:
            loads = self.bus.sync_read('Present_Load', self.ids)
        except BusError as e:
            self.get_logger().warn(f'load read failed: {e}', throttle_duration_sec=5.0)
            return
        values = [loads[i] / 10.0 for i in self.ids]
        msg = Float64MultiArray()
        msg.layout.dim = [MultiArrayDimension(label='joint', size=len(values), stride=len(values))]
        msg.data = values
        self.load_pub.publish(msg)

    def read_temperatures(self):
        try:
            temps = self.bus.sync_read('Present_Temperature', self.ids)
        except BusError as e:
            self.get_logger().warn(f'temperature read failed: {e}', throttle_duration_sec=5.0)
            return
        values = [float(temps[i]) for i in self.ids]
        msg = Float64MultiArray()
        msg.layout.dim = [MultiArrayDimension(label='joint', size=len(values), stride=len(values))]
        msg.data = values
        self.temp_pub.publish(msg)
        hottest = max(values)
        if hottest >= self.temp_stop:
            if self.torque_on:
                self.get_logger().error(f'servo at {hottest:.0f} C, cutting torque')
                self.set_torque(False)
            self.too_hot = True
        elif hottest >= self.temp_warn:
            self.get_logger().warn(f'servo at {hottest:.0f} C (HOT)', throttle_duration_sec=10.0)
        elif self.too_hot:
            self.too_hot = False
            self.get_logger().info(f'servos back under {self.temp_warn:.0f} C')

    def on_command(self, msg):
        if not self.torque_on:
            self.get_logger().warn('joint command ignored, torque is off',
                                   throttle_duration_sec=2.0)
            return
        if self.present is None or len(msg.name) != len(msg.position):
            return
        for name, target in zip(msg.name, msg.position):
            if name not in self.joints:
                self.get_logger().warn(f'unknown joint {name} in command',
                                       throttle_duration_sec=5.0)
                continue
            if not math.isfinite(target):
                continue
            lo, hi = self.limits[name]
            if self.smooth > 0:
                self.target[name] = min(max(target, lo), hi)
            else:
                self.goal[name] = clamp_goal(target, self.present[name], lo, hi, self.max_lead)
        if self.smooth > 0:
            self.ramp_from, self.ramp_t0 = dict(self.goal), time.monotonic()
        else:
            self.write_goals()

    def write_goals(self):
        values = {self.joints[n].id: self.joints[n].rad_to_raw(self.goal[n]) for n in self.names}
        self.bus.sync_write('Goal_Position', values)

    def on_enable_torque(self, request, response):
        if request.data and self.too_hot:
            response.success = False
            response.message = f'servos are too hot, wait until they are under {self.temp_warn} C'
            return response
        try:
            self.set_torque(request.data)
        except BusError as e:
            response.success = False
            response.message = f'bus error: {e}'
            return response
        response.success = True
        response.message = 'torque on' if request.data else 'torque off'
        return response

    def set_torque(self, on):
        if on:
            # goal = where the arm is right now, then torque on, so nothing jumps
            raw = self.bus.sync_read('Present_Position', self.ids)
            self.goal = {n: self.joints[n].raw_to_rad(raw[self.joints[n].id]) for n in self.names}
            self.target, self.ramp_t0 = dict(self.goal), None
            self.bus.sync_write('Goal_Position', {i: raw[i] for i in self.ids})
            self.bus.sync_write('Torque_Enable', {i: 1 for i in self.ids})
            self.torque_on = True
            self.get_logger().info('torque ON, holding the current pose')
        else:
            self.bus.sync_write('Torque_Enable', {i: 0 for i in self.ids})
            self.torque_on = False
            self.get_logger().info('torque OFF. the arm drops, keep a hand under it')

    def shutdown(self):
        if self.torque_on:
            try:
                self.set_torque(False)
            except BusError as e:
                self.get_logger().error(f'could not cut torque on shutdown: {e}')
        self.get_logger().info(f'{self.reads} joint reads, {self.failed_total} failed')
        self.bus.close()


def _stop(signum, frame):
    raise KeyboardInterrupt


def main(args=None):
    # ROS's own Ctrl+C handler shuts ROS down before our cleanup runs. Turn it off
    # and handle Ctrl+C and kill here instead, so torque always gets cut while ROS
    # is still up. Setting the handlers by hand also works when the node was started
    # from something that ignores Ctrl+C.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    node = JointInterfaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
