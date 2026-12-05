#!/usr/bin/env python3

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


# Moves one joint slowly by a small amount through the joint interface node.
# Reads the joint's current angle from joint_states, then walks the goal to current + delta
# in small steps (default 5 deg/s), so the joint creeps instead of jumping.
# Torque has to be on first (ros2 service call /enable_torque std_srvs/srv/SetBool "{data: true}").
# Usage: python3 scripts/nudge_joint.py wrist_flex 2.0 [speed_deg_per_s]   (delta can be negative)

import math
import sys
import time

import rclpy
from sensor_msgs.msg import JointState


def main():
    if len(sys.argv) not in (3, 4):
        print('usage: nudge_joint.py <joint_name> <delta_deg> [speed_deg_per_s]')
        return
    joint, delta_deg = sys.argv[1], float(sys.argv[2])
    speed = float(sys.argv[3]) if len(sys.argv) == 4 else 5.0
    rate = 20.0  # goal updates per second
    if abs(delta_deg) > 10 or not 0 < speed <= 10:
        print('keeping it small: delta at most 10 deg, speed above 0 and at most 10 deg/s')
        return
    rclpy.init()
    node = rclpy.create_node('nudge_joint')
    state = {}
    node.create_subscription(JointState, 'joint_states',
                             lambda m: state.update(zip(m.name, m.position)), 10)
    pub = node.create_publisher(JointState, 'joint_commands', 10)
    for _ in range(50):  # wait up to 5 s for a reading
        rclpy.spin_once(node, timeout_sec=0.1)
        if state and pub.get_subscription_count() > 0:
            break
    if joint not in state:
        print(f'no reading for {joint}. is joint_interface_node running? '
              f'joints seen: {list(state)}')
    else:
        start = state[joint]
        target = start + math.radians(delta_deg)
        steps = max(1, int(round(abs(delta_deg) / speed * rate)))
        print(f'{joint}: at {math.degrees(start):.2f} deg, '
              f'moving to {math.degrees(target):.2f} deg in {steps / rate:.1f} s')
        cmd = JointState()
        cmd.name = [joint]
        t0 = time.monotonic()
        for k in range(1, steps + 1):
            cmd.position = [start + (target - start) * k / steps]
            pub.publish(cmd)
            # pace by the clock. spin_once returns early on every joint_states message
            next_t = t0 + k / rate
            while (left := next_t - time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=left)
        for _ in range(15):  # give it 1.5 s to settle, then report where it ended up
            rclpy.spin_once(node, timeout_sec=0.1)
        print(f'{joint}: now {math.degrees(state[joint]):.2f} deg '
              f'(moved {math.degrees(state[joint] - start):+.2f} deg)')
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
