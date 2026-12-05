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


# Reads joint angles from the SO-101 follower arm and prints them live.
# Default mode turns torque off so the arm can be moved by hand. It never sends a move.
# --hold mode holds the arm where it is, then cuts torque on Ctrl+C or Enter.
# That is the software stop test.

import argparse
import json
import select
import sys
import time

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = [
    ('shoulder_pan', 1),
    ('shoulder_lift', 2),
    ('elbow_flex', 3),
    ('wrist_flex', 4),
    ('wrist_roll', 5),
    ('gripper', 6),
]


def make_bus(port, calib_path):
    with open(calib_path) as f:
        raw = json.load(f)
    calib = {name: MotorCalibration(**raw[name]) for name, _ in JOINTS}
    motors = {}
    for name, motor_id in JOINTS:
        mode = MotorNormMode.RANGE_0_100 if name == 'gripper' else MotorNormMode.DEGREES
        motors[name] = Motor(motor_id, 'sts3215', mode)
    # calibration only lives in the bus here. nothing gets written to the servos.
    return FeetechMotorsBus(port=port, motors=motors, calibration=calib)


def enter_pressed():
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if ready:
        sys.stdin.readline()
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--calib', default='config/observo_follower.json')
    ap.add_argument('--rate', type=float, default=10.0, help='reads per second')
    ap.add_argument('--hold', action='store_true',
                    help='hold position, then cut torque on Enter or Ctrl+C')
    args = ap.parse_args()

    bus = make_bus(args.port, args.calib)
    bus.connect()
    print('connected on', args.port)

    if args.hold:
        # set the goal to where the arm already is before turning torque on, so it doesn't jump
        try:
            here = bus.sync_read('Present_Position', normalize=False)
            bus.sync_write('Goal_Position', here, normalize=False)
        except TypeError:
            # older lerobot without the normalize option. same calibration both ways, so same spot.
            bus.sync_write('Goal_Position', bus.sync_read('Present_Position'))
        bus.enable_torque()
        print('torque ON, arm is holding. press Enter or Ctrl+C to cut torque.')
        print('keep a hand under the arm. it drops when torque goes off.')
    else:
        print("turning torque off. hold the arm so it doesn't drop.")
        bus.disable_torque()
        print('torque OFF. move the arm by hand. Ctrl+C to stop.')

    print('   pan   lift  elbow  wflex   roll   grip%  temp')
    period = 1.0 / args.rate
    reads = dropped = 0
    start = time.monotonic()
    try:
        while True:
            t0 = time.monotonic()
            try:
                pos = bus.sync_read('Present_Position')
                temp = bus.sync_read('Present_Temperature')
                reads += 1
                # kept short so it fits on one terminal line. angles in degrees, gripper in %
                line = ''.join(f'{pos[name]:7.1f}' for name, _ in JOINTS)
                line += f'  {max(temp.values()):3}C'
                print('\r' + line + '   ', end='', flush=True)
            except Exception as e:
                dropped += 1
                print(f'\nread failed ({dropped}): {e}')

            if args.hold and enter_pressed():
                raise KeyboardInterrupt

            wait = period - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        pass
    finally:
        t_stop = time.monotonic()
        bus.disable_torque()
        print(f'\ntorque OFF ({(time.monotonic() - t_stop) * 1000:.0f} ms to send)')
        elapsed = time.monotonic() - start
        if elapsed > 0:
            print(f'{reads} reads in {elapsed:.1f} s = {reads / elapsed:.1f} Hz, '
                  f'{dropped} dropped')
        bus.disconnect(disable_torque=True)


if __name__ == '__main__':
    main()
