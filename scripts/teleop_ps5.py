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


# Drive the SO-101 follower arm with a PS5 controller (DualSense or Edge, over USB).
# Used for setting up poses, hand-eye capture and the demo. Never for experiment trials.
#
#   hold L1          deadman. nothing moves unless it's held
#   hold R1          fine mode, quarter speed
#   left stick       X = shoulder pan, Y = shoulder lift
#   right stick      Y = elbow flex, X = wrist flex
#   L2 / R2          wrist roll one way / the other
#   cross / square   gripper open / close
#   triangle         save the current pose to data/poses/
#   D-pad up / down  faster / slower
#   circle           STOP. torque off and quit (Ctrl+C does the same)
#
# Run with --check first to see the controller buttons without touching the arm.

import argparse
import csv
from datetime import datetime
import glob
import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PAD_NAME = 'DualSense'  # matches DualSense and DualSense Edge
DEG = 360 / 4095

# joystick numbering from the Linux driver for the DualSense
AXES = {0: 'lx', 1: 'ly', 2: 'l2', 3: 'rx', 4: 'ry', 5: 'r2', 6: 'dpad_x', 7: 'dpad_y'}
BUTTONS = {0: 'cross', 1: 'circle', 2: 'triangle', 3: 'square', 4: 'l1', 5: 'r1',
           6: 'l2_btn', 7: 'r2_btn', 8: 'create', 9: 'options', 10: 'ps', 11: 'l3', 12: 'r3'}

SPEEDS = [5, 10, 20, 30]  # deg per second at full stick
STICK_DEADZONE = 0.15
LIMIT_MARGIN = 35  # counts kept away from each calibrated end (about 3 deg)
MAX_LEAD = 60  # goal can't run more than this many counts ahead of the joint (about 5 deg)
TEMP_WARN, TEMP_STOP = 50, 60  # C


def find_pad():
    # pick the controller itself, not its motion sensors or touchpad
    for js in sorted(glob.glob('/dev/input/js*')):
        name_file = f'/sys/class/input/{os.path.basename(js)}/device/name'
        try:
            name = open(name_file).read().strip()
        except OSError:
            continue
        if PAD_NAME in name and 'Motion' not in name and 'Touchpad' not in name:
            return js, name
    return None, None


class Pad:
    def __init__(self, path):
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.axes = {name: 0.0 for name in AXES.values()}
        self.axes['l2'] = self.axes['r2'] = -1.0  # triggers rest at -1
        self.buttons = {name: False for name in BUTTONS.values()}
        self.pressed = set()  # buttons that went down since the last poll
        self.lost = False

    def poll(self):
        self.pressed.clear()
        while True:
            try:
                data = os.read(self.fd, 8)
            except BlockingIOError:
                return
            except OSError:
                # unplugged. let go of everything so nothing keeps moving
                self.lost = True
                for k in self.buttons:
                    self.buttons[k] = False
                for k in self.axes:
                    self.axes[k] = -1.0 if k in ('l2', 'r2') else 0.0
                return
            if len(data) < 8:
                return
            _, value, kind, number = struct.unpack('IhBB', data)
            kind &= ~0x80  # drop the startup flag
            if kind == 1 and number in BUTTONS:
                name = BUTTONS[number]
                if value and not self.buttons[name]:
                    self.pressed.add(name)
                self.buttons[name] = bool(value)
            elif kind == 2 and number in AXES:
                self.axes[AXES[number]] = value / 32767.0


def stick(v):
    if abs(v) < STICK_DEADZONE:
        return 0.0
    return (abs(v) - STICK_DEADZONE) / (1 - STICK_DEADZONE) * (1 if v > 0 else -1)


def trigger(v):
    return (v + 1) / 2  # -1..1 to 0..1


def check_mode(path, name):
    print(f'found {name} at {path}')
    print('press buttons and move sticks. Ctrl+C to quit. the arm is not used.')
    pad = Pad(path)
    last = ''
    try:
        while True:
            pad.poll()
            for b in pad.pressed:
                print(f'\npressed {b}')
            line = '  '.join(f'{k}={pad.axes[k]:+.2f}'
                             for k in ('lx', 'ly', 'rx', 'ry', 'l2', 'r2'))
            if line != last:
                print('\r' + line + '   ', end='', flush=True)
                last = line
            time.sleep(0.02)
    except KeyboardInterrupt:
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--calib', default='config/observo_follower.json')
    ap.add_argument('--js', default=None, help='joystick device, found by name if left out')
    ap.add_argument('--check', action='store_true', help='test the controller only')
    ap.add_argument('--flip', default='',
                    help='comma list of joints to reverse, e.g. shoulder_lift,elbow_flex')
    ap.add_argument('--rate', type=float, default=20.0)
    args = ap.parse_args()

    path, name = (args.js, args.js) if args.js else find_pad()
    if not path:
        print('no DualSense found. plug it in by USB and check: ls /dev/input/js*')
        return
    if args.check:
        check_mode(path, name)
        return

    from read_joints import JOINTS, make_bus

    flip = {j.strip() for j in args.flip.split(',') if j.strip()}
    pad = Pad(path)
    bus = make_bus(args.port, args.calib)
    bus.connect()
    calib = bus.calibration
    lo = {n: calib[n].range_min + LIMIT_MARGIN for n, _ in JOINTS}
    hi = {n: calib[n].range_max - LIMIT_MARGIN for n, _ in JOINTS}

    # goal = where the arm is, then torque on, so it doesn't jump
    present = {k: int(v) for k, v in bus.sync_read('Present_Position', normalize=False).items()}
    goal = {k: float(v) for k, v in present.items()}
    bus.sync_write('Goal_Position', {k: int(v) for k, v in goal.items()}, normalize=False)
    bus.enable_torque()
    print(f'controller: {name}')
    print('torque ON. hold L1 to move, R1 for fine. circle or Ctrl+C = stop.')
    print('keep a hand near the arm. it drops when you stop.')

    os.makedirs('data/poses', exist_ok=True)
    pose_file = f"data/poses/poses_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    saved = 0
    speed_i = 1
    dpad_held = False
    period = 1.0 / args.rate
    temp_max, last_temp_check, last_print = 0, 0.0, 0.0
    reason = 'Ctrl+C'

    try:
        while True:
            t0 = time.monotonic()
            pad.poll()
            if pad.lost:
                print('\ncontroller lost. holding the arm where it is. '
                      'plug it back in and restart.')
                pad.lost = False

            if 'circle' in pad.pressed:
                reason = 'circle'
                break
            # D-pad shows up as an axis: up is -1, down is +1. one speed change per press
            dy = pad.axes['dpad_y']
            if abs(dy) > 0.5 and not dpad_held:
                speed_i = min(speed_i + 1, len(SPEEDS) - 1) if dy < 0 else max(speed_i - 1, 0)
            dpad_held = abs(dy) > 0.5

            present = {k: int(v) for k, v in
                       bus.sync_read('Present_Position', normalize=False).items()}

            if pad.buttons['l1']:
                rate = SPEEDS[speed_i] * (0.25 if pad.buttons['r1'] else 1.0)
                step = rate / DEG * period  # counts this tick at full input
                cmd = {
                    'shoulder_pan': stick(pad.axes['lx']),
                    'shoulder_lift': -stick(pad.axes['ly']),  # stick up is negative
                    'elbow_flex': -stick(pad.axes['ry']),
                    'wrist_flex': stick(pad.axes['rx']),
                    'wrist_roll': trigger(pad.axes['r2']) - trigger(pad.axes['l2']),
                    'gripper': ((1.0 if pad.buttons['cross'] else 0.0)
                                - (1.0 if pad.buttons['square'] else 0.0)),
                }
                for n, v in cmd.items():
                    if n in flip:
                        v = -v
                    g = goal[n] + v * step
                    # don't let the goal run far ahead of the joint, or past its limits
                    g = min(max(g, present[n] - MAX_LEAD), present[n] + MAX_LEAD)
                    goal[n] = min(max(g, lo[n]), hi[n])
                bus.sync_write('Goal_Position', {k: int(round(v)) for k, v in goal.items()},
                               normalize=False)

            if 'triangle' in pad.pressed:
                deg = bus.sync_read('Present_Position')
                new = not os.path.exists(pose_file)
                with open(pose_file, 'a', newline='') as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(['time'] + [f'{n}_raw' for n, _ in JOINTS]
                                   + [f'{n}_norm' for n, _ in JOINTS])
                    w.writerow([datetime.now().isoformat(timespec='seconds')]
                               + [present[n] for n, _ in JOINTS]
                               + [round(deg[n], 2) for n, _ in JOINTS])
                saved += 1
                print(f'\nsaved pose {saved} to {pose_file}')

            if t0 - last_temp_check > 1.0:
                temp_max = max(int(v) for v in bus.sync_read('Present_Temperature').values())
                last_temp_check = t0
                if temp_max >= TEMP_STOP:
                    reason = f'servo at {temp_max} C'
                    break

            if t0 - last_print > 0.2:
                state = 'MOVE' if pad.buttons['l1'] else 'hold'
                fine = ' fine' if pad.buttons['r1'] else ''
                warn = ' HOT' if temp_max >= TEMP_WARN else ''
                print(f'\r{state:4}{fine:5} {SPEEDS[speed_i]:2} deg/s  {temp_max}C{warn}  '
                      f'poses {saved}   ', end='', flush=True)
                last_print = t0

            wait = period - (time.monotonic() - t0)
            if wait > 0:
                time.sleep(wait)
    except KeyboardInterrupt:
        pass
    finally:
        bus.disable_torque()
        print(f'\nstopped ({reason}). torque OFF')
        bus.disconnect(disable_torque=True)
        os.close(pad.fd)


if __name__ == '__main__':
    main()
