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


# Runs the demo one step at a time and waits for Enter before each step, so whoever presents
# controls the pace. Needs bringup running (any estimator) and install/setup.bash sourced.
#
#   /usr/bin/python3 scripts/demo.py
#   /usr/bin/python3 scripts/demo.py --targets "8 -6 5 7 10" "-6 4 -5 -6 -10"
#   /usr/bin/python3 scripts/demo.py --skip-explore
#
# Steps:
#   1. torque on (the servos hold where the arm is, nothing jumps)
#   2. go to the start pose
#   3. test moves, which give the estimator its starting Jacobian (skipped with --skip-explore,
#      then the J from earlier in the same bringup is used)
#   4. for each target: go to start plus the offset, save that marker pose as the target, go
#      back to the start pose, then servo to the target with the camera and print the error
#
# The defaults are the start pose and the target from the first live runs (2026-12-05).
# Offsets have to be 15 deg or less. The arm ends at the start pose with torque on. Torque off
# drops the arm, so this script never turns it off.
#
# Ctrl-C at any point calls the controller's stop service, which holds the arm where it is.
# Run it only when someone is at the arm with a hand near the stop.
import argparse
import sys
import time

from jacobian_online_estimator.controller_client import ControllerClient

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
TARGET_DEG = [8.0, -6.0, 5.0, 7.0, 10.0]
MAX_OFFSET_DEG = 15.0


def pause(text):
    input(f'\n{text}\n  press Enter ')


def offsets(text):
    deg = [float(v) for v in text.split()]
    if len(deg) != 5 or max(abs(v) for v in deg) > MAX_OFFSET_DEG:
        raise argparse.ArgumentTypeError(
            f'a target is 5 offsets in deg, each {MAX_OFFSET_DEG:.0f} or less')
    return deg


def main():
    ap = argparse.ArgumentParser(description='ObserVo demo, one step at a time')
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--targets', type=offsets, nargs='+', default=[TARGET_DEG],
                    help='one or more targets, each "5 offsets in deg" from the start pose')
    ap.add_argument('--skip-explore', action='store_true',
                    help='keep the Jacobian from earlier in this bringup')
    args = ap.parse_args()

    demo = ControllerClient('observo_demo')
    try:
        print(f'controller: {demo.wait_for_bringup()}')

        pause('Step 1: torque on. The arm holds where it is. Hand near the stop.')
        print(f'    {demo.torque_on()}')

        pause(f'Step 2: go to the start pose {args.start_deg} deg.')
        print(f'    {demo.goto(args.start_deg)}')

        if not args.skip_explore:
            pause('Step 3: test moves. Each joint moves out and back, and the camera measures '
                  'how the marker moves. That gives the starting Jacobian.')
            print(f'    {demo.run_service("explore", "idle: test moves done", 60.0)}')

        for i, off in enumerate(args.targets, 1):
            goal = [s + o for s, o in zip(args.start_deg, off)]
            pause(f'Target {i}: go to start plus {off} deg and save the marker pose there '
                  'as the target.')
            print(f'    {demo.goto(goal)}')
            print(f'    {demo.run_service("set_target_here", "idle: target captured", 10.0)}')
            pause('Back to the start pose.')
            print(f'    {demo.goto(args.start_deg)}')
            pause(f'Target {i}: servo to the target with the camera and the estimated '
                  'Jacobian.')
            # forget the last step of the previous target, so the first error printed is
            # from this target
            demo.step = None
            t0 = time.time()
            result = demo.run_service('start', 'reached', 30.0, show_error=True)
            print(f'    {result}, in {time.time() - t0:.1f} s')

        print('\nDone. The arm is holding with torque on. Torque off drops it, so keep a hand '
              'under it if you turn torque off.')
    except KeyboardInterrupt:
        print('\nCtrl-C, sending stop')
        try:
            demo.trigger('stop')
            print('    stopped, the arm is holding where it is')
        except RuntimeError as e:
            print(f'    {e}')
        sys.exit(1)
    except RuntimeError as e:
        print(f'\nstopped the demo: {e}')
        sys.exit(1)
    finally:
        demo.close()


if __name__ == '__main__':
    main()
