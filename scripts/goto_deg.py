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

# Sends the arm through one or more joint poses given in degrees, in order. Needs bringup
# running and install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/goto_deg.py --pose 3.6 -76 10 -3 3.6 --pose 3.6 -60 -58 -40 3.6
#
# Used to get to a start pose that is far from where the arm is, through a pose in between, so
# each goto stays well inside the controller's goto_timeout_s (15 s at 10 deg/s). Turns torque
# on first if --torque-on is given. Leaves torque on and the arm holding at the last pose.
import argparse
import sys

from jacobian_online_estimator.controller_client import ControllerClient


def main():
    ap = argparse.ArgumentParser(description='goto joint poses in deg, in order')
    ap.add_argument('--pose', type=float, nargs=5, action='append', required=True,
                    metavar='DEG')
    ap.add_argument('--torque-on', action='store_true')
    args = ap.parse_args()
    c = ControllerClient('observo_goto_deg')
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input(f'{len(args.pose)} gotos. Hand near the stop. Enter ')
        if args.torque_on:
            print(f'  {c.torque_on()}')
        for deg in args.pose:
            print(f'  {deg}: {c.goto(deg)}', flush=True)
    except (KeyboardInterrupt, RuntimeError) as err:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        sys.exit(f'stopped: {err}')
    finally:
        c.close()


if __name__ == '__main__':
    main()
