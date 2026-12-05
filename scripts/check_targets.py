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


# Checks each target before a batch: goes to the start pose plus the target's offsets, then
# watches the gripper marker for a few seconds. Servoes nothing, only gotos. Needs bringup
# running and install/setup.bash sourced. The arm moves: run it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/check_targets.py --targets "8 -6 5 7 10" "-6 4 -5 -6 -10"
#
# For the start pose and each target it prints the share of frames with a gripper pose, the
# largest ambiguity, and how far each joint stopped from its goal. A target is OK when the
# gripper pose is in at least 95 percent of frames and the ambiguity stays under
# --max-ambiguity (the estimator gate's max_ambiguity, 0.6 in params.yaml). Prints only, saves
# nothing. The arm ends at the start pose.
import argparse
import sys

from jacobian_online_estimator.controller_client import ControllerClient
import numpy as np

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
MAX_OFFSET_DEG = 15.0


def offsets(text):
    deg = [float(v) for v in text.split()]
    if len(deg) != 5 or max(abs(v) for v in deg) > MAX_OFFSET_DEG:
        raise argparse.ArgumentTypeError(
            f'a target is 5 offsets in deg, each {MAX_OFFSET_DEG:.0f} or less')
    return deg


def look(c, name, goal, seconds, max_amb):
    c.goto(goal)
    frac, amb, n = c.gripper_seen(seconds)
    off = np.degrees(c.q) - np.asarray(goal) if c.q is not None else [float('nan')] * 5
    ok = frac >= 0.95 and amb < max_amb
    print(f'{name:10s} {"OK   " if ok else "CHECK"} gripper pose in {100 * frac:5.1f}% of {n} '
          f'frames, max ambiguity {amb:.3f}, joints minus goal (deg) '
          f'{np.round(off, 1).tolist()}')
    return ok


def main():
    ap = argparse.ArgumentParser(description='check targets before a batch')
    ap.add_argument('--targets', type=offsets, nargs='+', required=True)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--seconds', type=float, default=2.0)
    ap.add_argument('--max-ambiguity', type=float, default=0.6)
    args = ap.parse_args()

    c = ControllerClient('observo_check_targets')
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input('Torque on, then gotos to each target and back. Hand near the stop. Enter ')
        print(c.torque_on())
        results = [look(c, 'start', args.start_deg, args.seconds, args.max_ambiguity)]
        for i, off in enumerate(args.targets, 1):
            goal = [s + o for s, o in zip(args.start_deg, off)]
            results.append(look(c, f'target {i}', goal, args.seconds, args.max_ambiguity))
            c.goto(args.start_deg)
        print('all OK' if all(results) else 'some poses need a look (CHECK)')
    except KeyboardInterrupt:
        print('\nCtrl-C, sending stop')
        c.trigger('stop')
        sys.exit(1)
    except RuntimeError as err:
        sys.exit(f'stopped: {err}')
    finally:
        c.close()


if __name__ == '__main__':
    main()
