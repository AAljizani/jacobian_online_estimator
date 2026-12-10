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
# controls the pace. Needs bringup running and install/setup.bash sourced.
#
# Two ways to run it.
#
# Learning demo (for the presentation). Targets and the measured starting Jacobian come from a
# prep file made before the talk with scripts/prepare_batch.py. The arm starts from a Jacobian
# that is wrong on purpose (--wrong, names from wrong_j0.py, for example flip_pan: the base
# joint's column with the wrong sign, as if the arm thought the base turned the other way). The
# estimator has to learn its way out live, so the first target takes a longer, crooked path
# and the next ones get straighter. Nothing is scripted, the motion is the real estimator.
# The arm goes from target to target without going back to the start pose. With
# --home-between it holds at each reached target until Enter, then shows the next target, goes
# back to the start pose, waits --show-target-s and servos to it. Targets named in --chain start
# from where the arm is instead.
#
#   /usr/bin/python3 scripts/demo.py --prep data/demo/<date>_demo_prep.yaml --wrong flip_pan
#
# Teach demo (the first live demo). Each target is taught by moving there, then the arm goes
# back to the start pose and servos to it.
#
#   /usr/bin/python3 scripts/demo.py
#   /usr/bin/python3 scripts/demo.py --targets "8 -6 5 7 10" "-6 4 -5 -6 -10"
#   /usr/bin/python3 scripts/demo.py --skip-explore
#
# Steps of the teach demo:
#   1. torque on (the servos hold where the arm is, nothing jumps)
#   2. go to the start pose
#   3. test moves, which give the estimator its starting Jacobian (skipped with --skip-explore,
#      then the J from earlier in the same bringup is used)
#   4. for each target: go to start plus the offset, save that marker pose as the target, go
#      back to the start pose, then servo to the target with the camera and print the error
#
# The defaults are the start pose and the target from the first live runs (2026-12-05).
# Offsets have to be 15 deg or less. The arm ends where it is with torque on. Torque off
# drops the arm, so this script never turns it off. The learning demo stops the arm if a joint
# gets more than --max-excursion-deg from the start pose, the same guard as the batches. A
# target that is --far-from-deg or more out on a joint (the base turn that shows ID 8) lets
# that joint go up to --far-margin-deg past the target instead, for that target only. For a
# target run from where the arm is (--chain), the range also covers where the leg starts,
# so a long jump from one far target to another is allowed.
#
# Enter in this terminal or Enter/Space in the demo screen's window (demo_next) goes on to the
# next step. --estimator kalman broyden runs the targets once per method, each from the same
# wrong starting Jacobian, and prints the times side by side at the end. demo_status tells the
# screen which run and which target it is on, and 'done' at the end.
#
# Ctrl-C at any point calls the controller's stop service, which holds the arm where it is.
# Run it only when someone is at the arm with a hand near the stop.
import argparse
import select
import sys
import threading
import time

from jacobian_online_estimator.controller_client import ControllerClient
from jacobian_online_estimator.wrong_j0 import condition_j0
import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Empty, String
import yaml

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
TARGET_DEG = [8.0, -6.0, 5.0, 7.0, 10.0]
MAX_OFFSET_DEG = 15.0


NEXT = threading.Event()  # set by Enter or Space in the demo screen's window (demo_next)


def pause(text):
    """Wait for Enter here or Enter/Space in the screen window. Presses made before are dropped."""
    print(f'\n{text}\n  press Enter (here or on the screen) ', end='', flush=True)
    NEXT.clear()
    while True:
        if NEXT.is_set():
            print('(screen)')
            return
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            if not sys.stdin.readline():
                raise EOFError('stdin closed')
            return


def offsets(text):
    deg = [float(v) for v in text.split()]
    if len(deg) != 5 or max(abs(v) for v in deg) > MAX_OFFSET_DEG:
        raise argparse.ArgumentTypeError(
            f'a target is 5 offsets in deg, each {MAX_OFFSET_DEG:.0f} or less')
    return deg


def wrong_j0(J0, names):
    """Apply each wrong J0 condition in turn, so two mistakes can be stacked."""
    J = np.asarray(J0, dtype=float).reshape(6, 5)
    for name in names:
        J = condition_j0(J, name)
    return J


def target_guard(c, start_deg, offsets_deg, max_deg, margin_deg, far_deg, from_deg=None):
    """
    Make a check for wait_done that stops when a joint leaves its allowed range.

    The range is max_deg either side of the start pose. On a joint where the target, or the
    place the leg starts from (from_deg, offsets from the start pose, for a target that does
    not start at the start pose), is far_deg or more from the start pose, the range covers
    both of them plus margin_deg past each (or max_deg, whichever is further).
    """
    if max_deg <= 0:
        return None
    start = np.radians(start_deg)
    o = np.asarray(offsets_deg, float)
    f = o if from_deg is None else np.asarray(from_deg, float)
    far = np.maximum(np.abs(o), np.abs(f)) >= far_deg
    lo = np.where(far, np.minimum(-max_deg, np.minimum(o, f) - margin_deg), -max_deg)
    hi = np.where(far, np.maximum(max_deg, np.maximum(o, f) + margin_deg), max_deg)

    def guard():
        if c.q is None:
            return None
        off = np.degrees(c.q - start)
        out = (off < lo) | (off > hi)
        if out.any():
            j = int(np.argmax(out))
            return (f'guard: joint {j + 1} {off[j]:+.1f} deg from the start pose, allowed '
                    f'{lo[j]:+.0f} to {hi[j]:+.0f}')
        return None
    return guard


def learning_demo(demo, args):
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    labels = args.order or list(prep['targets'])
    missing = [k for k in labels if k not in prep['targets']]
    if missing:
        raise RuntimeError(f'targets {missing} are not in {args.prep}')
    J0 = wrong_j0(prep['j0']['jacobian'], args.wrong)
    wrong = ' and '.join(args.wrong) if args.wrong else 'none, the measured one'

    pause('Step 1: torque on. The arm holds where it is. Hand near the stop.')
    print(f'    {demo.torque_on()}')
    results = {}
    for r, est in enumerate(args.estimator, 1):
        run = f'run {r} of {len(args.estimator)}, {est}: ' if len(args.estimator) > 1 else ''
        demo.status(f'run {est} {r} {len(args.estimator)}')
        pause(f'{run}go to the start pose {prep["start_deg"]} deg.')
        print(f'    {demo.goto(prep["start_deg"])}')
        demo.set_estimator(est)
        pause(f'{run}give the {est} estimator its starting Jacobian. Mistake: {wrong}.')
        demo.send_j0(J0)
        print('    sent')
        results[est] = run_targets(demo, args, prep, labels, run)
    demo.status('done')
    if len(results) > 1:
        print('\nTime to reach each target (s)')
        print('target ' + ''.join(f'{e:>10s}' for e in results))
        for i, k in enumerate(labels):
            print(f'{k:6s} ' + ''.join(f'{results[e][i]:10.1f}' for e in results))
        print('total  ' + ''.join(f'{sum(results[e]):10.1f}' for e in results))


def run_targets(demo, args, prep, labels, run):
    times = []
    for i, k in enumerate(labels, 1):
        # after a target is reached the arm holds there (green ring and the time on the
        # screen) until Enter. Only then does it go back to the start pose for the next one
        home = args.home_between and i > 1 and k not in args.chain
        t = prep['targets'][k]
        here = None if home or i == 1 or demo.q is None else (
            np.degrees(demo.q) - np.asarray(prep['start_deg']))
        guard = target_guard(demo, prep['start_deg'], t['offsets_deg'],
                             args.max_excursion_deg, args.far_margin_deg, args.far_from_deg,
                             here)
        if home:
            pause(f'{run}target {i} of {len(labels)} ({k}): back to the start pose, then servo '
                  'to it.')
            # the new target goes up first, so the old green ring is gone once the arm leaves it
            demo.status(f'target {i} {len(labels)} {k}')
            demo.set_target(t['p'], t['R'])
            print(f'    back to the start pose: {demo.goto(prep["start_deg"])}')
            time.sleep(args.show_target_s)
        elif i > 1:
            # chained: the reached target stays green on the screen until Enter, then the
            # next one goes up and the arm goes to it from where it is
            pause(f'{run}target {i} of {len(labels)} ({k}): servo to it from here.')
            demo.status(f'target {i} {len(labels)} {k}')
            demo.set_target(t['p'], t['R'])
            time.sleep(args.show_target_s)
        else:
            demo.status(f'target {i} {len(labels)} {k}')
            demo.set_target(t['p'], t['R'])
            pause(f'{run}target {i} of {len(labels)} ({k}) is on the screen. Servo to it.')
        demo.step = None
        since, t0 = len(demo.states), time.time()
        demo.trigger('start')
        result = demo.wait_done(since, args.leg_limit_s, show_error=True, guard=guard)
        dt = time.time() - t0
        if not result.startswith('reached'):
            raise RuntimeError(f'target {i}: {result}')
        times.append(dt)
        print(f'    {result}, in {dt:.1f} s')
        print('    times so far: ' + ', '.join(f'{v:.1f} s' for v in times))
    return times


def teach_demo(demo, args):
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


def main():
    ap = argparse.ArgumentParser(description='ObserVo demo, one step at a time')
    ap.add_argument('--prep', help='learning demo: prep yaml with the targets and the '
                    'measured starting Jacobian')
    ap.add_argument('--wrong', nargs='*', default=['flip_pan'],
                    help='learning demo: mistakes in the starting Jacobian, applied in order '
                    '(wrong_j0.py names). Give none for the measured J')
    ap.add_argument('--estimator', nargs='+', default=['kalman'], choices=('broyden', 'kalman'),
                    help='learning demo: one or more, run one after the other over the same '
                         'targets, each from the same wrong starting Jacobian. The screen '
                         'compares them at the end')
    ap.add_argument('--order', nargs='+', help='learning demo: target labels in order, '
                    'default all targets in the prep file')
    ap.add_argument('--home-between', action='store_true',
                    help='learning demo: go back to the start pose (joint move, no Jacobian) '
                    'before each target after the first, so every trip starts from the same '
                    'place')
    ap.add_argument('--leg-limit-s', type=float, default=30.0)
    ap.add_argument('--max-excursion-deg', type=float, default=20.0)
    ap.add_argument('--show-target-s', type=float, default=1.5,
                    help='with --home-between: time the arm waits at the start pose, with the new '
                         'target on the screen, before it servos to it')
    ap.add_argument('--chain', nargs='*', default=[],
                    help='targets that start from the last target, not the start pose, with '
                         '--home-between (the steps of a long base turn)')
    ap.add_argument('--far-margin-deg', type=float, default=10.0,
                    help='how far past a far target a joint may go')
    ap.add_argument('--far-from-deg', type=float, default=15.0,
                    help='a target this far or further on a joint counts as far for it')
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--targets', type=offsets, nargs='+', default=[TARGET_DEG],
                    help='one or more targets, each "5 offsets in deg" from the start pose')
    ap.add_argument('--skip-explore', action='store_true',
                    help='keep the Jacobian from earlier in this bringup')
    args = ap.parse_args()
    for name in args.wrong:
        condition_j0(np.eye(6, 5), name)  # an unknown name fails here, before the arm moves

    demo = ControllerClient('observo_demo')
    demo.node.create_subscription(Empty, 'demo_next', lambda m: NEXT.set(), 10)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    status_pub = demo.node.create_publisher(String, 'demo_status', latched)
    demo.status = lambda text: status_pub.publish(String(data=text))
    try:
        print(f'controller: {demo.wait_for_bringup()}')
        if args.prep:
            learning_demo(demo, args)
        else:
            teach_demo(demo, args)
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
        try:
            demo.trigger('stop')
        except RuntimeError:
            pass
        print(f'\nstopped the demo: {e}')
        sys.exit(1)
    finally:
        demo.close()


if __name__ == '__main__':
    main()
