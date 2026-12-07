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
# Moves the arm between the start pose and a far pose a few times and records it, to measure
# how much the arm shakes while it moves. Run it once with smooth_time_s:=0 (old jumps to every
# goal) and once with the params file value, then compare with analysis/shake_compare.py.
# Needs bringup running and install/setup.bash sourced. The arm moves: run it only with a hand
# near the stop.
#
#   ros2 launch jacobian_online_estimator bringup.launch.py smooth_time_s:=0
#   /usr/bin/python3 scripts/shake_test.py --name jump --operator Abdullah
#
# The far pose defaults to the reach1 step at 150 mm out (346 mm from the pan axis), where the
# marker is still seen. Out and back are each one goto. A trial logger records everything to
# data/raw/trials/<date>_shake_<name>.
import argparse
from datetime import datetime
import os
import sys
import time

from jacobian_online_estimator.controller_client import ControllerClient
from run_batch import Logger


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='record the arm moving, to measure shake')
    ap.add_argument('--name', required=True)
    ap.add_argument('--operator', required=True)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--pause', type=float, default=1.0, help='s held at each end')
    ap.add_argument('--start-deg', type=float, nargs=5,
                    default=[3.21, -91.65, 78.24, 34.02, 3.21])
    ap.add_argument('--far-deg', type=float, nargs=5, default=[3.21, 1.38, 22.62, -3.4, 3.21])
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    trial_id = f'{datetime.now():%Y%m%d}_shake_{args.name}'
    if os.path.exists(os.path.join(args.trials_dir, trial_id)):
        sys.exit(f'{trial_id} already exists, it is never replaced')
    c = ControllerClient('observo_shake_test')
    logger, status = None, 'complete'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        print(f'  {c.torque_on()}')
        print(f'  start pose: {c.goto(args.start_deg)}')
        note = (f'shake test, {args.repeats} times start to far pose {args.far_deg} and back')
        logger = Logger(repo, args.trials_dir, trial_id, 'shake', 0, args.operator, note)
        time.sleep(args.pause)
        for k in range(args.repeats):
            print(f'  {k + 1} out: {c.goto(args.far_deg)}', flush=True)
            time.sleep(args.pause)
            print(f'  {k + 1} back: {c.goto(args.start_deg)}', flush=True)
            time.sleep(args.pause)
    except KeyboardInterrupt:
        status = 'stopped by Ctrl-C, arm left holding where it was'
        c.trigger('stop')
    except RuntimeError as err:
        status = f'stopped: {err}'
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
    finally:
        print(logger.stop() if logger else 'no logger')
        c.close()
    print(status)


if __name__ == '__main__':
    main()
