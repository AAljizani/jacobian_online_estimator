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


# Records everything for a while with the arm still: the marker noise and encoder readings in
# whatever state the arm is in (torque on and holding, or torque off). Sends no commands, so
# nothing moves. Needs bringup running and install/setup.bash sourced. Nobody should touch the
# arm or the table while it records.
#
#   /usr/bin/python3 scripts/record_rest.py --name torque_on_start --seconds 60 \
#       --operator Abdullah --notes "holding at the start pose"
#
# Saves a trial folder data/raw/trials/<date>_rest_<name>/ through the trial logger (read-only).
# analysis/marker_noise.py and analysis/joint_flicker.py read it.
import argparse
from datetime import datetime
import os
import sys
import time

from run_batch import Logger


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='record the arm at rest, sends no commands')
    ap.add_argument('--name', required=True, help='letters, digits and _, like torque_on_start')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--operator', required=True)
    ap.add_argument('--notes', default='')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()
    if not args.name.replace('_', '').isalnum():
        sys.exit('name: letters, digits and _ only')
    trial_id = f'{datetime.now():%Y%m%d}_rest_{args.name}'
    if os.path.exists(os.path.join(args.out_dir, trial_id)):
        sys.exit(f'{trial_id} already exists, a recording is never replaced')
    logger = Logger(repo, args.out_dir, trial_id, 'rest', -1, args.operator,
                    f'rest recording, {args.seconds:g} s. {args.notes}')
    print(f'recording {trial_id} for {args.seconds:g} s, keep off the arm and the table',
          flush=True)
    try:
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        print('stopped early by Ctrl-C')
    print(logger.stop())


if __name__ == '__main__':
    main()
