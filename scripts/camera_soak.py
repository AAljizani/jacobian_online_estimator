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


# Run the camera for a while doing one thing over and over, and stop at the first failure, to
# find out what makes it get stuck (stalls, or all black frames at full rate).
#
# Modes:
#   stream  open once and read frames the whole time, no control writes
#   open    open, read 100 frames, close, again and again. No control writes
#   lock    open, lock_exposure, read 100 frames, close, again and again (what the scripts do)
#
#   /usr/bin/python3 scripts/camera_soak.py --mode open --minutes 10 --out <file>.csv
#
# One csv row per second (stream) or per cycle (open, lock): time, cycle, frames read, fps,
# image mean, the controls read back, and the result. On a failure it also records the size of
# the raw MJPG frames and the last kernel log lines about the camera.

import argparse
import csv
from datetime import datetime
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.camera_settings import (  # noqa: E402, I100
    get_controls, lock_exposure, open_camera)

DEVICE = '/dev/video0'
BLACK = 5.0  # image mean below this counts as a black frame


def read_frames(cap, n=None, seconds=None):
    """Read n frames or for some seconds. Return (frames read, fps, mean gray, failed)."""
    t0, k, means = time.time(), 0, []
    while (n is None or k < n) and (seconds is None or time.time() - t0 < seconds):
        ok, f = cap.read()
        if not ok:
            return k, k / (time.time() - t0), float(np.mean(means)) if means else 0.0, True
        if k % 10 == 0:
            means.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean())
        k += 1
    return k, k / (time.time() - t0), float(np.mean(means)), False


def raw_sizes():
    cap = open_camera(0)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    sizes = []
    for _ in range(10):
        ok, f = cap.read()
        if not ok:
            break
        sizes.append(f.size)
    cap.release()
    return sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['stream', 'open', 'lock'], required=True)
    ap.add_argument('--minutes', type=float, default=10)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f'{args.out} already exists')

    f = open(args.out, 'w', newline='')
    w = csv.writer(f)
    w.writerow(['time', 'cycle', 'frames', 'fps', 'mean', 'locked', 'auto_exposure',
                'exposure_100us', 'gain', 'result'])
    end = time.time() + 60 * args.minutes
    cycle, failure = 0, None
    cap = open_camera(0) if args.mode == 'stream' else None
    while time.time() < end and failure is None:
        locked = ''
        if args.mode != 'stream':
            cap = open_camera(0)
            if args.mode == 'lock':
                locked = int(lock_exposure(cap, DEVICE))
            n, fps, mean, failed = read_frames(cap, n=100)
            cap.release()
        else:
            n, fps, mean, failed = read_frames(cap, seconds=1.0)
        ctrls = get_controls(DEVICE)
        result = 'read_failed' if failed else ('black' if mean < BLACK else (
            'lock_failed' if locked == 0 else 'ok'))
        w.writerow([datetime.now().isoformat(timespec='milliseconds'), cycle, n, f'{fps:.1f}',
                    f'{mean:.1f}', locked, ctrls.get('auto_exposure'),
                    ctrls.get('exposure_time_absolute'), ctrls.get('gain'), result])
        f.flush()
        if result != 'ok':
            failure = result
        cycle += 1
    if cap is not None and args.mode == 'stream':
        cap.release()

    print(f'{args.mode}: {cycle} {"seconds" if args.mode == "stream" else "cycles"}, '
          f'{"stopped on " + failure if failure else "no failure"}', flush=True)
    if failure:
        sizes = raw_sizes()
        log = subprocess.run(['journalctl', '-k', '--since', '-15min', '--no-pager'],
                             capture_output=True, text=True).stdout
        cam = [ln for ln in log.splitlines() if 'usb 1-3' in ln or 'uvc' in ln.lower()][-5:]
        f.write(f'# failure at {datetime.now().isoformat(timespec="seconds")}: {failure}\n')
        f.write(f'# raw MJPG frame sizes after the failure (bytes): {sizes}\n')
        for ln in cam:
            f.write(f'# kernel: {ln}\n')
        print(f'raw frame sizes after: {sizes}', flush=True)
        print('\n'.join(cam), flush=True)
    f.close()


if __name__ == '__main__':
    main()
