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


# Start of session check for the rig. Read only: it never turns torque on or moves the arm.
#
# Camera: checks the exposure is still locked (it resets to auto when the camera is unplugged
# or the PC restarts) and puts it back if not, then checks the frame rate and that the
# markers that should be in view are detected.
# Camera USB: checks USB power saving is off for the camera and counts how many times it
# dropped off USB and came back since the PC started (from the kernel log).
# Servos: checks all 6 answer, torque is off, temperatures, and that the homing offsets
# still match the locked calibration file.
# Camera bump check: compares where the fixed markers sit in the image with a saved
# reference. Save one with --save-reference once the rig is final.
#
# Run with the system Python, from the repo root, with nothing else using the camera or the bus:
#   /usr/bin/python3 scripts/check_rig.py

import argparse
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.camera_settings import (  # noqa: E402, I100
    EXPOSURE, GAIN, get_controls, lock_exposure, open_camera)
from jacobian_online_estimator.feetech_bus import BusError, open_bus  # noqa: E402
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402
from jacobian_online_estimator.marker_pose import pick_one_per_id  # noqa: E402

ARM_MARKERS = [1]  # gripper marker facing the camera in the rest pose
WALL_MARKERS = [2, 3, 4]  # fixed markers: 2 and 3 on the wall, 4 upright on the table (2026-12-03)
TEMP_WARN = 50
BUMP_PX = 1.0  # wall marker shift in pixels that counts as "something moved"
BRIGHT_TOL = 0.05  # fixed marker white level change (fraction) that counts as "brightness changed"

problems = []


def say(ok, text):
    print(('  OK     ' if ok else '  CHECK  ') + text)
    if not ok:
        problems.append(text)


def gray_frames(cap, n):
    frames, stamps = [], []
    for _ in range(n):
        ok, f = cap.read()
        stamps.append(time.monotonic())
        if ok:
            frames.append(cv2.rotate(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180))
    return frames, stamps


def check_camera(args):
    print('camera')
    device = f'/dev/video{args.device}'
    if not os.path.exists(device):
        say(False, f'{device} not found. Is the camera plugged in?')
        return None
    before = get_controls(device)
    cap = open_camera(args.device)
    for _ in range(20):  # the first frames after opening are slow and can be black
        cap.read()
    found, _ = gray_frames(cap, 30)
    # how the camera was found, before the lock. After a reconnect it comes up bright even
    # with the controls right (see camera_settings.py), so this is worth keeping track of
    print(f'         as found: controls {before}, image mean '
          f'{np.mean([g.mean() for g in found]) if found else float("nan"):.1f}')
    locked = lock_exposure(cap, device)
    say(locked, f'exposure locked: auto pass, then manual {EXPOSURE / 10:g} ms, gain {GAIN}')
    frames, stamps = gray_frames(cap, 100)
    cap.release()
    fps = 1 / np.diff(stamps).mean()
    say(len(frames) == 100 and fps > 90, f'{len(frames)}/100 frames, {fps:.1f} fps')
    if not frames:
        return None
    # the camera sometimes gets stuck sending all black frames at full rate, with no stall and
    # no USB error. Only a replug fixed it (2026-12-04)
    mean = float(np.mean([g.mean() for g in frames]))
    say(mean > 5, f'image not black (mean {mean:.1f}). If black, replug the camera')

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    seen, white = {}, {}
    for g in frames:
        corners, ids, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
        # one detection per id. OpenCV sometimes finds the same marker twice, nested, which
        # made ID 4 show up more often than there were frames (see marker_pose.py)
        found = pick_one_per_id(corners, ids.flatten()) if ids is not None else {}
        for i, c in found.items():
            seen.setdefault(int(i), []).append(c.mean(0))
            x0, y0 = np.floor(c.min(0)).astype(int)
            x1, y1 = np.ceil(c.max(0)).astype(int)
            patch = g[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
            white.setdefault(int(i), []).append(np.percentile(patch, 95))
    for i in ARM_MARKERS + WALL_MARKERS:
        n = len(seen.get(i, []))
        say(n >= 95, f'ID {i} detected in {n}/{len(frames)} frames')
    print(f'         image mean {np.mean([g.mean() for g in frames]):.1f} (106.8 on 2026-12-03 '
          'with the arm in the rest pose and the lamp on the arm)')
    return {'centers': {i: np.mean(seen[i], axis=0).tolist() for i in WALL_MARKERS if i in seen},
            'white': {i: float(np.mean(white[i])) for i in WALL_MARKERS if i in white}}


def check_usb(args):
    # The camera drops off USB by itself sometimes and most drops come back within a second,
    # so nobody notices. The kernel log keeps every one, so count them since the PC started.
    print('camera USB')
    usb_dev = os.path.realpath(f'/sys/class/video4linux/video{args.device}/device/..')
    try:
        with open(os.path.join(usb_dev, 'power', 'control')) as f:
            power = f.read().strip()
        say(power == 'on', f'USB power saving off (power/control is "{power}")')
    except OSError:
        say(False, 'could not read the camera USB power setting')
    out = subprocess.run(['journalctl', '-k', '-b', '--no-pager', '-o', 'short-iso'],
                         capture_output=True, text=True)
    if out.returncode != 0:
        say(False, 'could not read the kernel log: ' + out.stderr.strip()[:100])
        return
    found, failed = [], []
    for line in out.stdout.splitlines():
        if 'Found UVC' in line and 'Arducam OV9281' in line:
            found.append(line.split()[0][:19])
        elif 'uvcvideo' in line and 'Failed to initialize' in line:
            failed.append(line.split()[0][:19])
    reconnects = found[1:]  # the first one is the camera showing up at boot
    if reconnects:
        print('         reconnect times: ' + ', '.join(t[11:] for t in reconnects[-10:]))
    say(not reconnects, f'camera reconnected {len(reconnects)} time(s) since boot '
        '(replugging by hand counts too)')
    say(not failed, f'camera failed to start {len(failed)} time(s) since boot'
        + (f', last at {failed[-1][11:]}' if failed else ''))


def check_bump(found, args):
    print('camera bump and brightness check (fixed markers)')
    centers, white = found['centers'], found['white']
    print('         fixed marker white levels: '
          + ', '.join(f'ID {k} {v:.1f}' for k, v in sorted(white.items())))
    if args.save_reference:
        missing = [i for i in WALL_MARKERS if i not in centers]
        if missing:
            say(False, f'reference not saved, fixed markers not seen: {missing}')
            return
        with open(args.reference, 'w') as f:
            json.dump({'saved': time.strftime('%Y-%m-%d %H:%M'),
                       'wall_marker_centers_px': {str(k): v for k, v in centers.items()},
                       'wall_marker_white': {str(k): v for k, v in white.items()}}, f,
                      indent=2)
        say(True, f'saved fixed marker reference to {args.reference}')
        return
    if not os.path.exists(args.reference):
        print('         no reference saved yet. Run with --save-reference once the rig is final.')
        return
    with open(args.reference) as f:
        ref = json.load(f)
    for k, v in ref['wall_marker_centers_px'].items():
        if int(k) not in centers:
            say(False, f'ID {k} not seen, cannot compare')
            continue
        shift = float(np.linalg.norm(np.subtract(centers[int(k)], v)))
        say(shift < BUMP_PX, f'ID {k} moved {shift:.2f} px from the reference ({ref["saved"]})')
    for k, v in ref.get('wall_marker_white', {}).items():
        if int(k) not in white:
            continue
        change = white[int(k)] / v - 1
        say(abs(change) < BRIGHT_TOL, f'ID {k} white level {white[int(k)]:.1f}, '
            f'{100 * change:+.1f} percent from the reference')


def check_servos(args):
    print('servos')
    joints = load_calibration(args.calib)
    ids = [j.id for j in joints.values()]
    try:
        bus = open_bus(args.port)
    except Exception as e:
        say(False, f'could not open {args.port}: {e}')
        return
    try:
        missing = [n for n, j in joints.items() if not bus.ping(j.id)]
        say(not missing, 'all 6 servos answer' if not missing else f'no answer from {missing}. '
            'Is the 12V supply on and every cable seated?')
        if missing:
            return
        torque = bus.sync_read('Torque_Enable', ids)
        say(not any(torque.values()), f'torque off on all servos {torque}')
        temps = bus.sync_read('Present_Temperature', ids)
        say(max(temps.values()) < TEMP_WARN, f'temperatures {list(temps.values())} C')
        offsets = bus.sync_read('Homing_Offset', ids)
        wrong = [n for n, j in joints.items() if offsets[j.id] != j.homing_offset]
        say(not wrong, 'homing offsets match the locked calibration' if not wrong
            else f'homing offsets differ for {wrong}. The arm may have been recalibrated.')
    except BusError as e:
        say(False, f'bus error: {e}')
    finally:
        bus.close()


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--calib', default=os.path.join(here, 'config', 'observo_follower.json'))
    ap.add_argument('--reference', default=os.path.join(here, 'config', 'rig_reference.json'))
    ap.add_argument('--save-reference', action='store_true')
    args = ap.parse_args()

    print(time.strftime('rig check %Y-%m-%d %H:%M'))
    found = check_camera(args)
    check_usb(args)
    if found is not None:
        check_bump(found, args)
    check_servos(args)
    print('\nall good' if not problems else f'\n{len(problems)} thing(s) to check:')
    for p in problems:
        print('  - ' + p)


if __name__ == '__main__':
    main()
