#!/usr/bin/env python3
# Start of session check for the rig. Read only: it never turns torque on or moves the arm.
#
# Camera: checks the exposure is still locked (it resets to auto when the camera is unplugged
# or the PC restarts) and puts it back if not, then checks the frame rate and that the
# markers that should be in view are detected.
# Servos: checks all 6 answer, torque is off, temperatures, and that the homing offsets
# still match the locked calibration file.
# Camera bump check: compares where the wall markers sit in the image with a saved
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
from jacobian_online_estimator.feetech_bus import BusError, open_bus  # noqa: E402, I100
from jacobian_online_estimator.joint_calibration import load_calibration  # noqa: E402

EXPOSURE = 80  # 100 us units, so 8 ms. Locked 2026-12-02
GAIN = 0
ARM_MARKERS = [1]  # gripper marker facing the camera in the rest pose
WALL_MARKERS = [3, 4]  # fixed markers on the wall
TEMP_WARN = 50
BUMP_PX = 1.0  # wall marker shift in pixels that counts as "something moved"

problems = []


def say(ok, text):
    print(('  OK     ' if ok else '  CHECK  ') + text)
    if not ok:
        problems.append(text)


def camera_controls(device):
    out = subprocess.run(['v4l2-ctl', '-d', device,
                          '--get-ctrl=auto_exposure,exposure_time_absolute,gain'],
                         capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        k, _, v = line.partition(':')
        vals[k.strip()] = int(v.split()[0])
    return vals


def check_camera(args):
    print('camera')
    device = f'/dev/video{args.device}'
    if not os.path.exists(device):
        say(False, f'{device} not found. Is the camera plugged in?')
        return None
    vals = camera_controls(device)
    locked = (vals.get('auto_exposure') == 1 and vals.get('exposure_time_absolute') == EXPOSURE
              and vals.get('gain') == GAIN)
    if not locked:
        print(f'         exposure was reset ({vals}), setting it back')
        subprocess.run(['v4l2-ctl', '-d', device, '--set-ctrl=auto_exposure=1,'
                        f'exposure_time_absolute={EXPOSURE},gain={GAIN}'], check=False)
        vals = camera_controls(device)
        locked = (vals.get('auto_exposure') == 1
                  and vals.get('exposure_time_absolute') == EXPOSURE and vals.get('gain') == GAIN)
    say(locked, f'exposure locked: manual, {EXPOSURE / 10:g} ms, gain {GAIN}')

    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
    for _ in range(20):  # the first frames after opening are slow and can be black
        cap.read()
    frames, stamps = [], []
    for _ in range(100):
        ok, f = cap.read()
        stamps.append(time.monotonic())
        if ok:
            frames.append(cv2.rotate(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180))
    cap.release()
    fps = 1 / np.diff(stamps).mean()
    say(len(frames) == 100 and fps > 90, f'{len(frames)}/100 frames, {fps:.1f} fps')
    if not frames:
        return None

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    seen = {}
    for g in frames:
        corners, ids, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
        for c, i in zip(corners, [] if ids is None else ids.flatten()):
            seen.setdefault(int(i), []).append(c.reshape(4, 2).mean(0))
    for i in ARM_MARKERS + WALL_MARKERS:
        n = len(seen.get(i, []))
        say(n >= 95, f'ID {i} detected in {n}/{len(frames)} frames')
    say(True, f'image brightness {np.mean([g.mean() for g in frames]):.1f} '
              '(was 99.9 on 2026-12-02 with the arm in the rest pose)')
    return {i: np.mean(seen[i], axis=0).tolist() for i in WALL_MARKERS if i in seen}


def check_bump(centers, args):
    print('camera bump check')
    if args.save_reference:
        with open(args.reference, 'w') as f:
            json.dump({'saved': time.strftime('%Y-%m-%d %H:%M'),
                       'wall_marker_centers_px': {str(k): v for k, v in centers.items()}}, f,
                      indent=2)
        say(True, f'saved wall marker reference to {args.reference}')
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
    centers = check_camera(args)
    if centers is not None:
        check_bump(centers, args)
    check_servos(args)
    print('\nall good' if not problems else f'\n{len(problems)} thing(s) to check:')
    for p in problems:
        print('  - ' + p)


if __name__ == '__main__':
    main()
