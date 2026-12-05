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

# Capture images where a set of ArUco markers are all in view, hands free. Made for the
# gripper board: pose the arm (PS5 teleop) so both gripper markers show, hold still, and a
# frame is saved by itself. Same idea as capture_charuco.py.
#
# A frame is saved when every id in --ids is found, the corners moved --max-step px or less
# since the frame before (the arm is still), and the corners are on average at least
# --min-change px from every image already saved (a new pose).
#
#   /usr/bin/python3 scripts/capture_marker_images.py --ids 1 11 \
#       --out data/raw/<date>_gripper_board
#
# Keys if you are at the keyboard: u undo the last save (moved to rejected/), q or Esc quit.
# Output: img_NNN.png (gray, rotated 180, lossless) and captures.csv.

import argparse
import csv
from datetime import datetime
import os
import shutil
import signal
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.camera_settings import (  # noqa: E402, I100
    get_controls, lock_exposure, open_camera)
from jacobian_online_estimator.marker_pose import ARUCO_DICT, pick_one_per_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', type=int, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--max-step', type=float, default=0.5)
    ap.add_argument('--min-change', type=float, default=15.0)
    args = ap.parse_args()
    device = f'/dev/video{args.device}'
    ids = sorted(args.ids)

    os.makedirs(os.path.join(args.out, 'rejected'), exist_ok=True)
    log_path = os.path.join(args.out, 'captures.csv')
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, 'a', newline='')
    log = csv.writer(log_f)
    if new_log:
        log.writerow(['index', 'time', 'status', 'ids', 'step_px', 'min_change_px',
                      'image_mean', 'auto_exposure', 'exposure_100us', 'gain'])
    aruco = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    def find(g):
        corners, found, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
        got = pick_one_per_id(corners, found.flatten()) if found is not None else {}
        if all(i in got for i in ids):
            return np.vstack([got[i] for i in ids]), got
        return None, got

    saved = sorted(int(f[4:7]) for f in os.listdir(args.out) if f.startswith('img_'))
    poses = []
    for k in saved:
        c, _ = find(cv2.imread(os.path.join(args.out, f'img_{k:03d}.png'), 0))
        poses.append(c if c is not None else np.empty((0, 2)))
    index = saved[-1] + 1 if saved else 0

    win = 'marker capture ' + ' '.join(map(str, ids))
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, np.zeros((800, 1280, 3), np.uint8))
    cv2.waitKey(50)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))

    def start():
        for attempt in range(10):
            cap = open_camera(args.device)
            if cap.isOpened() and lock_exposure(cap, device):
                return cap, get_controls(device)
            cap.release()
            cv2.waitKey(500)
        raise SystemExit('camera did not start')

    cap, ctrls = start()
    print(f'camera locked {ctrls}, {len(saved)} images already in {args.out}', flush=True)
    prev, flash_t = None, 0.0
    while not stop:
        ok, frame = cap.read()
        if not ok:
            print(f'{datetime.now():%H:%M:%S} frame read failed, reopening', flush=True)
            cap.release()
            cap, ctrls = start()
            prev = None
            continue
        g = cv2.rotate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180)
        c, got = find(g)
        step = float(np.abs(c - prev).max()) if c is not None and prev is not None \
            else float('inf')
        prev = c
        change = float('inf')
        if c is not None and any(len(p) for p in poses):
            change = min(float(np.linalg.norm(c - p, axis=1).mean()) for p in poses if len(p))
        if c is not None and step <= args.max_step and change >= args.min_change:
            path = os.path.join(args.out, f'img_{index:03d}.png')
            cv2.imwrite(path, g)
            log.writerow([index, datetime.now().isoformat(timespec='milliseconds'), 'saved',
                          ' '.join(map(str, ids)), f'{step:.3f}',
                          '' if change == float('inf') else f'{change:.1f}', f'{g.mean():.1f}',
                          ctrls.get('auto_exposure'), ctrls.get('exposure_time_absolute'),
                          ctrls.get('gain')])
            log_f.flush()
            poses.append(c)
            saved.append(index)
            print(f'saved {path}', flush=True)
            index += 1
            flash_t = time.time()

        vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        for i, q in got.items():
            colour = (0, 220, 0) if i in ids else (120, 120, 120)
            cv2.polylines(vis, [q.astype(np.int32)], True, colour, 2)
            cv2.putText(vis, str(i), tuple(q[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        colour, 2)
        h, w = g.shape
        if time.time() - flash_t < 0.6:
            cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 255, 0), 30)
        missing = [i for i in ids if i not in got]
        status = (f'need {missing}' if missing else
                  'MOVE TO A NEW POSE' if change < args.min_change else 'HOLD STILL')
        cv2.putText(vis, f'{len(saved)} saved', (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.5,
                    (0, 255, 0), 8)
        cv2.putText(vis, status, (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 255), 5)
        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('u') and saved:
            k = saved.pop()
            poses.pop()
            shutil.move(os.path.join(args.out, f'img_{k:03d}.png'),
                        os.path.join(args.out, 'rejected', f'img_{k:03d}.png'))
            log.writerow([k, datetime.now().isoformat(timespec='milliseconds'), 'undone', '',
                          '', '', '', '', '', ''])
            log_f.flush()
    cap.release()
    log_f.close()
    cv2.destroyAllWindows()
    print(f'{len(saved)} images in {args.out}', flush=True)


if __name__ == '__main__':
    main()
