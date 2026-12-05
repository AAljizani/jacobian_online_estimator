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


# Capture ChArUco board images for the camera intrinsics, hands free.
#
# Live view, rotated 180 like the rest of the pipeline. A frame is saved automatically as soon
# as all 48 board corners are found, as long as:
#   - the board isn't moving fast (corners moved MAX_STEP_PX or less since the frame before,
#     10 ms earlier at 100 fps), so the image isn't smeared
#   - the pose is different enough from every pose already saved (the corners are on average
#     at least --min-change px away from each saved pose), so it doesn't save the same pose
#     100 times a second
# The screen flashes green on every save and shows the count in big text, so it can be read
# from across the room.
#
# Run once per format. MJPG is what we run at 100 fps. YUYV is raw (no compression) but only
# 10 fps at 1280x800, so the live view is slower:
#   /usr/bin/python3 scripts/capture_charuco.py --out data/raw/<date>_intrinsics/mjpg
#   /usr/bin/python3 scripts/capture_charuco.py --out data/raw/<date>_intrinsics/yuyv --format YUYV
#
# Keys, if you are at the keyboard: u undo the last save (moved to rejected/, never deleted),
# c coverage dots on / off, q or Esc quit.
#
# Output in --out (numbering continues if the folder already has images):
#   img_NNN.png    gray, rotated 180, lossless
#   captures.csv   one row per saved image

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

SQUARES_X, SQUARES_Y = 9, 7  # same board as scripts/make_charuco.py
SQUARE_M, MARKER_M = 0.025, 0.018
N_CORNERS = (SQUARES_X - 1) * (SQUARES_Y - 1)
MAX_STEP_PX = {'MJPG': 1.0, 'YUYV': 3.0}  # per frame. YUYV frames are 100 ms apart, not 10


class Detector:
    def __init__(self):
        self.aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        self.board = cv2.aruco.CharucoBoard_create(SQUARES_X, SQUARES_Y, SQUARE_M, MARKER_M,
                                                   self.aruco)
        self.params = cv2.aruco.DetectorParameters_create()
        self.params.minMarkerDistanceRate = 0.02

    def __call__(self, g):
        """Return the 48 corners in id order, or None if not all of them are found."""
        corners, ids, _ = cv2.aruco.detectMarkers(g, self.aruco, parameters=self.params)
        if ids is None or len(ids) == 0:
            return None, 0
        n, ch_corners, ch_ids = cv2.aruco.interpolateCornersCharuco(corners, ids, g, self.board)
        if not n:
            return None, 0
        c = ch_corners.reshape(-1, 2)
        if n != N_CORNERS:
            return c, int(n)
        return c[np.argsort(ch_ids.flatten())], N_CORNERS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--format', choices=['MJPG', 'YUYV'], default='MJPG')
    ap.add_argument('--min-change', type=float, default=40.0,
                    help='mean corner distance in px from every saved pose before saving again')
    args = ap.parse_args()
    device = f'/dev/video{args.device}'
    max_step = MAX_STEP_PX[args.format]

    os.makedirs(os.path.join(args.out, 'rejected'), exist_ok=True)
    log_path = os.path.join(args.out, 'captures.csv')
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, 'a', newline='')
    log = csv.writer(log_f)
    if new_log:
        log.writerow(['index', 'time', 'status', 'format', 'step_px', 'min_change_px',
                      'image_mean', 'auto_exposure', 'exposure_100us', 'gain'])
    det = Detector()
    saved = sorted(int(f[4:7]) for f in os.listdir(args.out) if f.startswith('img_'))
    poses = []  # corners of each saved image, for the change check and the coverage dots
    for k in saved:
        c, n = det(cv2.imread(os.path.join(args.out, f'img_{k:03d}.png'), 0))
        poses.append(c if n == N_CORNERS else np.empty((0, 2)))
    index = saved[-1] + 1 if saved else 0

    # the window opens before the camera. On 2026-12-03 that looked like it fixed the stream
    # stalls, but on 2026-12-04 the real cause turned out to be the exposure lock (see
    # camera_settings.py). The order is kept since it does no harm
    win = f'ChArUco capture {args.format}'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.imshow(win, np.zeros((800, 1280, 3), np.uint8))
    cv2.waitKey(50)

    def start_camera(why):
        """
        Open the camera and lock the exposure. Retry until frames come in and the lock holds.

        The stream sometimes stalls right after opening (10 s with no frame, no USB drop in the
        kernel log). Reopening fixes it, so keep trying instead of waiting on a dead stream.
        """
        for attempt in range(1, 11):
            cap = open_camera(args.device, args.format)
            if cap.isOpened() and lock_exposure(
                    cap, device, auto_frames=100 if args.format == 'MJPG' else 15,
                    settle_frames=30 if args.format == 'MJPG' else 5):
                ctrls = get_controls(device)
                print(f'{datetime.now():%H:%M:%S} camera {why} (attempt {attempt}), '
                      f'exposure {ctrls}', flush=True)
                return cap, ctrls
            print(f'{datetime.now():%H:%M:%S} camera stalled or lock failed on attempt '
                  f'{attempt}, reopening', flush=True)
            cap.release()
            cv2.waitKey(500)
        raise SystemExit('camera did not start after 10 attempts')

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))  # so kill closes the camera cleanly

    cap, ctrls = start_camera('started')
    print(f'{args.format}, {len(saved)} images already in {args.out}', flush=True)

    show_cov, prev, flash_t, message, message_t = True, None, 0.0, '', 0.0
    while not stop:
        ok, frame = cap.read()
        if not ok:
            # the camera stalls or drops off USB now and then. reopen it and lock again
            print(f'{datetime.now():%H:%M:%S} frame read failed, reopening the camera',
                  flush=True)
            cap.release()
            cap, ctrls = start_camera('reconnected')
            prev = None
            message, message_t = 'camera reconnected', time.time()
            continue
        g = cv2.rotate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180)
        c, n = det(g)
        full = n == N_CORNERS

        step = float('inf')
        if full and prev is not None:
            step = float(np.abs(c - prev).max())
        prev = c if full else None
        change = float('inf')
        if full and poses:
            change = min(float(np.linalg.norm(c - p, axis=1).mean()) for p in poses if len(p))
        if full and step <= max_step and change >= args.min_change:
            path = os.path.join(args.out, f'img_{index:03d}.png')
            cv2.imwrite(path, g)
            log.writerow([index, datetime.now().isoformat(timespec='milliseconds'), 'saved',
                          args.format, f'{step:.3f}',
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
        if show_cov:
            for p in poses:
                for x, y in p:
                    cv2.circle(vis, (int(x), int(y)), 3, (255, 160, 0), -1)
        if c is not None:
            colour = (0, 220, 0) if full else (0, 160, 255)
            for x, y in c:
                cv2.circle(vis, (int(x), int(y)), 5, colour, 2)
        h, w = g.shape
        if time.time() - flash_t < 0.6:
            cv2.rectangle(vis, (0, 0), (w - 1, h - 1), (0, 255, 0), 30)
        status = 'MOVE TO A NEW POSE' if full and change < args.min_change else (
            'HOLD STILL' if full else f'{n}/{N_CORNERS} corners')
        cv2.putText(vis, f'{len(saved)} saved', (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 3.5,
                    (0, 255, 0), 8)
        cv2.putText(vis, status, (30, 190), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 200, 255), 5)
        if message and time.time() - message_t < 3:
            cv2.putText(vis, message, (30, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow(win, vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('c'):
            show_cov = not show_cov
        if key == ord('u') and saved:
            k = saved.pop()
            poses.pop()
            src = os.path.join(args.out, f'img_{k:03d}.png')
            shutil.move(src, os.path.join(args.out, 'rejected', f'img_{k:03d}.png'))
            log.writerow([k, datetime.now().isoformat(timespec='milliseconds'), 'undone',
                          args.format, '', '', '', '', '', ''])
            log_f.flush()
            message, message_t = f'image {k} moved to rejected/', time.time()

    cap.release()
    log_f.close()
    cv2.destroyAllWindows()
    print(f'{len(saved)} images in {args.out}', flush=True)


if __name__ == '__main__':
    main()
