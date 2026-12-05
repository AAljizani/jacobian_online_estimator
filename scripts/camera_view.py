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


# Live view of the camera, rotated 180 degrees like the rest of the pipeline.
# Draws a center crosshair and horizontal guide lines for leveling the camera,
# and shows the ArUco markers it finds (DICT_4X4_50) with their size in pixels.
#
#   q or Esc   quit
#   d          markers on / off
#   g          guide lines on / off
#   s          save the current frame (no overlay) to --out
#
# It locks the exposure when it opens the camera (an auto exposure pass, then manual 8 ms, gain 0
# by default), because the camera forgets its settings every time it is unplugged. See
# jacobian_online_estimator/camera_settings.py for why the auto pass is needed.
#
# Run with the system Python (the lerobot env has headless OpenCV, no windows):
#   /usr/bin/python3 scripts/camera_view.py

import argparse
from datetime import datetime
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.camera_settings import lock_exposure  # noqa: E402, I100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=800)
    ap.add_argument('--out', default='camera_frames')
    ap.add_argument('--exposure', type=int, default=80,
                    help='exposure in units of 100 us (80 = 8 ms). 0 leaves auto exposure on')
    ap.add_argument('--gain', type=int, default=0)
    args = ap.parse_args()

    device = f'/dev/video{args.device}'

    def open_camera():
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cap.isOpened():
            return cap
        if args.exposure > 0:
            lock_exposure(cap, device, args.exposure, args.gain)
        else:
            subprocess.run(['v4l2-ctl', '-d', device,
                            f'--set-ctrl=auto_exposure=3,gain={args.gain}'], check=False)
        return cap

    cap = open_camera()
    if not cap.isOpened():
        print('could not open the camera. is something else using it?')
        return

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02  # OpenCV 4.6 drops markers with a thin border without this

    win = 'ObserVo camera (q to quit)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    show_markers, show_guides = True, True
    last, fps = time.monotonic(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            # usually the USB cable got bumped. wait for the camera to come back
            print('frame read failed, trying to reconnect', flush=True)
            cap.release()
            for _ in range(20):
                time.sleep(0.5)
                cap = open_camera()
                ok, frame = cap.read()
                if ok:
                    print('camera back', flush=True)
                    break
                cap.release()
            if not ok:
                print('camera did not come back after 10 s')
                break
        gray = cv2.rotate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180)
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        h, w = gray.shape

        if show_guides:
            for y in range(0, h, 50):
                cv2.line(vis, (0, y), (w, y), (90, 90, 90), 1)
            # center lines. with a level camera, things at lens height sit on the horizontal one
            cv2.line(vis, (0, h // 2), (w, h // 2), (0, 255, 255), 2)
            cv2.line(vis, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
            cv2.circle(vis, (w // 2, h // 2), 6, (0, 255, 255), 2)

        if show_markers:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco, parameters=params)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(vis, corners, ids)
                for c, i in zip(corners, ids.flatten()):
                    c = c.reshape(4, 2)
                    side = np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)])
                    # tilt of the marker's top edge in the image, in degrees
                    tilt = np.degrees(np.arctan2(c[1][1] - c[0][1], c[1][0] - c[0][0]))
                    x, y = int(c[:, 0].max()) + 6, int(c[:, 1].mean())
                    cv2.putText(vis, f'id {i}  {side:.0f}px  {tilt:+.1f}deg', (x, y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        expo = 'auto exp'
        if args.exposure > 0:
            expo = f'exp {args.exposure / 10:g} ms gain {args.gain}'
        keys = 'd markers  g guides  s save  q quit'
        cv2.putText(vis, f'{w}x{h}  {fps:.0f} fps  {expo}   {keys}',
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow(win, vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        if key == ord('d'):
            show_markers = not show_markers
        if key == ord('g'):
            show_guides = not show_guides
        if key == ord('s'):
            os.makedirs(args.out, exist_ok=True)
            path = os.path.join(args.out, f'frame_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png')
            cv2.imwrite(path, gray)
            print('saved', path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
