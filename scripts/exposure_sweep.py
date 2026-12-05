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


# Exposure sweep for the camera. Read only for the arm: it only uses the camera.
#
# For each setting it drops some frames so the camera settles, then grabs frames and measures,
# for each ArUco marker (DICT_4X4_50): how many frames it was detected in, its black and white
# gray levels, and corner jitter. Corner jitter is the std of each corner coordinate over the
# frames, averaged over the 4 corners and x and y, with subpixel corner refinement on.
# It also measures the whole image brightness and the fraction of pixels at 255 (clipped).
#
# Output goes in --out:
#   summary.csv   one row per setting and marker
#   corners.csv   every detected corner in every frame, so the summary can be recomputed
#   frame_<setting>.png   the first frame of each setting, rotated 180 like the pipeline
#
# It starts with an auto exposure pass so the camera's hidden gain is in the same state as
# every other program leaves it (see jacobian_online_estimator/camera_settings.py).
# The arm has to stay still the whole time. At the end the camera is left on --final.
#
# Run with the system Python, nothing else using the camera:
#   /usr/bin/python3 scripts/exposure_sweep.py --out data/raw/<date>_exposure_sweep

import argparse
import csv
import os
import subprocess
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.camera_settings import lock_exposure  # noqa: E402, I100

# exposure in units of 100 us. 0 means auto exposure
DEFAULT_SETTINGS = [0, 10, 20, 30, 40, 50, 60, 80, 100]


def set_controls(device, exposure, gain):
    if exposure > 0:
        ctrls = f'auto_exposure=1,exposure_time_absolute={exposure},gain={gain}'
    else:
        ctrls = f'auto_exposure=3,gain={gain}'
    subprocess.run(['v4l2-ctl', '-d', device, f'--set-ctrl={ctrls}'], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--settings', type=int, nargs='+', default=DEFAULT_SETTINGS,
                    help='exposures in units of 100 us, 0 for auto')
    ap.add_argument('--gain', type=int, default=0)
    ap.add_argument('--settle', type=int, default=30, help='frames dropped after each change')
    ap.add_argument('--frames', type=int, default=60, help='frames measured per setting')
    ap.add_argument('--final', type=int, default=None,
                    help='exposure to leave the camera on at the end '
                         '(default: the first manual one)')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=False)
    device = f'/dev/video{args.device}'
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
    if not cap.isOpened():
        raise SystemExit('could not open the camera')

    # put the camera's hidden gain in its usual state first (see camera_settings.py)
    lock_exposure(cap, device)

    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = 0.02
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    summary = open(os.path.join(args.out, 'summary.csv'), 'w', newline='')
    sw = csv.writer(summary)
    sw.writerow(['exposure_100us', 'gain', 'marker_id', 'detected', 'frames', 'side_px',
                 'black_p5', 'white_p95', 'jitter_px', 'image_mean', 'clipped_frac', 'fps'])
    corners_f = open(os.path.join(args.out, 'corners.csv'), 'w', newline='')
    cw = csv.writer(corners_f)
    cw.writerow(['exposure_100us', 'gain', 'frame', 't_s', 'marker_id']
                + [f'c{k}{a}' for k in range(4) for a in 'xy'])

    print(f'{"setting":>10} {"mean":>6} {"clip%":>6} {"fps":>6}   '
          'per marker: det, black/white, jitter px')
    for exp in args.settings:
        set_controls(device, exp, args.gain)
        for _ in range(args.settle):
            cap.read()
        seen = {}
        means, clipped, stamps = [], [], []
        t0 = time.monotonic()
        for n in range(args.frames):
            ok, f = cap.read()
            t = time.monotonic() - t0
            stamps.append(t)
            if not ok:
                continue
            g = cv2.rotate(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.ROTATE_180)
            if n == 0:
                cv2.imwrite(os.path.join(args.out, f'frame_{exp:03d}.png'), g)
            means.append(g.mean())
            clipped.append(np.mean(g == 255))
            corners, ids, _ = cv2.aruco.detectMarkers(g, aruco, parameters=params)
            for c, i in zip(corners, [] if ids is None else ids.flatten()):
                c = c.reshape(4, 2)
                cw.writerow([exp, args.gain, n, f'{t:.4f}', int(i)]
                            + [f'{v:.3f}' for v in c.flatten()])
                x0, y0 = np.floor(c.min(0)).astype(int)
                x1, y1 = np.ceil(c.max(0)).astype(int)
                patch = g[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1]
                seen.setdefault(int(i), []).append(
                    (c, np.percentile(patch, 5), np.percentile(patch, 95)))
        fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
        label = 'auto' if exp == 0 else f'{exp / 10:g} ms'
        parts = []
        for i in sorted(seen):
            cs = np.array([s[0] for s in seen[i]])
            jitter = float(cs.std(axis=0).mean()) if len(cs) > 1 else float('nan')
            side = float(np.mean([np.linalg.norm(cs[:, k] - cs[:, (k + 1) % 4], axis=1).mean()
                                  for k in range(4)]))
            black = float(np.mean([s[1] for s in seen[i]]))
            white = float(np.mean([s[2] for s in seen[i]]))
            sw.writerow([exp, args.gain, i, len(cs), len(means), f'{side:.1f}', f'{black:.1f}',
                         f'{white:.1f}', f'{jitter:.4f}', f'{np.mean(means):.1f}',
                         f'{np.mean(clipped):.5f}', f'{fps:.1f}'])
            parts.append(f'{i}: {len(cs)}, {black:.0f}/{white:.0f}, {jitter:.3f}')
        print(f'{label:>10} {np.mean(means):6.1f} {100 * np.mean(clipped):6.2f} {fps:6.1f}   '
              + '  |  '.join(parts), flush=True)

    final = args.final if args.final is not None else next((s for s in args.settings if s > 0), 0)
    set_controls(device, final, args.gain)
    cap.release()
    summary.close()
    corners_f.close()
    print(f'camera left on exposure {final} (100 us units), gain {args.gain}')


if __name__ == '__main__':
    main()
