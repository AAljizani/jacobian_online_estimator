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


# Locking the camera exposure the same way every time.
#
# The camera (Arducam OV9281) has a setting inside it that v4l2 doesn't show, most likely the
# sensor's analog gain. After the camera powers up or reconnects it sits at a high default, and
# setting manual exposure and gain 0 doesn't reset it: the image came out about twice as bright
# (mean 201 instead of 107) at the same locked 8 ms, gain 0. Running auto exposure for about a
# second while frames stream, then switching to manual, brings it back to the same state every
# time (106.8 three times in a row on 2026-12-03). So every program that opens the camera has to
# go through lock_exposure(), not just set the controls.

import subprocess

EXPOSURE = 80  # 100 us units, so 8 ms. Locked 2026-12-02, rechecked 2026-12-03
GAIN = 0
WIDTH, HEIGHT = 1280, 800


def set_controls(device, ctrls):
    subprocess.run(['v4l2-ctl', '-d', device, f'--set-ctrl={ctrls}'], check=True)


def get_controls(device):
    out = subprocess.run(['v4l2-ctl', '-d', device,
                          '--get-ctrl=auto_exposure,exposure_time_absolute,gain'],
                         capture_output=True, text=True).stdout
    vals = {}
    for line in out.splitlines():
        k, _, v = line.partition(':')
        if v.strip():
            vals[k.strip()] = int(v.split()[0])
    return vals


def open_camera(index, fourcc='MJPG'):
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    return cap


def lock_exposure(cap, device, exposure=EXPOSURE, gain=GAIN, auto_frames=100, settle_frames=30):
    """
    Run auto exposure on live frames, then switch to manual exposure and gain.

    cap has to be an open cv2.VideoCapture on the same device, because the auto pass only
    does anything while frames are streaming. At 100 fps the defaults take about 1.3 s.

    Returns False right away if a frame read fails, because then the auto pass didn't run on
    live frames and the lock can't be trusted. The caller should reopen the camera and try again.
    """
    def frames(n):
        for _ in range(n):
            if not cap.read()[0]:
                return False
        return True

    if not frames(5):  # make sure the stream is running before switching modes
        return False
    set_controls(device, 'auto_exposure=3')
    if not frames(5):
        return False
    set_controls(device, f'gain={gain}')
    if not frames(auto_frames):
        return False
    # one control per write, with frames in between. Writing all three in one command while
    # streaming stalled the stream after 4 frames, every time from about 20:00 on 2026-12-04
    # (it had worked earlier that day). One at a time never stalled.
    for ctrl in ('auto_exposure=1', f'exposure_time_absolute={exposure}', f'gain={gain}'):
        set_controls(device, ctrl)
        if not frames(5):
            return False
    if not frames(settle_frames):
        return False
    vals = get_controls(device)
    return (vals.get('auto_exposure') == 1 and vals.get('exposure_time_absolute') == exposure
            and vals.get('gain') == gain)


def frame_age(cap, now_monotonic, max_age=0.2):
    """
    How long ago (s) the frame just read was captured, from the driver's buffer timestamp.

    The V4L2 driver stamps every frame on the monotonic clock, and OpenCV gives it as
    CAP_PROP_POS_MSEC. Frames are read about 13 ms after that stamp (7.6 to 14.2 ms on
    2026-12-04), so stamping with the read time would be late and jittery. Returns None if the
    stamp is missing or doesn't make sense (negative or older than max_age), so the caller can
    fall back to the read time.
    """
    import cv2
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    if not ms or ms <= 0:
        return None
    age = now_monotonic - ms / 1000.0
    return age if 0 <= age <= max_age else None
