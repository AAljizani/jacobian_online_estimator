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


# The screen for the live demo. It never commands the arm. Enter or Space in its window only
# tells demo.py to go on to its next step (demo_next), the same as Enter in demo.py's terminal.
#
#   /usr/bin/python3 scripts/demo_screen.py --prep data/demo/<date>_demo_prep.yaml
#   /usr/bin/python3 scripts/demo_screen.py --prep ... --fullscreen
#
# Left: the camera image (needs bringup with config/params_demo.yaml, which turns on
# camera_preview), with the target drawn as a ring the size of the 5 mm reach tolerance (at
# least 18 px, so it shows from the back of a room) and the
# path of the gripper marker since the target appeared. Without the image the same drawing is
# made on a dark background.
# Right: the distance to the target, how wrong the estimator's guess for each joint is, and the
# time it took to reach each target.
# Top: which estimator runs (read from the estimator node's 'estimator' parameter) and a big
# timer on the camera image. The timer counts while the arm servos and stays on the final time,
# with the target ring green, once the target is reached, until the next target shows up.
#
# "How wrong" is the column error of the estimator's Jacobian against the Jacobian measured
# with the test moves in the prep file, |J[:, j] - J_prep[:, j]| / |J_prep[:, j]|. It uses no
# calibration, so it still works after the rig was moved. The prep J was measured at the start
# pose, and the demo targets are within a few degrees of it, so it is only a rough reference
# away from the start pose.
#
# With demo.py --estimator kalman broyden the same targets run once per method. The screen keeps
# the times per method (demo.py says which run and which target on demo_status), and when
# demo.py is done it shows them side by side instead of the camera image.
#
# Keys: Enter or Space next step, v camera or comparison, q or Esc quits, c clears the times
# and paths.
import argparse
import os
import threading
import time

import cv2
from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.marker_pose import load_intrinsics
import numpy as np
from rcl_interfaces.msg import ParameterEvent
from rcl_interfaces.srv import GetParameters
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Empty, Float64MultiArray, String
import yaml

W, H = 1600, 900
CAM_X, CAM_Y, CAM_W, CAM_H = 30, 110, 1080, 675
PANEL_X = 1140
BG = (22, 17, 14)
CARD = (34, 27, 22)
TEXT = (232, 232, 232)
MUTED = (158, 148, 139)
GREEN = (80, 200, 80)
AMBER = (35, 166, 245)
CYAN = (238, 211, 34)
RED = (77, 77, 255)
KAL = (12, 89, 232)
BROY = (214, 126, 28)
METHODS = {'kalman': ('Kalman filter', KAL), 'broyden': ('Broyden', BROY),
           'model': ('model (no learning)', MUTED)}
EST_NODE = '/jacobian_estimator_node'
FONT = cv2.FONT_HERSHEY_DUPLEX
JOINTS = ['base turn', 'shoulder', 'elbow', 'wrist bend', 'wrist twist']
REACH_M = 0.005


def put(img, text, x, y, size=0.7, color=TEXT, thick=1):
    cv2.putText(img, text, (int(x), int(y)), FONT, size, color, thick, cv2.LINE_AA)


class Screen:
    def __init__(self, node, J_ref, K, dist, full_size):
        self.lock = threading.Lock()
        self.J_ref = J_ref
        self.K, self.dist, self.full_size = K, dist, full_size
        self.image = None
        self.gripper = None
        self.J = None
        self.state = ''
        self.target = None
        self.n_target = 0
        self.trail, self.old_trails = [], []
        self.times = []
        self.t_start = None
        self.err_mm = None
        self.method = None
        self.reached_n = 0
        self.last_time = None
        self.label, self.of = None, None  # target label and count from demo.py
        self.by_method = {}  # method -> {label: time to reach (s)}
        self.order = []      # target labels in the order demo.py ran them
        self.runs = []       # methods in the order they ran
        self.done = False
        self.view = 'camera'
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(CompressedImage, 'camera_preview', self.on_image, 1)
        node.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 10)
        node.create_subscription(PoseStamped, 'target_pose', self.on_target, 10)
        node.create_subscription(Float64MultiArray, 'jacobian', self.on_j, latched)
        node.create_subscription(String, 'controller_state', self.on_state, latched)
        node.create_subscription(String, 'demo_status', self.on_status, latched)
        self.next_pub = node.create_publisher(Empty, 'demo_next', 10)
        # the estimator kind: changes come on /parameter_events, the first value from a
        # get_parameters call (read only, retried until the estimator node answers)
        node.create_subscription(ParameterEvent, '/parameter_events', self.on_params, 10)
        self.get_client = node.create_client(GetParameters, EST_NODE + '/get_parameters')
        self.pending = None
        node.create_timer(1.0, self.ask_method)

    def ask_method(self):
        if self.method is not None or self.pending is not None:
            return
        if not self.get_client.service_is_ready():
            return
        self.pending = self.get_client.call_async(GetParameters.Request(names=['estimator']))
        self.pending.add_done_callback(self.on_method_reply)

    def on_method_reply(self, future):
        self.pending = None
        r = future.result()
        if r is not None and r.values and r.values[0].string_value:
            with self.lock:
                if self.method is None:
                    self.method = r.values[0].string_value

    def on_params(self, msg):
        if msg.node != EST_NODE:
            return
        for prm in list(msg.new_parameters) + list(msg.changed_parameters):
            if prm.name == 'estimator' and prm.value.string_value:
                with self.lock:
                    self.method = prm.value.string_value

    def on_image(self, msg):
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            with self.lock:
                self.image = img

    def on_pose(self, msg):
        p = msg.pose.position
        with self.lock:
            self.gripper = np.array([p.x, p.y, p.z])
            if self.target is not None:
                self.err_mm = 1000 * np.linalg.norm(self.gripper - self.target)
            if self.state == 'servoing':
                self.trail.append(self.gripper)

    def on_target(self, msg):
        p = msg.pose.position
        t = np.array([p.x, p.y, p.z])
        with self.lock:
            if self.target is None or np.linalg.norm(t - self.target) > 1e-4:
                if self.of is None:  # demo.py numbers the targets on demo_status
                    self.n_target += 1
                if self.trail:
                    self.old_trails = (self.old_trails + [self.trail])[-3:]
                self.trail = []
            self.target = t

    def on_status(self, msg):
        w = msg.data.split()
        with self.lock:
            if w[:1] == ['run'] and len(w) >= 2:
                self.done, self.view = False, 'camera'
                if w[1] not in self.runs:
                    self.runs.append(w[1])
                self.by_method[w[1]] = {}
                self.method = w[1]
                self.times, self.trail, self.old_trails = [], [], []
                self.last_time = None
            elif w[:1] == ['target'] and len(w) >= 4:
                self.n_target, self.of, self.label = int(w[1]), int(w[2]), w[3]
                if self.label not in self.order:
                    self.order.append(self.label)
            elif w[:1] == ['done']:
                self.done = True
                if len(self.by_method) > 1:
                    self.view = 'compare'

    def on_j(self, msg):
        if len(msg.data) == 30:
            with self.lock:
                self.J = np.array(msg.data).reshape(6, 5)

    def on_state(self, msg):
        state = msg.data.split(':', 1)[0]
        now = time.monotonic()
        with self.lock:
            if state == 'servoing' and self.state != 'servoing':
                self.t_start = now
                self.trail = []
                self.last_time = None
            if state == 'reached' and self.t_start is not None:
                self.times.append(now - self.t_start)
                if self.method and self.label:
                    self.by_method.setdefault(self.method, {})[self.label] = now - self.t_start
                self.last_time = now - self.t_start
                self.reached_n = self.n_target
                self.t_start = None
            if state not in ('servoing', 'reached'):
                self.t_start = None
            self.state = state

    def toggle_view(self):
        with self.lock:
            if self.view == 'compare' or len(self.by_method) > 1:
                self.view = 'camera' if self.view == 'compare' else 'compare'

    def clear(self):
        with self.lock:
            self.times, self.trail, self.old_trails = [], [], []
            self.n_target = self.reached_n = 0
            self.last_time = None
            self.by_method, self.order, self.runs = {}, [], []
            self.done, self.view = False, 'camera'

    def project(self, P):
        """Camera frame points (m) to pixels on the screen's camera area."""
        P = np.atleast_2d(np.asarray(P, dtype=float))
        uv, _ = cv2.projectPoints(P, np.zeros(3), np.zeros(3), self.K, self.dist)
        uv = uv.reshape(-1, 2)
        sx, sy = CAM_W / self.full_size[0], CAM_H / self.full_size[1]
        return np.column_stack([CAM_X + uv[:, 0] * sx, CAM_Y + uv[:, 1] * sy])

    def column_errors(self):
        if self.J is None:
            return None
        return (np.linalg.norm(self.J - self.J_ref, axis=0)
                / np.linalg.norm(self.J_ref, axis=0))

    def draw_compare(self, img, by_method, order, runs):
        """Time to reach each target, one bar per method, in the camera area."""
        cv2.rectangle(img, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), CARD, -1)
        runs = [m for m in runs if by_method.get(m)]
        put(img, 'same targets, same wrong start: time to reach each target', CAM_X + 25,
            CAM_Y + 45, 0.85, TEXT, 2)
        x0 = CAM_X + 25
        for i, m in enumerate(runs):
            name, color = METHODS.get(m, (m, MUTED))
            cv2.rectangle(img, (x0, CAM_Y + 65), (x0 + 22, CAM_Y + 83), color, -1)
            put(img, name, x0 + 32, CAM_Y + 82, 0.65, color, 2)
            x0 += 60 + 15 * len(name)
        labels = [k for k in order if any(k in by_method[m] for m in runs)]
        if not labels:
            return
        top = max(v for m in runs for v in by_method[m].values())
        y0, y1 = CAM_Y + 105, CAM_Y + CAM_H - 120
        rh = (y1 - y0) / len(labels)
        bh = max(4, int((rh - 6) / max(1, len(runs))))
        bx, bw = CAM_X + 80, CAM_W - 200
        for r, k in enumerate(labels):
            y = int(y0 + r * rh)
            put(img, k, CAM_X + 30, y + int(rh / 2) + 6, 0.6, TEXT)
            for i, m in enumerate(runs):
                v = by_method[m].get(k)
                if v is None:
                    continue
                yy = y + 2 + i * bh
                color = METHODS.get(m, (m, MUTED))[1]
                cv2.rectangle(img, (bx, yy), (bx + int(bw * v / top), yy + bh - 2), color, -1)
                put(img, f'{v:.1f}', bx + int(bw * v / top) + 8, yy + bh - 3,
                    min(0.5, 0.04 * bh), TEXT)
        y = y1 + 35
        for m in runs:
            name, color = METHODS.get(m, (m, MUTED))
            v = [by_method[m][k] for k in labels if k in by_method[m]]
            first = by_method[m].get(labels[0])
            put(img, f'{name}:', CAM_X + 30, y, 0.75, color, 2)
            put(img, f'first target {first:.1f} s    total {sum(v):.1f} s    average '
                f'{np.mean(v):.1f} s    ({len(v)} targets)', CAM_X + 260, y, 0.7, TEXT)
            y += 38

    def draw(self):
        with self.lock:
            image, gripper, target = self.image, self.gripper, self.target
            trail, old = list(self.trail), [list(t) for t in self.old_trails]
            state, times, err = self.state, list(self.times), self.err_mm
            col = self.column_errors()
            n = self.n_target
            running = None if self.t_start is None else time.monotonic() - self.t_start
            method = self.method
            done = n > 0 and self.reached_n == n
            last = self.last_time if done else None
            of, label_k = self.of, self.label
            view = self.view
            by_method = {m: dict(v) for m, v in self.by_method.items()}
            order, runs = list(self.order), list(self.runs)
        img = np.full((H, W, 3), BG, np.uint8)
        put(img, 'ObserVo', 30, 60, 1.4, TEXT, 2)
        put(img, 'live: the arm learns how its joints move the gripper', 250, 58, 0.8, MUTED)
        name, mcolor = METHODS.get(method, (method or 'waiting for the estimator', MUTED))
        put(img, 'method', PANEL_X, 40, 0.6, MUTED)
        put(img, name, PANEL_X, 80, 1.2, mcolor, 2)

        # camera area
        if view == 'compare':
            self.draw_compare(img, by_method, order, runs)
            image = gripper = target = None
            trail, old, running, last = [], [], None, None
        elif image is not None:
            cam = cv2.resize(image, (CAM_W, CAM_H), interpolation=cv2.INTER_LINEAR)
            img[CAM_Y:CAM_Y + CAM_H, CAM_X:CAM_X + CAM_W] = cv2.cvtColor(
                (cam * 0.8).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        elif view == 'camera':
            cv2.rectangle(img, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), CARD, -1)
            put(img, 'no camera image (start bringup with config/params_demo.yaml)',
                CAM_X + 20, CAM_Y + CAM_H - 20, 0.6, MUTED)
        cv2.rectangle(img, (CAM_X, CAM_Y), (CAM_X + CAM_W, CAM_Y + CAM_H), (61, 54, 48), 1)
        put(img, 'what the camera sees' if view == 'camera' else 'comparison', CAM_X, CAM_Y - 12,
            0.6, MUTED)
        clip = (CAM_X, CAM_Y, CAM_W, CAM_H)
        for t in old:
            if len(t) > 1:
                pts = self.project(np.array(t)).astype(np.int32)
                cv2.polylines(img, [pts], False, (90, 80, 70), 2, cv2.LINE_AA)
        if len(trail) > 1:
            pts = self.project(np.array(trail)).astype(np.int32)
            cv2.polylines(img, [pts], False, AMBER, 3, cv2.LINE_AA)
        if target is not None:
            c = self.project(target)[0]
            edge = self.project(target + np.array([REACH_M, 0, 0]))[0]
            r = max(18, int(np.linalg.norm(edge - c)))
            color = GREEN if done else RED
            cv2.circle(img, tuple(c.astype(int)), r, color, 3, cv2.LINE_AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a = (int(c[0] + dx * (r + 6)), int(c[1] + dy * (r + 6)))
                b = (int(c[0] + dx * (r + 26)), int(c[1] + dy * (r + 26)))
                cv2.line(img, a, b, color, 3, cv2.LINE_AA)
            put(img, f'target {n}', c[0] + r + 30, c[1] - 8, 0.7, color, 2)
            if gripper is not None:
                g = self.project(gripper)[0]
                cv2.line(img, tuple(g.astype(int)), tuple(c.astype(int)), (120, 110, 100), 1,
                         cv2.LINE_AA)
        if gripper is not None:
            g = self.project(gripper)[0]
            if cv2.clipLine(clip, tuple(g.astype(int)), tuple(g.astype(int)))[0]:
                cv2.circle(img, tuple(g.astype(int)), 9, AMBER, -1, cv2.LINE_AA)
                cv2.circle(img, tuple(g.astype(int)), 9, (0, 0, 0), 1, cv2.LINE_AA)

        # timer on the camera image: counts while servoing, stays on the final time when reached
        if running is not None or last is not None:
            secs, tcolor = (running, AMBER) if running is not None else (last, GREEN)
            word = 'reaching...' if running is not None else 'reached in'
            bx, by = CAM_X + 20, CAM_Y + 20
            box = img[by:by + 120, bx:bx + 330]
            img[by:by + 120, bx:bx + 330] = (box * 0.35).astype(np.uint8)
            put(img, word, bx + 18, by + 32, 0.75, tcolor, 2)
            put(img, f'{secs:.1f} s', bx + 18, by + 100, 2.4, tcolor, 4)

        # panel: target and distance
        x = PANEL_X
        cv2.rectangle(img, (x, CAM_Y), (W - 30, CAM_Y + 190), CARD, -1)
        head = f'TARGET {n} OF {of}  ({label_k})' if of else f'TARGET {n}'
        head = head if n else 'NO TARGET YET'
        put(img, head, x + 20, CAM_Y + 40, 0.8, MUTED)
        put(img, f'{err:.0f} mm' if err is not None else '-- mm', x + 20, CAM_Y + 115, 2.2,
            TEXT, 3)
        label = ('searching...', AMBER) if state == 'servoing' else (
            ('reached', GREEN) if done else ('waiting', MUTED))
        put(img, 'from the target', x + 20, CAM_Y + 150, 0.6, MUTED)
        put(img, label[0], x + 230, CAM_Y + 150, 0.8, label[1], 2)

        # panel: how wrong each joint's guess is
        y0 = CAM_Y + 215
        cv2.rectangle(img, (x, y0), (W - 30, y0 + 235), CARD, -1)
        put(img, "how wrong the arm's guess is, per joint", x + 20, y0 + 32, 0.6, MUTED)
        bw = W - 30 - (x + 160) - 70
        for j, name in enumerate(JOINTS):
            yy = y0 + 62 + 36 * j
            put(img, name, x + 20, yy + 14, 0.6, TEXT)
            cv2.rectangle(img, (x + 160, yy), (x + 160 + bw, yy + 18), (48, 41, 36), -1)
            if col is not None:
                v = float(col[j])
                frac = min(v, 2.0) / 2.0
                c = GREEN if v < 0.2 else AMBER if v < 0.5 else RED
                cv2.rectangle(img, (x + 160, yy), (x + 160 + int(bw * frac), yy + 18), c, -1)
                put(img, f'{100 * v:.0f}%', x + 168 + bw, yy + 15, 0.55, TEXT)

        # panel: time to each target
        y1 = y0 + 260
        cv2.rectangle(img, (x, y1), (W - 30, CAM_Y + CAM_H), CARD, -1)
        put(img, 'time to reach each target', x + 20, y1 + 32, 0.6, MUTED)
        shown = times[-6:]
        top = max(shown + [3.0])
        for i, t in enumerate(shown):
            yy = y1 + 55 + 30 * i
            k = len(times) - len(shown) + i + 1
            put(img, f'{k}', x + 20, yy + 15, 0.6, TEXT)
            cv2.rectangle(img, (x + 50, yy), (x + 50 + int(bw * t / top), yy + 18), CYAN, -1)
            put(img, f'{t:.1f} s', x + 60 + int(bw * t / top), yy + 15, 0.6, TEXT)
        put(img, 'Enter or Space: next step   v: camera or comparison   q quits, c clears', 30,
            H - 25, 0.5, (90, 80, 70))
        return img


def main():
    ap = argparse.ArgumentParser(description='ObserVo demo screen (listens only)')
    ap.add_argument('--prep', required=True,
                    help='prep yaml of the demo, for the measured Jacobian')
    ap.add_argument('--intrinsics', default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config',
        'camera_intrinsics.yaml'))
    ap.add_argument('--fullscreen', action='store_true')
    ap.add_argument('--record', metavar='DIR',
                    help='also save every drawn frame as a JPEG in DIR, with its time in '
                         'DIR/times.csv, to make a video of the demo afterwards')
    args = ap.parse_args()
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    J_ref = np.asarray(prep['j0']['jacobian'], dtype=float).reshape(6, 5)
    K, dist, size = load_intrinsics(args.intrinsics)

    rclpy.init()
    node = rclpy.create_node('observo_demo_screen')
    screen = Screen(node, J_ref, K, dist, size)
    # messages are handled here between frames, on the same thread as the window. A spin
    # thread next to the Qt window crashed the screen twice on 2026-12-09
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    win = 'ObserVo'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win, W, H)
    rec = None
    if args.record:
        os.makedirs(args.record, exist_ok=False)
        rec = open(os.path.join(args.record, 'times.csv'), 'w')
        rec.write('frame,t_s\n')
    n_rec = 0
    try:
        while True:
            end = time.monotonic() + 0.02
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=0.002)
            frame = screen.draw()
            cv2.imshow(win, frame)
            if rec is not None:
                name = f'{n_rec:06d}.jpg'
                cv2.imwrite(os.path.join(args.record, name), frame,
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                rec.write(f'{name},{time.time():.4f}\n')
                n_rec += 1
            key = cv2.waitKey(13) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('c'):
                screen.clear()
            if key in (13, 10, 141, 32):  # Enter, keypad Enter or Space: demo.py's next step
                screen.next_pub.publish(Empty())
            if key == ord('v'):
                screen.toggle_view()
            # no check on WND_PROP_VISIBLE: on this desktop it read 0 while the window was up
            # and closed the screen. q or Esc quits
    except KeyboardInterrupt:
        pass
    finally:
        if rec is not None:
            rec.close()
        cv2.destroyAllWindows()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
