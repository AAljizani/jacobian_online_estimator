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


# Measures servo deadband on the SO-101 follower arm.
# For each joint it commands small steps (1 to 30 counts) and records how far the joint really
# moved.
# Each step always comes in from the same side first, so gear play doesn't mix into the result.
# Writes a CSV, a plot, and a short summary. Ctrl+C cuts torque at any time.

import argparse
import csv
from datetime import datetime
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_joints import JOINTS, make_bus  # noqa: E402

ARM = [name for name, _ in JOINTS if name != 'gripper']
STEPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]  # counts
PRELOAD = 60  # counts to back off before each step (about 5 deg)
MARGIN = 50  # stay this many counts inside the calibrated range
DEG = 360 / 4095


def read_raw(bus, name):
    return int(bus.sync_read('Present_Position', normalize=False)[name])


def settle(bus, name, timeout=3.0):
    # wait at least half a second, then until the joint holds still for 10 reads (about 0.3 s).
    # a loaded joint like shoulder_lift keeps creeping for a while, so a short wait reads it
    # mid-creep.
    time.sleep(0.5)
    last, same, t0 = None, 0, time.monotonic()
    while time.monotonic() - t0 < timeout:
        p = read_raw(bus, name)
        same = same + 1 if p == last else 0
        if same >= 10:
            return p, True
        last = p
        time.sleep(0.03)
    return last, False


def send(bus, goals):
    bus.sync_write('Goal_Position', goals, normalize=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--calib', default='config/observo_follower.json')
    ap.add_argument('--joints', default=','.join(ARM), help='comma list, default all 5 arm joints')
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--out', default='data/deadband')
    args = ap.parse_args()

    joints = [j.strip() for j in args.joints.split(',')]
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M')
    csv_path = os.path.join(args.out, f'deadband_{stamp}.csv')

    bus = make_bus(args.port, args.calib)
    bus.connect()

    # servo settings that shape the deadband. saved next to the CSV so the result can be
    # explained later
    settings = []
    for reg in ('CW_Dead_Zone', 'CCW_Dead_Zone', 'P_Coefficient', 'I_Coefficient',
                'D_Coefficient'):
        try:
            vals = bus.sync_read(reg, normalize=False)
            settings.append(f'{reg}: ' + ', '.join(f'{k}={v}' for k, v in vals.items()))
        except Exception:
            settings.append(f'{reg}: could not read')
    print('\n'.join(settings))
    with open(csv_path.replace('.csv', '_settings.txt'), 'w') as f:
        f.write('\n'.join(settings) + '\n')

    calib = bus.calibration
    bus.disable_torque()
    input('torque is off. put the arm in the middle pose, clear the area, then press Enter ')
    # goal = where the arm is right now, then torque on, so it doesn't jump
    try:
        here = {k: int(v) for k, v in bus.sync_read('Present_Position', normalize=False).items()}
        send(bus, here)
    except TypeError:
        print('this lerobot version has no raw read/write option. '
              'paste this so the script can be adjusted.')
        bus.disconnect()
        return
    bus.enable_torque()
    print('torque ON. holding the middle pose. Ctrl+C cuts torque.')

    rows = []
    goals = dict(here)
    stopped = False
    try:
        for name in joints:
            q0 = goals[name]
            lo = calib[name].range_min + MARGIN
            hi = calib[name].range_max - MARGIN
            reach = PRELOAD + max(STEPS)
            if q0 - reach < lo or q0 + reach > hi:
                print(f'{name}: too close to its limit for the test, skipping')
                continue
            mid = (calib[name].range_min + calib[name].range_max) / 2
            print(f'\n{name}: start {(q0 - mid) * DEG:.1f} deg (raw {q0})')
            for direction in (+1, -1):
                for step in STEPS:
                    for rep in range(args.reps):
                        # come in from the same side every time
                        goals[name] = q0 - direction * PRELOAD
                        send(bus, goals)
                        settle(bus, name)
                        goals[name] = q0
                        send(bus, goals)
                        base, ok1 = settle(bus, name)
                        # the small step, measured from the last goal, not from where the
                        # joint sits. a loaded joint sits a little off its goal, and that
                        # offset shouldn't count as a step.
                        goals[name] = q0 + direction * step
                        send(bus, goals)
                        after, ok2 = settle(bus, name)
                        moved = (after - base) * direction
                        temp = int(bus.sync_read('Present_Temperature')[name])
                        rows.append({
                            'time': datetime.now().isoformat(timespec='seconds'),
                            'joint': name,
                            'direction': '+' if direction > 0 else '-',
                            'step_cmd_counts': step,
                            'rep': rep + 1,
                            'goal_before': q0,
                            'base_counts': base,
                            'goal_after': q0 + direction * step,
                            'after_counts': after,
                            'offset_before': base - q0,
                            'offset_after': after - (q0 + direction * step),
                            'settled': ok1 and ok2,
                            'moved_counts': moved,
                            'step_cmd_deg': round(step * DEG, 3),
                            'moved_deg': round(moved * DEG, 3),
                            'temp_c': temp,
                        })
                    last = [r['moved_counts'] for r in rows[-args.reps:]]
                    sign = '+' if direction > 0 else '-'
                    print(f'  {sign} step {step:2d}  moved {last}', flush=True)
            # put the joint back where it started
            goals[name] = q0
            send(bus, goals)
            settle(bus, name)
    except KeyboardInterrupt:
        # Ctrl+C means stop now. torque goes off right away
        stopped = True
        print('\nstopped by Ctrl+C')
    finally:
        if not stopped:
            try:
                input('\ntest done. keep a hand under the arm, then press Enter to cut torque ')
            except (KeyboardInterrupt, EOFError):
                pass
        bus.disable_torque()
        bus.disconnect(disable_torque=True)
        print('torque OFF')

    if not rows:
        return
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'saved {csv_path}')

    # deadband guess: smallest step where the joint moved at least half of what was asked,
    # every rep
    print('\ndeadband (smallest step that actually moved, all reps):')
    for name in joints:
        for d in ('+', '-'):
            ok = None
            for step in STEPS:
                moved = [r['moved_counts'] for r in rows
                         if r['joint'] == name and r['direction'] == d
                         and r['step_cmd_counts'] == step]
                if moved and min(moved) >= step / 2:
                    ok = step
                    break
            if any(r['joint'] == name for r in rows):
                txt = f'{ok} counts = {ok * DEG:.2f} deg' if ok else 'never moved cleanly'
                print(f'  {name:13} {d}  {txt}')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed, skipping the plot. run: pip install matplotlib')
        return
    done = [j for j in joints if any(r['joint'] == j for r in rows)]
    fig, axes = plt.subplots(1, len(done), figsize=(4 * len(done), 4), squeeze=False)
    for ax, name in zip(axes[0], done):
        for d, style in (('+', 'o-'), ('-', 's--')):
            xs, ys = [], []
            for step in STEPS:
                m = [r['moved_deg'] for r in rows
                     if r['joint'] == name and r['direction'] == d
                     and r['step_cmd_counts'] == step]
                if m:
                    xs.append(step * DEG)
                    ys.append(sum(m) / len(m))
            ax.plot(xs, ys, style, label=f'{d} direction')
        top = max(STEPS) * DEG
        ax.plot([0, top], [0, top], ':', color='gray', label='moved = commanded')
        ax.set_title(name)
        ax.set_xlabel('commanded step (deg)')
        ax.set_ylabel('measured move (deg)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    png = csv_path.replace('.csv', '.png')
    fig.savefig(png, dpi=150)
    print(f'saved {png}')


if __name__ == '__main__':
    main()
