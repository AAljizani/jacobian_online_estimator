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

# Compares how much the arm shakes while it moves, between shake test trials (made by
# scripts/shake_test.py), for example the old jump to every goal against the goal slide.
#
#   /usr/bin/python3 analysis/shake_compare.py data/raw/trials/<date>_shake_jump \
#       data/raw/trials/<date>_shake_smooth --out <date>_shake
#
# Moving means within 0.15 s of a joint command that changed the goal. Still means more than
# 1 s after the last such command. Slow motion is taken out with a 0.5 s moving average, and
# what is left is the shake: its std per joint from joint_states.csv (deg) and per axis of the
# gripper marker from gripper_pose.csv (mm), and the share of the shake's power between 8 and
# 12 Hz (the 10 Hz command rate) for shoulder_lift and the marker's y. The moving average
# runs inside each unbroken run of samples, so frames where the marker was lost don't count.
# Also the time of every goto, from the controller events.
# Writes data/derived/shake/<out>.csv, one row per trial and part (moving, still).
import argparse
import csv
import json
import os

import numpy as np


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    data = np.array([[float(x) if x not in ('', 'nan') else np.nan for x in r]
                     for r in rows[1:]], float)
    return rows[0], data


def runs(t, gap=3.0):
    """Index ranges of t with no gap over gap times the usual sample spacing."""
    dt = np.median(np.diff(t))
    cuts = np.where(np.diff(t) > gap * dt)[0] + 1
    edges = np.r_[0, cuts, len(t)]
    return list(zip(edges[:-1], edges[1:])), dt


def shake(t, x, sel, window=0.5, lo=8.0, hi=12.0):
    """
    Std of x (columns) minus its moving average, over the selected samples, and band share.

    The moving average runs inside each unbroken run of samples, and half a window at each
    end of a run is left out. The band share is the share of the first column's power between
    lo and hi Hz, over the selected stretches of at least 1 s.
    """
    pieces, dt = runs(t)
    n = max(int(round(window / dt)), 1)
    keep, out = np.zeros(len(t), bool), np.zeros_like(x)
    for a, b in pieces:
        if b - a <= 2 * n:
            continue
        for i in range(x.shape[1]):
            out[a:b, i] = x[a:b, i] - np.convolve(x[a:b, i], np.ones(n) / n, mode='same')
        keep[a + n:b - n] = True
    use = keep & sel
    std = out[use].std(axis=0) if use.any() else np.full(x.shape[1], np.nan)
    band = total = 0.0
    idx = np.where(use)[0]
    if len(idx):
        for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(seg) * dt < 1.0:
                continue
            f = np.fft.rfftfreq(len(seg), dt)
            pw = np.abs(np.fft.rfft(out[seg, 0] - out[seg, 0].mean())) ** 2
            band += pw[(f >= lo) & (f <= hi)].sum()
            total += pw[1:].sum()
    return std, (band / total if total else float('nan')), int(use.sum())


def moving_mask(times, cmd_t, cmd_q):
    changed = cmd_t[1:][np.abs(np.diff(cmd_q, axis=0)).max(axis=1) > 1e-9]
    if not len(changed):
        return np.zeros(len(times), bool), np.zeros(len(times), bool)
    k = np.clip(np.searchsorted(changed, times), 1, len(changed)) - 1
    nxt = np.clip(np.searchsorted(changed, times), 0, len(changed) - 1)
    near = np.minimum(np.abs(times - changed[k]), np.abs(times - changed[nxt]))
    since = times - changed[k]
    still = (since > 1.0) | (times < changed[0] - 1.0)
    return near < 0.15, still


def goto_times(path):
    out, t0 = [], None
    with open(path) as f:
        for line in f:
            e = json.loads(line)
            if e.get('source') != 'controller' or e.get('event') != 'state':
                continue
            if e.get('state') == 'moving':
                t0 = e['t']
            elif t0 is not None:
                out.append(e['t'] - t0)
                t0 = None
    return out


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='compare shake between shake test trials')
    ap.add_argument('trials', nargs='+')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = []
    for d in args.trials:
        _, js = read_csv(os.path.join(d, 'joint_states.csv'))
        _, cmd = read_csv(os.path.join(d, 'joint_commands.csv'))
        _, gp = read_csv(os.path.join(d, 'gripper_pose.csv'))
        tj, q = js[:, 1], np.degrees(js[:, 2:7])
        tg, p = gp[:, 1], 1000 * gp[:, 2:5]
        mj = moving_mask(tj, cmd[:, 0], cmd[:, 1:6])
        mg = moving_mask(tg, cmd[:, 0], cmd[:, 1:6])
        gotos = goto_times(os.path.join(d, 'events.jsonl'))
        for part, sel_j, sel_g in (('moving', mj[0], mg[0]), ('still', mj[1], mg[1])):
            sq, bq, nq = shake(tj, q[:, [1, 2, 3, 4, 0]], sel_j)
            sp, bp, npx = shake(tg, p[:, [1, 0, 2]], sel_g)
            row = {'trial': os.path.basename(os.path.normpath(d)), 'part': part,
                   'joint_samples': nq, 'marker_frames': npx}
            for i, n in enumerate(['shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll',
                                   'shoulder_pan']):
                row[f'{n}_shake_deg'] = round(float(sq[i]), 4)
            for i, a in enumerate('yxz'):
                row[f'marker_{a}_shake_mm'] = round(float(sp[i]), 3)
            row['lift_8_12hz_share'] = round(bq, 3)
            row['marker_y_8_12hz_share'] = round(bp, 3)
            row['goto_s'] = ' '.join(f'{g:.1f}' for g in gotos)
            rows.append(row)
    out = os.path.join(repo, 'data', 'derived', 'shake', f'{args.out}.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: v for k, v in r.items() if k not in ('trial',)}, r['trial'])
    print(f'wrote {os.path.relpath(out, repo)}')


if __name__ == '__main__':
    main()
