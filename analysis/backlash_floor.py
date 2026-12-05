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


# Works out the backlash floor per joint from a run of scripts/backlash_test.py.
#
#   /usr/bin/python3 analysis/backlash_floor.py \
#       data/raw/backlash/20261205_backlash_rig1_steps.csv
#
# For every sweep (one repeat, one joint, one direction) it averages each recording window:
# the encoder angle of the swept joint, and the gripper marker position and rotation. All of
# them are taken relative to step 0, the window right after the reversal. Encoder change is in
# degrees and signed so that positive is the sweep direction.
#
# The marker motion of a sweep is its position change (mm) projected on the direction it had
# moved by the end of the sweep, or the same for its rotation (deg). The one with more signal
# over the frame noise at step 0 is used (rotation for wrist_roll, most likely). Then:
# - backlash (fit): a line is fit to marker motion against encoder change over the windows
#   where the marker had moved at least a quarter of its final motion. Where that line hits
#   zero marker motion is how far the shaft turned before the link came along (deg).
# - backlash (onset): the encoder change at the first window where the marker moved more
#   than its noise threshold. A coarser check on the fit.
# - encoder onset: the goal offset at the first window where the encoder moved 1.5 counts
#   or more. That is the deadband side, which the encoder does see.
# - shaft offset at step 0: where the shaft sat at step 0 against the start goal, signed so
#   positive is the sweep direction (the return to start can stop short, like the elbow does).
#   Lost motion is encoder onset minus that offset: how far the goal had to pass the shaft
#   before the shaft moved.
#
# Writes one row per sweep to data/derived/backlash/<test>_sweeps.csv and one row per joint
# and direction to <test>_summary.csv (median, min and max over repeats), and a figure of
# marker motion against encoder change for each joint to figures/<test>_backlash.pdf and .png.
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from jacobian_online_estimator.pose_math import (  # noqa: E402, I100
    matrix_from_quat, rotvec_from_matrix)

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
COUNT_DEG = 360.0 / 4096
ENCODER_ONSET_COUNTS = 1.5
FIT_FRACTION = 0.25
NOISE_FACTOR = 5.0
NOISE_FLOOR = 0.02  # mm or deg, so a noiseless marker still needs a real move
SWEEP_FIELDS = ['rep', 'joint', 'direction', 'windows', 'frames_min', 'used',
                'final_encoder_deg', 'final_pos_mm', 'final_rot_deg', 'snr_pos', 'snr_rot',
                'threshold', 'backlash_fit_deg', 'fit_slope', 'fit_points', 'fit_r2',
                'backlash_onset_deg', 'encoder_onset_goal_deg', 'shaft_offset_at_step0_deg',
                'lost_motion_deg', 'goto_not_idle']
SUMMARY_FIELDS = ['joint', 'direction', 'n', 'used', 'backlash_fit_median_deg',
                  'backlash_fit_min_deg', 'backlash_fit_max_deg', 'backlash_onset_median_deg',
                  'encoder_onset_median_deg', 'shaft_offset_median_deg',
                  'lost_motion_median_deg', 'slope_median']


def read_table(path):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        data = np.array([[float(v) for v in row] for row in r])
    return header, data


def window_means(steps, js, jcol, gp):
    """Per window: encoder angle (deg), mean position (mm), mean rotation, frame counts."""
    out = []
    for s in steps:
        t0, t1 = float(s['t_start']), float(s['t_end'])
        jm = (js[:, 0] >= t0) & (js[:, 0] <= t1)
        gm = (gp[:, 0] >= t0) & (gp[:, 0] <= t1)
        q = np.degrees(js[jm, jcol].mean()) if jm.any() else np.nan
        Rs = [matrix_from_quat(row[5:9]) for row in gp[gm]]
        out.append({'q': q, 'p': gp[gm, 2:5] * 1000.0, 'R': Rs, 'n_js': int(jm.sum()),
                    'n_gp': int(gm.sum())})
    return out


def rotations_deg(Rs, R0):
    """Rotation vectors (deg) of each R relative to R0, in the camera frame."""
    return np.array([np.degrees(rotvec_from_matrix(R @ R0.T)) for R in Rs]).reshape(-1, 3)


def first_crossing(values, limit):
    for k, v in enumerate(values):
        if v >= limit:
            return k
    return None


def analyse_sweep(steps, start_deg):
    """Return the sweep row and the curves for the figure."""
    j = NAMES.index(steps[0]['joint'])
    d = int(steps[0]['direction'])
    w = steps[0]['_windows']
    row = {'rep': steps[0]['rep'], 'joint': NAMES[j], 'direction': d, 'windows': len(w),
           'frames_min': min(min(x['n_js'], x['n_gp']) for x in w),
           'goto_not_idle': sum(1 for s in steps
                                if not s['result'].startswith(('idle', 'start')))}
    if row['frames_min'] == 0:
        row['used'] = 'no (a window had no frames)'
        return row, None
    enc = d * np.array([x['q'] - w[0]['q'] for x in w])
    R0 = w[0]['R'][0]
    p0 = w[0]['p'].mean(axis=0)
    r_base = rotations_deg(w[0]['R'], R0)
    r0 = r_base.mean(axis=0)
    dp = np.array([x['p'].mean(axis=0) - p0 for x in w])
    dr = np.array([rotations_deg(x['R'], R0).mean(axis=0) - r0 for x in w])
    curves = {}
    for kind, delta, frames in (('pos', dp, w[0]['p']), ('rot', dr, r_base)):
        final = np.linalg.norm(delta[-1])
        u = delta[-1] / final if final > 0 else np.zeros(3)
        motion = delta @ u
        noise = np.std((frames - frames.mean(axis=0)) @ u)
        curves[kind] = (motion, noise, final)
        row[f'final_{kind}_{"mm" if kind == "pos" else "deg"}'] = round(final, 4)
        row[f'snr_{kind}'] = round(final / max(noise, 1e-9), 1)
    kind = 'pos' if row['snr_pos'] >= row['snr_rot'] else 'rot'
    motion, noise, final = curves[kind]
    row['used'] = kind
    row['final_encoder_deg'] = round(enc[-1], 4)
    threshold = max(NOISE_FACTOR * noise, NOISE_FLOOR)
    row['threshold'] = round(threshold, 4)
    k = first_crossing(motion, threshold)
    row['backlash_onset_deg'] = round(enc[k], 4) if k is not None else ''
    k = first_crossing(enc, ENCODER_ONSET_COUNTS * COUNT_DEG)
    row['encoder_onset_goal_deg'] = abs(float(steps[k]['goal_offset_deg'])) if k else ''
    row['shaft_offset_at_step0_deg'] = round(d * (w[0]['q'] - start_deg[j]), 4)
    row['lost_motion_deg'] = (round(row['encoder_onset_goal_deg']
                                    - row['shaft_offset_at_step0_deg'], 4) if k else '')
    fit = (motion >= FIT_FRACTION * final) & (np.arange(len(w)) > 0)
    row['fit_points'] = int(fit.sum())
    if fit.sum() >= 3 and np.ptp(enc[fit]) > 0:
        slope, icept = np.polyfit(enc[fit], motion[fit], 1)
        pred = slope * enc[fit] + icept
        ss = np.sum((motion[fit] - motion[fit].mean()) ** 2)
        row['fit_slope'] = round(slope, 4)
        row['fit_r2'] = round(1 - np.sum((motion[fit] - pred) ** 2) / ss, 4) if ss > 0 else ''
        row['backlash_fit_deg'] = round(-icept / slope, 4) if slope > 0 else ''
    else:
        row['fit_slope'] = row['fit_r2'] = row['backlash_fit_deg'] = ''
    return row, (enc, motion, kind)


def summarise(rows):
    out = []
    for name in NAMES:
        for d in (1, -1):
            mine = [r for r in rows if r['joint'] == name and r['direction'] == d]
            if not mine:
                continue

            def vals(key):
                return [r[key] for r in mine if r.get(key, '') != '']
            fit = vals('backlash_fit_deg')
            out.append({
                'joint': name, 'direction': d, 'n': len(mine),
                'used': '/'.join(sorted({str(r['used']) for r in mine})),
                'backlash_fit_median_deg': round(float(np.median(fit)), 3) if fit else '',
                'backlash_fit_min_deg': round(min(fit), 3) if fit else '',
                'backlash_fit_max_deg': round(max(fit), 3) if fit else '',
                'backlash_onset_median_deg': (round(float(np.median(vals('backlash_onset_deg'))),
                                                    3) if vals('backlash_onset_deg') else ''),
                'encoder_onset_median_deg': (round(float(np.median(
                    vals('encoder_onset_goal_deg'))), 3) if vals('encoder_onset_goal_deg')
                    else ''),
                'shaft_offset_median_deg': round(float(np.median(
                    vals('shaft_offset_at_step0_deg'))), 3),
                'lost_motion_median_deg': (round(float(np.median(vals('lost_motion_deg'))), 3)
                                           if vals('lost_motion_deg') else ''),
                'slope_median': (round(float(np.median(vals('fit_slope'))), 3)
                                 if vals('fit_slope') else '')})
    return out


def write_csv(path, fields, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='backlash per joint from a backlash test')
    ap.add_argument('steps_csv')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'derived', 'backlash'))
    ap.add_argument('--fig-dir', default=os.path.join(repo, 'figures'))
    ap.add_argument('--start-deg', type=float, nargs=5, metavar='DEG',
                    default=[3.6, -92.0, 78.0, 33.0, 3.6],
                    help='start pose goal of the test (in its metadata notes)')
    args = ap.parse_args()
    test = os.path.basename(args.steps_csv)[:-len('_steps.csv')]
    trial_dir = os.path.join(os.path.dirname(args.steps_csv), test)
    with open(args.steps_csv) as f:
        steps = list(csv.DictReader(f))
    jh, js = read_table(os.path.join(trial_dir, 'joint_states.csv'))
    _, gp = read_table(os.path.join(trial_dir, 'gripper_pose.csv'))
    # times: the steps file uses the wall clock, joint_states and gripper_pose 'stamp' too
    sweeps = {}
    for s in steps:
        sweeps.setdefault((s['rep'], s['joint'], s['direction']), []).append(s)
    rows, curves = [], {}
    for key, ss in sweeps.items():
        ss.sort(key=lambda s: int(s['step']))
        ss[0]['_windows'] = window_means(ss, js, jh.index(ss[0]['joint']), gp)
        row, curve = analyse_sweep(ss, args.start_deg)
        rows.append(row)
        curves[key] = curve
    summary = summarise(rows)
    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(os.path.join(args.out_dir, f'{test}_sweeps.csv'), SWEEP_FIELDS, rows)
    write_csv(os.path.join(args.out_dir, f'{test}_summary.csv'), SUMMARY_FIELDS, summary)

    joints = [n for n in NAMES if any(r['joint'] == n for r in rows)]
    fig, axes = plt.subplots(1, len(joints), figsize=(3.2 * len(joints), 3.2), squeeze=False)
    for ax, name in zip(axes[0], joints):
        units = set()
        for (rep, joint, d), c in curves.items():
            if joint != name or c is None:
                continue
            enc, motion, kind = c
            units.add('mm' if kind == 'pos' else 'deg')
            ax.plot(enc, motion, '-o' if d == '1' else '--s', ms=3, lw=1,
                    color='#333333' if d == '1' else '#888888',
                    label=f'{"+" if d == "1" else "-"} rep {rep}')
        ax.axvline(0, color='k', lw=0.5)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(name)
        ax.set_xlabel('encoder change after reversal (deg)')
        ax.set_ylabel(f'marker motion ({"/".join(sorted(units))})')
        ax.legend(fontsize=6)
    fig.tight_layout()
    os.makedirs(args.fig_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(args.fig_dir, f'{test}_backlash.{ext}'), dpi=300)

    print(f'{test}: {len(rows)} sweeps')
    for r in summary:
        print(f'  {r["joint"]:13s} {"+" if r["direction"] > 0 else "-"}  n {r["n"]}  '
              f'{r["used"]:3s}  fit {r["backlash_fit_median_deg"]} deg '
              f'({r["backlash_fit_min_deg"]} to {r["backlash_fit_max_deg"]}), onset '
              f'{r["backlash_onset_median_deg"]} deg, encoder onset at goal '
              f'{r["encoder_onset_median_deg"]} deg, shaft at step 0 '
              f'{r["shaft_offset_median_deg"]} deg, lost motion {r["lost_motion_median_deg"]} deg')
    bad = [r for r in rows if r['goto_not_idle'] or str(r['used']).startswith('no')]
    for r in bad:
        print(f'  CHECK rep {r["rep"]} {r["joint"]} {r["direction"]}: {r["used"]}, '
              f'{r["goto_not_idle"]} gotos not idle')
    print(f'saved {args.out_dir}/{test}_sweeps.csv, _summary.csv and '
          f'{args.fig_dir}/{test}_backlash.pdf/.png')


if __name__ == '__main__':
    main()
