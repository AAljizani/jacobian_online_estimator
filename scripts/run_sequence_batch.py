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


# Makes the trial order for a batch and saves it to data/trial_orders/. Moves nothing.
# Runs a target sequence batch in the saved order, in one bringup. Needs bringup running,
# install/setup.bash sourced, and a prep file from scripts/prepare_batch.py. The arm moves: run
# it only with a hand near the stop.
#
#   /usr/bin/python3 scripts/run_sequence_batch.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml --operator Abdullah
#
# Each trial: wait for the cooldown (60 s since the last trial and every servo at 40 C or less),
# set the estimator kind, start a trial logger, go to the start pose, send J0 from the prep file
# once, then servo to each target of the sequence in turn without sending J0 again. A leg ends
# 1 s after the controller says reached (the arm holds still and the error keeps being logged),
# or at the leg limit (15 s), which stops the servo and counts as a failed leg, and the trial
# goes on to the next target. A watchdog stop ends the trial as failed. The whole trial has
# 60 s. Failed trials are kept, not run again, and the batch waits for Enter after one.
# One row per trial goes to data/raw/batches/<order name>_log.csv, read-only once every trial
# of the order is done. Trials already in data/raw/trials/ are skipped, so a stopped batch
# carries on where it stopped.
#
# The condition column of the order picks the J0 each trial starts from
# (jacobian_online_estimator/wrong_j0.py): good, or a J0 that is wrong on purpose, made from the
# prep file's J0 the same way every time. Orders without J0 conditions (condition "sequence")
# use the prep J0 as it is. While servoing, a trial stops as failed if any joint gets more than
# --max-excursion-deg (20) from the start pose, since a wrong J0 can send a joint the wrong way
# first. 0 turns that off.
#
# A dither condition (jacobian_online_estimator/dither_condition.py, for example
# dither_roll1p5) starts from the good J0 and sets the controller's dither for that trial, with
# --dither-period-s (2). Every other trial sets the dither to 0, and the batch sets it back to 0
# at the end. The trial metadata records the controller's dither, and the batch log flags a
# trial whose recorded dither isn't the one asked for.
#
# A probe condition (probe_roll, 2026-12-08) starts from the good J0 and has no dither. After
# every leg but the last, once the leg's hold is over, the controller's probe moves wrist roll
# alone 10 deg out and back, and the estimator learns from those two moves read at rest. The
# last leg has no probe, so the J at the end of the trial has been through a whole leg of
# servoing since the last probe. The probe time doesn't count in the leg time, but it does
# count in the trial limit, so a probe batch needs a longer --trial-limit-s (each probe takes
# about 8 s). A probe that fails is written in the leg text and the trial goes on.
import argparse
import csv
from datetime import datetime
import hashlib
import os
import re
import stat
import sys
import time

from jacobian_online_estimator.controller_client import ControllerClient
from jacobian_online_estimator.dither_condition import (dither_amplitude, is_dither,
                                                        j0_condition, probe_joint)
from jacobian_online_estimator.wrong_j0 import condition_j0
import numpy as np
from run_batch import cooldown, Logger, params_check, sha256
import yaml

LOG_FIELDS = ['order', 'trial_id', 'estimator', 'sequence', 'targets', 'outcome',
              'legs_reached', 'legs', 'start', 'end', 'temp_start_max_c', 'temp_end_max_c',
              'note']


def excursion_guard(c, start_deg, max_deg):
    """Make a check for wait_done that stops when a joint is max_deg from the start pose."""
    if max_deg <= 0:
        return None
    start = np.radians(start_deg)

    def guard():
        if c.q is None:
            return None
        off = np.degrees(np.abs(c.q - start))
        if off.max() > max_deg:
            return f'joint {int(off.argmax()) + 1} {off.max():.1f} deg from the start pose'
        return None
    return guard


def run_leg(c, label, target, limit_s, hold_s, guard=None):
    """Servo to one target. Returns (result word, text for the log, trial can go on)."""
    c.set_target(target['p'], target['R'])
    since, t0 = len(c.states), time.time()
    c.trigger('start')
    result = c.wait_done(since, limit_s, guard=guard)
    dt = time.time() - t0
    if result.startswith('reached'):
        m = re.search(r'error ([0-9.]+) mm, ([0-9.]+) deg', result)
        err = f' {m.group(1)} mm {m.group(2)} deg' if m else ''
        time.sleep(hold_s)
        return 'reached', f'{label} reached {dt:.2f} s{err}', True
    if result == 'timeout':  # wait_done already called stop, the arm holds
        return 'timeout', f'{label} leg limit {dt:.1f} s', True
    return 'failed', f'{label} {result}', False


def run_probe(c):
    """Run the roll probe after a leg. Returns a short text for the leg log."""
    t0 = time.time()
    try:
        c.probe()
    except RuntimeError as err:
        return f'(probe failed: {err})'
    return f'(probe {time.time() - t0:.1f} s)'


def run_trial(c, row, prep, args, repo, prep_note):
    labels = row['targets'].split()
    log = {k: row[k] for k in ('order', 'trial_id', 'estimator', 'sequence', 'targets')}
    c.set_estimator(row['estimator'])
    probing = probe_joint(row['condition']) is not None
    dither = dither_amplitude(row['condition'])
    c.set_dither(dither, args.dither_period_s)
    j0 = condition_j0(prep['j0']['jacobian'], j0_condition(row['condition']))
    j0_sha = hashlib.sha256(np.ascontiguousarray(j0, dtype='<f8').tobytes()).hexdigest()
    notes = (f'estimator {row["estimator"]} batch {row["batch"]} order {row["order"]} block '
             f'{row["block"]} sequence {row["sequence"]} targets {row["targets"]} start_deg '
             f'{prep["start_deg"]} leg_limit_s {args.leg_limit_s} hold_s {args.hold_s} '
             f'trial_limit_s {args.trial_limit_s} j0_condition {row["condition"]} '
             f'j0_values_sha256 {j0_sha} max_excursion_deg {args.max_excursion_deg} '
             f'dither_deg {np.round(np.degrees(dither), 3).tolist()} dither_period_s '
             f'{args.dither_period_s} probe {probing} '
             f'{prep_note}')
    guard = excursion_guard(c, prep['start_deg'], args.max_excursion_deg)
    logger = Logger(repo, args.trials_dir, row['trial_id'], row['condition'], row['seed'],
                    args.operator, notes)
    log['start'] = datetime.now().isoformat(timespec='seconds')
    log['temp_start_max_c'] = max(c.temps) if c.temps else ''
    legs, words = [], []
    try:
        c.goto(prep['start_deg'])
        c.send_j0(j0)
        time.sleep(0.5)  # so the controller has the new J too, not the last trial's
        t_trial = time.time()
        for i, k in enumerate(labels):
            left = args.trial_limit_s - (time.time() - t_trial)
            if left <= 0:
                words.append('not_run')
                legs.append(f'{k} not run, trial limit')
                continue
            word, text, go_on = run_leg(c, k, prep['targets'][k], min(args.leg_limit_s, left),
                                        args.hold_s, guard)
            words.append(word)
            if go_on and probing and word == 'reached' and i < len(labels) - 1:
                text += ' ' + run_probe(c)
            legs.append(text)
            print(f'    {text}', flush=True)
            if not go_on:
                break
        if 'failed' in words:
            log['outcome'] = 'failed'
        elif all(w == 'reached' for w in words) and len(words) == len(labels):
            log['outcome'] = 'complete'
        else:
            log['outcome'] = 'legs_failed'
        time.sleep(1.0)  # a little data after the end
    except KeyboardInterrupt:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log['outcome'] = 'aborted'
        legs.append('Ctrl-C')
        raise
    except RuntimeError as err:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log['outcome'] = 'failed'
        legs.append(str(err))
    finally:
        log['legs_reached'] = f'{words.count("reached")}/{len(labels)}'
        log['legs'] = '; '.join(legs)
        log['end'] = datetime.now().isoformat(timespec='seconds')
        log['temp_end_max_c'] = max(c.temps) if c.temps else ''
        log['note'] = (logger.stop() + params_check(args.trials_dir, row)
                       + dither_check(args.trials_dir, row, dither))
        write_log(args.log_path, log)
    return log


def write_log(path, log):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(log)


def dither_check(trials_dir, row, dither):
    """Check the controller dither in the trial metadata is the one the condition asked for."""
    try:
        with open(os.path.join(trials_dir, row['trial_id'], 'metadata.yaml')) as f:
            meta = yaml.safe_load(f)
        got = meta['parameters']['/visual_servo_controller_node']['dither_amplitude_rad']
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return ' | CHECK: dither not in the metadata'
    if not np.allclose(np.asarray(got, dtype=float), dither, atol=1e-9):
        return f' | CHECK: metadata says dither {got}'
    return ''


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='run a target sequence batch in the saved order')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True, help='prep yaml from scripts/prepare_batch.py')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--cooldown-s', type=float, default=60.0)
    ap.add_argument('--max-start-temp', type=float, default=40.0)
    ap.add_argument('--resume-temp', type=float, default=36.0,
                    help='after a torque off cooldown, start again at this or less')
    ap.add_argument('--hold-between', action='store_true',
                    help='hold the start pose with torque on between trials (as before Dec 7)')
    ap.add_argument('--rest-path', type=float, nargs=5, action='append', metavar='DEG',
                    help='joint pose (deg) to go to before resting with torque off, give it '
                         'more than once for a path, the last is where the arm rests')
    ap.add_argument('--leg-limit-s', type=float, default=15.0)
    ap.add_argument('--hold-s', type=float, default=1.0)
    ap.add_argument('--trial-limit-s', type=float, default=60.0)
    ap.add_argument('--max-excursion-deg', type=float, default=20.0,
                    help='stop a trial if a joint gets this far from the start pose, 0 is off')
    ap.add_argument('--dither-period-s', type=float, default=2.0,
                    help='period of the dither in dither conditions (s)')
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--log-dir', default=os.path.join(repo, 'data', 'raw', 'batches'))
    args = ap.parse_args()
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    with open(args.prep) as f:
        prep = yaml.safe_load(f)
    j0 = np.asarray(prep.get('j0', {}).get('jacobian', []), dtype=float)
    if j0.size != 30 or not np.all(np.isfinite(j0)):
        sys.exit('the prep file has no J0 (made with --captures-only?)')
    if order and order[0]['batch'] != prep['batch']:
        sys.exit(f'the order is for batch {order[0]["batch"]}, the prep for {prep["batch"]}')
    missing = {k for r in order for k in r['targets'].split()} - set(prep['targets'])
    if missing:
        sys.exit(f'targets not in the prep file: {sorted(missing)}')
    for name in {r['condition'] for r in order}:
        try:
            condition_j0(j0, j0_condition(name))
            dither_amplitude(name)
        except ValueError as e:
            sys.exit(str(e))
        if probe_joint(name) not in (None, 4):
            sys.exit(f'{name}: only probe_roll, the controller probes the joint in its '
                     'probe_joint parameter (wrist_roll), set at startup')
    if any(probe_joint(r['condition']) is not None for r in order) and args.trial_limit_s < 90:
        sys.exit('a probe batch needs --trial-limit-s of at least 90 (about 8 s per probe)')
    prep_note = f'prep_file {os.path.basename(args.prep)} prep_sha256 {sha256(args.prep)}'
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    args.log_path = os.path.join(args.log_dir, f'{name}_log.csv')
    todo = [r for r in order if not os.path.exists(os.path.join(args.trials_dir,
                                                                r['trial_id']))]
    print(f'{len(order)} trials in {name}, {len(order) - len(todo)} done already, '
          f'{len(todo)} to run')
    if not todo:
        return

    c = ControllerClient('observo_run_sequence_batch')
    last_end = None
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input('Torque on and the batch starts. Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        c.goto(prep['start_deg'])
        for row in todo:
            print(f'\n{row["order"]}/{len(order)} {row["trial_id"]}  {row["targets"]}',
                  flush=True)
            temp, note = cooldown(c, last_end, args.cooldown_s, args.max_start_temp,
                                  args.resume_temp, prep['start_deg'],
                                  rest_off=not args.hold_between, rest_path=args.rest_path)
            print(f'    starting, hottest servo {temp:.0f} C', flush=True)
            log = run_trial(c, row, prep, args, repo,
                            prep_note + (f' cooldown: {note}' if note else ''))
            last_end = time.time()
            print(f'    {log["outcome"]}, {log["legs_reached"]} legs reached', flush=True)
            if log['outcome'] == 'failed':
                input('    trial failed (kept, not run again). Check the rig, then Enter ')
        print('\nbatch done')
    except KeyboardInterrupt:
        print('\nCtrl-C, stopped. Torque stays as it was, check it before letting go of the arm.')
        sys.exit(1)
    except RuntimeError as err:
        print(f'\nbatch stopped: {err}')
        sys.exit(1)
    finally:
        if any(is_dither(r['condition']) for r in order):
            try:
                c.set_dither(np.zeros(5), args.dither_period_s)
                print('dither set back to 0')
            except RuntimeError as err:
                print(f'CHECK: could not set the dither back to 0 ({err})')
        c.close()
        if os.path.exists(args.log_path) and len(todo) and all(
                os.path.exists(os.path.join(args.trials_dir, r['trial_id'])) for r in order):
            os.chmod(args.log_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


if __name__ == '__main__':
    main()
