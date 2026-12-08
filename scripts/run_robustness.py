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

# Runs a robustness batch (stretch 2) in the saved order, in one bringup. Needs bringup running,
# install/setup.bash sourced, an order from scripts/make_robustness_order.py and a prep file
# from scripts/prepare_batch.py for its targets file. The arm moves: run it only with a hand
# near the stop.
#
#   /usr/bin/python3 scripts/run_robustness.py data/trial_orders/<date>_<batch>_seed<s>.csv \
#       --prep data/raw/sequences/<date>_<batch>_prep.yaml --operator Abdullah
#
# Each trial: cooldown (as run_sequence_batch.py), set the estimator kind, start a trial logger,
# go to the start pose, send the prep J0, then by kind:
#   target_change  target 1, start servoing, and --change-s later send target 2 while the arm is
#                  still moving (if target 1 was reached first, the servo is started again).
#                  The leg ends at reached plus --hold-s, or at --leg-limit-s
#   disturbance    servo to target 1 and hold --hold-s. Then stop, goto the joints where they
#                  are plus --kick-deg (the knock, done in joint space with the camera still
#                  watching, so the estimator sees it too), and start servoing to target 1
#                  again. Recovery ends at reached plus --hold-s, or at --leg-limit-s
# The target switch shows in events.jsonl as the second target event, the knock as the
# controller's moving state. A trial stops as failed if a joint gets more than
# --max-excursion-deg from the start pose. One row per trial goes to
# data/raw/batches/<order name>_log.csv, read-only once every trial is done.
import argparse
import csv
from datetime import datetime
import os
import stat
import sys
import time

from jacobian_online_estimator.controller_client import BUSY, ControllerClient
import numpy as np
from run_batch import cooldown, Logger, params_check, sha256
from run_sequence_batch import excursion_guard, write_log
import yaml

LOG_FIELDS = ['order', 'trial_id', 'estimator', 'sequence', 'targets', 'outcome',
              'legs_reached', 'legs', 'start', 'end', 'temp_start_max_c', 'temp_end_max_c',
              'note']


def reach(c, limit_s, hold_s, guard, since=None):
    """Wait for the servo to finish. Returns (word, seconds)."""
    since = len(c.states) if since is None else since
    t0 = time.time()
    result = c.wait_done(since, limit_s, guard=guard)
    dt = time.time() - t0
    if result.startswith('reached'):
        time.sleep(hold_s)
        return 'reached', dt, result
    return ('timeout' if result == 'timeout' else 'failed'), dt, result


def target_change(c, prep, labels, args, guard):
    a, b = (prep['targets'][k] for k in labels)
    c.set_target(a['p'], a['R'])
    since = len(c.states)
    c.trigger('start')
    end = time.time() + args.change_s
    while time.time() < end:
        new = c.states[since:]
        if new and not new[-1].startswith(BUSY):
            break
        reason = guard() if guard else None
        if reason:
            c.trigger('stop')
            return ['failed'], [f'guard: {reason}']
        time.sleep(0.02)
    state = c.states[-1] if c.states else ''
    early = not state.startswith('servoing')
    since = len(c.states)
    c.set_target(b['p'], b['R'])
    if early:
        if not state.startswith('reached'):
            return ['failed'], [f'{labels[0]} {state} before the change']
        since = len(c.states)
        c.trigger('start')
    word, dt, result = reach(c, args.leg_limit_s, args.hold_s, guard, since)
    text = (f'{labels[0]} to {labels[1]} after {args.change_s:.1f} s'
            f'{" (first target reached before the change)" if early else ""}: {word} '
            f'{dt:.2f} s after the change ({result})')
    return [word], [text]


def disturbance(c, prep, labels, args, guard):
    a = prep['targets'][labels[0]]
    c.set_target(a['p'], a['R'])
    since = len(c.states)
    c.trigger('start')
    word, dt, result = reach(c, args.leg_limit_s, args.hold_s, guard, since)
    words, texts = [word], [f'{labels[0]} {word} {dt:.2f} s ({result})']
    if word != 'reached':
        return words, texts
    knocked = np.degrees(c.q) + np.asarray(args.kick_deg)
    c.goto([float(v) for v in knocked])
    since = len(c.states)
    c.trigger('start')
    word, dt, result = reach(c, args.leg_limit_s, args.hold_s, guard, since)
    words.append(word)
    texts.append(f'knock {args.kick_deg} deg, recovery {word} {dt:.2f} s ({result})')
    return words, texts


def run_trial(c, row, prep, args, repo, prep_note):
    labels = row['targets'].split()
    log = {k: row[k] for k in ('order', 'trial_id', 'estimator', 'sequence', 'targets')}
    c.set_estimator(row['estimator'])
    notes = (f'estimator {row["estimator"]} batch {row["batch"]} order {row["order"]} block '
             f'{row["block"]} kind {row["condition"]} targets {row["targets"]} start_deg '
             f'{prep["start_deg"]} change_s {args.change_s} kick_deg {args.kick_deg} '
             f'leg_limit_s {args.leg_limit_s} hold_s {args.hold_s} max_excursion_deg '
             f'{args.max_excursion_deg} {prep_note}')
    guard = excursion_guard(c, prep['start_deg'], args.max_excursion_deg)
    logger = Logger(repo, args.trials_dir, row['trial_id'], row['condition'], row['seed'],
                    args.operator, notes)
    log['start'] = datetime.now().isoformat(timespec='seconds')
    log['temp_start_max_c'] = max(c.temps) if c.temps else ''
    words, texts = [], []
    try:
        c.goto(prep['start_deg'])
        c.send_j0(prep['j0']['jacobian'])
        time.sleep(0.5)
        run = target_change if row['condition'] == 'target_change' else disturbance
        words, texts = run(c, prep, labels, args, guard)
        for t in texts:
            print(f'    {t}', flush=True)
        log['outcome'] = ('complete' if words and all(w == 'reached' for w in words)
                          and len(words) == (2 if row['condition'] == 'disturbance' else 1)
                          else 'failed' if 'failed' in words else 'legs_failed')
        time.sleep(1.0)
    except KeyboardInterrupt:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log['outcome'] = 'aborted'
        texts.append('Ctrl-C')
        raise
    except RuntimeError as err:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log['outcome'] = 'failed'
        texts.append(str(err))
    finally:
        log['legs_reached'] = f'{words.count("reached")}/{len(words)}'
        log['legs'] = '; '.join(texts)
        log['end'] = datetime.now().isoformat(timespec='seconds')
        log['temp_end_max_c'] = max(c.temps) if c.temps else ''
        log['note'] = logger.stop() + params_check(args.trials_dir, row)
        write_log(args.log_path, log)
    return log


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='run a robustness batch in the saved order')
    ap.add_argument('order_csv')
    ap.add_argument('--prep', required=True)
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
    ap.add_argument('--change-s', type=float, default=1.0,
                    help='target_change: seconds of servoing before the switch')
    ap.add_argument('--kick-deg', type=float, nargs=5, default=[6.0, -6.0, 6.0, -6.0, 10.0],
                    help='disturbance: joint offsets of the knock (deg)')
    ap.add_argument('--max-excursion-deg', type=float, default=25.0)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--log-dir', default=os.path.join(repo, 'data', 'raw', 'batches'))
    args = ap.parse_args()
    if max(abs(v) for v in args.kick_deg) > 15:
        sys.exit('--kick-deg: each offset 15 deg or less')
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
    prep_note = f'prep_file {os.path.basename(args.prep)} prep_sha256 {sha256(args.prep)}'
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    args.log_path = os.path.join(args.log_dir, f'{name}_log.csv')
    todo = [r for r in order if not os.path.exists(os.path.join(args.trials_dir,
                                                                r['trial_id']))]
    print(f'{len(order)} trials in {name}, {len(order) - len(todo)} done already, '
          f'{len(todo)} to run')
    if not todo:
        return
    c = ControllerClient('observo_run_robustness')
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
            print(f'    {log["outcome"]}, {log["legs_reached"]} reached', flush=True)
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
        c.close()
        if os.path.exists(args.log_path) and len(todo) and all(
                os.path.exists(os.path.join(args.trials_dir, r['trial_id'])) for r in order):
            os.chmod(args.log_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


if __name__ == '__main__':
    main()
