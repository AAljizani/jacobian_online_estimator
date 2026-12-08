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


# Runs a batch of trials in the order from scripts/make_trial_order.py, all in one bringup.
# Needs bringup running and install/setup.bash sourced. The arm moves: run it only with a hand
# near the stop.
#
#   /usr/bin/python3 scripts/run_batch.py data/trial_orders/20261205_pilot1_seed123.csv \
#       --j0 data/raw/j0/20261205_pilot1.yaml --operator Abdullah
#
# Each trial, in order:
#   1. cooldown: wait until --cooldown-s (60) since the last trial ended and every servo reads
#      --max-start-temp (40 C) or less. If a servo is still hotter when the time is up, torque
#      goes off (the operator holds the arm and presses Enter) until every servo reads
#      --resume-temp (36 C) or less, then torque goes back on and the arm goes to the start pose.
#      With --rest-torque-off (run_sequence_batch.py and run_robustness.py turn it on by default)
#      the arm rests with torque off for the whole wait, with no prompts
#   2. set the estimator kind for this trial (the estimator drops its J until step 5)
#   3. start a trial logger (trial_id, condition and seed from the order file)
#   4. go to the start pose, go to start plus the target offsets, save that marker pose as the
#      target, go back to the start pose
#   5. send the J0 from the --j0 file, so both estimators start every trial from the same J
#      (the estimator also updates during the gotos in step 4)
#   6. servo until reached, a watchdog stop, or --limit-s (30) seconds, then stop the logger
#
# A trial that doesn't reach the target counts as failed. It is kept and never run again
# (protocol decided 2026-12-05). After a failed trial the batch waits for Enter, so the rig can
# be checked. One row per trial goes to data/raw/batches/<order file name>_log.csv, which is
# made read-only at the end. Trials whose folder already exists are skipped, so after a crash
# the same command carries on with the next trial.
#
# Ctrl-C calls the controller's stop service, lets the logger save, and writes the trial as
# aborted. Torque stays on.
import argparse
import csv
from datetime import datetime
import hashlib
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time

from jacobian_online_estimator.controller_client import ControllerClient
import numpy as np
import yaml

START_DEG = [3.6, -92.0, 78.0, 33.0, 3.6]
LOG_FIELDS = ['order', 'trial_id', 'estimator', 'target', 'outcome', 'result', 'start',
              'end', 'servo_s', 'e_pos_mm', 'e_rot_deg', 'temp_start_max_c', 'temp_end_max_c',
              'note']


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


class Logger:
    """One trial_logger process. Waits for its 'recording' line, Ctrl-C makes it save."""

    def __init__(self, repo, out_dir, trial_id, condition, seed, operator, notes):
        def text(v):
            # -p values are read as YAML, so brackets or ': ' in notes would break the parse
            return "'" + str(v).replace("'", "''") + "'"

        cmd = ['ros2', 'run', 'jacobian_online_estimator', 'trial_logger', '--ros-args',
               '-p', f'trial_id:={trial_id}', '-p', f'condition:={condition}',
               '-p', f'seed:={seed}', '-p', f'operator:={text(operator)}',
               '-p', f'notes:={text(notes)}',
               '-p', f'output_dir:={out_dir}', '-p', f'repo_dir:={repo}',
               '-p', 'param_timeout_s:=5.0']
        self.proc = subprocess.Popen(cmd, cwd=repo, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True,
                                     start_new_session=True)
        self.lines, self.recording = [], threading.Event()
        threading.Thread(target=self.read, daemon=True).start()
        if not self.recording.wait(45.0):  # it asks 4 nodes, up to 2 x 5 s each
            self.stop()
            raise RuntimeError('trial logger did not start: ' + ' | '.join(self.lines[-3:]))

    def read(self):
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())
            if 'recording trial' in line:
                self.recording.set()

    def stop(self):
        # to the whole process group: ros2 run starts the logger as a child process and
        # doesn't pass the signal on, so signalling only ros2 run left the logger recording
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(20.0)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
        saved = [ln for ln in self.lines if ' saved to ' in ln]
        return saved[-1] if saved else 'logger ended without saving: ' + ' | '.join(
            self.lines[-2:])


SERVOS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']


def hottest(temps):
    """Text naming the hottest servo, like 'elbow_flex 43 C'."""
    i = max(range(len(temps)), key=lambda k: temps[k])
    name = SERVOS[i] if i < len(SERVOS) else f'servo {i + 1}'
    return f'{name} {temps[i]:.0f} C'


def cooldown(c, last_end, wait_s, max_temp, resume_temp=None, start_deg=None, ask=input,
             sleep=time.sleep, now=time.time, rest_off=False, rest_path=None):
    """
    Wait for the cooldown time and for every servo to be at max_temp or less.

    Holding the start pose with torque on doesn't cool the arm (on Dec 7 the elbow went from 41
    to 49 C while it waited), because the elbow carries the arm's weight there. With rest_off the
    arm rests with torque off for the whole wait, with no prompts, and if a servo is still over
    max_temp when the time is up it stays off until every servo is at resume_temp or less. The
    start pose is within about 1 deg of where the arm rests with torque off, so it barely moves.
    Without rest_off but with resume_temp, a servo still over max_temp when the time is up makes
    it ask the operator to hold the arm and turn torque off until resume_temp. Either way torque
    goes back on and the arm goes to start_deg before it returns. Returns the hottest
    temperature at the end and a note of what happened ('' if torque stayed on).

    rest_path is for a start pose the arm can't rest at with torque off (sg1, arm stretched
    toward the camera): a list of joint poses (deg) to goto before torque goes off, the last
    one being where the arm rests. After the wait it goes back through them in reverse to
    start_deg.
    """
    shown = 0.0
    if rest_off and last_end is not None:
        return _rest_off(c, last_end, wait_s, max_temp, resume_temp, start_deg, sleep, now,
                         rest_path or [])
    while True:
        left = last_end + wait_s - now() if last_end else 0.0
        temps = c.temps
        if temps is not None and left <= 0 and max(temps) <= max_temp:
            return max(temps), ''
        if temps is not None and left <= 0 and resume_temp is not None:
            break
        if now() - shown > 10:
            shown = now()
            t = 'no temperatures yet' if temps is None else f'hottest servo {max(temps):.0f} C'
            print(f'    cooldown: {max(left, 0):.0f} s left, {t}', flush=True)
        sleep(0.5)
    hot = hottest(c.temps)
    ask(f'    {hot}, over {max_temp:.0f} C. Torque off to cool. Hand on the arm, Enter ')
    t_off = now()
    print(f'    {c.torque_off()}', flush=True)
    _wait_cool(c, resume_temp, sleep, now)
    cool = hottest(c.temps)
    ask(f'    cooled to {cool}. Torque on and back to the start pose. Hand near the stop, Enter ')
    print(f'    {c.torque_on()}', flush=True)
    if start_deg is not None:
        c.goto(start_deg)
    note = f'torque off cooldown {now() - t_off:.0f} s, {hot} to {cool}'
    print(f'    {note}', flush=True)
    return max(c.temps), note


def _wait_cool(c, limit, sleep, now):
    shown = now()
    while c.temps is None or max(c.temps) > limit:
        if now() - shown > 30:
            shown = now()
            print(f'    cooling with torque off, {hottest(c.temps)}, waiting for {limit:.0f} C',
                  flush=True)
        sleep(1.0)


def _rest_off(c, last_end, wait_s, max_temp, resume_temp, start_deg, sleep, now, rest_path):
    t_off = now()
    hot = hottest(c.temps) if c.temps is not None else 'no temperatures yet'
    for q in rest_path:
        c.goto(q)
    print(f'    resting with torque off: {c.torque_off()}', flush=True)
    shown = now()
    while c.temps is None or now() < last_end + wait_s:
        if now() - shown > 10:
            shown = now()
            print(f'    cooldown: {max(last_end + wait_s - now(), 0):.0f} s left', flush=True)
        sleep(0.5)
    if max(c.temps) > max_temp:
        _wait_cool(c, max_temp if resume_temp is None else resume_temp, sleep, now)
    cool = hottest(c.temps)
    print(f'    {c.torque_on()}', flush=True)
    for q in reversed(rest_path[:-1]):
        c.goto(q)
    if start_deg is not None:
        c.goto(start_deg)
    note = f'rested with torque off {now() - t_off:.0f} s, {hot} to {cool}'
    print(f'    {note}', flush=True)
    return max(c.temps), note


def run_trial(c, row, j0, args, repo, j0_note):
    """Run one trial. Returns the log row (outcome reached, failed or aborted)."""
    off = [float(row[f'offset{i}_deg']) for i in range(1, 6)]
    goal = [s + o for s, o in zip(args.start_deg, off)]
    log = {k: row[k] for k in ('order', 'trial_id', 'estimator', 'target')}
    c.set_estimator(row['estimator'])
    notes = (f'estimator {row["estimator"]} batch {row["batch"]} order {row["order"]} '
             f'block {row["block"]} target '
             f'{row["target"]} offsets_deg {off} start_deg {args.start_deg} {j0_note}')
    logger = Logger(repo, args.trials_dir, row['trial_id'], row['condition'], row['seed'],
                    args.operator, notes)
    log['start'] = datetime.now().isoformat(timespec='seconds')
    log['temp_start_max_c'] = max(c.temps) if c.temps else ''
    try:
        c.goto(args.start_deg)
        c.goto(goal)
        c.run_service('set_target_here', 'idle: target captured', 10.0)
        c.goto(args.start_deg)
        c.send_j0(j0)
        time.sleep(0.5)  # so the controller has the new J too, not the last trial's
        since, t0 = len(c.states), time.time()
        c.trigger('start')
        result = c.wait_done(since, args.limit_s, show_error=True)
        log['servo_s'] = round(time.time() - t0, 2)
        log['outcome'] = 'reached' if result.startswith('reached') else 'failed'
        log['result'] = result
        m = re.search(r'error ([0-9.]+) mm, ([0-9.]+) deg', result)
        if m:  # the controller's own numbers when it reached
            log['e_pos_mm'] = float(m.group(1))
            log['e_rot_deg'] = float(m.group(2))
        elif c.step:  # otherwise the last controller step
            log['e_pos_mm'] = round(c.step['e_pos_mm'], 2)
            log['e_rot_deg'] = round(c.step['e_rot_deg'], 2)
        time.sleep(1.0)  # a little data after the end
    except KeyboardInterrupt:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log.update(outcome='aborted', result='Ctrl-C')
        raise
    except RuntimeError as err:
        try:
            c.trigger('stop')
        except RuntimeError:
            pass
        log.update(outcome='failed', result=str(err))
    finally:
        log['end'] = datetime.now().isoformat(timespec='seconds')
        log['temp_end_max_c'] = max(c.temps) if c.temps else ''
        log['note'] = logger.stop() + params_check(args.trials_dir, row)
        write_log(args.log_path, log)
    return log


def params_check(trials_dir, row):
    """Check the trial metadata: the estimator kind the order asked for, and no empty logs."""
    path = os.path.join(trials_dir, row['trial_id'], 'metadata.yaml')
    try:
        with open(path) as f:
            meta = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return ' | CHECK: no metadata'
    out = ''
    try:
        kind = meta['parameters']['/jacobian_estimator_node']['estimator']
        if kind != row['estimator']:
            out += f' | CHECK: metadata says estimator {kind}'
    except (KeyError, TypeError):
        out += ' | CHECK: estimator parameters not in the metadata'
    # a dry run on 2026-12-05 had trials where the logger got no controller_step at all
    counts = meta.get('message_counts') or {}
    for name in ('controller_step', 'estimator_step', 'joint_states', 'gripper_pose'):
        if not counts.get(name):
            out += f' | CHECK: no {name} rows'
    return out


def write_log(path, log):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(log)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='run a batch of trials in the saved order')
    ap.add_argument('order_csv')
    ap.add_argument('--j0', required=True, help='J0 yaml from scripts/make_j0.py')
    ap.add_argument('--operator', required=True)
    ap.add_argument('--start-deg', type=float, nargs=5, default=START_DEG, metavar='DEG')
    ap.add_argument('--cooldown-s', type=float, default=60.0)
    ap.add_argument('--max-start-temp', type=float, default=40.0)
    ap.add_argument('--resume-temp', type=float, default=36.0,
                    help='after a torque off cooldown, start again at this or less')
    ap.add_argument('--limit-s', type=float, default=30.0)
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    ap.add_argument('--log-dir', default=os.path.join(repo, 'data', 'raw', 'batches'))
    args = ap.parse_args()
    with open(args.order_csv) as f:
        order = list(csv.DictReader(f))
    with open(args.j0) as f:
        j0 = np.asarray(yaml.safe_load(f)['jacobian'], dtype=float)
    if j0.size != 30 or not np.all(np.isfinite(j0)):
        sys.exit('the J0 file needs 30 finite values under jacobian')
    j0_note = f'j0_file {os.path.basename(args.j0)} j0_sha256 {sha256(args.j0)}'
    name = os.path.splitext(os.path.basename(args.order_csv))[0]
    args.log_path = os.path.join(args.log_dir, f'{name}_log.csv')
    todo = [r for r in order if not os.path.exists(os.path.join(args.trials_dir,
                                                                r['trial_id']))]
    print(f'{len(order)} trials in {name}, {len(order) - len(todo)} done already, '
          f'{len(todo)} to run')
    if not todo:
        return

    c = ControllerClient('observo_run_batch')
    last_end = None
    try:
        print(f'controller: {c.wait_for_bringup()}')
        input('Torque on and the batch starts. Hand near the stop. Enter ')
        print(f'  {c.torque_on()}')
        c.goto(args.start_deg)
        for row in todo:
            print(f'\n{row["order"]}/{len(order)} {row["trial_id"]}', flush=True)
            temp, note = cooldown(c, last_end, args.cooldown_s, args.max_start_temp,
                                  args.resume_temp, args.start_deg)
            print(f'    starting, hottest servo {temp:.0f} C', flush=True)
            log = run_trial(c, row, j0, args, repo,
                            j0_note + (f' cooldown: {note}' if note else ''))
            last_end = time.time()
            print(f'    {log["outcome"]}: {log["result"]}')
            if log['outcome'] != 'reached':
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
