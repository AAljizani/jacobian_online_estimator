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
# Finds how far out the arm can reach before shoulder_lift can't hold it up. Needs bringup
# running with servo loads on (load_rate_hz:=5) and install/setup.bash sourced. The arm moves:
# run it only with a hand near the stop.
#
#   ros2 launch jacobian_online_estimator bringup.launch.py load_rate_hz:=5
#   /usr/bin/python3 scripts/reach_limit.py --name reach1 --operator Abdullah
#
# The tip (gripper_frame_joint origin) moves straight out from the shoulder_pan axis in
# --step-mm steps, at the start pose height plus --height-mm, with shoulder_pan, wrist_roll
# and the gripper's pitch kept as at the start pose. The joint goals for each step come from
# the URDF with the hand-eye joint offsets (--solution), worked out before anything moves
# (--plan-only prints them and stops). It asks again at the start pose, so the path can be
# checked with the arm pointing the way it will go. At each step: goto, wait --settle s,
# record --record s of joint readings, servo loads, temperatures and marker ID 1. It stops
# after the first step where shoulder_lift ends up more than --max-lift-error deg from its
# goal, a servo load reaches --max-load percent, a goto fails, or a servo reaches --stop-temp
# C. Then back to the start pose (not after Ctrl-C, which leaves the arm holding where it is).
# A trial logger records everything to data/raw/trials/<date>_reach_<name>. The steps go to
# data/raw/reach/<date>_<name>_reach.yaml, read-only, sha256 printed.
import argparse
from datetime import datetime
import os
import stat
import sys
import threading
import time

from handeye_capture import git, Recorder, sha256, summarize
from jacobian_online_estimator.controller_client import ControllerClient
from jacobian_online_estimator.joint_calibration import load_calibration
from jacobian_online_estimator.kinematics import Arm, JOINTS
from jacobian_online_estimator.pose_math import rotvec_from_matrix
import numpy as np
from plan_handeye_poses import TIP
from run_batch import Logger
from scipy.optimize import least_squares
from std_msgs.msg import Float64MultiArray
import yaml

L = 0.05  # m, weight of the pitch error against the tip position error in the joint solve


def plan_steps(arm, q0, offsets, step, max_out, height, limits):
    """Joint goals (rad) that move the tip straight out from the pan axis, and why it ended."""
    T0 = arm.fk(q0, offsets)
    tip0 = (T0 @ np.append(TIP, 1.0))[:3]
    axis = arm.origins[0][:2, 3]  # the pan axis is vertical through the shoulder_pan origin
    out = (tip0[:2] - axis) / np.linalg.norm(tip0[:2] - axis)
    steps, x, d = [], np.asarray(q0[1:4], float), 0.0
    while d <= max_out + 1e-9:
        target = tip0 + np.r_[out * d, height]

        def res(v):
            q = np.array(q0, float)
            q[1:4] = v
            T = arm.fk(q, offsets)
            tip = (T @ np.append(TIP, 1.0))[:3]
            return np.r_[tip - target, L * rotvec_from_matrix(T0[:3, :3].T @ T[:3, :3])]
        sol = least_squares(res, x)
        if np.linalg.norm(sol.fun[:3]) > 1e-3:
            return steps, f'the model arm cannot reach {1000 * d:.0f} mm out'
        q = np.array(q0, float)
        q[1:4] = sol.x
        bad = [JOINTS[i] for i in range(5) if not limits[i][0] <= q[i] <= limits[i][1]]
        if bad:
            return steps, f'{", ".join(bad)} would leave the calibrated range at ' \
                f'{1000 * d:.0f} mm out'
        tip = (arm.fk(q, offsets) @ np.append(TIP, 1.0))[:3]
        steps.append({'out_mm': round(1000 * d, 1),
                      'reach_mm': round(1000 * float(np.linalg.norm(tip[:2] - axis)), 1),
                      'tip_z_mm': round(1000 * float(tip[2]), 1),
                      'goal_deg': [round(float(v), 2) for v in np.degrees(q)]})
        x, d = sol.x, d + step
    return steps, f'stopped at --max-out-mm {1000 * max_out:.0f}'


def go_back(c, start_deg, last_goal):
    """Back to the start pose in two gotos, so neither runs into the controller's timeout."""
    # From full stretch, shoulder_lift and elbow_flex each turn about 150 deg. At 1 deg per tick
    # that ramp alone is 15 s, the goto timeout, and lifting the stretched arm is slower still
    # (reach1, 2026-12-06)
    mid = [(a + b) / 2 for a, b in zip(start_deg, last_goal)]
    first = c.goto(mid)
    return f'halfway: {first}, start pose: {c.goto(start_deg)}'


class LoadRecorder:
    """Keeps the servo loads (percent, signed) with receive times."""

    def __init__(self, node):
        self.lock, self.rows = threading.Lock(), []
        node.create_subscription(Float64MultiArray, 'servo_loads', self.on_loads, 100)

    def on_loads(self, m):
        with self.lock:
            self.rows.append((time.time(), list(m.data)))

    def window(self, t0, t1):
        with self.lock:
            rows = [d for t, d in self.rows if t0 <= t < t1]
            self.rows = [r for r in self.rows if r[0] >= t0 - 60]
        return np.array(rows, float).reshape(-1, len(rows[0]) if rows else 6)


def main():
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description='find the shoulder reach limit')
    ap.add_argument('--name', required=True)
    ap.add_argument('--operator', default='')
    ap.add_argument('--solution', default=os.path.join(
        repo, 'data', 'derived', 'handeye', '20261206_he1_solution.yaml'))
    ap.add_argument('--start-deg', type=float, nargs=5,
                    default=[3.21, -91.65, 78.24, 34.02, 3.21])
    ap.add_argument('--step-mm', type=float, default=10.0)
    ap.add_argument('--max-out-mm', type=float, default=250.0)
    ap.add_argument('--height-mm', type=float, default=0.0)
    ap.add_argument('--settle', type=float, default=1.0)
    ap.add_argument('--record', type=float, default=2.0)
    ap.add_argument('--max-lift-error', type=float, default=3.0, help='deg')
    ap.add_argument('--max-load', type=float, default=80.0, help='percent')
    ap.add_argument('--stop-temp', type=float, default=50.0)
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--out-dir', default=os.path.join(repo, 'data', 'raw', 'reach'))
    ap.add_argument('--trials-dir', default=os.path.join(repo, 'data', 'raw', 'trials'))
    args = ap.parse_args()

    with open(args.solution) as f:
        sol = yaml.safe_load(f)['models']['with_offsets']
    offsets = np.radians(sol['offsets_deg'])
    joints = load_calibration(os.path.join(repo, 'config', 'observo_follower.json'))
    limits = [joints[n].limits_rad(np.radians(3.0)) for n in JOINTS]
    arm = Arm(os.path.join(repo, 'urdf', 'so101_new_calib.urdf'))
    steps, end = plan_steps(arm, np.radians(args.start_deg), offsets, args.step_mm / 1000,
                            args.max_out_mm / 1000, args.height_mm / 1000, limits)
    print(f'{len(steps)} steps, reach {steps[0]["reach_mm"]:.0f} to {steps[-1]["reach_mm"]:.0f} '
          f'mm from the pan axis at tip height {steps[0]["tip_z_mm"]:.0f} mm. Plan ends: {end}')
    for s in steps:
        print(f'  {s["out_mm"]:5.0f} mm out  reach {s["reach_mm"]:5.0f}  goal {s["goal_deg"]}')
    if args.plan_only:
        return
    if not args.operator:
        sys.exit('--operator is needed to run on the arm')

    name = f'{datetime.now():%Y%m%d}_{args.name}'
    trial_id = f'{datetime.now():%Y%m%d}_reach_{args.name}'
    path = os.path.join(args.out_dir, f'{name}_reach.yaml')
    if os.path.exists(path) or os.path.exists(os.path.join(args.trials_dir, trial_id)):
        sys.exit(f'{name} already exists, it is never replaced')
    c = ControllerClient('observo_reach_limit')
    rec, loads = Recorder(c.node), LoadRecorder(c.node)
    logger, results, status, moved = None, [], 'reached the end of the plan', False
    last_goal, back = list(args.start_deg), 'not tried'
    try:
        print(f'controller: {c.wait_for_bringup()}')
        time.sleep(1.0)
        if not len(loads.window(time.time() - 1.0, time.time())):
            raise RuntimeError('no servo_loads. Launch bringup with load_rate_hz:=5')
        input(f'Torque on, start pose, then up to {len(steps)} steps out. Hand near the stop. '
              'Enter ')
        print(f'  {c.torque_on()}')
        print(f'  start pose: {c.goto(args.start_deg)}')
        moved = True
        input(f'The tip moves straight out, the way the gripper points now, up to '
              f'{steps[-1]["reach_mm"]:.0f} mm from the pan axis at '
              f'{steps[-1]["tip_z_mm"]:.0f} mm above base_link. Path clear? Enter, or Ctrl-C '
              'to stop here ')
        note = f'reach limit, {args.step_mm:g} mm steps, height {args.height_mm:+g} mm'
        logger = Logger(repo, args.trials_dir, trial_id, 'reach', 0, args.operator, note)
        for s in steps:
            if c.temps and max(c.temps) >= args.stop_temp:
                status = f'stopped: a servo is at {max(c.temps):.0f} C'
                break
            last_goal = s['goal_deg']
            try:
                result, failed = c.goto(s['goal_deg']), False
            except RuntimeError as err:
                result, failed = f'goto failed: {err}', True
            time.sleep(args.settle)
            t0 = time.time()
            time.sleep(args.record)
            t1 = time.time()
            r = summarize(*rec.window(t0, t1))
            ld = loads.window(t0, t1)
            q = np.array(r['joints_deg']) if r.get('joints_deg') else np.full(5, np.nan)
            err = np.array(s['goal_deg']) - q
            r.update(s)
            r.update({'goto': result,
                      'joint_error_deg': [round(float(v), 3) for v in err],
                      'load_mean_pct': [round(float(v), 1) for v in ld.mean(0)]
                      if len(ld) else None,
                      'load_max_abs_pct': [round(float(v), 1) for v in np.abs(ld).max(0)]
                      if len(ld) else None,
                      'load_readings': int(len(ld)),
                      'temp_max_c': max(c.temps) if c.temps else None})
            results.append(r)
            lift_load = r['load_mean_pct'][1] if r['load_mean_pct'] else float('nan')
            print(f'  {s["out_mm"]:5.0f} mm out, reach {s["reach_mm"]:.0f} mm: lift error '
                  f'{err[1]:+.2f} deg, elbow error {err[2]:+.2f} deg, lift load {lift_load:+.1f} '
                  f'percent, marker {100 * r["seen"]:.0f} percent, hottest {r["temp_max_c"]} C',
                  flush=True)
            if failed:
                status = f'stopped: {result}'
                break
            if abs(err[1]) > args.max_lift_error:
                status = f'stopped: shoulder_lift {err[1]:+.2f} deg from its goal'
                break
            if r['load_max_abs_pct'] and max(r['load_max_abs_pct'][:5]) >= args.max_load:
                status = f'stopped: a servo load reached {max(r["load_max_abs_pct"][:5])} percent'
                break
        try:
            back = go_back(c, args.start_deg, last_goal)
        except RuntimeError as e:  # keeps the sweep's own status
            back = f'could not go back to the start pose: {e}'
        print(f'  back: {back}')
    except KeyboardInterrupt:
        status = 'stopped by Ctrl-C, arm left holding where it was'
        c.trigger('stop')
    except RuntimeError as err:
        status = f'stopped: {err}'
        if moved:
            try:
                c.trigger('stop')
                back = go_back(c, args.start_deg, last_goal)
                print(f'  back: {back}')
            except RuntimeError as e:
                back = f'could not go back to the start pose: {e}'
                print(f'  {back}')
    finally:
        print(logger.stop() if logger else 'no logger')
        c.close()
    print(status)
    if not results:
        sys.exit('nothing recorded, nothing saved')
    os.makedirs(args.out_dir, exist_ok=True)
    data = {'trial_id': trial_id, 'made': datetime.now().isoformat(timespec='seconds'),
            'status': status, 'back_to_start': back, 'plan_end': end,
            'operator': args.operator,
            'settings': {k: getattr(args, k) for k in (
                'start_deg', 'step_mm', 'max_out_mm', 'height_mm', 'settle', 'record',
                'max_lift_error', 'max_load', 'stop_temp')},
            'solution_file': os.path.relpath(args.solution, repo),
            'solution_sha256': sha256(args.solution),
            'git_commit': git(repo, 'rev-parse', 'HEAD'),
            'git_has_uncommitted_changes': bool(git(repo, 'status', '--porcelain')),
            'calibration_sha256': sha256(os.path.join(repo, 'config', 'observo_follower.json')),
            'steps': results}
    with open(path, 'x') as f:
        f.write('# shoulder reach limit, made by scripts/reach_limit.py. Joints in deg, loads in '
                'percent of max torque (signed), reach and height of the tip in base_link in mm, '
                'p in m and R row by row (marker ID 1 in the camera frame)\n')
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f'saved {os.path.relpath(path, repo)}\n  sha256 {sha256(path)}')


if __name__ == '__main__':
    main()
