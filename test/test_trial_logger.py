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


"""
Tests for the trial logger.

Runs the logger next to the estimator, the controller and the fake arm for a short servo run,
then checks the trial folder: every file is there with the right columns, the metadata has the
parameters, git commit and checksums, and the files are read-only.
"""
import csv
import hashlib
import os
import subprocess
import threading
import time

from arm_model import L, Q0, true_J
from fake_arm_node import FakeArm, send_target
from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.jacobian_estimator_node import (
    JacobianEstimatorNode, STEP_FIELDS as EST_FIELDS)
from jacobian_online_estimator.trial_logger_node import git_info, TrialLoggerNode
from jacobian_online_estimator.visual_servo_controller_node import VisualServoControllerNode
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def spin_in_thread(nodes):
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()
    return ex


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


def make_logger(tmp_path, trial_id, **extra):
    params = [Parameter('trial_id', value=trial_id),
              Parameter('output_dir', value=str(tmp_path)),
              Parameter('repo_dir', value=REPO),
              Parameter('param_timeout_s', value=1.0),
              Parameter('record_params_from', value=['/jacobian_estimator_node',
                                                     '/visual_servo_controller_node',
                                                     '/no_such_node'])]
    params += [Parameter(k, value=v) for k, v in extra.items()]
    return TrialLoggerNode(parameter_overrides=params)


def read_csv(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def test_logger_records_a_trial(ros, tmp_path):
    j0 = tmp_path / 'j0.yaml'
    j0.write_text('jacobian: [' + ', '.join(repr(float(v)) for v in true_J(Q0).reshape(-1))
                  + ']\n')
    common = [Parameter('rotation_length_m', value=L)]
    arm = FakeArm(Q0)
    est = JacobianEstimatorNode(parameter_overrides=common + [
        Parameter('estimator', value='kalman'),
        Parameter('initial_jacobian_file', value=str(j0))])
    ctl = VisualServoControllerNode(parameter_overrides=common + [
        Parameter('control_rate_hz', value=20.0)])
    io = rclpy.create_node('tester')
    io.target_pub = io.create_publisher(PoseStamped, 'target_pose', 10)
    temps = io.create_publisher(Float64MultiArray, 'servo_temperatures', 10)
    ex = spin_in_thread([arm, est, ctl, io])
    time.sleep(0.5)

    log = make_logger(tmp_path, 'test_001', condition='fake_arm', seed=7, operator='test')
    log.start()
    ex_log = spin_in_thread([log])
    temps.publish(Float64MultiArray(data=[30.0, 31, 32, 33, 34]))
    send_target(io, Q0 + np.radians([6.0, -4, 4, 5, 8]))
    cli = io.create_client(Trigger, 'start')
    assert cli.wait_for_service(timeout_sec=2.0)
    cli.call_async(Trigger.Request())
    time.sleep(2.5)
    temps.publish(Float64MultiArray(data=[31.0, 32, 33, 34, 35]))
    time.sleep(0.3)
    ex_log.shutdown()
    log.finish()
    ex.shutdown()
    for n in (arm, est, ctl, io, log):
        n.destroy_node()

    d = tmp_path / 'test_001'
    names = sorted(os.listdir(d))
    assert names == sorted(['controller_step.csv', 'estimator_step.csv', 'events.jsonl',
                            'gripper_pose.csv', 'gripper_pose_quality.csv', 'jacobian.csv',
                            'joint_commands.csv', 'joint_states.csv', 'metadata.yaml',
                            'servo_temperatures.csv'])
    for n in names:  # read-only after the trial
        assert not os.stat(d / n).st_mode & 0o222

    header, rows = read_csv(d / 'estimator_step.csv')
    assert header == ['recv'] + EST_FIELDS and len(rows) > 100
    header, rows = read_csv(d / 'joint_states.csv')
    assert header[:3] == ['stamp', 'recv', 'shoulder_pan'] and len(rows) > 50
    header, rows = read_csv(d / 'joint_commands.csv')
    assert len(rows) > 5  # the controller moved the arm
    _, rows = read_csv(d / 'servo_temperatures.csv')
    assert len(rows) == 2
    events = (d / 'events.jsonl').read_text().splitlines()
    assert any('servoing' in e for e in events)

    text = (d / 'metadata.yaml').read_text()
    assert os.path.expanduser('~') + os.sep not in text  # no home folder, so no user name
    meta = yaml.safe_load(text)
    assert meta['complete'] and meta['trial_id'] == 'test_001' and meta['seed'] == 7
    assert meta['condition'] == 'fake_arm' and meta['end_time']
    est_params = meta['parameters']['/jacobian_estimator_node']
    assert est_params['estimator'] == 'kalman' and est_params['rotation_length_m'] == L
    assert meta['parameters']['/no_such_node'] == 'did not answer'
    assert len(meta['git']['commit']) == 40
    assert meta['input_files']['calibration']['sha256']
    assert meta['servo_temperatures_c']['first']['shoulder_pan'] == 30.0
    assert meta['servo_temperatures_c']['last']['shoulder_pan'] == 31.0
    for n, digest in meta['files'].items():
        assert hashlib.sha256((d / n).read_bytes()).hexdigest() == digest


def test_git_info_keeps_whole_file_names(tmp_path):
    # 'git status --porcelain' starts with ' M' for a changed file. Stripping the whole text
    # cut the first letter off the first file (config/params.yaml became onfig/params.yaml)
    def git(*args):
        subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=t', '-c',
                        'user.email=t@t', *args], check=True, capture_output=True)
    git('init', '-q')
    for name in ('alpha.txt', 'beta.txt'):
        (tmp_path / name).write_text('1')
    git('add', '.')
    git('commit', '-q', '-m', 'one')
    (tmp_path / 'alpha.txt').write_text('2')
    (tmp_path / 'gamma.txt').write_text('new')
    info = git_info(str(tmp_path))
    assert info['changed_files'] == ['alpha.txt', 'gamma.txt']
    assert info['uncommitted_changes'] and len(info['commit']) == 40


def test_logger_refuses_an_existing_trial(ros, tmp_path):
    (tmp_path / 'test_002').mkdir()
    with pytest.raises(FileExistsError):
        make_logger(tmp_path, 'test_002')
    with pytest.raises(ValueError):
        make_logger(tmp_path, '../escape')


def test_hide_home_inside_command_line_arguments():
    from jacobian_online_estimator.trial_logger_node import hide_home
    home = os.path.expanduser('~')
    meta = {'command_line': ['-p', f'output_dir:={home}/repo/data', f'{home}/x'],
            'path': home, 'other': f'{home}2/not_home', 'n': 3}
    out = hide_home(meta)
    assert out['command_line'] == ['-p', 'output_dir:=~/repo/data', '~/x']
    assert out['path'] == '~'
    assert out['other'] == f'{home}2/not_home'
    assert out['n'] == 3


def test_logger_records_gripper_corners(ros, tmp_path):
    io = rclpy.create_node('corner_tester')
    pub = io.create_publisher(Float64MultiArray, 'gripper_marker_corners', 10)
    log = make_logger(tmp_path, 'test_corners')
    log.start()
    ex = spin_in_thread([log, io])
    time.sleep(0.5)
    c1 = [float(v) for v in range(8)]
    c7 = [float(v) for v in range(10, 18)]
    pub.publish(Float64MultiArray(data=[12.5, 1.0] + c1 + [7.0] + c7))
    time.sleep(0.5)
    ex.shutdown()
    log.finish()
    for n in (log, io):
        n.destroy_node()
    header, rows = read_csv(tmp_path / 'test_corners' / 'gripper_marker_corners.csv')
    assert header == ['stamp', 'recv', 'id', 'x0', 'y0', 'x1', 'y1', 'x2', 'y2', 'x3', 'y3']
    assert len(rows) == 2
    assert [float(rows[0][2])] + [float(v) for v in rows[0][3:]] == [1.0] + c1
    assert float(rows[1][2]) == 7.0 and float(rows[1][0]) == 12.5
