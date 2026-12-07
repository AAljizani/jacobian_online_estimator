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
Records one trial: everything the other nodes publish, plus what is needed to repeat it.

Start one logger per trial, wait for its 'recording trial' line (it prints it after it has
asked every node for its parameters, which can take a few seconds), then run the trial. Stop
it with Ctrl-C when the trial is over:

    ros2 run jacobian_online_estimator trial_logger --ros-args
        -p trial_id:=pilot_001 -p condition:=static_target -p seed:=12
        -p operator:=Abdullah -p notes:="first pilot"

(all on one line).

It writes a new folder <output_dir>/<trial_id>/ (and refuses if it already exists):

  estimator_step.csv        one row per camera frame from the estimator (fields in
                            jacobian_estimator_node.STEP_FIELDS), with the receive time first
  controller_step.csv       one row per control tick (visual_servo_controller_node.STEP_FIELDS)
  joint_states.csv          measured joints, all 6, as published (rad)
  joint_commands.csv        the goals the controller sent (rad)
  gripper_pose.csv          gripper pose from the camera (m, quaternion x y z w)
  gripper_pose_quality.csv  reprojection error, ambiguity and marker ids for every frame
  gripper_marker_corners.csv  image corners (px) of every gripper marker in view, one row per
                            frame and marker, only when the pose node sends them
  servo_temperatures.csv    temperatures (C), about once a second
  servo_loads.csv           servo loads (percent of max torque, signed), only when the joint
                            interface has load_rate_hz over 0
  jacobian.csv              J (30 values row by row) every time the estimator publishes it
  events.jsonl              controller events, controller state changes and camera events,
                            one JSON object per line
  metadata.yaml             trial id, condition, seed, operator, notes, start and end time,
                            git commit and whether the code had changes not committed, sha256
                            of the calibration, intrinsics and installed gripper board files,
                            every parameter of every
                            node that answered, topics it wasn't connected to every
                            publisher of when the trial started (should be empty),
                            software versions, first and last servo
                            temperatures, message counts, and the sha256 of every file above

Times: 'stamp' is the time in the message header (capture time for camera frames), 'recv' is
when the logger got it, both in seconds on the ROS clock. When the trial ends the files are
made read-only (raw data is never edited). Copying them into the data manifest is a separate
step.
"""
import csv
from datetime import datetime
import hashlib
import json
import os
import platform
import re
import stat
import subprocess
import sys
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import numpy as np
from rcl_interfaces.srv import GetParameters, ListParameters
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
import yaml

from .jacobian_estimator_node import STEP_FIELDS as ESTIMATOR_FIELDS
from .visual_servo_controller_node import STEP_FIELDS as CONTROLLER_FIELDS

DEFAULT_NODES = ['/jacobian_estimator_node', '/visual_servo_controller_node',
                 '/aruco_pose_node', '/joint_interface_node']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def param_value(v):
    """Turn an rcl_interfaces ParameterValue into a plain Python value."""
    fields = {1: 'bool_value', 2: 'integer_value', 3: 'double_value', 4: 'string_value',
              5: 'byte_array_value', 6: 'bool_array_value', 7: 'integer_array_value',
              8: 'double_array_value', 9: 'string_array_value'}
    if v.type not in fields:
        return None
    out = getattr(v, fields[v.type])
    return list(out) if v.type >= 5 else out


def git_info(repo):
    def run(*args):
        r = subprocess.run(['git', '-C', repo, *args], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    commit = run('rev-parse', 'HEAD')
    commit = commit.strip() if commit is not None else None
    # porcelain lines are 'XY path', and X can be a space, so the text can't be stripped
    # before cutting the first 3 characters (until 2026-12-05 the first file lost a letter)
    status = run('status', '--porcelain')
    changed = [ln[3:] for ln in status.splitlines() if ln.strip()] if status else []
    return {'repo': repo, 'commit': commit, 'uncommitted_changes': bool(changed),
            'changed_files': changed}


def hide_home(value):
    """Write the home folder as ~ in every string, so trial files don't show the user name."""
    home = os.path.expanduser('~')
    if isinstance(value, str):
        # anywhere in the string, since the command line has it after output_dir:= and so on
        value = value.replace(home + os.sep, '~' + os.sep)
        return '~' if value == home else value
    if isinstance(value, dict):
        return {k: hide_home(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [hide_home(v) for v in value]
    return value


def versions():
    out = {'python': platform.python_version(), 'kernel': platform.release(),
           'ros_distro': os.environ.get('ROS_DISTRO'), 'numpy': np.__version__}
    for name in ('cv2', 'scipy'):
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    return out


class TrialLoggerNode(Node):
    def __init__(self, **kwargs):
        super().__init__('trial_logger', **kwargs)
        d = self.declare_parameter
        d('trial_id', '')
        d('output_dir', '')
        d('condition', '')
        d('seed', -1)
        d('operator', '')
        d('notes', '')
        d('repo_dir', '')
        d('calibration_file', '')
        d('intrinsics_file', '')
        d('record_params_from', DEFAULT_NODES)
        d('param_timeout_s', 2.0)
        d('match_timeout_s', 5.0)
        p = lambda name: self.get_parameter(name).value  # noqa: E731

        self.trial_id = p('trial_id')
        if not re.fullmatch(r'[A-Za-z0-9_\-]+', self.trial_id or ''):
            raise ValueError('trial_id is required (letters, numbers, _ and - only)')
        base = p('output_dir') or os.path.join(os.getcwd(), 'data', 'raw', 'trials')
        self.dir = os.path.join(base, self.trial_id)
        if os.path.exists(self.dir):
            raise FileExistsError(f'{self.dir} already exists, use a new trial_id')
        os.makedirs(self.dir)
        share = get_package_share_directory('jacobian_online_estimator')
        self.repo = p('repo_dir') or os.getcwd()
        self.files_in = {
            'calibration': p('calibration_file') or os.path.join(share, 'config',
                                                                 'observo_follower.json'),
            'intrinsics': p('intrinsics_file') or os.path.join(share, 'config',
                                                               'camera_intrinsics.yaml'),
            'gripper_board': os.path.join(share, 'config', 'gripper_board.yaml'),
            'calibrated_model': os.path.join(share, 'config', 'calibrated_model.yaml')}
        self.nodes = list(p('record_params_from'))
        self.param_timeout = p('param_timeout_s')
        self.match_timeout = p('match_timeout_s')
        self.info = {k: p(k) for k in ('trial_id', 'condition', 'seed', 'operator', 'notes')}
        self.joint_names = None
        self.temps = {'first': None, 'last': None}
        self.counts = {}
        self.files, self.writers, self.header_pending = {}, {}, set()
        self.params, self.git = 'not fetched', git_info(self.repo)
        self.finished = False

        self.table('estimator_step', ['recv'] + ESTIMATOR_FIELDS)
        self.table('controller_step', ['recv'] + CONTROLLER_FIELDS)
        self.table('jacobian', ['recv'] + [f'J_r{r}c{c}' for r in range(1, 7)
                                           for c in range(1, 6)])
        self.table('gripper_pose', ['stamp', 'recv', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        self.table('gripper_pose_quality', ['stamp', 'recv', 'reproj_px', 'ambiguity', 'ids'])
        # these get their header from the first message (joint names)
        for name in ('joint_states', 'joint_commands', 'servo_temperatures'):
            self.table(name, None)
        self.events = open(os.path.join(self.dir, 'events.jsonl'), 'w')
        self.files['events'] = self.events

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subs = {}

        def sub(msg_type, topic, callback, qos):
            self.subs[topic] = self.create_subscription(msg_type, topic, callback, qos)
        sub(Float64MultiArray, 'estimator_step', lambda m: self.row(
            'estimator_step', [self.now()] + list(m.data)), 1000)
        sub(Float64MultiArray, 'controller_step', lambda m: self.row(
            'controller_step', [self.now()] + list(m.data)), 1000)
        sub(Float64MultiArray, 'jacobian', lambda m: self.row(
            'jacobian', [self.now()] + list(m.data)), latched)
        sub(PoseStamped, 'gripper_pose', self.on_pose, 1000)
        sub(Float64MultiArray, 'gripper_pose_quality', self.on_quality, 1000)
        sub(Float64MultiArray, 'gripper_marker_corners', self.on_corners, 1000)
        sub(JointState, 'joint_states', self.on_joints, 1000)
        sub(JointState, 'joint_commands', self.on_commands, 1000)
        sub(Float64MultiArray, 'servo_temperatures', self.on_temps, 100)
        sub(Float64MultiArray, 'servo_loads', self.on_loads, 100)
        sub(String, 'controller_events', lambda m: self.event('controller', m.data), 1000)
        sub(String, 'controller_state', lambda m: self.event('controller_state', m.data),
            latched)
        sub(String, 'camera_events', lambda m: self.event('camera', m.data), 100)
        self.create_timer(1.0, self.flush)
        self.start_time = datetime.now().astimezone().isoformat(timespec='seconds')

    # writing

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def table(self, name, header):
        f = open(os.path.join(self.dir, f'{name}.csv'), 'w', newline='')
        self.files[name] = f
        self.writers[name] = csv.writer(f)
        self.counts[name] = 0
        if header is not None:
            self.writers[name].writerow(header)
        else:
            self.header_pending.add(name)

    def row(self, name, values, header=None):
        if self.finished:
            return
        w = self.writers[name]
        if name in self.header_pending:
            if header is None:
                return  # no header yet, can't write rows without knowing the columns
            w.writerow(header)
            self.header_pending.discard(name)
        w.writerow([v if isinstance(v, str) else repr(float(v)) for v in values])
        self.counts[name] += 1

    def event(self, source, text):
        if self.finished:
            return
        try:
            data = json.loads(text)
        except ValueError:
            data = {'text': text}
        if not isinstance(data, dict):
            data = {'text': text}
        self.events.write(json.dumps({'recv': self.now(), 'source': source, **data}) + '\n')
        self.counts['events'] = self.counts.get('events', 0) + 1

    def flush(self):
        for f in self.files.values():
            if not f.closed:
                f.flush()

    # callbacks

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def on_pose(self, m):
        p, q = m.pose.position, m.pose.orientation
        self.row('gripper_pose', [self.stamp(m), self.now(), p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def on_quality(self, m):
        d = list(m.data)
        if len(d) >= 3:
            self.row('gripper_pose_quality', [d[0], self.now(), d[1], d[2],
                                              ' '.join(str(int(i)) for i in d[3:])])

    def on_corners(self, m):
        d = list(m.data)
        if 'gripper_marker_corners' not in self.writers:
            if self.finished:
                return
            self.table('gripper_marker_corners',
                       ['stamp', 'recv', 'id'] + [f'{a}{k}' for k in range(4) for a in 'xy'])
        recv = self.now()
        for k in range(1, len(d) - 8, 9):
            self.row('gripper_marker_corners', [d[0], recv] + d[k:k + 9])

    def on_joints(self, m):
        self.joint_names = list(m.name)
        self.row('joint_states', [self.stamp(m), self.now()] + list(m.position),
                 header=['stamp', 'recv'] + list(m.name))

    def on_commands(self, m):
        self.row('joint_commands', [self.now()] + list(m.position),
                 header=['recv'] + list(m.name))

    def on_temps(self, m):
        names = self.joint_names or [f'servo{i + 1}' for i in range(len(m.data))]
        if len(names) != len(m.data):
            names = [f'servo{i + 1}' for i in range(len(m.data))]
        values = dict(zip(names, map(float, m.data)))
        self.temps['last'] = values
        if self.temps['first'] is None:
            self.temps['first'] = values
        self.row('servo_temperatures', [self.now()] + list(m.data),
                 header=['recv'] + names)

    def on_loads(self, m):
        # the file only gets made once loads come in, so trials without them look the same
        if self.finished:
            return
        if 'servo_loads' not in self.writers:
            self.table('servo_loads', None)
        names = self.joint_names or [f'servo{i + 1}' for i in range(len(m.data))]
        if len(names) != len(m.data):
            names = [f'servo{i + 1}' for i in range(len(m.data))]
        self.row('servo_loads', [self.now()] + list(m.data), header=['recv'] + names)

    # metadata

    def fetch_params(self, node_name):
        """All parameters of another node, or None if it doesn't answer in time."""
        lst = self.create_client(ListParameters, f'{node_name}/list_parameters')
        get = self.create_client(GetParameters, f'{node_name}/get_parameters')
        try:
            if not lst.wait_for_service(timeout_sec=self.param_timeout):
                return None
            fut = lst.call_async(ListParameters.Request())
            rclpy.spin_until_future_complete(self, fut, timeout_sec=self.param_timeout)
            if not fut.done() or fut.result() is None:
                return None
            names = sorted(fut.result().result.names)
            if not get.wait_for_service(timeout_sec=self.param_timeout):
                return None
            fut = get.call_async(GetParameters.Request(names=names))
            rclpy.spin_until_future_complete(self, fut, timeout_sec=self.param_timeout)
            if not fut.done() or fut.result() is None:
                return None
            return {n: param_value(v) for n, v in zip(names, fut.result().values)}
        finally:
            self.destroy_client(lst)
            self.destroy_client(get)

    def start(self):
        """Ask every node for its parameters and write the first metadata file."""
        self.params = {}
        # a node that doesn't answer gets asked once more after the others: a logger that just
        # started may not have found every node yet (2026-12-05, mostly the first node asked)
        for n in self.nodes + self.nodes:
            if isinstance(self.params.get(n), dict):
                continue
            got = self.fetch_params(n)
            self.params[n] = got if got is not None else 'did not answer'
        for n in self.nodes:
            if not isinstance(self.params[n], dict):
                self.get_logger().warn(f'{n} did not answer, its parameters are not recorded')
        self.git = git_info(self.repo)
        if self.git['uncommitted_changes']:
            self.get_logger().warn('the code has changes that are not committed, the commit '
                                   'hash alone will not reproduce this trial')
        self.unmatched = self.wait_for_publishers()
        if self.unmatched:
            self.get_logger().warn(f'not connected to every publisher of {self.unmatched}')
        self.write_metadata(final=False)
        # only now: while it waits for a node's parameter service it doesn't take messages,
        # and a new logger can take seconds to connect to every topic, so a trial started
        # before this line can lose data (found 2026-12-05: one trial had no controller_step)
        got = sum(isinstance(v, dict) for v in self.params.values())
        self.get_logger().info(f'recording trial {self.trial_id} to {self.dir} (parameters '
                               f'from {got} of {len(self.nodes)} nodes)')

    def wait_for_publishers(self):
        """
        Take messages until every topic is connected to all the publishers the graph shows.

        Returns the topics still missing a publisher after match_timeout_s.
        """
        end = time.time() + self.match_timeout
        while True:
            missing = sorted(t for t, s in self.subs.items()
                             if s.get_publisher_count() < self.count_publishers(t))
            if not missing or time.time() > end:
                return missing
            rclpy.spin_once(self, timeout_sec=0.05)

    def write_metadata(self, final):
        meta = {
            **self.info,
            'start_time': self.start_time,
            'end_time': (datetime.now().astimezone().isoformat(timespec='seconds')
                         if final else None),
            'complete': final,
            'git': self.git,
            'input_files': {k: {'path': v, 'sha256': sha256(v) if os.path.exists(v) else None}
                            for k, v in self.files_in.items()},
            'parameters': self.params,
            'topics_not_connected_at_start': getattr(self, 'unmatched', None),
            'software': versions(),
            'command_line': sys.argv,
            'servo_temperatures_c': self.temps,
            'message_counts': self.counts,
        }
        if final:
            meta['files'] = {os.path.basename(f.name): sha256(f.name)
                             for f in self.files.values()}
        path = os.path.join(self.dir, 'metadata.yaml')
        if os.path.exists(path):
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        with open(path, 'w') as f:
            yaml.safe_dump(hide_home(meta), f, sort_keys=False)

    def finish(self):
        """Close everything, write the final metadata with checksums, make it all read-only."""
        if self.finished:
            return
        self.finished = True
        for f in self.files.values():
            f.close()
        self.write_metadata(final=True)
        for name in os.listdir(self.dir):
            path = os.path.join(self.dir, name)
            os.chmod(path, os.stat(path).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        print(f'trial {self.trial_id} saved to {hide_home(self.dir)}: '
              + ', '.join(f'{k} {v}' for k, v in self.counts.items()), flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = TrialLoggerNode()
    try:
        node.start()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
