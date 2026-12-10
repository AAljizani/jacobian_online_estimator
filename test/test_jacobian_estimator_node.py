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
Runs jacobian_estimator_node on made up messages from the 5 joint test arm.

Joint states at 50 per s and camera frames at 100 per s, with their own stamps, are sent as
fast as the node takes them (the node only looks at the stamps, not the clock). Checks that
the published J gets close to the true J, that every frame gives one estimator_step message
with the right reason, and that missing markers, flipped poses and missing joints are
skipped.
"""
from arm_model import fk, L, Q0, rel_err, rot, true_J
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.estimators import (
    BroydenEstimator, KalmanJacobianEstimator, REASONS)
from jacobian_online_estimator.jacobian_estimator_node import (JacobianEstimatorNode,
                                                               STEP_FIELDS)
from jacobian_online_estimator.pose_math import quat_from_matrix
import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, Header, String

NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']
NAN = float('nan')


def to_time(t):
    return Time(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


class Feeder:
    """Publishes made up joint states and frames and collects what the node sends back."""

    def __init__(self, node):
        self.node, self.io = node, rclpy.create_node('feeder')
        self.js = self.io.create_publisher(JointState, 'joint_states', 1000)
        self.pose = self.io.create_publisher(PoseStamped, 'gripper_pose', 1000)
        self.qual = self.io.create_publisher(Float64MultiArray, 'gripper_pose_quality', 1000)
        self.init = self.io.create_publisher(Float64MultiArray, 'initial_jacobian', 10)
        self.steps, self.J = [], None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.io.create_subscription(Float64MultiArray, 'estimator_step',
                                    lambda m: self.steps.append(list(m.data)), 10000)
        self.io.create_subscription(Float64MultiArray, 'jacobian', self.on_j, latched)
        self.spin(0.3)  # let discovery finish

    def on_j(self, m):
        self.J = np.array(m.data).reshape(6, 5)

    def spin(self, seconds=0.0, n=1):
        for _ in range(n):
            rclpy.spin_once(self.node, timeout_sec=0.0)
            rclpy.spin_once(self.io, timeout_sec=0.0)
        if seconds:
            import time
            end = time.time() + seconds
            while time.time() < end:
                rclpy.spin_once(self.node, timeout_sec=0.01)
                rclpy.spin_once(self.io, timeout_sec=0.01)

    def joints(self, t, q):
        self.js.publish(JointState(header=Header(stamp=to_time(t)), name=NAMES,
                                   position=[float(v) for v in q] + [0.0]))

    def frame(self, t, p=None, R=None, ids=(1,), reproj=0.2, amb=0.1):
        if p is None:
            self.qual.publish(Float64MultiArray(data=[t, NAN, NAN]))
            return
        m = PoseStamped()
        m.header.stamp, m.header.frame_id = to_time(t), 'camera_optical'
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        qx, qy, qz, qw = quat_from_matrix(R)
        m.pose.orientation.x, m.pose.orientation.y = qx, qy
        m.pose.orientation.z, m.pose.orientation.w = qz, qw
        self.pose.publish(m)
        stamp = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        self.qual.publish(Float64MultiArray(data=[stamp, reproj, amb] + [float(i) for i in ids]))

    def reasons(self):
        return [REASONS[int(s[STEP_FIELDS.index('reason')])] for s in self.steps]


def make_node(tmp_path, estimator, J0=None):
    params = [Parameter('estimator', value=estimator),
              Parameter('rotation_length_m', value=L)]
    if J0 is not None:
        path = tmp_path / 'j0.yaml'
        path.write_text('jacobian: [' + ', '.join(repr(float(v)) for v in J0.reshape(-1))
                        + ']\n')
        params.append(Parameter('initial_jacobian_file', value=str(path)))
    return JacobianEstimatorNode(parameter_overrides=params)


def wiggle(feed, seconds, rng, t0=100.0, hook=None, mask=np.ones(5)):
    """Joints move between random targets a few degrees around Q0, 0.5 s per move."""
    q_from = Q0.copy()
    q_to = Q0 + mask * rng.uniform(-np.radians(4), np.radians(4), 5)
    for k in range(int(seconds * 100)):
        t = t0 + 0.01 * k
        if k % 50 == 0 and k:
            q_from, q_to = q_to, Q0 + mask * rng.uniform(-np.radians(4), np.radians(4), 5)
        q = q_from + (k % 50) / 50 * (q_to - q_from)
        if k % 2 == 0:
            feed.joints(t, q)
        p, R = fk(q)
        if hook is None or not hook(feed, k, t, p, R):
            feed.frame(t, p, R)
        feed.spin(n=3)
    feed.joints(t0 + seconds + 0.01, q)  # one newer joint state so the last frames finish
    feed.spin(0.5)


@pytest.mark.parametrize('estimator', ['broyden', 'kalman'])
def test_node_estimate_gets_close_to_true_J(ros, tmp_path, estimator):
    rng = np.random.default_rng(20)
    J_true = true_J(Q0)
    J0 = J_true * (1 + rng.normal(0, 0.3, J_true.shape))
    node = make_node(tmp_path, estimator, J0)
    feed = Feeder(node)
    wiggle(feed, 20.0, rng)
    reasons = feed.reasons()
    assert len(feed.steps) == 2000  # one per frame
    assert reasons.count('none') > 100
    assert set(reasons) <= {'start', 'none', 'below_gate'}
    assert rel_err(J0, J_true) > 0.2
    assert rel_err(feed.J, J_true) < 0.05
    s = np.array(feed.steps)
    fired = s[:, STEP_FIELDS.index('fired')] == 1
    eps = s[:, STEP_FIELDS.index('eps')]
    assert np.all(np.isfinite(eps[fired])) and np.all(np.isnan(eps[~fired]))
    assert np.all(s[fired, STEP_FIELDS.index('dq_norm')] >= np.radians(1.5) - 1e-9)
    innov = s[:, STEP_FIELDS.index('innov1'):STEP_FIELDS.index('innov6') + 1]
    np.testing.assert_allclose(np.linalg.norm(innov[fired], axis=1), eps[fired], rtol=1e-9)
    nis = s[:, STEP_FIELDS.index('nis')]
    assert np.all(np.isnan(nis)) if estimator == 'broyden' else np.all(nis[fired] >= 0)
    trace = s[:, STEP_FIELDS.index('trace_P')]
    var = s[:, STEP_FIELDS.index('var_r1c1'):]
    assert var.shape[1] == 30
    if estimator == 'broyden':
        assert np.all(np.isnan(trace)) and np.all(np.isnan(var))
    else:
        assert np.all(trace > 0)
        np.testing.assert_allclose(var.sum(1), trace, rtol=1e-12)
    node.destroy_node()
    feed.io.destroy_node()


def test_node_skips_bad_frames(ros, tmp_path):
    rng = np.random.default_rng(21)
    node = make_node(tmp_path, 'kalman', true_J(Q0))
    feed = Feeder(node)

    def hook(feed, k, t, p, R):
        if 100 <= k < 110:
            feed.frame(t)  # no marker
        elif k == 200:
            feed.frame(t, p, rot('z', np.radians(90)) @ R)  # one flipped frame
        elif k == 300:
            feed.frame(t, p, R, reproj=9.0)
        elif k == 400:
            feed.frame(t, p, R, ids=(1, 11))
        else:
            return False
        return True

    wiggle(feed, 6.0, rng, hook=hook)
    r = feed.reasons()
    assert r[100:110] == ['no_marker'] * 10
    assert r[200] == 'pose_jump' and r[201] == 'pose_jump'  # flipping back is a jump too
    assert r[300] == 'bad_marker'
    assert r[400] == 'source_switch' and r[401] == 'source_switch'
    # J stayed close to the truth, nothing bad got into it
    assert rel_err(feed.J, true_J(Q0)) < 0.05
    node.destroy_node()
    feed.io.destroy_node()


def test_node_waits_for_initial_jacobian_and_restarts_on_it(ros, tmp_path):
    rng = np.random.default_rng(22)
    node = make_node(tmp_path, 'broyden')
    feed = Feeder(node)
    wiggle(feed, 1.0, rng)
    assert feed.steps == [] and feed.J is None
    J0 = true_J(Q0)
    feed.init.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
    feed.spin(0.3)
    np.testing.assert_allclose(feed.J, J0)
    wiggle(feed, 2.0, rng, t0=200.0)
    assert feed.reasons()[0] == 'start' and 'none' in feed.reasons()
    node.destroy_node()
    feed.io.destroy_node()


def test_estimator_kind_changes_at_the_next_initial_jacobian(ros, tmp_path):
    # a batch runs in one bringup (cutting torque between trials would drop the arm)
    node = make_node(tmp_path, 'broyden')
    feed = Feeder(node)
    J0 = true_J(Q0)
    feed.init.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
    feed.spin(0.3)
    assert isinstance(node.est, BroydenEstimator)
    assert node.set_parameters([Parameter('estimator', value='kalman')])[0].successful
    assert node.est is None  # never a trial with half of each kind
    feed.init.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
    feed.spin(0.3)
    assert isinstance(node.est, KalmanJacobianEstimator)
    assert not node.set_parameters([Parameter('estimator', value='other')])[0].successful
    assert not node.set_parameters([Parameter('gate_delta_rad', value=0.01)])[0].successful
    assert node.kind == 'kalman' and isinstance(node.est, KalmanJacobianEstimator)
    node.destroy_node()
    feed.io.destroy_node()


def test_node_flags_frames_with_no_joint_states(ros, tmp_path):
    node = make_node(tmp_path, 'broyden', true_J(Q0))
    feed = Feeder(node)
    p, R = fk(Q0)
    feed.joints(10.0, Q0)
    feed.joints(10.5, Q0)  # half a second with no joint states
    feed.frame(10.2, p, R)
    feed.spin(0.3)
    assert feed.reasons() == ['no_joints']
    node.destroy_node()
    feed.io.destroy_node()


def test_node_logs_growing_wrist_roll_variance(ros, tmp_path):
    rng = np.random.default_rng(23)
    node = make_node(tmp_path, 'kalman', true_J(Q0))
    feed = Feeder(node)
    wiggle(feed, 10.0, rng, mask=np.array([1.0, 1, 1, 1, 0]))  # wrist roll held still
    s = np.array(feed.steps)
    var = s[:, STEP_FIELDS.index('var_r1c1'):].reshape(len(s), 6, 5)
    fired = s[:, STEP_FIELDS.index('fired')] == 1
    first, last = var[fired][0], var[fired][-1]
    assert np.all(last[:, 4] > first[:, 4])   # wrist roll column only grew
    assert np.all(last[:, :4] < first[:, :4])  # the joints that moved got more certain
    node.destroy_node()
    feed.io.destroy_node()


def test_node_holds_the_gate_while_probing_and_learns_the_probe_moves(ros, tmp_path):
    J_true = true_J(Q0)
    J0 = J_true.copy()
    J0[:, 4] *= 0.3  # a bad wrist roll column for the probe to fix
    node = make_node(tmp_path, 'broyden', J0)
    feed = Feeder(node)
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    state = feed.io.create_publisher(String, 'controller_state', latched)
    probe = feed.io.create_publisher(Float64MultiArray, 'probe_moves', 10)
    t = 100.0
    feed.joints(t, Q0)
    feed.frame(t, *fk(Q0))
    feed.spin(0.2)
    state.publish(String(data='probing: probe service'))
    feed.spin(0.2)
    # the probe moves roll out 10 deg: every frame meanwhile is held, nothing fires
    for k in range(1, 51):
        t = 100.0 + 0.01 * k
        q = Q0 + np.radians([0, 0, 0, 0, 0.2 * k])
        feed.joints(t, q)
        feed.frame(t, *fk(q))
        feed.spin(n=3)
    feed.spin(0.3)
    dq = np.radians([0, 0, 0, 0, 10.0])
    moves = [np.r_[Q0, dq, J_true @ dq], np.r_[Q0 + dq, -dq, -(J_true @ dq)]]
    probe.publish(Float64MultiArray(data=[float(v) for v in np.concatenate(moves)]))
    feed.spin(0.3)
    state.publish(String(data='idle: probe done, 2 moves sent to the estimator'))
    feed.spin(0.3)
    for k in range(51, 54):  # the arm sits still after the probe
        t = 100.0 + 0.01 * k
        feed.joints(t, Q0)
        feed.frame(t, *fk(Q0))
        feed.spin(n=3)
    feed.joints(t + 0.01, Q0)
    feed.spin(0.5)
    reasons = feed.reasons()
    assert 'none' not in reasons
    assert reasons.count('probe') == 2
    held = [r for r in reasons if r == 'probing']
    assert len(held) >= 50  # the frames during the probe, then the new anchor after it
    assert reasons.count('start') == 1
    s = np.array(feed.steps)
    probe_rows = s[s[:, STEP_FIELDS.index('reason')] == REASONS.index('probe')]
    assert np.all(probe_rows[:, STEP_FIELDS.index('fired')] == 1)
    # the first probe move predicted with the bad column, so its error is big
    assert probe_rows[0, STEP_FIELDS.index('eps')] > 0.001
    np.testing.assert_allclose(feed.J[:, 4], J_true[:, 4], atol=1e-9)  # roll column fixed
    np.testing.assert_allclose(feed.J[:, :4], J0[:, :4], atol=1e-12)  # the rest untouched
    assert node.counts()['probe'] == 2
    node.destroy_node()
    feed.io.destroy_node()


def model_node(tmp_path, hold_s):
    from jacobian_online_estimator.calibrated_model import CalibratedModel
    from jacobian_online_estimator.kinematics import DEFAULT_URDF, transform
    from jacobian_online_estimator.pose_math import matrix_from_rotvec
    X = transform(matrix_from_rotvec([1.2, -1.1, 1.3]), [0.02, 0.2, 0.58])
    Y = {1: transform(matrix_from_rotvec([2.0, 0.3, -0.4]), [0.011, 0.003, -0.126])}
    model = CalibratedModel(X, Y, np.radians([0, 0.4, -7.0, -1.2, 0]), L)
    path = tmp_path / 'model.yaml'
    model.save(str(path))
    model = CalibratedModel.load(str(path))  # the node sees X and Y rounded the same way
    params = [Parameter('estimator', value='model'), Parameter('rotation_length_m', value=L),
              Parameter('model_file', value=str(path)),
              Parameter('urdf_file', value=DEFAULT_URDF),
              Parameter('model_hold_s', value=hold_s)]
    return model, JacobianEstimatorNode(parameter_overrides=params)


def feed_model(feed, model, seconds, rng):
    q0 = np.radians([3.6, -92.0, 78.0, 33.0, 3.6])
    q_from, q_to = q0, q0 + rng.uniform(-np.radians(4), np.radians(4), 5)
    for k in range(int(seconds * 100)):
        t = 100.0 + 0.01 * k
        if k % 50 == 0 and k:
            q_from, q_to = q_to, q0 + rng.uniform(-np.radians(4), np.radians(4), 5)
        q = q_from + (k % 50) / 50 * (q_to - q_from)
        if k % 2 == 0:
            feed.joints(t, q)
        T = model.marker_pose(q)
        feed.frame(t, T[:3, 3], T[:3, :3])
        feed.spin(n=3)
    feed.joints(100.0 + seconds + 0.01, q)
    feed.spin(0.5)
    return q


def test_model_kind_publishes_the_model_J(ros, tmp_path):
    rng = np.random.default_rng(22)
    model, node = model_node(tmp_path, 0.0)
    feed = Feeder(node)
    J0 = np.full((6, 5), 0.01)
    feed.init.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
    feed.spin(0.3)
    q = feed_model(feed, model, 4.0, rng)
    assert rel_err(feed.J, model.jacobian(q)) < 1e-3  # last frame, a joint state behind
    s = np.array(feed.steps)
    fired = s[:, STEP_FIELDS.index('fired')] == 1
    assert fired.sum() > 10
    eps = s[fired, STEP_FIELDS.index('eps')]
    dx = s[fired, STEP_FIELDS.index('dx1'):STEP_FIELDS.index('dx6') + 1]
    # the model is the truth here, so only the curvature over a move is left
    assert np.all(eps < 0.02 * np.linalg.norm(dx, axis=1))
    assert np.all(np.isnan(s[:, STEP_FIELDS.index('nis')]))
    assert np.all(np.isnan(s[:, STEP_FIELDS.index('trace_P')]))
    node.destroy_node()
    feed.io.destroy_node()


def test_model_kind_holds_the_J0_that_was_sent(ros, tmp_path):
    rng = np.random.default_rng(23)
    model, node = model_node(tmp_path, 100.0)
    feed = Feeder(node)
    J0 = np.full((6, 5), 0.01)
    feed.init.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
    feed.spin(0.3)
    feed_model(feed, model, 1.0, rng)
    np.testing.assert_array_equal(feed.J, J0)
    node.destroy_node()
    feed.io.destroy_node()


def test_estimator_can_switch_to_model(ros, tmp_path):
    from jacobian_online_estimator.kinematics import DEFAULT_URDF
    model, node = model_node(tmp_path, 0.0)
    node.destroy_node()
    path = str(tmp_path / 'model.yaml')
    node = JacobianEstimatorNode(parameter_overrides=[
        Parameter('estimator', value='broyden'), Parameter('model_file', value=path),
        Parameter('urdf_file', value=DEFAULT_URDF)])
    assert node.set_parameters([Parameter('estimator', value='model')])[0].successful
    assert node.kind == 'model' and node.model is not None
    assert not node.set_parameters([Parameter('estimator', value='other')])[0].successful
    node.destroy_node()
