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
Runs one Jacobian estimator (Broyden or Kalman) while the arm moves.

A third kind, model, takes J from the calibrated model (calibrated_model.py, model_file) at the
current joint angles and never learns, to test whether the model J alone is good enough
(DECISIONS.md 2026-12-06). It starts like the others from initial_jacobian and publishes that J
unchanged for model_hold_s, so the client sees the J0 it sent. After that it publishes the model
J at the joint angles of every frame. Its prediction error uses the model J at the middle of
the gated move.

For every camera frame: match it with the joint angles at its capture time (estimators/sync),
run it through the gate (estimators/gate), and when the gate lets it through, compute the
prediction error with the current J and then update J.

Subscribes:
  joint_states           sensor_msgs/JointState, the 5 arm joints are picked out by name
  gripper_pose           geometry_msgs/PoseStamped from aruco_pose_node
  gripper_pose_quality   std_msgs/Float64MultiArray [stamp, reproj px, ambiguity, ids...]
  initial_jacobian       std_msgs/Float64MultiArray, 30 values row by row. Starts the
                         estimator over from this J (and P0 for Kalman), for example after
                         the controller's test moves
  controller_state       std_msgs/String (latched). While it says probing, the gate is held
                         (reason probing), so no update spans the probe move
  probe_moves            std_msgs/Float64MultiArray from the controller's roll probe
                         (2026-12-08): 16 values per move, q at the start of the move (5),
                         dq (5), dx (6), all read at rest and averaged. Each move goes to the
                         estimator as one update and is logged with reason probe, fired 1.
                         The model kind never learns, so it only logs them

The estimator parameter can be changed while the node runs (ros2 param set), so one bringup
can run a whole batch with both kinds. The change drops the current estimate, and the new kind
starts at the next initial_jacobian. No other parameter can change while running.

Publishes:
  jacobian               std_msgs/Float64MultiArray, J (6x5) as 30 values row by row, after
                         every update. Latched (transient local), so a node that starts later
                         still gets the current J
  estimator_step         std_msgs/Float64MultiArray, one per camera frame, for the logger.
                         The layout is STEP_FIELDS below: stamp, fired, reason index (into
                         estimators.REASONS), norm of measured dq since the anchor,
                         prediction error, smallest singular value of J, trace of P (NaN for
                         Broyden), q (5), dq (5, NaN unless fired), dx (6, NaN unless fired),
                         innovation dx - J dq before the update (6, NaN unless fired), NIS
                         (Kalman only, see kalman.py, NaN otherwise), then the 30 variances
                         on the diagonal of P in the same row by row order as J (var_r6c5
                         is row 6, column 5). All NaN for Broyden. Column 5 is wrist roll,
                         so its 6 variances show how unsure the filter is about the null
                         space direction while the arm doesn't move along it

The starting J comes from initial_jacobian_file (a yaml with a 'jacobian' list of 30 values),
or from the initial_jacobian topic. Until there is one the node ignores the frames and
warns. Two of these nodes can run side by side with different names (one Broyden, one Kalman)
on the same data, but only one of them should feed the controller.
"""
import os

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
import yaml

from .calibrated_model import CalibratedModel
from .estimators import (BroydenEstimator, GateResult, KalmanJacobianEstimator, ModelJacobian,
                         per_row, REASONS, UpdateGate)
from .estimators.sync import SampleSync
from .pose_math import matrix_from_quat

ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
STEP_FIELDS = (['stamp', 'fired', 'reason', 'dq_norm', 'eps', 'sigma_min', 'trace_P']
               + [f'q{i}' for i in range(1, 6)] + [f'dq{i}' for i in range(1, 6)]
               + [f'dx{i}' for i in range(1, 7)]
               + [f'innov{i}' for i in range(1, 7)] + ['nis']
               + [f'var_r{r}c{c}' for r in range(1, 7) for c in range(1, 6)])
NAN = float('nan')
KINDS = ('broyden', 'kalman', 'model')


def stamp_s(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


def load_jacobian_file(path):
    with open(path) as f:
        values = yaml.safe_load(f)['jacobian']
    J = np.asarray(values, dtype=float).reshape(-1)
    if J.size != 30:
        raise ValueError(f'{path}: jacobian needs 30 values (6x5 row by row), got {J.size}')
    return J.reshape(6, 5)


class ProbeSample:
    """Stands in for a frame sample when a probe move is logged (time and q)."""

    def __init__(self, t, q):
        self.t, self.q = t, q


def optional(value):
    """Parameters can't be None, so a limit set to 0 or less means off."""
    return None if value <= 0 else value


class JacobianEstimatorNode(Node):
    def __init__(self, **kwargs):
        super().__init__('jacobian_estimator_node', **kwargs)
        d = self.declare_parameter
        d('estimator', 'broyden')
        d('joint_names', ARM_JOINTS)
        d('initial_jacobian_file', '')
        d('rotation_length_m', 0.05)
        d('gate_delta_rad', 0.0262)
        d('max_reproj_px', 2.0)
        d('max_ambiguity', 0.6)
        d('max_jump_m', 0.02)
        d('max_jump_rad', 0.2618)
        d('max_joint_gap_s', 0.1)
        d('broyden_alpha', 1.0)
        d('kalman_p0', [1e-2] * 6)
        d('kalman_q', [1e-5] * 6)
        d('dx_noise_std', [7.6e-6, 1.30e-5, 7.14e-5, 1.456e-3, 1.217e-3, 2.25e-4])
        d('model_file', '')
        d('urdf_file', '')
        d('model_hold_s', 0.3)
        p = self.get_parameter

        self.kind = p('estimator').value
        if self.kind not in KINDS:
            raise ValueError(f'estimator has to be one of {KINDS}, got {self.kind}')
        self.joint_names = list(p('joint_names').value)
        if len(self.joint_names) != 5:
            raise ValueError('joint_names needs the 5 arm joints (not the gripper)')
        self.L = p('rotation_length_m').value
        self.alpha = p('broyden_alpha').value
        self.p0 = per_row(p('kalman_p0').value, 5)
        self.q = per_row(p('kalman_q').value, 5)
        std = np.asarray(p('dx_noise_std').value, dtype=float)
        if std.shape != (6,):
            raise ValueError('dx_noise_std needs 6 values (m, m, m, rad, rad, rad)')
        # the rotation part of dx is L times radians, so its noise is too
        self.R = np.diag((std * np.r_[1, 1, 1, self.L, self.L, self.L]) ** 2)
        self.gate = UpdateGate(delta=p('gate_delta_rad').value, L=self.L,
                               max_reproj_px=optional(p('max_reproj_px').value),
                               max_ambiguity=optional(p('max_ambiguity').value),
                               max_jump_m=optional(p('max_jump_m').value),
                               max_jump_rad=optional(p('max_jump_rad').value))
        self.sync = SampleSync(max_joint_gap=p('max_joint_gap_s').value)
        self.est = None
        self.model = None
        self.model_hold_s = p('model_hold_s').value
        self.model_free_at = 0.0
        if self.kind == 'model':
            self.load_model()
        self.add_on_set_parameters_callback(self.on_set_parameters)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.j_pub = self.create_publisher(Float64MultiArray, 'jacobian', latched)
        self.step_pub = self.create_publisher(Float64MultiArray, 'estimator_step', 100)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 100)
        self.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 100)
        self.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality,
                                 100)
        self.create_subscription(Float64MultiArray, 'initial_jacobian', self.on_initial, 10)
        self.create_subscription(String, 'controller_state', self.on_controller_state, latched)
        self.create_subscription(Float64MultiArray, 'probe_moves', self.on_probe, 10)

        path = p('initial_jacobian_file').value
        if path:
            self.start(load_jacobian_file(path), f'file {path}')
        else:
            self.get_logger().warn('no initial_jacobian_file, waiting for initial_jacobian')

    def on_set_parameters(self, params):
        """
        Let the estimator kind change while the node runs (one bringup for a whole batch).

        The current estimate is dropped, and the new kind starts at the next initial_jacobian.
        So a trial never mixes the two kinds. Other parameters can't change while running.
        """
        for prm in params:
            if prm.name != 'estimator':
                return SetParametersResult(successful=False,
                                           reason=f'{prm.name} only takes effect at startup')
            if prm.value not in KINDS:
                return SetParametersResult(successful=False,
                                           reason=f'estimator has to be one of {KINDS}')
            if prm.value == 'model':
                try:
                    self.load_model()
                except (OSError, ValueError, KeyError) as err:
                    return SetParametersResult(successful=False,
                                               reason=f'model not loaded: {err}')
        for prm in params:
            self.kind, self.est = prm.value, None
            self.get_logger().info(f'estimator set to {self.kind}, waiting for initial_jacobian')
        return SetParametersResult(successful=True)

    def load_model(self):
        """Load the calibrated model once (the installed config/calibrated_model.yaml if empty)."""
        if self.model is not None:
            return
        share = get_package_share_directory('jacobian_online_estimator')
        path = (self.get_parameter('model_file').value
                or os.path.join(share, 'config', 'calibrated_model.yaml'))
        urdf = (self.get_parameter('urdf_file').value
                or os.path.join(share, 'urdf', 'so101_new_calib.urdf'))
        self.model = CalibratedModel.load(path, urdf)
        self.get_logger().info(f'calibrated model from {path}')

    def start(self, J0, where):
        if self.kind == 'broyden':
            self.est = BroydenEstimator(J0, alpha=self.alpha)
        elif self.kind == 'model':
            self.est = ModelJacobian(self.model, J0)
            self.model_free_at = self.get_clock().now().nanoseconds * 1e-9 + self.model_hold_s
        else:
            self.est = KalmanJacobianEstimator(J0, P0=self.p0, Q=self.q, R=self.R)
        self.gate.reset()
        self.publish_jacobian()
        self.get_logger().info(f'{self.kind} started from the J in {where}')

    def on_initial(self, msg):
        J0 = np.asarray(msg.data, dtype=float)
        if J0.size != 30 or not np.all(np.isfinite(J0)):
            self.get_logger().error(f'initial_jacobian needs 30 finite values, got {J0.size}')
            return
        self.start(J0.reshape(6, 5), 'initial_jacobian topic')

    def on_controller_state(self, msg):
        """Hold the gate while the controller probes, so no update spans the probe move."""
        if msg.data.split(':')[0] == 'probing':
            self.gate.hold()
        else:
            self.gate.release()

    def on_probe(self, msg):
        """Feed the probe's moves (read at rest) to the estimator, one update each."""
        d = np.asarray(msg.data, dtype=float)
        if d.size == 0 or d.size % 16 or not np.all(np.isfinite(d)):
            self.get_logger().error(f'probe_moves needs 16 finite values per move, got {d.size}')
            return
        if self.est is None:
            self.get_logger().warn('probe moves came in before a starting J, ignored')
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        for row in d.reshape(-1, 16):
            q, dq, dx = row[:5], row[5:10], row[10:]
            r = GateResult(fired=True, reason='probe', dq=dq, dx=dx,
                           dq_norm=float(np.linalg.norm(dq)))
            if self.kind == 'model':  # q is where the move ends, as for a frame
                eps = self.est.prediction_error(dq, dx, q + dq)
                self.est.update(dq, dx, q + dq)
            else:
                eps = self.est.prediction_error(dq, dx)
                self.est.update(dq, dx)
                self.publish_jacobian()
            self.gate.counts['probe'] += 1
            self.publish_step(ProbeSample(t, q), r, eps)
        self.get_logger().info(f'{len(d) // 16} probe moves applied')

    def on_joints(self, msg):
        try:
            q = [msg.position[list(msg.name).index(n)] for n in self.joint_names]
        except ValueError:
            self.get_logger().error(f'joint_states is missing one of {self.joint_names}',
                                    throttle_duration_sec=5.0)
            return
        self.sync.add_joints(stamp_s(msg.header.stamp), q)
        self.process()

    def on_pose(self, msg):
        o = msg.pose.orientation
        self.sync.add_pose(stamp_s(msg.header.stamp),
                           [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
                           matrix_from_quat([o.x, o.y, o.z, o.w]))
        self.process()

    def on_quality(self, msg):
        d = list(msg.data)
        if len(d) < 3:
            return
        self.sync.add_quality(d[0], d[1], d[2], d[3:])
        self.process()

    def process(self):
        for s in self.sync.pop_ready():
            if self.est is None:
                self.get_logger().warn('no starting J yet, frames are ignored',
                                       throttle_duration_sec=5.0)
                continue
            if s.problem == 'no_joints':
                r = self.gate.skip('no_joints')
            else:
                r = self.gate.step(s.q, s.p, s.R, s.ids, s.reproj_px, s.ambiguity)
            eps = NAN
            if self.kind == 'model':
                if r.fired:
                    eps = self.est.prediction_error(r.dq, r.dx, s.q)
                    self.est.update(r.dq, r.dx, s.q)
                if (s.q is not None
                        and self.get_clock().now().nanoseconds * 1e-9 >= self.model_free_at):
                    self.est.set_q(s.q)
                    self.publish_jacobian()
            elif r.fired:
                eps = self.est.prediction_error(r.dq, r.dx)
                self.est.update(r.dq, r.dx)
                self.publish_jacobian()
            self.publish_step(s, r, eps)

    def publish_jacobian(self):
        self.j_pub.publish(Float64MultiArray(data=[float(v) for v in self.est.J.reshape(-1)]))

    def publish_step(self, s, r, eps):
        J = self.est.J
        sigma_min = float(np.linalg.svd(J, compute_uv=False)[-1])
        if self.kind == 'kalman':
            var = np.diag(self.est.P)
            trace_p = float(var.sum())
        else:
            var, trace_p = np.full(30, NAN), NAN
        q = s.q if s.q is not None else np.full(5, NAN)
        dq = r.dq if r.fired else np.full(5, NAN)
        dx = r.dx if r.fired else np.full(6, NAN)
        nu = (self.est.last_innovation if r.fired and self.est.last_innovation is not None
              else np.full(6, NAN))
        nis = self.est.last_nis if r.fired and self.est.last_nis is not None else NAN
        data = ([s.t, float(r.fired), float(REASONS.index(r.reason)), r.dq_norm, eps,
                 sigma_min, trace_p] + list(q) + list(dq) + list(dx) + list(nu) + [nis]
                + list(var))
        assert len(data) == len(STEP_FIELDS)
        self.step_pub.publish(Float64MultiArray(data=[float(v) for v in data]))

    def counts(self):
        return dict(self.gate.counts)


def main(args=None):
    rclpy.init(args=args)
    node = JacobianEstimatorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        # ExternalShutdownException: stopped by a signal from outside (launch, kill -INT)
        pass
    except Exception:
        # the same signal can shut ROS down between two spins, and then spin fails on the
        # dead context. Only an error while ROS is still up is a real one
        if rclpy.ok():
            raise
    finally:
        # after Ctrl-C the ROS context is already shut down, so the log can't go to rosout
        print(f'gate counts: {node.counts()}', flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
