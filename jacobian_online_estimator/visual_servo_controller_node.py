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
Closes the loop: turns the pose error into joint commands with the estimated Jacobian.

The control law is in control.py (damped pseudo-inverse, one scale factor for the step limit,
optional dither). This node adds the states, the watchdogs and the ROS side.

States (published on controller_state when they change, with the reason):
  idle       sends nothing. The node starts here and comes back here after every task
  moving     ramps the joints to a goal from goto_joints, then idle. Joint space only, no
             camera needed. Used to go to a start pose
  exploring  the test moves for the starting Jacobian (exploration.py), started with the
             explore service. When done, J0 goes out on initial_jacobian and the estimator
             starts from it
  capturing  holds still and averages the gripper pose, started with set_target_here. The
             result becomes the target. Sends nothing
  servoing   visual servoing to the target, started with the start service
  reached    the error is under the reach tolerance. Sends nothing, keeps logging the error
  stopped    a watchdog fired or a task failed. Sends nothing until a service is called
  probing    the roll probe (2026-12-08), started with the probe service from idle or
             reached: probe_joint alone goes out by probe_step_rad and back, read at rest
             (exploration.py with one joint). The two moves go to the estimator on
             probe_moves, then idle. The estimator holds its gate while this state is on.
             Servoing barely moves wrist roll compared with the camera noise, so its column
             of J drifts. A big roll move on its own, read at rest, measures it well

Nothing moves until a service is called, and the joint interface ignores commands until its
own enable_torque service is called. So the arm only moves after two deliberate steps.

How dq_cmd becomes a servo goal is command_mode (measured, integrate or deadband_comp, see
control.py). The plain q + dq_cmd can stall short of the target because of the servo deadband.

Watchdogs: in servoing, no good gripper pose for marker_timeout_s (0.3 s) stops the loop and
holds the arm where it is. In any moving state, no joint states for joint_timeout_s stops too.
If the controller itself was paused (a tick more than two periods late), the inputs look old
only because their callbacks are still queued behind the timer. Then the tick holds the arm
and waits for a joint state (and a pose, when the pose is used) that came in after the pause,
for up to joint_timeout_s, before the watchdogs judge anything. The pause is logged as a
controller_stall event. A servo driver that really stopped still trips the watchdog.
A gripper pose only counts as good if its quality message (matched by stamp) has reprojection
error and ambiguity under the limits.

Targets: a 5 joint arm can't reach every 6 number pose, so a target should be a pose the arm
has really been at. The way to get one: goto_joints to a saved joint pose, set_target_here,
goto_joints back to the start pose, then start. The target can also come in on target_pose.

Subscribes: joint_states, gripper_pose, gripper_pose_quality, jacobian (latched),
  target_pose (PoseStamped, camera frame), goto_joints (JointState, the 5 arm joints in rad)
Publishes: joint_commands (JointState, 5 arm joints), initial_jacobian, probe_moves
  (Float64MultiArray, 16 values per move: q at the start (5), dq (5), dx (6)), controller_state
  (String), controller_events (String, one JSON line per event, for the logger),
  controller_step (Float64MultiArray, layout STEP_FIELDS, one per control tick while active)
Services (std_srvs/Trigger): explore, probe, start, stop, set_target_here
"""
import json

from geometry_msgs.msg import PoseStamped
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger

from .control import COMMAND_MODES, control_step, Dither, next_goal, ramp
from .exploration import Exploration, Settle
from .pose_math import matrix_from_quat

ARM_JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
# probing is last so the state index in older controller_step logs stays the same
STATES = ('idle', 'moving', 'exploring', 'capturing', 'servoing', 'reached', 'stopped',
          'probing')
BUSY_STATES = ('moving', 'exploring', 'capturing', 'servoing', 'probing')
MOVING_STATES = ('moving', 'exploring', 'servoing', 'probing')
STEP_FIELDS = (['stamp', 'state'] + [f'e{i}' for i in range(1, 7)]
               + ['e_pos_mm', 'e_rot_deg'] + [f'dq_cmd{i}' for i in range(1, 6)]
               + [f'goal{i}' for i in range(1, 6)] + [f'q{i}' for i in range(1, 6)]
               + ['sigma_min', 'mu', 'scale'] + [f'dither{i}' for i in range(1, 6)])
NAN = float('nan')


def stamp_s(stamp):
    return stamp.sec + 1e-9 * stamp.nanosec


class VisualServoControllerNode(Node):
    def __init__(self, **kwargs):
        super().__init__('visual_servo_controller_node', **kwargs)
        d = self.declare_parameter
        d('joint_names', ARM_JOINTS)
        d('rotation_length_m', 0.05)
        d('proportional_gain', 0.2)
        d('control_rate_hz', 10.0)
        d('max_step_rad', [0.0349] * 5)
        d('sigma_threshold', 0.02)
        d('mu_max', 0.02)
        d('reach_pos_m', 0.005)
        d('reach_rot_rad', 0.0524)
        d('marker_timeout_s', 0.3)
        d('joint_timeout_s', 0.2)
        d('max_reproj_px', 2.0)
        d('max_ambiguity', 0.6)
        d('dither_amplitude_rad', [0.0] * 5)
        d('dither_period_s', 4.0)
        d('explore_step_rad', 0.1745)
        d('explore_frames', 20)
        d('explore_timeout_s', 5.0)
        d('probe_joint', 4)            # wrist_roll
        d('probe_step_rad', 0.1745)    # 10 deg, the same as the test moves
        d('command_mode', 'integrate')
        d('max_goal_lead_rad', 0.0873)
        d('deadband_rad', [0.004602, 0.00767, 0.00767, 0.004602, 0.00767])
        d('goto_tolerance_rad', 0.0175)
        d('goto_timeout_s', 15.0)
        d('goto_settle_s', 0.5)
        d('goto_max_error_rad', 0.0873)
        p = lambda name: self.get_parameter(name).value  # noqa: E731

        self.names = list(p('joint_names'))
        if len(self.names) != 5:
            raise ValueError('joint_names needs the 5 arm joints (not the gripper)')
        self.L = p('rotation_length_m')
        self.gain = p('proportional_gain')
        self.max_step = np.asarray(p('max_step_rad'), dtype=float)
        if self.max_step.shape != (5,) or np.any(self.max_step <= 0):
            raise ValueError('max_step_rad needs 5 values over 0')
        self.sigma_threshold, self.mu_max = p('sigma_threshold'), p('mu_max')
        self.reach_pos, self.reach_rot = p('reach_pos_m'), p('reach_rot_rad')
        self.marker_timeout, self.joint_timeout = p('marker_timeout_s'), p('joint_timeout_s')
        self.max_reproj, self.max_amb = p('max_reproj_px'), p('max_ambiguity')
        self.dither = Dither(p('dither_amplitude_rad'), p('dither_period_s'))
        self.add_on_set_parameters_callback(self.on_set_parameters)
        self.explore_step = p('explore_step_rad')
        self.explore_frames, self.explore_timeout = p('explore_frames'), p('explore_timeout_s')
        self.probe_joint, self.probe_step = int(p('probe_joint')), p('probe_step_rad')
        if not 0 <= self.probe_joint <= 4:
            raise ValueError('probe_joint has to be a joint index from 0 to 4')
        self.goto_tol, self.goto_timeout = p('goto_tolerance_rad'), p('goto_timeout_s')
        self.goto_settle, self.goto_max_error = p('goto_settle_s'), p('goto_max_error_rad')
        self.still_q, self.still_t = None, None
        self.period = 1.0 / p('control_rate_hz')
        self.mode = p('command_mode')
        if self.mode not in COMMAND_MODES:
            raise ValueError(f'command_mode has to be one of {COMMAND_MODES}, got {self.mode}')
        self.max_lead = p('max_goal_lead_rad')
        self.deadband = np.asarray(p('deadband_rad'), dtype=float)
        if self.deadband.shape != (5,):
            raise ValueError('deadband_rad needs 5 values, one per arm joint')
        self.servo_goal = None  # last goal sent while servoing (for command_mode integrate)

        self.state = 'idle'
        self.q = self.q_time = None        # latest measured joints and when they came in
        self.pose = self.pose_time = None  # latest good (p, R) and when it came in
        self.pending = {}                  # pose or quality waiting for its partner
        self.J = None
        self.target = None                 # (p, R)
        self.task = None                   # Exploration, Settle or goto goal
        self.task_t0 = None
        self.goal = None
        self.last_tick = None              # when the last tick ran, to see controller pauses
        self.resume_t = None               # when the last pause ended

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.cmd_pub = self.create_publisher(JointState, 'joint_commands', 10)
        self.j0_pub = self.create_publisher(Float64MultiArray, 'initial_jacobian', 10)
        self.probe_pub = self.create_publisher(Float64MultiArray, 'probe_moves', 10)
        self.state_pub = self.create_publisher(String, 'controller_state', latched)
        self.event_pub = self.create_publisher(String, 'controller_events', 100)
        self.step_pub = self.create_publisher(Float64MultiArray, 'controller_step', 100)
        self.create_subscription(JointState, 'joint_states', self.on_joints, 100)
        self.create_subscription(PoseStamped, 'gripper_pose', self.on_pose, 100)
        self.create_subscription(Float64MultiArray, 'gripper_pose_quality', self.on_quality,
                                 100)
        self.create_subscription(Float64MultiArray, 'jacobian', self.on_jacobian, latched)
        self.create_subscription(PoseStamped, 'target_pose', self.on_target, 10)
        self.create_subscription(JointState, 'goto_joints', self.on_goto, 10)
        self.create_service(Trigger, 'explore', self.srv_explore)
        self.create_service(Trigger, 'probe', self.srv_probe)
        self.create_service(Trigger, 'start', self.srv_start)
        self.create_service(Trigger, 'stop', self.srv_stop)
        self.create_service(Trigger, 'set_target_here', self.srv_set_target)
        self.create_timer(self.period, self.tick)
        self.set_state('idle', 'node started')

    def on_set_parameters(self, params):
        """
        Let the dither change between trials (one bringup for a whole batch).

        Only dither_amplitude_rad and dither_period_s, and not while the arm is servoing or
        moving, so a leg never changes its dither halfway. Other parameters only take effect
        at startup.
        """
        amp, period = self.dither.a, self.dither.period
        for prm in params:
            if prm.name == 'dither_amplitude_rad':
                amp = np.asarray(prm.value, dtype=float)
                if amp.shape != (5,) or np.any(amp < 0):
                    return SetParametersResult(successful=False,
                                               reason='dither_amplitude_rad needs 5 values, '
                                                      '0 or more')
            elif prm.name == 'dither_period_s':
                period = float(prm.value)
                if period <= 0:
                    return SetParametersResult(successful=False,
                                               reason='dither_period_s has to be over 0')
            else:
                return SetParametersResult(successful=False,
                                           reason=f'{prm.name} only takes effect at startup')
        if getattr(self, 'state', 'idle') in BUSY_STATES:
            return SetParametersResult(successful=False,
                                       reason=f'not while {self.state}, stop first')
        self.dither = Dither(amp, period)
        self.get_logger().info(f'dither now {np.round(np.degrees(amp), 3).tolist()} deg, '
                               f'period {period:g} s')
        return SetParametersResult(successful=True)

    # inputs

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_joints(self, msg):
        try:
            self.q = np.array([msg.position[list(msg.name).index(n)] for n in self.names])
        except ValueError:
            return
        self.q_time = self.now()

    def on_pose(self, msg):
        o = msg.pose.orientation
        pose = (np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z]),
                matrix_from_quat([o.x, o.y, o.z, o.w]))
        self.match(round(stamp_s(msg.header.stamp) * 1e6), pose=pose)

    def on_quality(self, msg):
        d = list(msg.data)
        if len(d) < 3:
            return
        if d[1] != d[1]:
            return  # NaN: no gripper in this frame, so no pose is coming
        self.match(round(d[0] * 1e6), quality=(d[1], d[2]))

    def match(self, key, pose=None, quality=None):
        """
        Pair a pose with its quality message by stamp, whichever comes first.

        The two come on separate topics, so their order isn't guaranteed. The pose only counts
        as good once both are in and the quality is under the limits.
        """
        entry = self.pending.setdefault(key, {})
        if pose is not None:
            entry['pose'] = pose
        if quality is not None:
            entry['quality'] = quality
        if 'pose' in entry and 'quality' in entry:
            del self.pending[key]
            reproj, amb = entry['quality']
            if reproj <= self.max_reproj and amb <= self.max_amb:
                self.pose, self.pose_time = entry['pose'], self.now()
        while len(self.pending) > 50:  # a message that never got its partner
            self.pending.pop(next(iter(self.pending)))

    def on_jacobian(self, msg):
        J = np.asarray(msg.data, dtype=float)
        if J.size == 30 and np.all(np.isfinite(J)):
            self.J = J.reshape(6, 5)

    def on_target(self, msg):
        o = msg.pose.orientation
        self.target = (np.array([msg.pose.position.x, msg.pose.position.y,
                                 msg.pose.position.z]), matrix_from_quat([o.x, o.y, o.z, o.w]))
        self.event('target', source='topic', p=self.target[0].tolist(),
                   R=self.target[1].tolist())

    def on_goto(self, msg):
        try:
            goal = np.array([msg.position[list(msg.name).index(n)] for n in self.names])
        except ValueError:
            self.get_logger().error(f'goto_joints needs all of {self.names}')
            return
        if not self.joints_fresh():
            self.get_logger().error('goto_joints ignored, no joint states')
            return
        self.task, self.task_t0, self.goal = goal, self.now(), self.q.copy()
        self.still_q, self.still_t = None, None
        self.set_state('moving', 'goto_joints')

    # services

    def srv_explore(self, request, response):
        if not self.joints_fresh():
            return self.reply(response, False, 'no joint states')
        self.task = Exploration(self.q, self.explore_step, self.max_step, self.L,
                                n_frames=self.explore_frames, timeout_s=self.explore_timeout)
        self.goal = self.q.copy()
        self.set_state('exploring', 'explore service')
        return self.reply(response, True, f'exploring with {np.degrees(self.explore_step):.1f}'
                          ' deg test moves')

    def srv_probe(self, request, response):
        if self.state not in ('idle', 'reached'):
            return self.reply(response, False, f'not while {self.state}')
        if not self.joints_fresh():
            return self.reply(response, False, 'no joint states')
        self.task = Exploration(self.q, self.probe_step, self.max_step, self.L,
                                n_frames=self.explore_frames, timeout_s=self.explore_timeout,
                                joints=[self.probe_joint])
        self.goal = self.q.copy()
        self.set_state('probing', 'probe service')
        return self.reply(response, True, f'probing {self.names[self.probe_joint]} with '
                          f'{np.degrees(self.probe_step):.1f} deg')

    def srv_start(self, request, response):
        missing = [what for what, ok in (('a Jacobian', self.J is not None),
                                         ('a target', self.target is not None),
                                         ('joint states', self.joints_fresh()),
                                         ('a gripper pose', self.marker_fresh())) if not ok]
        if missing:
            return self.reply(response, False, 'missing ' + ', '.join(missing))
        self.dither.reset()
        self.servo_goal = None
        self.set_state('servoing', 'start service')
        return self.reply(response, True, 'servoing')

    def srv_stop(self, request, response):
        self.task = None
        self.set_state('idle', 'stop service')
        return self.reply(response, True, 'stopped')

    def srv_set_target(self, request, response):
        self.task = Settle(self.explore_frames, np.radians(0.2), 0.3, self.explore_timeout)
        self.set_state('capturing', 'set_target_here service')
        return self.reply(response, True, 'capturing the target, hold the arm still')

    @staticmethod
    def reply(response, ok, message):
        response.success, response.message = ok, message
        return response

    # state handling

    def set_state(self, state, reason):
        if state != self.state or reason == 'node started':
            self.get_logger().info(f'{self.state} -> {state}: {reason}')
        self.state = state
        self.state_pub.publish(String(data=f'{state}: {reason}'))
        self.event('state', state=state, reason=reason)

    def event(self, kind, **data):
        self.event_pub.publish(String(data=json.dumps({'t': self.now(), 'event': kind,
                                                       **data})))

    def stop(self, reason):
        """Watchdog or failure: hold the arm where it is and stop sending."""
        if self.q is not None and self.joints_fresh():
            self.send(self.q)
        self.task = None
        self.set_state('stopped', reason)

    def waiting_after_stall(self, t):
        """Check if a pause just ended and the inputs haven't caught up yet (hold the arm)."""
        if self.resume_t is None or t - self.resume_t > self.joint_timeout:
            return False
        times = [self.q_time]
        if self.state in ('exploring', 'servoing', 'probing'):
            times.append(self.pose_time)
        return any(x is None or x < self.resume_t for x in times)

    def joints_fresh(self):
        return self.q_time is not None and self.now() - self.q_time <= self.joint_timeout

    def marker_fresh(self):
        return self.pose_time is not None and self.now() - self.pose_time <= self.marker_timeout

    def send(self, goal):
        self.cmd_pub.publish(JointState(name=self.names, position=[float(v) for v in goal]))

    # the control loop

    def tick(self):
        t = self.now()
        if self.last_tick is not None and t - self.last_tick > 2.0 * self.period:
            # 2026-12-05 the whole controller process paused 0.37 s while joint states kept
            # coming. The tick ran before the queued joint states and stopped the trial
            self.resume_t = t
            self.event('controller_stall', gap_s=t - self.last_tick, state=self.state)
            self.get_logger().warning(
                f'controller paused {t - self.last_tick:.3f} s (state {self.state})')
        self.last_tick = t
        if self.state in MOVING_STATES and self.waiting_after_stall(t):
            return
        if self.state in MOVING_STATES and not self.joints_fresh():
            self.stop('no joint states')
            return
        if self.state == 'moving':
            self.goal = ramp(self.goal, self.task, self.max_step)
            self.send(self.goal)
            err = self.q - self.task
            if np.max(np.abs(err)) <= self.goto_tol:
                self.set_state('idle', 'reached the joint goal')
            elif self.goto_settled(t):
                # a joint holding against gravity can stop short of its goal (2026-12-05:
                # elbow_flex 3.2 deg short). A start pose doesn't need to be exact, so accept
                # it when the joints have stopped, and say how far off each one is
                off = ', '.join(f'{n} {np.degrees(e):+.1f}' for n, e in zip(self.names, err)
                                if abs(e) > self.goto_tol)
                self.event('goto_settled', error_deg=np.degrees(err).tolist())
                if np.max(np.abs(err)) <= self.goto_max_error:
                    self.set_state('idle', f'joints stopped short of the goal: {off} deg')
                else:
                    self.stop(f'joints stopped too far from the goal: {off} deg')
            elif t - self.task_t0 > self.goto_timeout:
                self.stop(f'joint goal not reached in {self.goto_timeout} s')
        elif self.state == 'exploring':
            self.tick_explore(t)
        elif self.state == 'probing':
            self.tick_probe(t)
        elif self.state == 'capturing':
            pose = self.pose if self.marker_fresh() else (None, None)
            got = self.task.add(t, self.q, *pose) if self.q is not None else None
            if got is not None:
                self.target = (got[1], got[2])
                self.event('target', source='set_target_here', p=got[1].tolist(),
                           R=got[2].tolist(), q=got[0].tolist())
                self.set_state('idle', 'target captured')
            elif self.task.timed_out(t):
                self.stop('could not capture a still target with the marker in view')
        elif self.state in ('servoing', 'reached'):
            self.tick_servo(t)

    def goto_settled(self, t):
        """Check the goal is at the target and no joint moved 0.2 deg for goto_settle_s."""
        if not np.allclose(self.goal, self.task):
            return False
        if self.still_q is None or np.max(np.abs(self.q - self.still_q)) > np.radians(0.2):
            self.still_q, self.still_t = self.q.copy(), t
            return False
        return t - self.still_t >= self.goto_settle

    def tick_explore(self, t):
        pose = self.pose if self.marker_fresh() else (None, None)
        goal = self.task.tick(t, self.q, *pose)
        self.send(goal)
        if self.task.failed:
            self.stop(self.task.failed)
        elif self.task.done:
            try:
                J0 = self.task.jacobian()
            except ValueError as e:
                self.stop(f'test moves did not give a Jacobian: {e}')
                return
            dQ, dX = self.task.moves()
            self.event('explore_done', J0=J0.tolist(), dQ=dQ.tolist(), dX=dX.tolist(),
                       step_rad=self.explore_step)
            self.J = J0
            self.j0_pub.publish(Float64MultiArray(data=[float(v) for v in J0.reshape(-1)]))
            self.task = None
            self.set_state('idle', 'test moves done, J0 sent to the estimator')

    def tick_probe(self, t):
        pose = self.pose if self.marker_fresh() else (None, None)
        goal = self.task.tick(t, self.q, *pose)
        self.send(goal)
        if self.task.failed:
            self.stop(f'probe: {self.task.failed}')
        elif self.task.done:
            dQ, dX = self.task.moves()
            short = self.task.short_moves()
            starts = [stop[0] for stop in self.task.stops[:-1]]
            self.task = None
            if short:
                # a move that small would be mostly noise in the update, so it isn't sent
                self.event('probe_done', sent=False, short=short, dQ=dQ.tolist(),
                           dX=dX.tolist(), step_rad=self.probe_step, joint=self.probe_joint)
                self.set_state('idle', 'probe too small, not sent: ' + ', '.join(short))
                return
            data = np.hstack([np.array(starts), dQ, dX]).reshape(-1)
            self.probe_pub.publish(Float64MultiArray(data=[float(v) for v in data]))
            self.event('probe_done', sent=True, dQ=dQ.tolist(), dX=dX.tolist(),
                       step_rad=self.probe_step, joint=self.probe_joint)
            self.set_state('idle', f'probe done, {len(dQ)} moves sent to the estimator')

    def tick_servo(self, t):
        if not self.marker_fresh():
            if self.state == 'servoing':
                self.stop(f'no good gripper pose for {self.marker_timeout} s')
            return
        p, R = self.pose
        d = self.dither.step(t) if self.state == 'servoing' else np.zeros(5)
        r = control_step(self.J, p, R, *self.target, self.L, self.gain, self.max_step,
                         self.sigma_threshold, self.mu_max, dither=d)
        goal = np.full(5, NAN)
        if self.state == 'servoing':
            if r['e_pos_m'] <= self.reach_pos and r['e_rot_rad'] <= self.reach_rot:
                self.set_state('reached', f'error {1000 * r["e_pos_m"]:.1f} mm, '
                               f'{np.degrees(r["e_rot_rad"]):.1f} deg')
            else:
                goal = next_goal(self.mode, self.q, r['dq_cmd'], self.servo_goal,
                                 self.max_lead, self.deadband)
                self.servo_goal = goal
                self.send(goal)
        dq = r['dq_cmd'] if self.state == 'servoing' else np.full(5, NAN)
        data = ([t, float(STATES.index(self.state))] + list(r['e'])
                + [1000 * r['e_pos_m'], float(np.degrees(r['e_rot_rad']))] + list(dq)
                + list(goal) + list(self.q) + [r['sigma_min'], r['mu'], r['scale']] + list(d))
        assert len(data) == len(STEP_FIELDS)
        self.step_pub.publish(Float64MultiArray(data=[float(v) for v in data]))


def main(args=None):
    rclpy.init(args=args)
    node = VisualServoControllerNode()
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
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
