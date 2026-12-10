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
The whole loop with a fake arm: controller node, estimator node, and a fake arm node.

The fake arm follows joint_commands with a short lag (like a servo, but no deadband or
backlash) and publishes joint_states and the gripper pose from the made up 5 joint arm, with
quality messages like aruco_pose_node. Runs in real time, so these tests take a while.

Checks: nothing is commanded until a service is called, the test moves give the estimator a
J0, the loop reaches a target the arm has been at (with Broyden and with Kalman), and the
marker watchdog stops the loop and holds the arm.
"""
import threading
import time

from arm_model import fk, L, Q0, rel_err, true_J
from fake_arm_node import FakeArm, NAMES, send_target
from geometry_msgs.msg import PoseStamped
from jacobian_online_estimator.jacobian_estimator_node import JacobianEstimatorNode
from jacobian_online_estimator.pose_math import pose_error
from jacobian_online_estimator.visual_servo_controller_node import (
    STEP_FIELDS, VisualServoControllerNode)
import numpy as np
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger


@pytest.fixture
def loop():
    rclpy.init()
    nodes = {}

    def build(estimator, ctl_alone=False):
        common = [Parameter('rotation_length_m', value=L)]
        nodes['arm'] = FakeArm(Q0)
        nodes['est'] = JacobianEstimatorNode(parameter_overrides=common + [
            Parameter('estimator', value=estimator),
            Parameter('kalman_q', value=[1e-6] * 6),
            Parameter('dx_noise_std', value=[1e-4] * 6)])
        nodes['ctl'] = VisualServoControllerNode(parameter_overrides=common + [
            Parameter('control_rate_hz', value=20.0),
            Parameter('proportional_gain', value=0.5),
            Parameter('explore_frames', value=5)])
        nodes['io'] = rclpy.create_node('tester')
        # one thread, like each node spinning in its own process. rclpy's multi threaded
        # executor delivered only 21 of 150 joint states in 3 s here, with gaps up to 0.7 s
        # ctl_alone puts the controller in its own executor, so the others keep going while
        # it is paused
        ex = SingleThreadedExecutor()
        executors = [ex]
        if ctl_alone:
            executors.append(SingleThreadedExecutor())
        for k, n in nodes.items():
            (executors[-1] if k == 'ctl' else ex).add_node(n)
        for e in executors:
            threading.Thread(target=e.spin, daemon=True).start()
        nodes['executors'] = executors
        io = nodes['io']
        io.states, io.steps = [], []
        io.create_subscription(String, 'controller_state', lambda m: io.states.append(m.data),
                               100)
        io.create_subscription(Float64MultiArray, 'controller_step',
                               lambda m: io.steps.append(list(m.data)), 1000)
        io.target_pub = io.create_publisher(PoseStamped, 'target_pose', 10)
        time.sleep(0.5)
        return nodes

    yield build
    for e in nodes['executors']:
        e.shutdown()
    for k in ('arm', 'est', 'ctl', 'io'):
        nodes[k].destroy_node()
    rclpy.shutdown()


def call(io, name, timeout=5.0):
    cli = io.create_client(Trigger, name)
    assert cli.wait_for_service(timeout_sec=timeout)
    fut = cli.call_async(Trigger.Request())
    end = time.time() + timeout
    while not fut.done() and time.time() < end:
        time.sleep(0.01)
    return fut.result()


def wait_state(io, prefix, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if io.states and io.states[-1].startswith(prefix):
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize('estimator', ['broyden', 'kalman'])
def test_explore_then_servo_to_target(loop, estimator):
    n = loop(estimator)
    io, arm, ctl = n['io'], n['arm'], n['ctl']
    time.sleep(0.5)
    assert arm.commands == 0  # nothing commanded before a service call
    assert not call(io, 'start').success  # no J and no target yet
    assert call(io, 'explore').success
    assert wait_state(io, 'idle: test moves done', 30.0), io.states[-3:]
    assert rel_err(ctl.J, true_J(Q0)) < 0.15
    time.sleep(0.3)
    q_goal = Q0 + np.radians([8.0, -6, 5, 7, 10])
    send_target(io, q_goal)
    assert call(io, 'start').success
    assert wait_state(io, 'reached', 30.0), io.states[-3:]
    # reached means the pose error is under the tolerance (5 mm, 3 deg), checked here on the
    # arm's true pose. The joints only end up near q_goal, not on it
    p, R = fk(arm.q)
    e = pose_error(p, R, *fk(q_goal), L)
    assert np.linalg.norm(e[:3]) <= 0.0055 and np.linalg.norm(e[3:]) / L <= np.radians(3.2)
    steps = np.array(io.steps)
    assert steps.shape[1] == len(STEP_FIELDS)
    assert steps[-1, STEP_FIELDS.index('e_pos_mm')] <= 5.0
    assert n['est'].counts()['none'] > 0  # the estimator kept updating while servoing


def test_probe_moves_roll_and_feeds_the_estimator(loop):
    n = loop('broyden')
    io, arm, est = n['io'], n['arm'], n['est']
    io.probes = []
    io.create_subscription(Float64MultiArray, 'probe_moves',
                           lambda m: io.probes.append(list(m.data)), 10)
    assert call(io, 'explore').success
    assert wait_state(io, 'idle: test moves done', 30.0), io.states[-3:]
    updates = est.counts()['none']
    q_before = arm.q.copy()
    assert call(io, 'probe').success
    assert wait_state(io, 'probing', 2.0)
    assert not call(io, 'probe').success  # not while probing
    assert wait_state(io, 'idle: probe done', 20.0), io.states[-3:]
    time.sleep(0.3)
    assert len(io.probes) == 1 and len(io.probes[0]) == 32
    moves = np.array(io.probes[0]).reshape(2, 16)
    dq = moves[:, 5:10]
    np.testing.assert_allclose(dq[:, :4], 0, atol=np.radians(0.3))
    assert dq[0, 4] > np.radians(9) and dq[1, 4] < -np.radians(9)
    assert np.max(np.abs(arm.q - q_before)) < np.radians(0.5)  # back where it started
    assert est.counts()['probe'] == 2
    assert est.counts()['probing'] > 0
    assert est.counts()['none'] == updates  # nothing fired from the probe motion itself


def test_marker_watchdog_stops_and_holds(loop):
    n = loop('broyden')
    io, arm = n['io'], n['arm']
    io_j0 = io.create_publisher(Float64MultiArray, 'initial_jacobian', 10)
    time.sleep(0.3)
    io_j0.publish(Float64MultiArray(data=[float(v) for v in true_J(Q0).reshape(-1)]))
    time.sleep(0.3)
    send_target(io, Q0 + np.radians([20.0, -15, 10, 15, 20]))
    assert call(io, 'start').success
    time.sleep(0.5)
    arm.marker_on = False
    assert wait_state(io, 'stopped: no good gripper pose', 2.0), io.states[-3:]
    sent = arm.commands
    q_stop = arm.q.copy()
    time.sleep(0.5)
    assert arm.commands == sent  # nothing more sent after the stop
    np.testing.assert_allclose(arm.q, q_stop, atol=np.radians(1.0))  # held where it was


def test_stop_service_and_goto(loop):
    n = loop('broyden')
    io, arm = n['io'], n['arm']
    goto = io.create_publisher(JointState, 'goto_joints', 10)
    time.sleep(0.3)
    q_goal = Q0 + np.radians([15.0, 0, 0, 0, -10])
    goto.publish(JointState(name=NAMES, position=[float(v) for v in q_goal]))
    assert wait_state(io, 'idle: reached the joint goal', 10.0), io.states[-3:]
    np.testing.assert_allclose(arm.q, q_goal, atol=np.radians(1.0))
    goto.publish(JointState(name=NAMES, position=[float(v) for v in Q0]))
    assert wait_state(io, 'moving', 2.0)
    assert call(io, 'stop').success
    assert wait_state(io, 'idle: stop service', 1.0)
    sent = arm.commands
    time.sleep(0.3)
    assert arm.commands == sent


@pytest.mark.parametrize('sag_deg, expected', [
    (3.0, 'idle: joints stopped short of the goal: elbow_flex -3.0 deg'),
    (8.0, 'stopped: joints stopped too far from the goal: elbow_flex -8.0 deg')])
def test_goto_ends_when_a_joint_stops_short(loop, sag_deg, expected):
    # the elbow held 3.2 deg short on the real arm (2026-12-05), goto has to end anyway
    n = loop('broyden')
    io, arm = n['io'], n['arm']
    arm.sag[2] = np.radians(sag_deg)
    goto = io.create_publisher(JointState, 'goto_joints', 10)
    time.sleep(0.3)
    goto.publish(JointState(name=NAMES, position=[float(v) for v in Q0 + np.radians(5.0)]))
    assert wait_state(io, expected, 8.0), io.states[-3:]


def pause_controller_once(ctl, seconds):
    """
    Make the controller's next tick wait first, like the process stalling.

    The tick then runs before the joint states that came in meanwhile, as on 2026-12-05.
    """
    timer = next(iter(ctl.timers))
    tick = timer.callback

    def paused():
        timer.callback = tick
        time.sleep(seconds)
        tick()
    timer.callback = paused


@pytest.mark.parametrize('joints_stop', [False, True])
def test_controller_pause_holds_instead_of_stopping(loop, joints_stop):
    # 2026-12-05 live_03: the controller paused 0.374 s and stopped with no joint states,
    # while the servo driver kept publishing
    n = loop('broyden', ctl_alone=True)
    io, arm = n['io'], n['arm']
    events = []
    io.create_subscription(String, 'controller_events', lambda m: events.append(m.data), 100)
    goto = io.create_publisher(JointState, 'goto_joints', 10)
    time.sleep(0.3)
    q_goal = Q0 + np.radians([30.0, -20, 20, 20, 30])
    goto.publish(JointState(name=NAMES, position=[float(v) for v in q_goal]))
    assert wait_state(io, 'moving', 2.0)
    time.sleep(0.1)
    if joints_stop:
        arm.joints_on = False  # a dead servo driver still has to trip the watchdog
    pause_controller_once(n['ctl'], 0.4)
    if joints_stop:
        assert wait_state(io, 'stopped: no joint states', 3.0), io.states[-3:]
    else:
        assert wait_state(io, 'idle: reached the joint goal', 10.0), io.states[-3:]
        assert not any(s.startswith('stopped') for s in io.states)
    assert any('controller_stall' in e for e in events)


def test_pose_and_quality_pair_in_either_order():
    rclpy.init()
    try:
        ctl = VisualServoControllerNode()
        p, R = fk(Q0)
        ctl.match(1, quality=(0.2, 0.1))  # quality first
        assert ctl.pose is None
        ctl.match(1, pose=(p, R))
        np.testing.assert_allclose(ctl.pose[0], p)
        ctl.pose = None
        ctl.match(2, pose=(p, R))  # pose first, but the quality is bad
        ctl.match(2, quality=(9.0, 0.1))
        assert ctl.pose is None and ctl.pending == {}
        for k in range(100):  # partners that never come don't pile up
            ctl.match(10 + k, pose=(p, R))
        assert len(ctl.pending) <= 50
        ctl.destroy_node()
    finally:
        rclpy.shutdown()


def test_dither_changes_between_trials_only():
    rclpy.init()
    try:
        ctl = VisualServoControllerNode()
        assert not np.any(ctl.dither.a)
        a = [0.0, 0.0, 0.0, 0.0, np.radians(1.5)]
        r = ctl.set_parameters([Parameter('dither_amplitude_rad', value=a),
                                Parameter('dither_period_s', value=2.0)])
        assert all(x.successful for x in r)
        np.testing.assert_allclose(ctl.dither.a, a)
        assert ctl.dither.period == 2.0
        assert not ctl.set_parameters([Parameter('proportional_gain', value=0.9)])[0].successful
        assert not ctl.set_parameters([Parameter('dither_amplitude_rad',
                                                 value=[0.1] * 4)])[0].successful
        ctl.state = 'servoing'  # never halfway through a leg
        r = ctl.set_parameters([Parameter('dither_amplitude_rad', value=[0.0] * 5)])
        assert not r[0].successful
        np.testing.assert_allclose(ctl.dither.a, a)
        ctl.destroy_node()
    finally:
        rclpy.shutdown()
