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

    def build(estimator):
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
        ex = SingleThreadedExecutor()
        for n in nodes.values():
            ex.add_node(n)
        threading.Thread(target=ex.spin, daemon=True).start()
        nodes['ex'] = ex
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
    nodes['ex'].shutdown()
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
