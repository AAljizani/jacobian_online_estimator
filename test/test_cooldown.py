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

"""run_batch.cooldown: waits with torque on when cool, torque off break when a servo is hot."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'scripts'))
from run_batch import cooldown  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeArm:
    """Temperatures that go down 1 C per second with torque off and stay put with it on."""

    def __init__(self, clock, temps):
        self.clock, self._temps, self.torque = clock, list(temps), True
        self.calls, self.last = [], clock.now()

    @property
    def temps(self):
        dt = self.clock.now() - self.last
        self.last = self.clock.now()
        if not self.torque:
            self._temps = [max(30.0, v - dt) for v in self._temps]
        return list(self._temps)

    def torque_off(self):
        self.torque = False
        self.calls.append('off')
        return 'torque off'

    def torque_on(self):
        self.torque = True
        self.calls.append('on')
        return 'torque on'

    def goto(self, q):
        self.calls.append(('goto', list(q)))


def test_cool_arm_waits_only_for_the_time():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 38, 33, 34, 34])
    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, 36.0, [1, 2, 3, 4, 5],
                          ask=lambda _: None, sleep=clock.sleep, now=clock.now)
    assert temp == 38 and note == '' and arm.calls == []
    assert clock.now() >= 1060.0


def test_hot_arm_cools_with_torque_off_then_goes_to_start():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 43, 33, 34, 34])
    asked = []
    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, 36.0, [1, 2, 3, 4, 5],
                          ask=asked.append, sleep=clock.sleep, now=clock.now)
    assert arm.calls == ['off', 'on', ('goto', [1, 2, 3, 4, 5])]
    assert len(asked) == 2 and 'elbow_flex 43 C' in asked[0]
    assert temp <= 36.0 and 'elbow_flex 43 C to elbow_flex 36 C' in note


def test_without_resume_temp_it_waits_with_torque_on_as_before():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 43, 33, 34, 34])
    clock_sleep = clock.sleep

    def sleep(s):
        clock_sleep(s)
        if clock.now() > 1100:
            arm._temps[2] = 39.0

    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, None, None,
                          ask=lambda _: None, sleep=sleep, now=clock.now)
    assert arm.calls == [] and note == '' and temp == 39.0


def test_rest_off_turns_torque_off_for_the_whole_wait_without_asking():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 39, 33, 34, 34])
    asked = []
    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, 36.0, [1, 2, 3, 4, 5],
                          ask=asked.append, sleep=clock.sleep, now=clock.now, rest_off=True)
    assert asked == [] and arm.calls == ['off', 'on', ('goto', [1, 2, 3, 4, 5])]
    assert clock.now() >= 1060.0 and 'rested with torque off' in note


def test_rest_off_hot_arm_stays_off_until_resume_temp():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 120, 33, 34, 34])
    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, 36.0, [1, 2, 3, 4, 5],
                          ask=lambda _: None, sleep=clock.sleep, now=clock.now, rest_off=True)
    assert temp <= 36.0 and arm.calls == ['off', 'on', ('goto', [1, 2, 3, 4, 5])]


def test_rest_off_first_trial_does_nothing():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 35, 33, 34, 34])
    temp, note = cooldown(arm, None, 60.0, 40.0, 36.0, [1, 2, 3, 4, 5],
                          ask=lambda _: None, sleep=clock.sleep, now=clock.now, rest_off=True)
    assert arm.calls == [] and note == ''


def test_rest_path_goes_out_and_back_through_it():
    clock = Clock()
    arm = FakeArm(clock, [33, 33, 38, 33, 34, 34])
    via, rest = [3.6, -34, 6, 58, 3.6], [3.6, -92, 78, 33, 3.6]
    start = [3.6, 24.1, -66.8, 82.4, 3.6]
    temp, note = cooldown(arm, clock.now(), 60.0, 40.0, 36.0, start, ask=lambda _: None,
                          sleep=clock.sleep, now=clock.now, rest_off=True, rest_path=[via, rest])
    assert arm.calls == [('goto', via), ('goto', rest), 'off', 'on', ('goto', via),
                         ('goto', start)]
