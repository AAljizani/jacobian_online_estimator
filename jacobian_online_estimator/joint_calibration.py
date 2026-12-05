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
Turns raw servo counts into joint angles using a LeRobot calibration file.

This uses the same formula LeRobot uses for joints in degree mode, so the
angles here line up with what LeRobot and scripts/read_joints.py print:

    degrees = (raw - mid) * 360 / 4095,  where mid = (range_min + range_max) / 2

The only difference is that this file works in radians, since ROS 2 does.

LeRobot writes the homing offset into each servo when it calibrates, so the
raw reading from a servo already has it built in. The homing offset in the
file is only used to check that the servo still has the offset we expect.
If it doesn't, the arm was calibrated again and the angles would not match
the locked calibration anymore.

In degree mode LeRobot doesn't use drive_mode, so it isn't used here either.
"""

from dataclasses import dataclass
import json
import math

MAX_RES = 4095  # LeRobot divides by resolution - 1, and the STS3215 has 4096 counts per turn


@dataclass(frozen=True)
class JointCalibration:
    """Calibration for one joint, as stored by LeRobot."""

    name: str
    id: int  # noqa: A003, the key LeRobot uses in the file
    homing_offset: int
    range_min: int
    range_max: int
    drive_mode: int = 0

    @property
    def mid(self):
        return (self.range_min + self.range_max) / 2

    def raw_to_rad(self, raw):
        """Raw counts from the servo to radians."""
        return math.radians((raw - self.mid) * 360 / MAX_RES)

    def rad_to_raw(self, rad):
        """
        Radians to raw counts for a goal position.

        This rounds to the nearest count. LeRobot cuts off the decimals
        instead, which can be one count different. Reading is not affected.
        """
        return int(round(math.degrees(rad) * MAX_RES / 360 + self.mid))

    def limits_rad(self, margin_rad=0.0):
        """Lowest and highest angle allowed, kept margin_rad inside the calibrated range."""
        lo = self.raw_to_rad(self.range_min) + margin_rad
        hi = self.raw_to_rad(self.range_max) - margin_rad
        if lo >= hi:
            raise ValueError(f'{self.name}: margin is bigger than half the range')
        return lo, hi


def load_calibration(path):
    """Read a LeRobot calibration JSON. Returns {joint name: JointCalibration} in file order."""
    with open(path) as f:
        raw = json.load(f)
    joints = {}
    for name, values in raw.items():
        cal = JointCalibration(name=name, **values)
        if cal.range_min >= cal.range_max:
            raise ValueError(f'{name}: range_min must be below range_max')
        joints[name] = cal
    ids = [cal.id for cal in joints.values()]
    if len(set(ids)) != len(ids):
        raise ValueError('two joints have the same servo id')
    return joints
