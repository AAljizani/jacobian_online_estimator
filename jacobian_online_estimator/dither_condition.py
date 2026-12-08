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
Dither conditions for a batch, like dither_roll1p5.

A dither condition name is dither_<joint><deg>, with p for the decimal point because trial
ids can't have a dot (dither_roll1p5 is 1.5 deg): a sine of that amplitude on that joint
while servoing, on top of the controller's steps (control.Dither). Every other joint gets 0.
The trial starts from the batch's good J0, so a dither batch compares dither on and off with
nothing else changed. Joints: pan, lift, elbow, wflex, roll.

Any other condition name (good, a wrong J0 condition) means no dither.
"""
import re

import numpy as np

JOINTS = {'pan': 0, 'lift': 1, 'elbow': 2, 'wflex': 3, 'roll': 4}
PATTERN = re.compile(r'dither_(pan|lift|elbow|wflex|roll)(\d+(?:p\d+)?)')
MAX_DEG = 3.0


def is_dither(name):
    """Return True if the condition name is a dither condition."""
    return PATTERN.fullmatch(name) is not None


def dither_amplitude(name):
    """Amplitude per joint (5, rad) for a condition name, zeros if it isn't a dither one."""
    a = np.zeros(5)
    m = PATTERN.fullmatch(name)
    if m:
        deg = float(m.group(2).replace('p', '.'))
        if deg <= 0 or deg > MAX_DEG:
            raise ValueError(f'{name}: the dither has to be over 0 and at most {MAX_DEG} deg')
        a[JOINTS[m.group(1)]] = np.radians(deg)
    return a


def j0_condition(name):
    """Return the J0 condition a trial uses: good for a dither condition, else the name."""
    return 'good' if is_dither(name) else name
