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

"""make_robustness_order.py: every (estimator, kind) pair once per block, the right targets."""
import csv
import os
import subprocess
import sys

import yaml

SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts',
                      'make_robustness_order.py')


def test_order_and_targets(tmp_path):
    r = subprocess.run([sys.executable, SCRIPT, '--batch', 'rbtest', '--repeats', '2',
                        '--seed', '4', '--targets', 'A:8 -6 5 7 8', 'C:5 5 -5 8 8',
                        '--out-dir', str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    csv_path = next(p for p in tmp_path.iterdir() if p.suffix == '.csv')
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 12
    for block in ('1', '2'):
        pairs = {(x['estimator'], x['condition']) for x in rows if x['block'] == block}
        assert len(pairs) == 6
    for x in rows:
        assert x['targets'] == ('A C' if x['condition'] == 'target_change' else 'A')
        assert x['trial_id'].endswith(f'{x["estimator"]}_{x["condition"]}')
    plan = yaml.safe_load(open(str(csv_path)[:-4] + '_targets.yaml'))
    assert plan['targets'] == {'A': [8, -6, 5, 7, 8], 'C': [5, 5, -5, 8, 8]}
    again = subprocess.run([sys.executable, SCRIPT, '--batch', 'rbtest', '--seed', '4',
                            '--targets', 'A:8 -6 5 7 8', 'C:5 5 -5 8 8',
                            '--out-dir', str(tmp_path)], capture_output=True, text=True)
    assert again.returncode != 0  # never replaced


def test_offsets_limited(tmp_path):
    r = subprocess.run([sys.executable, SCRIPT, '--batch', 'rbtest', '--targets',
                        'A:18 -6 5 7 8', 'C:5 5 -5 8 8', '--out-dir', str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode != 0
