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

"""Trial order: same seed same order, every pair once per block, no long runs, no replacing."""
import csv

from jacobian_online_estimator.trial_order import (
    condition_rows, longest_run, make_order, make_sequences, rows, SEQUENCE_FIELDS,
    sequence_rows, write)
import pytest

TARGETS = [[8.0, -6, 5, 7, 10], [-6.0, 4, -5, -6, -10], [5.0, 5, -5, 8, -8]]
ESTS = ['broyden', 'kalman']


def test_same_seed_same_order():
    assert make_order(ESTS, TARGETS, 3, 42) == make_order(ESTS, TARGETS, 3, 42)
    assert make_order(ESTS, TARGETS, 3, 42) != make_order(ESTS, TARGETS, 3, 43)


@pytest.mark.parametrize('seed', range(20))
def test_every_pair_once_per_block_and_short_runs(seed):
    order = make_order(ESTS, TARGETS, 3, seed)
    assert len(order) == 18
    for block in (1, 2, 3):
        pairs = sorted((e, t) for b, e, t in order if b == block)
        assert pairs == sorted((e, t) for e in ESTS for t in (1, 2, 3))
    assert [b for b, _, _ in order] == sorted(b for b, _, _ in order)  # blocks in order
    assert longest_run([e for _, e, _ in order]) <= 2


def test_impossible_run_limit_is_refused():
    with pytest.raises(ValueError):
        make_order(['broyden'], TARGETS, 1, 0, max_run=2)


def test_longest_run():
    assert longest_run([]) == 0
    assert longest_run(['a', 'a', 'b', 'a', 'a', 'a']) == 3


def test_rows_and_write(tmp_path):
    order = make_order(ESTS, TARGETS, 1, 7)
    table = rows(order, TARGETS, 'pilot1', 7, '20261205')
    assert table[0]['trial_id'] == f'20261205_pilot1_001_{order[0][1]}_t{order[0][2]}'
    t = order[0][2]
    assert [table[0][f'offset{i}_deg'] for i in range(1, 6)] == TARGETS[t - 1]
    assert table[0]['condition'] == 'static_target'
    path = tmp_path / 'o.csv'
    write(str(path), table)
    with open(path) as f:
        back = list(csv.DictReader(f))
    assert [r['trial_id'] for r in back] == [r['trial_id'] for r in table]
    with pytest.raises(FileExistsError):
        write(str(path), table)


SEQ_TARGETS = {'A': [8, -6, 5, 7, 8], 'B': [-6, 4, -5, -6, 8], 'C': [5, 5, -5, 8, 8],
               'D': [-8, -4, 6, -4, -8], 'E': [4, -6, 6, -6, -8], 'F': [-4, 6, -6, 4, -8]}


def test_sequences_keep_the_roll_groups_together():
    seqs = make_sequences(SEQ_TARGETS, 4, 11)
    assert len(seqs) == 4
    for k, s in enumerate(seqs):
        assert sorted(s) == sorted(SEQ_TARGETS)
        signs = [SEQ_TARGETS[x][4] > 0 for x in s]
        # one group, then the other: wrist_roll changes sign once inside the sequence
        assert sum(a != b for a, b in zip(signs, signs[1:])) == 1
        assert signs[0] == (k % 2 == 0)


def test_sequences_repeat_with_the_seed_and_leave_the_order_alone():
    assert make_sequences(SEQ_TARGETS, 4, 11) == make_sequences(SEQ_TARGETS, 4, 11)
    assert make_sequences(SEQ_TARGETS, 4, 11) != make_sequences(SEQ_TARGETS, 4, 12)
    seqs = make_sequences(SEQ_TARGETS, 4, 11)
    assert make_order(ESTS, seqs, 3, 11) == make_order(ESTS, [[1]] * 4, 3, 11)


def test_sequences_need_roll_on_both_sides():
    with pytest.raises(ValueError):
        make_sequences({'A': [1, 1, 1, 1, 5], 'B': [1, 1, 1, 1, 6]}, 2, 1)
    with pytest.raises(ValueError):
        make_sequences({'A': [1, 1, 1, 1, 5], 'B': [1, 1, 1, 1, 0]}, 2, 1)


def test_sequence_rows_and_write(tmp_path):
    seqs = make_sequences(SEQ_TARGETS, 4, 3)
    order = make_order(ESTS, seqs, 3, 3)
    table = sequence_rows(order, seqs, 'main1', 3, '20261206')
    assert len(table) == 24
    b, e, s = order[0]
    assert table[0]['trial_id'] == f'20261206_main1_001_{e}_s{s}'
    assert table[0]['targets'] == ' '.join(seqs[s - 1])
    assert table[0]['condition'] == 'sequence'
    path = tmp_path / 's.csv'
    write(str(path), table, SEQUENCE_FIELDS)
    with open(path) as f:
        back = list(csv.DictReader(f))
    assert back[5]['targets'] == table[5]['targets']


def test_condition_rows_every_pair_once_per_block(tmp_path):
    conds = ['good', 'rot_z60', 'pos_x2', 'flip_pan']
    seq = ['A', 'C', 'B', 'E', 'D', 'F']
    order = make_order(ESTS, conds, 3, 7)
    table = condition_rows(order, conds, seq, 'wj1', 7, '20261207')
    assert len(table) == 24
    assert longest_run([r['estimator'] for r in table]) <= 2
    for block in (1, 2, 3):
        pairs = {(r['estimator'], r['condition']) for r in table if r['block'] == block}
        assert pairs == {(e, c) for e in ESTS for c in conds}
    assert all(r['targets'] == 'A C B E D F' and r['sequence'] == 1 for r in table)
    first = table[0]
    assert first['trial_id'] == f'20261207_wj1_001_{first["estimator"]}_{first["condition"]}'
    write(str(tmp_path / 'o.csv'), table, SEQUENCE_FIELDS)
    with open(tmp_path / 'o.csv') as f:
        assert [r['condition'] for r in csv.DictReader(f)] == [r['condition'] for r in table]
