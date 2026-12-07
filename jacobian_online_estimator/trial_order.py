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
Trial order for a batch: every estimator on every target, interleaved and shuffled.

The order is made in blocks. One block has every (estimator, target) pair once, in a shuffled
order, and the batch is one block per repeat. So by the end of each block both estimators have
had the same targets, and neither gets all the early (cool servo) or late (warm servo) slots.
A shuffle is thrown away and drawn again if the same estimator would run more than max_run
times in a row, counting across block borders.

Everything comes from one numpy random generator made from the seed, so the same seed and
settings always give the same order. The seed is written into every row and goes to the trial
logger as its seed parameter.
"""
import csv
import os

import numpy as np

FIELDS = (['order', 'trial_id', 'batch', 'block', 'estimator', 'target', 'condition', 'seed']
          + [f'offset{i}_deg' for i in range(1, 6)])
SEQUENCE_FIELDS = ['order', 'trial_id', 'batch', 'block', 'estimator', 'sequence', 'targets',
                   'condition', 'seed']


def make_order(estimators, targets, repeats, seed, max_run=2, max_tries=10000):
    """
    Return the trial order as a list of (block, estimator, target index) tuples.

    targets is a list of 5 joint offsets (deg) from the start pose. Target indexes start at 1.
    """
    if repeats < 1 or not estimators or not targets:
        raise ValueError('need at least one estimator, one target and one repeat')
    if len(set(estimators)) != len(estimators):
        raise ValueError('an estimator is listed twice')
    rng = np.random.default_rng(seed)
    pairs = [(e, t) for e in estimators for t in range(1, len(targets) + 1)]
    order = []
    for block in range(1, repeats + 1):
        for _ in range(max_tries):
            shuffled = [pairs[i] for i in rng.permutation(len(pairs))]
            trial = order + [(block, e, t) for e, t in shuffled]
            if longest_run([e for _, e, _ in trial]) <= max_run:
                order = trial
                break
        else:
            raise ValueError(f'no order with at most {max_run} of one estimator in a row')
    return order


def make_sequences(targets, n, seed):
    """
    Return n orders of the target labels for target sequence trials.

    targets maps a label to its 5 joint offsets (deg). The targets are split by the sign of
    their wrist_roll offset. Each sequence runs one group in a shuffled order and then the
    other, and half the sequences start with each group. So wrist_roll only moves in the first
    leg (from the start pose) and the leg between the groups, and the other legs can show its
    column going stale. Uses its own generator from the seed, so the trial order made from the
    same seed doesn't change.
    """
    plus = [k for k, v in targets.items() if v[4] > 0]
    minus = [k for k, v in targets.items() if v[4] < 0]
    if not plus or not minus or len(plus) + len(minus) != len(targets):
        raise ValueError('every target needs a wrist_roll offset, some above 0 and some below')
    if n < 1:
        raise ValueError('need at least one sequence')
    rng = np.random.default_rng([seed, 1])
    out = []
    for k in range(n):
        a = [plus[i] for i in rng.permutation(len(plus))]
        b = [minus[i] for i in rng.permutation(len(minus))]
        out.append(a + b if k % 2 == 0 else b + a)
    return out


def sequence_rows(order, sequences, batch, seed, date, condition='sequence'):
    """One dict per trial for target sequence trials (sequence indexes start at 1)."""
    out = []
    for k, (block, est, s) in enumerate(order, 1):
        out.append({'order': k, 'trial_id': f'{date}_{batch}_{k:03d}_{est}_s{s}',
                    'batch': batch, 'block': block, 'estimator': est, 'sequence': s,
                    'targets': ' '.join(sequences[s - 1]), 'condition': condition,
                    'seed': seed})
    return out


def condition_rows(order, conditions, sequence, batch, seed, date):
    """
    One dict per trial for a batch where every trial runs the same target sequence.

    The order is made with the conditions in place of the targets (make_order), so each block
    has every (estimator, condition) pair once. sequence is the list of target labels.
    """
    out = []
    for k, (block, est, c) in enumerate(order, 1):
        cond = conditions[c - 1]
        out.append({'order': k, 'trial_id': f'{date}_{batch}_{k:03d}_{est}_{cond}',
                    'batch': batch, 'block': block, 'estimator': est, 'sequence': 1,
                    'targets': ' '.join(sequence), 'condition': cond, 'seed': seed})
    return out


def longest_run(items):
    best = run = 0
    for i, x in enumerate(items):
        run = run + 1 if i and x == items[i - 1] else 1
        best = max(best, run)
    return best


def rows(order, targets, batch, seed, date, condition='static_target'):
    """Turn the order into one dict per trial, with the trial id the logger will use."""
    out = []
    for k, (block, est, t) in enumerate(order, 1):
        row = {'order': k, 'trial_id': f'{date}_{batch}_{k:03d}_{est}_t{t}', 'batch': batch,
               'block': block, 'estimator': est, 'target': t, 'condition': condition,
               'seed': seed}
        row.update({f'offset{i}_deg': v for i, v in enumerate(targets[t - 1], 1)})
        out.append(row)
    return out


def write(path, table, fields=FIELDS):
    """Write the order as CSV. Refuses to replace a file that already exists."""
    if os.path.exists(path):
        raise FileExistsError(f'{path} already exists, an order is never replaced')
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(table)


def balance(order):
    """Print-ready summary: trials per estimator, mean position, longest run."""
    ests = sorted({e for _, e, _ in order})
    pos = {e: [k for k, (_, x, _) in enumerate(order, 1) if x == e] for e in ests}
    lines = [f'{e}: {len(pos[e])} trials, mean position {np.mean(pos[e]):.1f}' for e in ests]
    lines.append(f'longest run of one estimator: {longest_run([e for _, e, _ in order])}')
    return lines
