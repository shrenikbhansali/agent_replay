"""Legal changes of opponent for one published PPE row.

The alternatives are permutations of *incorrect* response slots. Each correct
occurrence, grade, and its left/right position is immutable. No reward enters
the support calculation.
"""

from collections import Counter
from itertools import permutations, product

import numpy as np


def profile(correct, wrong):
    return tuple(sorted(Counter(zip(correct, wrong, strict=True)).values()))


def legal(correct, wrong, left):
    """Unique arrays of incorrect indices restricted by the stored presentation."""
    assert len(correct) == len(wrong) == len(left) == 5 and not set(
        correct
    ).intersection(wrong)
    pattern = profile(correct, wrong)
    slots = [tuple(i for i, a in enumerate(left) if a == t) for t in (False, True)]
    vals = [sorted(set(permutations(wrong[i] for i in ix))) for ix in slots]
    all_choices = []
    subset = []
    for first, second in product(*vals):
        assigned = [None] * 5
        for ix, orders in zip(slots, (first, second), strict=True):
            for i, v in zip(ix, orders, strict=True):
                assigned[i] = v
        q = tuple(assigned)
        all_choices.append(q)
        if profile(correct, q) == pattern:
            subset.append(q)
    assert tuple(wrong) in subset and len(set(all_choices)) == len(all_choices)
    return sorted(subset), sorted(all_choices)


def slots(y, pairs):
    n = len(y)
    assert y.ndim == 2 and pairs.shape == (n, 5, 2)
    row = np.arange(n)[:, None]
    wins, losses = pairs.transpose(2, 0, 1)
    left = y[row, wins]
    assert np.all(y[row, losses] != left)
    return np.where(left, wins, losses), np.where(left, losses, wins), left


def support(y, pairs):
    c, w, left = slots(y, pairs)
    keep = []
    free = []
    for i in range(len(y)):
        tight, wide = legal(c[i].tolist(), w[i].tolist(), left[i].tolist())
        keep.append(tight)
        free.append(wide)
    return dict(correct=c, wrong=w, left=left, main=keep, free=free)


def occurrence_mean(scores, design):
    """Fill in every within-orientation comparison weighted by occurrence counts."""
    c, w, l = (design[k] for k in ("correct", "wrong", "left"))
    row = np.arange(len(c))[:, None]
    win = scores[row, c][:, :, None, :]
    lose = scores[row, w][:, None, :, :]
    acc = (win > lose) | ((win == lose) & ~l[:, :, None, None])
    compatible = l[:, :, None] == l[:, None, :]
    weights = compatible / compatible.sum(axis=-1, keepdims=True)
    return (acc * weights[..., None]).sum((1, 2))


def alternatives(scores, length, design, wide=False):
    """Compute the count of accurate decisions out of five for each feasible matching."""
    c, w, l = (design[k] for k in ("correct", "wrong", "left"))
    sets = design["free" if wide else "main"]
    n = len(c)
    count = np.fromiter(map(len, sets), dtype=np.int64)
    starts = np.cumsum(count) - count
    rows = np.repeat(np.arange(n), count)
    idx = np.array([x for choices in sets for x in choices], int)
    assert idx.shape == (len(rows), 5)
    here = rows[:, None]
    row = np.arange(n)[:, None]
    head = scores[row, c][rows]
    tail = scores[here, idx]
    # Official tie: if the correct response was on the right, a score tie succeeds.
    left = l[rows, :, None]
    acc = ((head > tail) | ((head == tail) & ~left)).sum(1, dtype=np.int16)
    halves = np.sign(head - tail).astype(np.int16).sum(1, dtype=np.int16) + 5
    original = (idx == w[rows]).all(axis=1)
    assert np.array_equal(rows[original], np.arange(n))
    total = np.add.reduceat(acc, starts, axis=0) / count[:, None]
    if wide:
        # Repeated incorrect slots have identical multiplicity for every legal vector.
        np.testing.assert_allclose(
            total, occurrence_mean(scores, design), atol=1.0e-12, rtol=0.0
        )
    # Legal vectors were generated in lexicographic order. Always keep first on ties.
    f = np.log1p(length.astype(float))
    cost = np.abs(f[row, c][rows] - f[here, idx]).sum(1)
    # Canonicalize sums that are equal to within floating point round-off.
    cost = np.round(cost, 12)

    def choose(maximum):
        op = np.maximum if maximum else np.minimum
        best = op.reduceat(cost, starts)
        i = np.flatnonzero(cost == best[rows])
        taken = i[np.r_[True, np.diff(rows[i]) > 0]]
        assert np.array_equal(rows[taken], np.arange(n))
        return acc[taken]

    return dict(
        rows=rows,
        n=count,
        starts=starts,
        count=acc,
        mean=total,
        half=halves,
        idx=idx,
        slots=(idx != w[rows]).sum(1),
        released=acc[original],
        half_original=halves[original],
        nearest=choose(False),
        farthest=choose(True),
    )


def utility(y, scores):
    """Probability of returning a correct response, drawing uniformly over tied top scores."""
    top = scores.max(1, keepdims=True) == scores
    return (top * y[:, :, None]).sum(1) / top.sum(1)


def auc(y, scores):
    """All positive-by-negative pairs, with half ties and equal row weight."""
    n, slots, m = scores.shape
    order = np.argsort(scores, axis=1, kind="stable")
    sorted_y = np.take_along_axis(y[:, :, None], order, axis=1)
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    not_tie = sorted_scores[:, 1:] != sorted_scores[:, :-1]
    rank = np.arange(slots)[None, :, None]
    end = np.ones((n, 1, m), dtype=bool)
    bottom = np.maximum.accumulate(
        rank * np.concatenate([end, not_tie], axis=1), axis=1
    )
    limits = np.where(np.concatenate([not_tie, end], axis=1), rank, slots)
    top = np.minimum.accumulate(limits[:, ::-1], axis=1)[:, ::-1]
    k = y.sum(axis=1, keepdims=True)
    assert np.all((k > 0) & (k < slots))
    answer = (((bottom + top) * sorted_y).sum(1) - k * (k - 1)) / (2 * k * (slots - k))
    assert np.all((answer >= 0) & (answer <= 1))
    return answer
