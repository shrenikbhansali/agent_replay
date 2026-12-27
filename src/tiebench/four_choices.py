"""What per-item grade records with two sets of source marginals lose.

All tables use [slot of primary, presentation, question] and 1 for choosing
the primary. The proposal grades are fixed by question. Payoffs below use
integer sums, in units of half a correct answer across all requests.
"""

from __future__ import annotations
from itertools import product
import math

import numpy as np


def validate(x, y, c):
    assert x.ndim == 1 and y.shape == x.shape and c.shape == (2, 2, len(x))
    assert all(np.isin(z, [0, 1]).all() for z in (x, y, c))


def record(x, y, c):
    validate(x, y, c)
    grades = np.where(c, x, y)
    return np.concatenate((grades.reshape(4, len(x)), c.sum(0), c.sum(1))).astype(int)


def orientation(c):
    # +1 for the main diagonal, -1 for the other, zero otherwise.
    diag = np.array([[1, 0], [0, 1]])[:, :, None]
    return np.all(c == diag, axis=(0, 1)).astype(int) - np.all(c == 1 - diag, axis=(0, 1))


def catalog():
    by = {}
    for a, b in product((0, 1), repeat=2):
        for z in product((0, 1), repeat=4):
            c = np.array(z).reshape(2, 2, 1)
            key = (a, b, *record(np.array([a]), np.array([b]), c)[:, 0])
            by.setdefault(key, []).append(z)
    for key, tables in by.items():
        assert 1 <= len(tables) <= 2
        if len(tables) > 1:
            assert key[0] == key[1] and tables == [(0, 1, 1, 0), (1, 0, 0, 1)]
    return by


OPTIONS = catalog()


def recover(x, y, log, bit):
    """Decode choice tables using only the log and a bit (or common hypothesis)."""
    n = len(x)
    assert x.shape == y.shape == (n,) and log.shape == (8, n)
    b = np.broadcast_to(bit, (n,))
    assert np.isin(b, [0, 1]).all()
    pred = []
    for j in range(n):
        vals = OPTIONS[(x[j], y[j], *log[:, j])]
        pred.append(vals[int(b[j]) if len(vals) == 2 else 0])
    return np.array(pred, int).reshape(n, 2, 2).transpose(1, 2, 0)


def diff(c):
    d = c.astype(int)
    return d[:, 0] - d[:, 1]


def payoff(x, y, z, c, q):
    validate(x, y, c)
    validate(z, y, q)
    gains = np.where(q, z, y).astype(int) - np.where(c, x, y)
    exact = diff(gains)
    hold = diff(c) * (z.astype(int) - x)
    np.testing.assert_array_equal(exact - hold, (diff(q) - diff(c)) * (z.astype(int) - y))
    return exact, hold


def fixed_positive(weights, k):
    """Bounds with exactly k positive signs, in units of signed weight."""
    w = np.sort(np.asarray(weights, int))
    assert w.ndim == 1 and 0 <= k <= len(w)
    return np.array([2 * w[:k].sum() - w.sum(), w.sum() - 2 * w[: len(w) - k].sum()], int)


def entropy(n):
    assert n >= 1
    return dict(bits=int((n - 1).bit_length()), log2=float(math.log2(n)))


def retained(x, y, z, c):
    """Sharp bounds for the fixed-choice target. Also count compatible histories."""
    _, keep = payoff(x, y, z, c, c)
    h = orientation(c)
    log = record(x, y, c)
    np.testing.assert_array_equal(recover(x, y, log, h > 0), c)
    amb = (h != 0) & (x == y)
    assert np.array_equal(amb, (x == y) & (log[4:] == 1).all(0))
    base = keep[:, ~amb].sum(1)
    full = keep.sum(1)
    w = z.astype(int) - x
    r = int(amb.sum())
    k = int((h[amb] > 0).sum())
    np.testing.assert_array_equal(full - base, np.array([1, -1]) * int(w[amb] @ h[amb]))
    weight = np.abs(w[amb]).sum()
    free = np.array([-weight, weight])
    cap = fixed_positive(w[amb], k)
    graded = np.zeros(2, dtype=int)
    count = 1
    for grade in (0, 1):
        take = amb & (x == grade)
        m = int((h[take] > 0).sum())
        count *= math.comb(int(take.sum()), m)
        graded += fixed_positive(w[take], m)
    bounds = {}
    earlier = None
    for label, p, n in (
        ("marginal", free, 1 << r),
        ("joint", cap, math.comb(r, k)),
        ("joint_by_grade", graded, count),
    ):
        both = base[:, None] + np.stack((p, -p[::-1]))
        assert np.all(both[:, 0] <= full) and np.all(both[:, 1] >= full)
        if earlier is not None:
            assert np.all(earlier[:, 0] <= both[:, 0]) and np.all(earlier[:, 1] >= both[:, 1])
        earlier = both
        bounds[label] = dict(
            low=both[:, 0].tolist(),
            high=both[:, 1].tolist(),
            identified=((both[:, 0] > 0) | (both[:, 1] < 0)).tolist(),
            **entropy(n),
        )
    return dict(
        n=len(x),
        ambiguous=r,
        both_fail=int((amb & (x == 0)).sum()),
        positive=k,
        full=full.tolist(),
        bounds=bounds,
    )


def match(x, y, a, b):
    """This function cannot use replacement labels or new reader outputs."""
    r = record(x, y, a)
    s = record(x, y, b)
    same = (r == s).all(0)
    identical = (a == b).all((0, 1))
    f, g = orientation(a), orientation(b)
    pos = (f == 1) & (g == -1) & (x == y)
    neg = (f == -1) & (g == 1) & (x == y)
    assert np.array_equal(same, identical | pos | neg)
    assert not ((pos | neg) & identical).any()
    assert np.all((a[0] == a[1])[:, same] == (b[0] == b[1])[:, same])
    assert np.all((a[:, 0] == a[:, 1])[:, same] == (b[:, 0] == b[:, 1])[:, same])
    return dict(matched=same, opposed=pos | neg, positive=pos, negative=neg)


def tracking(x, y, z, a, b, v, w):
    """v,w are the new choice tables. Values require all eight choices, not average matching."""
    d = match(x, y, a, b)
    keep = ((a == v) & (b == w)).all((0, 1))
    flip = ((a != v) & (b != w)).all((0, 1))
    e, f = payoff(x, y, z, a, v)[0], payoff(x, y, z, b, w)[0]
    opposite = e * f < 0
    # On a matched question, opposite nonzero effects require opposite switches
    # or a pre-existing difference between the answers in the two formats.
    d.update(
        matched00=d["matched"] & (x == 0) & (y == 0),
        opposed00=d["opposed"] & (x == 0) & (y == 0),
        opposed11=d["opposed"] & (x == 1) & (y == 1),
        new_conflict=d["opposed"] & (z != y),
        repair=d["opposed"] & (x == 0) & (z == 1),
        regress=d["opposed"] & (x == 1) & (z == 0),
    )
    fields = {}
    for label, mask in d.items():
        fields[label] = dict(
            mask=mask,
            kept=mask & keep,
            flipped=mask & flip,
            other=mask & ~(keep | flip),
            opposite_0=mask & opposite[0],
            opposite_1=mask & opposite[1],
        )
    return fields


def risk(u, v):
    """Operating on identical information, with adversarial choice of history."""
    return float(abs(u * v) / (abs(u) + abs(v))) if u * v < 0 else 0.0
