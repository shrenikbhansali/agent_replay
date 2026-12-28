"""Independent direct convolution over complete units for the GPQA inputs.

This module does not use the project generating-function routines. Use the
explicit matrix of all 690,074 vectors when preserving whole questions.
"""

from fractions import Fraction as Q
from math import gcd

import numpy as np

A = 1
B = 10
RIVALS = [j for j in range(13) if j != B]
CUTS = (1, 26, 52)


def weights(rows):
    data = []
    for x in rows:
        col = x[:, B]
        n = len(x)
        level = int(sorted(col)[n // 3])
        tied = np.count_nonzero(col == level)
        extra = 2 * n - 3 * int(np.count_nonzero(col > level))
        w = np.full(n, extra, np.int64)
        w[col > level] = 3 * tied
        w[col < level] = 0
        assert 0 < extra <= 3 * tied and int(w.sum()) == 2 * n * tied
        data.append((np.ones(n, np.int64), w, 3 * tied - w))
    return data


def distribution(units, weights, branch, target, opponent):
    offset = 0
    scale = 1
    poly = np.array([1], object)
    for v, w in zip(units, weights, strict=True):
        assert v.dtype == np.int64
        dif = v[:, target] - v[:, opponent]
        z = w[branch]
        lo = int(dif.min())
        freq = np.zeros(int(dif.max()) - lo + 1, np.int64)
        assert len(z) < 400000 and 0 <= z.min() <= z.max() < 1_300_000
        np.add.at(freq, dif - lo, z)
        m = np.flatnonzero(freq)
        a, b = int(m[0]), int(m[-1])
        offset += lo + a
        if a == b:
            continue
        factor = (freq[a : b + 1] // gcd(*map(int, freq))).astype(object)
        poly = np.convolve(poly, factor)
        scale *= sum(factor)
    assert min(poly) > -1 and sum(poly) == scale
    return [Q(scale - sum(poly[: max(0, k - offset)]), scale) for k in CUTS]


def simultaneous(units, w, branch):
    success = {j: distribution(units, w, branch, B, j) for j in RIVALS}
    spoiled = sum(distribution(units, w, branch, j, A)[0] for j in RIVALS if j != A)
    vals = []
    for i, k in enumerate(CUTS):
        anchor = success[A][i]
        complement = [1 - y[i] for y in success.values()]
        low = max(Q(0), 1 - sum(complement), anchor - spoiled)
        high = 1 - max(complement)
        assert low <= high <= anchor
        vals.append((low, high))
    return vals


def interval(pair):
    q = 10**15
    lo, hi = pair
    assert 0 <= lo <= hi <= 1
    return [lo * q // 1, -(-hi * q // 1)]


def check(old, new):
    assert len(old) == len(new) and len(old) in (512, 303)
    assert all(
        x.shape == y.shape
        and x.dtype == y.dtype == np.int64
        and x.shape[1] == 13
        and np.array_equal(x[:, RIVALS], y[:, RIVALS])
        for x, y in zip(old, new, strict=True)
    )
    expected = [sum(Q(int(x[:, j].sum()), len(x)) for x in new) for j in RIVALS]
    assert RIVALS[expected.index(max(expected))] == A
    total = {str(t): {} for t in CUTS}
    shared = None
    for method, source in (("frozen", old), ("refit", new)):
        w = weights(source)
        if shared is None:
            shared = simultaneous(new, w, 0)
        hi, lo = [simultaneous(new, w, j) for j in [1, 2]]
        for k, a, b, c in zip(CUTS, shared, hi, lo, strict=True):
            coin = tuple((2 * u + v) / 3 for u, v in zip(b, c, strict=True))
            total[str(k)][method] = dict(
                independent=interval(a),
                high=interval(b),
                low=interval(c),
                coin=interval(coin),
            )
    return total
