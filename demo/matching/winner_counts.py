"""Turn a sharp single-rival certificate into one or two integer quota tables.

A schedule has one file per column. Each schedule uses rational mass per file.
Rows in distinct schedules may individually exceed their option budgets. The
combined distribution must respect every option budget exactly or undershoot it.
"""

from fractions import Fraction as Q
from math import lcm

import numpy as np


def boundary(tables, a, p):
    values = []
    for row in tables:
        x = np.sort(row[:, a])[::-1]
        j = p * len(row)
        values.append(int(x[j.numerator // j.denominator]))
    return np.array(values)


def optimize(v, a, b, k, p, cut):
    """Among surplus-maximizing tails favor the smallest gap to another rival."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack

    others = [i for i in range(v[0].shape[1]) if i not in (a, b)]
    sizes = np.array(list(map(len, v)))
    mat = np.vstack(v)
    c = np.repeat(cut, sizes)
    n, m = len(sizes), len(mat)
    full = np.repeat(1.0 / sizes, sizes)
    row = csr_matrix(
        (np.ones(m), (np.repeat(np.arange(n), sizes), np.arange(m))), shape=(n, m)
    )
    eq = hstack([row, np.zeros((n, 1))], format="csr")
    ineq = csr_matrix(np.column_stack((-mat[:, others].T, np.ones(len(others)))))
    cap = full * (mat[:, a] >= c)
    bottom = full * (mat[:, a] > c)
    z = linprog(
        np.r_[np.zeros(m), -1.0],
        A_ub=ineq,
        b_ub=np.zeros(len(others)),
        A_eq=eq,
        b_eq=np.full(n, float(p)),
        bounds=np.column_stack((np.r_[bottom, -10 * n], np.r_[cap, 10 * n])),
        method="highs",
    )
    assert z.success, z.message
    return np.split(z.x[:-1], np.cumsum(sizes)[:-1]), z.x[-1] / float(p) - k


def rounded(alloc, m, n, L):
    cap = L // m
    assert L == m * cap
    q = alloc * L
    f = np.floor(q + 1e-8).astype(np.int64)
    assert np.all(f >= 0) and np.all(f <= cap)
    more = n - sum(f)
    assert 0 <= more <= m
    room = np.flatnonzero(f < cap)
    use = room[np.argsort((f - q)[room], kind="stable")[:more]]
    f[use] += 1
    assert sum(f) == n and np.all(f <= cap)
    return f


def choose(v, counts, cut, leader, r, h):
    """Move r surplus decisions out of the smaller design. Restore h-r in the other."""
    options = []
    for i, row in enumerate(v):
        val = row[:, leader] - cut[i]
        better = np.flatnonzero(val == 1)
        same = np.flatnonzero(val == 0)
        for j in better:
            if counts[0][i][j] < r:
                continue
            for t in same:
                if counts[1][i][t] >= h - r:
                    options.append((int(abs(row[j] - row[t]).sum()), i, int(j), int(t)))
    if not options:
        return False
    _, i, j, t = min(options)
    counts[0][i][j] -= r
    counts[0][i][t] += r
    counts[1][i][j] += h - r
    counts[1][i][t] -= h - r
    return True


def enroll(v, leader, target, k, p, scales=(1, 2, 3, 4, 6, 8)):
    assert 0 < p < 1 and leader != target
    length = lcm(*map(len, v))
    cut = boundary(v, leader, p)
    high = sum(
        Q(int(np.maximum(row[:, leader] - c, 0).sum()), len(row))
        for c, row in zip(cut, v, strict=True)
    )
    slope = k - int(cut.sum())
    assert slope > 0 and high / slope == p
    alloc, opt = optimize(v, leader, target, k, p, cut)
    for scale in scales:
        L = length * scale
        x = p * L
        h = x.denominator
        n, r = divmod(x.numerator, h)
        sizes = [n, n + 1] if r else [n]
        weights = [h - r, r] if r else [1]
        counts = [[rounded(y, len(y), s, L) for y in alloc] for s in sizes]

        def deviation(q, s):
            return int(
                sum(f @ row[:, leader] for row, f in zip(v, q, strict=True)) - s * k
            )

        excess = [deviation(z, s) for z, s in zip(counts, sizes, strict=True)]
        assert (
            excess[0] * h == r * slope
            and sum(u * w for u, w in zip(excess, weights, strict=True)) == 0
        )
        if r and not choose(v, counts, cut, leader, excess[0], slope):
            continue
        assert all(deviation(z, s) == 0 for z, s in zip(counts, sizes, strict=True))
        for j, row in enumerate(v):
            used = sum(qq[j] * w for qq, w in zip(counts, weights, strict=True))
            assert np.all(used * len(row) <= L * h) and np.all(used >= 0)
        out = []
        for w, s, z in zip(weights, sizes, counts, strict=True):
            totals = sum(row.T @ f for row, f in zip(v, z, strict=True))
            spare = float(np.delete(totals, [leader, target]).min() / s) - k
            out.append(
                dict(
                    columns=s, weight=str(Q(w, L * h)), counts=z, spare=round(spare, 6)
                )
            )
        return out, round(opt, 6)
    raise ValueError("No one-row balancing transfer")
