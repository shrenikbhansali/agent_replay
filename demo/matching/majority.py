"""Sufficient and necessary checks for a strict win more often than not.

Counts are integer decision units. A witness uses 1/T mass per file and
leaves the unused marginal capacity for independent residual completion.
"""

from fractions import Fraction as Q
from math import gcd, lcm
from hashlib import sha256

import numpy as np

from balanced_files import columns
import dependence as d
from uniform_bound import integral


def mix(v, w, k):
    """Round the threshold upward on the lattice of possible aggregate gaps."""
    assert min(w) >= 0 and sum(w) > 0
    x = [(a @ np.array(w, dtype=np.int64)).tolist() for a in v]
    offset = sum(row[0] for row in x)
    step = gcd(*(n - row[0] for row in x for n in row))
    if step > 1:
        k += (offset - k) % step
    return x, k


def upper(v, b):
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack

    m = v[0].shape[1]
    unit = np.eye(m, dtype=int).tolist()
    others = [j for j in range(m) if j != b]
    thresholds = np.zeros(m, dtype=int)
    top = []

    def add(w, thr):
        x, k = mix(v, w, thr)
        top.append((d.upper(x, k), sum(w), w, k))
        return k

    for j in others:
        thresholds[j] = add(unit[j], 1)
    lengths = np.array(list(map(len, v)))
    n, h = len(v), int(sum(lengths))
    A = csr_matrix(
        (np.ones(h), (np.repeat(np.arange(n), lengths), np.arange(h))), shape=(n, h)
    )
    eq = hstack([A, -np.ones((n, 1))], format="csr")
    data = np.vstack(v)
    req = csr_matrix(np.column_stack((-data[:, others].T, thresholds[others])))
    cap = np.r_[np.repeat(1 / lengths, lengths), 1.0]
    z = linprog(
        np.r_[np.zeros(h), -1.0],
        A_ub=req,
        b_ub=np.zeros(len(others)),
        A_eq=eq,
        b_eq=np.zeros(n),
        bounds=np.column_stack((np.zeros(h + 1), cap)),
        method="highs",
    )
    assert z.success, z.message
    alpha = np.zeros(m)
    alpha[others] = np.maximum(0.0, -z.ineqlin.marginals)
    if alpha.sum() > 0:
        for q in (8, 1200):
            w = integral(alpha / alpha.sum(), q)
            if sum(w) < 10**9:
                add(w, int(thresholds @ w))
    bound, _, weights, k = min(top)
    return dict(bound=str(bound), weights=weights, margin=k, minima=thresholds.tolist())


def allocations(v, b, T, n):
    """Maximize common aggregate slack on n columns and round the suggested counts."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, hstack

    sizes = np.array(list(map(len, v)))
    others = [i for i in range(v[0].shape[1]) if i != b]
    rows, h = len(sizes), int(sum(sizes))
    a = csr_matrix(
        (np.ones(h), (np.repeat(np.arange(rows), sizes), np.arange(h))), shape=(rows, h)
    )
    eq = hstack([a, np.zeros((rows, 1))], format="csr")
    mat = np.vstack(v)[:, others]
    ci = csr_matrix(np.column_stack((-mat.T, np.ones(len(others)))))
    cap = np.repeat(T // sizes, sizes)
    z = linprog(
        np.r_[np.zeros(h), -1.0],
        A_ub=ci,
        b_ub=np.zeros(len(others)),
        A_eq=eq,
        b_eq=np.full(rows, n),
        bounds=np.column_stack((np.r_[np.zeros(h), -1e12], np.r_[cap, 1e12])),
        method="highs",
    )
    assert z.success, z.message
    quota = []
    for r in np.split(z.x[:-1], np.cumsum(sizes)[:-1]):
        f = np.floor(r + 1e-7).astype(np.int64)
        room = np.flatnonzero(f < T // len(r))
        add = int(n - f.sum())
        assert 0 <= add <= len(room)
        f[room[np.argsort((f - r)[room], kind="stable")[:add]]] += 1
        assert f.sum() == n and f.min() >= 0 and f.max() * len(r) <= T
        quota.append(f)
    return quota


def check(v, target, idx, T):
    assert type(T) == int and T > 0 and idx.shape[1] * 2 > T
    n = idx.shape[1]
    s = np.zeros((n, v[0].shape[1]), dtype=np.int64)
    for x, y in zip(v, idx, strict=True):
        assert x.ndim == 2 and len(x) <= 120
        assert y.dtype == np.uint8 and int(y.max()) < len(x)
        assert int(np.bincount(y).max()) * len(x) <= T
        s += x[y]
    assert not s[:, target].any()
    gaps = np.delete(s, target, axis=1)
    assert np.all(gaps >= 1)
    return dict(
        den=T,
        files=n,
        lower=str(Q(n, T)),
        min_gap=int(gaps.min()),
        digest=sha256(idx.tobytes()).hexdigest(),
    )


def search(v, b, weight=1080):
    T = lcm(*map(len, v))
    T = T * max(1, (weight + T - 1) // T)
    n = T // 2 + 1
    count = allocations(v, b, T, n)
    m = v[0].shape[1]
    scores = sum(x.T @ f for x, f in zip(v, count, strict=True))
    others = sorted((int(scores[k]), k) for k in range(m) if k != b)
    if others[0][0] < n:
        return None, None
    for priority in [b, others[0][1], others[1][1]]:
        idx = columns(v, count, priority)
        gaps = sum(x[y] for x, y in zip(v, idx, strict=True))
        if np.all(np.delete(gaps, b, axis=1) > 0):
            return check(v, b, idx, T), idx
    return None, None


def transfer(v, target, idx, T):
    """Bound target win probability on an unchanged distribution, using new scores."""
    count = idx.shape[1]
    s = np.zeros((count, v[0].shape[1]), np.int64)
    residual = []
    for x, y in zip(v, idx, strict=True):
        assert T % len(x) == 0
        s += x[y]
        remain = T // len(x) - np.bincount(y, minlength=len(x))
        assert remain.min() >= 0 and sum(remain) == T - count
        residual.append(remain)
    wins = int(np.all(np.delete(s, target, axis=1) > 0, axis=1).sum())
    q = Q(wins, T)
    failures = []
    for j in range(s.shape[1]):
        if j == target:
            continue
        pmf = {0: 1}
        for x, f in zip(v, residual, strict=True):
            y = {}
            for r, u in zip(x[:, j], f, strict=True):
                if u > 0:
                    y[int(r)] = y.get(int(r), 0) + int(u)
            pmf = d.merge(pmf, d.compact(y))
        failures.append(1 - d.chance(pmf, 1))
    remain = Q(T - count, T)
    lo = q + remain * max(Q(0), 1 - sum(failures))
    hi = q + remain * (1 - max(failures))
    assert q <= lo <= hi <= 1
    return dict(
        wins=wins, trials=count, fixed=float(q), lower=float(lo), upper=float(hi)
    )
