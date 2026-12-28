"""Exact blockwise coordination of option orders, by multiplying integer polynomials."""

from collections import Counter
from fractions import Fraction as Q
from math import gcd, lcm
from hashlib import sha256
import numpy as np

import binary_law as law
import direct_orders
import keyfree
import three_draws


def block(x, w):
    # Shift supports to a common exponent, then average both branches before multiplying blocks.
    high, low = zip(*w, strict=True)
    u, v = law.offset_law(x, high), law.offset_law(x, low)
    start = min(u[0], v[0])
    p = [0] * (max(z[0] + len(z[1]) for z in (u, v)) - start)
    d = lcm(u[2], v[2])
    for rec, mult in ((u, 2), (v, 1)):
        factor = d // rec[2] * mult
        for i, coef in enumerate(rec[1], rec[0] - start):
            p[i] += int(coef) * factor
    assert sum(p) == 3 * d and p[0] and p[-1]
    g = gcd(*p)
    return start, tuple(t // g for t in p)


def sum_law(x, w, size, ks, expected):
    if size == 1:
        # Each unit has a separate coin. Its unconditional distribution is uniform.
        z = law.offset_law(x)
        assert z[3] == expected
        return law.tails(z, ks)
    factors = Counter()
    off = 0
    for i in range(0, len(x), size):
        j = i + size
        shift, k = block(x[i:j], w[i:j])
        off += shift
        if len(k) > 1:
            factors[k] += 1
    f = law.multiply([(list(k), n) for k, n in factors.items()])
    total = int(sum(f))
    assert (
        total > 0
        and Q(sum((off + j) * int(c) for j, c in enumerate(f)), total) == expected
    )
    return law.tails((off, f, total), ks)


def verify(x, w, ks):
    u, v = zip(*w, strict=True)
    h = law.tails(law.offset_law(x, u), ks)
    t = law.tails(law.offset_law(x, v), ks)
    return h, t


def union(values):
    return max(Q(0), sum(values) + 1 - len(values)), min(values)


def results(task, ids, target, hit, ans, sizes):
    tickets = [sha256(f"three-draws-block/{task}/{i}".encode()).digest() for i in ids]
    n = len(tickets)
    assert len(set(tickets)) == n == len(sizes)
    ix = sorted(range(n), key=tickets.__getitem__)
    x = np.split(hit.astype("i8"), np.cumsum(sizes)[:-1])
    choices = np.split(ans[:, target], np.cumsum(sizes)[:-1])
    rows = [x[i] for i in ix]
    m = hit.shape[1]
    den = lcm(*map(len, rows))
    mean = sum(row.sum(0) * (den // len(row)) for row in rows)
    levels = [keyfree.frequencies(choices[j]) for j in ix]
    cuts = [1, (n + 99) // 100, (n + 49) // 50]
    by = {}
    for tag, w in [
        ("frequency", [direct_orders.distributions(v) for v in levels]),
        ("three", [three_draws.weights(choices[j]) for j in ix]),
    ]:
        for pair in w:
            direct_orders.checked_weight(pair)
        laws = {}
        for j in range(m):
            if j == target:
                continue
            s = [r[:, target] - r[:, j] for r in rows]
            mu = Q(int(mean[target] - mean[j]), den)
            for b in sorted(set([1, 8, 32, 128, 512, n])):
                p = sum_law(s, w, b, cuts, mu)
                laws.setdefault(str(b), []).append(p)
            h, t = verify(s, w, cuts)
            for k in range(len(cuts)):
                assert laws[str(n)][-1][k] == (2 * h[k] + t[k]) / 3
            laws.setdefault("high", []).append(h)
            laws.setdefault("low", []).append(t)
        out = {
            b: [law.interval(*union(p)) for p in zip(*r, strict=True)]
            for b, r in laws.items()
        }
        top = []
        for prob in (laws["high"], laws["low"]):
            top.append([union(p) for p in zip(*prob, strict=True)])
        out["full_conditional"] = [
            law.interval(*[(2 * a + b) / 3 for a, b in zip(u, v, strict=True)])
            for u, v in zip(*top, strict=True)
        ]
        by[tag] = out
    assert by["three"]["1"] == by["frequency"]["1"]
    return dict(
        n=n,
        thresholds=cuts,
        permutation=sha256(b"".join(tickets[i] for i in ix)).hexdigest(),
        rules=by,
    )
