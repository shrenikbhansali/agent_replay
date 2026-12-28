"""Exact file probabilities for binary score tables with a common choice per item."""

from score_columns import signed
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import gcd, lcm

import numpy as np


def decimal(x):
    with localcontext() as c:
        c.prec = 21
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def interval(low, high=None, scale=10**15):
    high = low if high is None else high
    assert 0 <= low <= high <= 1
    return [int(low * scale), -((-high * scale) // 1)]


def multiply(factors, *, fast=True):
    size = sum(n * (len(v) - 1) for v, n in factors)
    if fast and size > 128:
        try:
            from flint import fmpz_poly
        except ImportError:
            pass
        else:
            from heapq import heappush, heappop

            heap = []
            for i, (v, n) in enumerate(factors):
                poly = fmpz_poly(v) ** n
                heappush(heap, (len(poly), i, poly))
            i = len(heap)
            while len(heap) > 1:
                a, b = heappop(heap)[2], heappop(heap)[2]
                y = a * b
                heappush(heap, (len(y), i, y))
                i += 1
            return np.array(list(map(int, heap[0][2])), dtype=object)

    p = np.ones(1, dtype=object)
    for block, n in factors:
        kernel = np.array(block, dtype=object)
        for _ in range(n):
            p = np.convolve(p, kernel)
    return p


def offset_law(rows, weights=None):
    """Multiply ternary generating polynomials, skipping point masses."""
    factors = []
    offset = 0
    mass = 1
    mu = Q(0)
    var = Q(0)
    # Combine repeated laws. Degree is twice the number of nondeterministic rows at most.
    freq = Counter()
    for i, row in enumerate(rows):
        if weights is None:
            w = np.bincount(row + 1, minlength=3)
        else:
            # At most 120 choices, weights of at most 360.
            w = np.bincount(row + 1, weights=weights[i], minlength=3)
            assert w.max() < 2**40 and (w.astype(np.int64) == w).all()
        a, b, c = map(int, w)
        assert min(a, b, c) >= 0 and a + b + c > 0
        g = gcd(a, b, c)
        freq[a // g, b // g, c // g] += 1
    for (a, b, c), n in freq.items():
        h = a + b + c
        z = Q(c - a, h)
        mu += n * z
        var += n * (Q(a + c, h) - z * z)
        if (a > 0) + (b > 0) + (c > 0) == 1:
            offset += n * (c - a)
            assert h == 1
            continue
        block = [a, b, c]
        if c == 0:
            block.pop()
        if a == 0:
            block.pop(0)
        else:
            offset -= n
        mass *= h**n
        factors.append((block, n))
    p = multiply(factors)
    # Compute means again from counts in the complete polynomial.
    assert p.dtype == object and sum(p) == mass
    assert (
        sum((i + offset) * v for i, v in enumerate(p)) * mu.denominator
        == mu.numerator * mass
    )
    return int(offset), p, mass, mu, var


def tails(law, ks):
    start, p, mass = law[:3]
    return [Q(sum(p[max(0, k - start) :]), mass) for k in ks]


def band(law, m, actual):
    offset, p, mass, mu, _ = law

    def endpoint(poly):
        prior = 0
        for i, x in enumerate(poly):
            if (x + prior) * 40 * m > mass:
                return i, prior
            prior += x
        raise ValueError("invalid polynomial")

    lo, n = endpoint(p)
    hi, t = endpoint(p[::-1])
    a = offset + lo
    b = offset + len(p) - 1 - hi
    assert (n + t) * 20 * m <= mass and a <= b and p[actual - offset] > 0
    return dict(
        lo=a,
        hi=b,
        mean=str(mu),
        original=int(actual),
        flag=not bool(a <= actual <= b),
        size=interval(Q(n + t, mass)),
    )


def split(z):
    """Ties exchangeable. Use the upper two thirds with a shared Bernoulli choice."""
    n = len(z)
    j = n // 3
    c = np.partition(z, j)[j]
    g = z > c
    ties = z == c
    high = int(g.sum())
    same = int(ties.sum())
    take = 2 * n - 3 * high
    assert 0 < take <= 3 * same
    a = np.where(g, 3 * same, np.where(ties, take, 0))
    b = 3 * same - a
    assert int(a.sum()) == 2 * n * same and int(b.sum()) == n * same
    return a, b


def shared(rows, ks, b, a):
    # One global quantile. Only the union of the per-row breakpoints matters.
    rows = signed(rows)
    sizes = sorted(set(map(len, rows)))
    L = lcm(*sizes)
    assert 0 < L <= 120
    totals = np.zeros((L, rows[0].shape[1]), np.int64)
    for v in rows:
        assert L % len(v) == 0
        totals += np.repeat(v, L // len(v), axis=0)
    best = totals.max(1)
    ties = (totals == best[:, None]).sum(1) > 1
    counts = np.bincount(totals[~ties].argmax(1), minlength=totals.shape[1])
    assert counts.sum() + ties.sum() == L
    all_gaps = totals[:, b] - np.delete(totals, b, axis=1).max(1)
    return dict(
        den=L,
        winners=counts.tolist(),
        tie=int(ties.sum()),
        pair=int((totals[:, b] > totals[:, a]).sum()),
        target=[int((all_gaps >= k).sum()) for k in ks],
        mean=[str(Q(int(v), L)) for v in totals.sum(0)],
    )


def product(rows, ks, b, a, weights):
    rows = signed(rows)
    mu = {}
    var = {}
    series = []
    for j in range(rows[0].shape[1]):
        if j == b:
            continue
        v = offset_law([x[:, b] - x[:, j] for x in rows], weights)
        series.append(tails(v, ks))
        mu[str(j)] = str(v[3])
        var[str(j)] = str(v[4])
        if j == a:
            direct = series[-1]
    summary = []
    for h, k in enumerate(ks):
        xs = [x[h] for x in series]
        low = max(Q(0), sum(xs) - len(xs) + 1)
        high = min(xs)
        assert low <= high <= direct[h]
        summary.append((low, high, direct[h]))
    return dict(mean=mu, variance=var), summary


def one_coin(rows, b, a, ks, rule, confidence=None):
    rows = signed(rows)
    if rule == "grade":
        stat = [x[:, b] for x in rows]
    elif rule == "margin":
        assert confidence is not None
        stat = [x[:, b] for x in confidence]
    else:
        assert rule == "pair"
        stat = [x[:, b] - x[:, a] for x in rows]
    h, low_weights = zip(*(split(z) for z in stat), strict=True)
    high, pro = product(rows, ks, b, a, h)
    low, con = product(rows, ks, b, a, low_weights)
    results = []
    for k, x, y in zip(ks, pro, con, strict=True):
        left, right, t = [(2 * z + w) / 3 for z, w in zip(x, y, strict=True)]
        assert 0 <= left <= right <= t <= 1
        if rule == "grade":
            assert x[0] >= y[0] and x[1] >= y[1] and x[2] >= y[2]
        results.append(
            dict(
                k=k,
                majority="yes"
                if left > Q(1, 2)
                else "no"
                if right <= Q(1, 2)
                else "open",
                lower=decimal(left),
                upper=decimal(right),
                all=interval(left, right),
                pair=decimal(t),
                high=interval(*x[:2]),
                low=interval(*y[:2]),
            )
        )
    return dict(high=high, low=low, tests=results)


def information(rows, b, stats):
    """Target-only conditional uplift. Verify the within-stratum formula separately."""
    rows = signed(rows)
    p = Q(2, 3)
    extra = {}
    capacity = {}
    m = len(rows[0][0])
    for j in range(m):
        if j == b:
            continue
        terms = Counter()
        for a in rows:
            t = a[:, b]
            c = a[:, j]
            terms[len(a), int(t.sum()), int(c.sum()), int(t @ c)] += 1
        old = Q(0)
        high = Q(0)
        own = Q(0)
        noise = Q(0)
        corner = Q(0)
        for (n, h, s, i), count in terms.items():
            q = Q(h, n)
            lose = Q(i - s, n - h) if n > h else Q(0)
            win = Q(h - i, h) if h else Q(0)
            assert -1 <= lose <= 0 <= win <= 1
            assert q * win + (1 - q) * lose == Q(h - s, n)
            partial = min(p, q) - p * q
            own += count * partial / p
            high += count * partial * (win - lose) / p
            old += count * Q(h - s, n)
            corner += count * (win if h else lose)
            noise += count * (q * win * (1 - win) + (1 - q) * (-lose) * (1 + lose))
        assert old + high == Q(stats["high"]["mean"][str(j)])
        assert high >= 0 and 0 <= noise
        assert old == p * Q(stats["high"]["mean"][str(j)]) + (1 - p) * Q(
            stats["low"]["mean"][str(j)]
        )
        extra[str(j)] = dict(
            relative=str(high),
            base=str(old),
            limit_at_zero=str(corner),
            noise=str(noise),
        )
        capacity[str(j)] = str(own)
    assert len(set(capacity.values())) == 1
    return dict(own_gain=str(own), advantages=extra)


def independent(rows, ks, a, b):
    rows = signed(rows)
    m = rows[0].shape[1]
    bands = []
    may = Q(0)
    ties = Q(0)
    upper = Q(0)
    worst = Q(0)
    pair = {}
    for j in range(m):
        r = offset_law([x[:, j] for x in rows])
        bands.append(band(r, m, sum(int(x[0, j]) for x in rows)))
        if j == a:
            continue
        gap = offset_law([x[:, j] - x[:, a] for x in rows])
        weak, strict = tails(gap, [0, 1])
        pair[str(j)] = dict(
            nonloss=decimal(weak), strict=decimal(strict), var=str(gap[4])
        )
        may += weak
        worst = max(worst, weak)
        ties += strict
        if j == b:
            direct = strict
        else:
            upper += strict
    capture = max(Q(0), direct - upper)
    lower = max(Q(0), 1 - may)
    return dict(
        bands=bands,
        individual=pair,
        strict_bound=interval(min(Q(1), ties)),
        first_lower=decimal(lower),
        mean_leader_first=interval(lower, 1 - worst),
        second_first=interval(capture, direct),
        passing_gap=bands[a]["lo"]
        - max(x["hi"] for j, x in enumerate(bands) if j != a),
    )


def analyze(rows, confidence):
    rows = signed(rows)
    assert rows and all(
        s.dtype == np.int64 and s.min() >= 0 and s.max() <= 1 for s in rows
    )
    assert all(
        v.shape == s.shape and np.isfinite(v).all() and v.min() >= 0
        for s, v in zip(rows, confidence, strict=True)
    )
    L = lcm(*map(len, rows))
    assert L <= 120
    totals = sum(v.sum(0) * (L // len(v)) for v in rows)
    order = np.argsort(-totals, kind="stable")
    a, b = map(int, order[:2])
    ks = [1, (len(rows) + 99) // 100]
    primary = shared(rows, ks, b, a)
    assert primary["mean"] == [str(Q(int(t), L)) for t in totals]
    ind = independent(rows, ks, a, b)
    assert [row["mean"] for row in ind["bands"]] == primary["mean"]
    results = {}
    for rule in ("grade", "margin", "pair"):
        r = one_coin(rows, b, a, ks, rule, confidence)
        for j in range(len(order)):
            if j == b:
                continue
            assert 2 * Q(r["high"]["mean"][str(j)]) + Q(r["low"]["mean"][str(j)]) == Q(
                3 * int(totals[b] - totals[j]), L
            )
        results[rule] = r
    info = information(rows, b, results["grade"])
    return dict(
        items=len(rows),
        support=sum(map(len, rows)),
        leader=a,
        runner=b,
        order=order.tolist(),
        top_ties=[int((totals == totals[k]).sum()) for k in (a, b)],
        shared=primary,
        independent=ind,
        coin=results,
        formula=info,
    )
