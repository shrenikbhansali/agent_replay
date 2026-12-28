"""Tail bounds for sums of finite integer-valued variables with fixed marginals.

A row is a list of *equally likely* score differences, one per assignment.
Every algorithm permits different numbers of options on different rows.
All calculations preceding rendering use integers or exact fractions.
"""

from collections import Counter
from fractions import Fraction as Q
from functools import reduce
from math import gcd, lcm


def compact(m):
    """Divide common masses out of a histogram."""
    g = reduce(gcd, m.values())
    assert g > 0 and all(x > 0 for x in m.values())
    return m if g == 1 else {v: x // g for v, x in m.items()}


def mass(m):
    return sum(m.values())


def total(m):
    return sum(k * n for k, n in m.items())


def expectation(m):
    return Q(total(m), mass(m))


def shared(rows):
    """One random number controls the index in each of the given lists."""
    whole = lcm(*(len(x) for x in rows))
    delta = Counter()
    initial = 0
    for x in rows:
        assert x
        initial += x[0]
        step = whole // len(x)
        for j in range(1, len(x)):
            if x[j] != x[j - 1]:
                delta[j * step] += x[j] - x[j - 1]
    out = Counter()
    s = initial
    prev = 0
    for t in sorted(delta):
        out[s] += t - prev
        s += delta[t]
        prev = t
    out[s] += whole - prev
    assert mass(out) == whole and total(out) == sum(
        sum(x) * (whole // len(x)) for x in rows
    )
    return compact(out)


def merge(a, b):
    """Independent sums."""
    out = Counter()
    for i, u in a.items():
        for j, v in b.items():
            out[i + j] += u * v
    return out


def block_draw(rows, labels):
    """Independent across groups, identical uniform number inside a group."""
    groups = {}
    for x, k in zip(rows, labels, strict=True):
        groups.setdefault(k, []).append(x)
    m = reduce(merge, (shared(g) for g in groups.values()), {0: 1})
    assert expectation(m) == sum(Q(sum(x), len(x)) for x in rows)
    return compact(m)


def chance(m, threshold):
    return Q(sum(n for x, n in m.items() if x >= threshold), mass(m))


def upper(rows, threshold):
    """Largest p where the sum of top p integrals is at least p*threshold.

    The derivative of that difference is a nonincreasing step function.
    Exact even if the root is inside an atom or follows a flat interval.
    """
    delta = Counter()
    slope = -threshold
    for row in rows:
        bins = Counter(row)
        previous = max(row)
        slope += previous
        n = 0
        for x in sorted(bins, reverse=True):
            if x != previous:
                delta[Q(n, len(row))] += x - previous
            previous = x
            n += bins[x]
    area = start = Q(0)
    for q in [*sorted(delta), Q(1)]:
        next_area = area + slope * (q - start)
        if next_area < 0:
            assert slope < 0
            return start - area / slope
        slope += delta[q]
        start, area = q, next_area
    return Q(1)


def split(row, whole, event):
    count = Counter(row)
    assert whole % len(row) == 0
    high, low = {}, {}
    keep = event
    for x in sorted(count, reverse=True):
        n = count[x] * (whole // len(row))
        take = min(n, keep)
        if take:
            high[x] = take
        if take < n:
            low[x] = n - take
        keep -= take
        assert high.get(x, 0) + low.get(x, 0) == n
    assert keep == 0 and mass(low) == whole - event
    return high, low


def opposite(a, b):
    """Prior partial sum ascending, next row descending.

    Returns a transport table. Sample the next row conditional on the
    partial sum using the integer masses of its outgoing edges.
    """
    assert mass(a) == mass(b)
    cap = b.copy()
    edges = Counter()
    out = Counter()
    for s in sorted(a):
        n = a[s]
        while n:
            x = max(cap)
            w = min(n, cap[x])
            n -= w
            cap[x] -= w
            if not cap[x]:
                del cap[x]
            edges[s, x] += w
            out[s + x] += w
    assert not cap
    assert max(out) - min(out) <= max(max(a) - min(a), max(b) - min(b))
    return out, edges


def rounding(weights, den):
    """One uniform offset, with cumulative intervals of the specified widths.

    Certify the inclusion probabilities and constant count by summing the
    interval lengths. Sample by marking offset + k*den for integer k.
    """
    assert den > 0 and all(0 <= x <= den for x in weights)
    assert sum(weights) % den == 0
    return sum(weights) // den


def sample(weights, den, offset):
    """A deterministic realization of the dependent rounding operation."""
    k = rounding(weights, den)
    assert 0 <= offset < den
    chosen = []
    t = offset
    a = 0
    for i, w in enumerate(weights):
        if a <= t < a + w:
            chosen.append(i)
            t += den
        a += w
    assert t >= a and len(chosen) == k
    return chosen


def construction(rows, threshold, p):
    """Check a sufficient certificate for a tight upper bound.

    On an interior solution the top tails must sum to the threshold exactly.
    Reserve all adjacent binary rows. Couple the other rows in opposite order.
    Offset each realized residual by modifying the binary probabilities. If
    insufficient slack remains we make no claim of sharpness.
    """
    assert 0 <= p <= 1 and p == upper(rows, threshold)
    whole = lcm(p.denominator, *(len(x) for x in rows))
    n = (whole * p.numerator) // p.denominator
    if n == 0:
        assert sum(map(max, rows)) < threshold
        return dict(attained=True, kind="impossible")
    tails, rest = zip(*(split(x, whole, n) for x in rows), strict=True)
    if n < whole:
        assert sum(map(max, rest)) < threshold
    moments = sum(map(total, tails))
    assert moments >= n * threshold and (n == whole or moments == n * threshold)
    goal = (moments + n - 1) // n
    added = goal * n - moments
    if added:
        assert 0 < added < n and goal - 1 >= threshold
        tails = (*tails, {1: added, 0: n - added})
    # An auxiliary Bernoulli makes the mean an integer for p=1.
    base = 0
    binary = []
    partial = {0: n}
    for b in tails:
        lo, hi = min(b), max(b)
        if lo == hi:
            base += lo
        elif hi == lo + 1:
            base += lo
            binary.append(b[hi])
        else:
            after, flow = opposite(partial, b)
            left, right, check = Counter(), Counter(), Counter()
            for (u, v), w in flow.items():
                assert w > 0
                left[u] += w
                right[v] += w
                check[u + v] += w
            assert left == partial and right == b and check == after
            partial = after
    sizes = [min(h, n - h) for h in binary]
    slack = sum(sizes)
    mean = sum(binary)
    assert (goal - base) * n == total(partial) + mean
    residuals = {s: (goal - base - s) * n - mean for s in partial}
    need = max(abs(w) for w in residuals.values())
    result = dict(
        kind="tail_balance",
        target=goal,
        residual_range=[min(partial), max(partial)],
        spare=len(binary),
        slack=float(Q(slack, n)),
        needed=float(Q(need, n)),
        auxiliary=bool(added),
        attained=bool(slack >= need),
    )
    if slack < need:
        return result
    if not slack:
        assert len(partial) == 1 and not binary
        return result
    marginals = [0] * len(binary)
    for s, w in partial.items():
        d = residuals[s]
        weights = [h * slack + y * d for h, y in zip(binary, sizes, strict=True)]
        count = rounding(weights, n * slack)
        assert count + s + base == goal
        for j, t in enumerate(weights):
            marginals[j] += w * t
    assert all(v == h * n * slack for v, h in zip(marginals, binary, strict=True))
    return result


def envelope(rows, threshold=1):
    assert rows and all(rows) and all(type(x) == int for row in rows for x in row)
    pair = []
    for data, target in [
        (rows, threshold),
        ([[-v for v in row] for row in rows], 1 - threshold),
    ]:
        p = upper(data, target)
        witness = construction(data, target, p)
        common = chance(shared([sorted(row) for row in data]), target)
        assert common <= p
        pair.append((p, witness, common))
    (hi, hit, c), (q, miss, d) = pair
    assert c == 1 - d and 1 - q <= hi
    return 1 - q, hi, c, miss, hit
