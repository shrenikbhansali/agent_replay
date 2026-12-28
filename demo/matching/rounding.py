"""Lower bounds for common-file winners using conditional means and row ranges.

A positive result here certifies a law with the given row marginals. The lower
bounds need not be attained by conditional independence or by our other laws.
"""

from score_columns import signed
from fractions import Fraction as Q
from math import lcm
import numpy as np


def guarantee(means, ranges, k=1):
    """Return the coordinate tolerances and an order for releasing constraints.

    ranges[j] is a list of widths for coordinate j on the branch support.
    """
    d = len(means)
    assert len(ranges) == d and d > 0
    count = []
    for h, v in zip(means, ranges, strict=True):
        assert min(v, default=0) >= 0
        capacity = 0
        margin = 0
        for i, x in enumerate(sorted(map(int, v), reverse=True)[:d] + [0] * d):
            if i == d:
                break
            margin += x
            if h >= max(k, k - 1 + margin):
                capacity = i + 1
            else:
                break
        count.append(capacity)
    order = sorted(range(d), key=lambda j: count[j])
    ordered = all(count[j] >= rank for rank, j in enumerate(order, 1))
    simple = min(count) >= d
    return dict(
        tolerances=count,
        order=order,
        ordered=ordered,
        simple=simple,
        means=list(map(str, means)),
    )


def check_slow(rows, b, p, w, split=False):
    """Independent implementation for a claim at a particular p.

    An empty w specifies target-only grading (with uniform tie breaking).
    """
    rows = signed(rows)
    m = rows[0].shape[1]
    d = m - 1
    assert Q(0) < p <= 1 and (not w or (len(w) == d and min(w) >= 0 and sum(w) > 0))
    rivals = [i for i in range(m) if i != b]
    sums = [Q(0)] * d
    ranges = []
    for row in rows:
        n = len(row)
        gap = row[:, b, None] - row[:, rivals]
        values = gap @ w if w else row[:, b]
        perm = sorted(range(n), key=lambda i: -int(values[i]))
        # Use a common integer denominator n*p.denominator.
        n_yes = n * p.numerator
        size = p.denominator
        weights = [0] * n
        for j in perm:
            v = min(size, n_yes)
            weights[j] = v
            n_yes -= v
            if n_yes == 0:
                break
        support = np.array(weights) > 0
        cut = int(values[j])
        if split:
            above = values > cut
            tied = values == cut
            support = above | tied
            before = int(above.sum())
            at = int(tied.sum())
            left = n * p.numerator - before * size
            assert 0 < left <= size * at
            total = gap[above].sum(0) * (size * at) + gap[tied].sum(0) * left
            den = n * p.numerator * at
        else:
            total = gap.T @ weights
            den = n * p.numerator
        ranges.append(np.ptp(gap[support], axis=0))
        sums = [x + Q(int(y), den) for x, y in zip(sums, total, strict=True)]
    return guarantee(sums, np.stack(ranges).T)


def combine_ranges(terms, d):
    # Only the d largest ranges per coordinate can matter.
    v = np.concatenate(terms, axis=0)
    return np.sort(v, axis=0)[-d:].T


class Summary:
    """Cumulative total scores and extreme widths for all prefixes of a policy."""

    def __init__(self, blocks, w, d):
        self.d = d
        self.w = list(map(int, w))
        self.data = {}
        for n, x in blocks.items():
            t = x @ w
            ind = np.argsort(-t, axis=1, kind="stable")
            y = x[np.arange(len(x))[:, None], ind]
            # Prefix sums over all rows in the block. Avoid a full L by n array.
            sums = np.vstack((np.zeros(d, np.int64), np.cumsum(y.sum(axis=0), axis=0)))
            wid = np.maximum.accumulate(y, axis=1) - np.minimum.accumulate(y, axis=1)
            wid = np.sort(wid, axis=0)[-d:]
            self.data[n] = sums, wid

    def assess(self, p):
        f = p.numerator
        g = p.denominator
        d = self.d
        coords = [Q(0)] * d
        widths = []
        for n, (s, w) in self.data.items():
            t, r = divmod(n * f, g)
            numer = [int(v) * g for v in s[t]]
            if r:
                numer = [
                    a + r * int(u) for a, u in zip(numer, s[t + 1] - s[t], strict=True)
                ]
            coords = [a + Q(x, n * f) for a, x in zip(coords, numer, strict=True)]
            widths.append(w[:, t if r else t - 1, :])
        return guarantee(coords, combine_ranges(widths, d))


def upper(blocks, d):
    """Single-rival necessary condition optimizing each row's p-tail independently."""
    L = lcm(*blocks)
    assert L < 1000000
    curves = np.zeros((L, d), np.int64)
    for n, z in blocks.items():
        rates = np.sort(z, axis=1).sum(axis=0)[::-1]
        curves += np.repeat(rates, L // n, axis=0)
    assert not (np.diff(curves, axis=0) > 0).any()
    terms = curves - 1
    costs = np.cumsum(terms, axis=0)
    bounds = []
    for i in range(d):
        ind = np.flatnonzero(costs[:, i] < 0)
        if not len(ind):
            p = Q(1)
        else:
            j = int(ind[0])
            area = int(costs[j - 1, i]) if j else 0
            assert area >= 0
            p = Q(j, L) + Q(area, -L * int(terms[j, i]))
        bounds.append(p)
    return bounds


def rank_vectors(caps, credit):
    d = len(caps)
    priority = sorted(range(d), key=lambda i: caps[i])
    rank = np.zeros(d, dtype=np.int64)
    rank[priority] = np.arange(d, 0, -1)
    # A dominant weight sends the hardest comparison first, then the field.
    unit = np.eye(d, dtype=np.int64)
    scale = 2 * d * d * credit + 1
    w = unit[priority[0]]
    yield scale * w + rank
    yield w
    yield rank
    if d > 1:
        r = unit[priority[1]]
        yield scale * (w + r) + rank
        yield scale * (2 * w + r) + rank
        yield scale * (w + 2 * r) + rank


def best(rows, b, bits=16):
    rows = signed(rows)
    m = rows[0].shape[1]
    assert 2 <= m <= 16 and len(rows) < 20000 and all(len(row) <= 120 for row in rows)
    rivals = [i for i in range(m) if i != b]
    d = len(rivals)
    blocks = {}
    for n in set(map(len, rows)):
        y = np.stack([r for r in rows if len(r) == n]).astype(np.int64)
        assert y.min() >= 0 and y.max() <= 20
        blocks[n] = y[:, :, b, None] - y[:, :, rivals]
    caps = upper(blocks, d)
    q = min(caps)
    info = dict(id=b, rivals=rivals, pair_caps=list(map(str, caps)), upper=str(q))
    info["grade"] = check_slow(rows, b, Q(2, 3), [], split=True)
    # Compare two sufficient criteria, using exactly the same candidate laws.
    records = {"ordered": (Q(0), None), "simple": (Q(0), None)}
    if q > 0:
        for w in rank_vectors(caps, max(int(np.abs(x).max()) for x in blocks.values())):
            if all(z[0] == q for z in records.values()):
                break
            policy = Summary(blocks, w, d)
            tried = {}

            def test(p):
                if p not in tried:
                    tried[p] = policy.assess(p)
                for key, (old, _) in records.items():
                    if p > old and tried[p][key]:
                        records[key] = p, (policy.w, tried[p])
                return tried[p]

            test(q)
            for p in (Q(2, 3), Q(1, 2) + Q(1, 2**bits)):
                if q > p:
                    test(p)
            for key in ("ordered", "simple"):
                # A search for witnesses, not a monotonicity claim about other gaps.
                lo = 0
                hi = int(q * 2**bits) + 1
                for _ in range(bits + 1):
                    if hi - lo <= 1:
                        break
                    mid = (hi + lo) // 2
                    y = test(Q(mid, 2**bits))
                    if y[key]:
                        lo = mid
                    else:
                        hi = mid
    for key, (low, certificate) in records.items():
        z = dict(lower=str(low))
        if low:
            w, res = certificate
            assert low <= q and res == check_slow(rows, b, low, w) and res[key]
            z.update(weights=w, check=res)
        info[key] = z
    assert Q(info["ordered"]["lower"]) >= Q(info["simple"]["lower"])
    if info["grade"]["ordered"]:
        assert q >= Q(2, 3)
    return info
