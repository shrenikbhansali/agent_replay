"""Transfer bounds for *all* old optimizers of a positive margin.

Only the target's grades may change. All options and each local reference
distribution remain fixed. A local option may itself be a vector of independent
assignments. The caller must separately certify that the old bound is attained.
"""

from collections import Counter
from fractions import Fraction as Q
from math import prod

import numpy as np
from question_law import upper, bins
from score_columns import signed


def joint(before, after, groups, b, a):
    before, after = signed(before), signed(after)
    m = before[0].shape[1]
    if a == b or not 0 <= b < m or not 0 <= a < m:
        raise ValueError("Need distinct target and comparator")
    grouped = []
    for x, y in zip(before, after, strict=True):
        if x.shape != y.shape or not np.array_equal(
            np.delete(x, b, 1), np.delete(y, b, 1)
        ):
            raise ValueError("Only one column may change")
        grouped.append(np.column_stack([x[:, b] - x[:, a], x[:, b] - y[:, b]]))
    out = []
    for part in bins(grouped, groups):
        d = {(0, 0): 1}
        for z in part:
            single = Counter((int(g), int(t)) for g, t in z)
            r = Counter()
            for (x, y), v in d.items():
                for (h, t), n in single.items():
                    r[x + h, y + t] += v * n
            d = r
        assert sum(d.values()) == prod(len(x) for x in part)
        out.append(d)
    return out


def margin(d, f):
    out = Counter()
    for (x, y), count in d.items():
        out[f(x, y)] += count
    return out


def extreme(d, p, sign, f):
    """Fill the sign*x upper mass, most favorable first within a tie for f.

    Scale the unit's equiprobable elementary mass to denominator(p). This
    simultaneously maximizes every upper tail of f at an admissible cutoff.
    No part of this computation chooses the distribution evaluated.
    """
    remaining = p.numerator * sum(d.values())
    out = Counter()
    order = sorted(d, key=lambda z: (sign * z[0], f(*z)), reverse=True)
    for z in order:
        use = min(remaining, d[z] * p.denominator)
        if use > 0:
            out[f(*z)] += use
            remaining -= use
        if not remaining:
            break
    assert sum(out.values()) == p.numerator * sum(d.values()) and not remaining
    return out


def mean(d):
    return Q(sum(n * x for x, n in d.items()), sum(d.values()))


def guard(ds, k, leads, reference):
    """Caller has an attained upper bound for B against A at margin k."""
    assert 0 < reference < 1 and k >= 1
    old = [margin(d, lambda x, y: x) for d in ds]
    p = upper(old, k)
    if reference != p:
        raise ValueError("Old bound must match the single-rival cap")
    high = [extreme(d, p, 1, lambda x, y: x) for d in ds]
    assert sum(map(mean, high)) == k
    loss = [margin(d, lambda x, y: y) for d in ds]
    max_loss = [extreme(d, p, 1, lambda x, y: y) for d in ds]
    max_gain = [extreme(d, p, 1, lambda x, y: -y) for d in ds]
    best_low = [extreme(d, 1 - p, -1, lambda x, y: x - y) for d in ds]
    result = {}
    for l in leads:
        assert l >= 1
        raw = max(Q(0), p - upper(loss, k - l + 1))
        left = p * (1 - upper(max_loss, k - l + 1))
        right = p * upper(max_gain, l - k) + (1 - p) * upper(best_low, l)
        lower = max(raw, left)
        assert 0 <= lower <= p and lower <= right <= 1
        if sum(map(max, loss)) <= k - l:
            assert lower == raw == p
        result[str(l)] = dict(
            raw=str(raw),
            conditional=str(left),
            lower=str(lower),
            upper=str(right),
            majority="yes" if lower > Q(1, 2) else "no" if right <= Q(1, 2) else "open",
        )
    return dict(
        bound=str(p),
        k=k,
        units=len(ds),
        affected=sum(any(y for x, y in d) for d in ds),
        mean_loss=str(sum(map(mean, loss))),
        worst_loss=sum(map(max, loss)),
        worst_loss_high=sum(map(max, max_loss)),
        best_loss_high=-sum(map(max, max_gain)),
        best_low=sum(map(max, best_low)),
        tests=result,
    )
