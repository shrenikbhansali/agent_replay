"""Evaluate a previously chosen two-thirds rule on new binary grades.

Rows are questions, options are all allowed permutations, columns are models.
The array position is the persistent option ID within the question.
"""

from collections import Counter
from fractions import Fraction as Q
from math import lcm
import numpy as np

import binary_law as law
import binary_report
from score_columns import signed


def outcomes(rows):
    rows = signed(rows)
    assert all((r >= 0).all() and (r <= 1).all() for r in rows)
    d = lcm(*map(len, rows))
    assert d <= 120
    counts = sum(x.sum(0) * (d // len(x)) for x in rows)
    order = np.argsort(-counts, kind="stable")
    return dict(
        mean=[str(Q(int(c), d)) for c in counts],
        order=order.tolist(),
        unique=[bool((counts == counts[j]).sum() == 1) for j in order[:2]],
    )


def covariance(source, target, b, heads, independent):
    """Group identical contingency tables and recover all changes from covariances."""
    m = source[0].shape[1]
    changed = np.zeros(m, dtype=np.int64)
    pairs = [Counter() for _ in range(m)]
    for s, t in zip(source, target, strict=True):
        assert s.shape == t.shape
        changed += (s != t).sum(0)
        feature = s[:, b]
        gap = t[:, b, None] - t
        n, h = len(s), int(feature.sum())
        v = gap.sum(0)
        c = feature @ gap
        for j in range(m):
            pairs[j][n, h, int(v[j]), int(c[j])] += 1
    labels = {}
    for j, bucket in enumerate(pairs):
        if j == b:
            continue
        pos = neg = flat = 0
        base = gain = total_cov = Q(0)
        for (n, h, v, c), count in bucket.items():
            base += count * Q(v, n)
            cov = Q(n * c - h * v, n * n)
            # q is the fraction correct in the original, w1 and w0 are
            # per-option probabilities on heads, conditional only on the bit.
            q = Q(h, n)
            p = Q(2, 3)
            if 0 < h < n:
                w1 = min(p, q) / (p * h)
                w0 = max(Q(0), p - q) / (p * (n - h))
                assert w1 > w0 and h * w1 + (n - h) * w0 == 1
            else:
                assert cov == 0
                w1 = w0 = Q(1, n)
            total_cov += count * cov
            gain += count * n * (w1 - w0) * cov
            pos += count * (cov > 0)
            neg += count * (cov < 0)
            flat += count * (cov == 0)
        assert pos + neg + flat == len(source)
        assert base == Q(independent["mean"][str(j)])
        assert gain + base == Q(heads["mean"][str(j)])
        labels[str(j)] = dict(
            covariance_sum=str(total_cov),
            gain=str(gain),
            positive=pos,
            negative=neg,
            zero=flat,
        )
    return dict(terms=labels, changed=changed.tolist(), options=sum(map(len, source)))


def variance_bounds(stats, k):
    # Conditional integer S. Bound Pr(S >= k) for each competitor by Cantelli.
    lower = upper = Q(1)
    for j, mean in stats["mean"].items():
        mu, v = Q(mean), Q(stats["variance"][j])
        assert v >= 0
        if mu > k - 1:
            lower -= v / (v + (mu - k + 1) ** 2)
        else:
            lower = Q(0)
        if mu < k:
            upper = min(upper, v / (v + (k - mu) ** 2))
    return max(Q(0), lower), upper


def replications(heads):
    means = [Q(x) for x in heads["mean"].values()]
    return "one" if min(means) > 0 else "zero" if min(means) < 0 else "unresolved"


def evaluate(source, target, a, b):
    source = signed(source)
    target = signed(target)
    assert len(source) == len(target)
    assert all(
        x.shape == y.shape
        and 0 <= x.min() <= x.max() <= 1
        and 0 <= y.min() <= y.max() <= 1
        for x, y in zip(source, target, strict=True)
    )
    assert a != b and min(a, b) >= 0 and max(a, b) < target[0].shape[1]
    ks = list(dict.fromkeys((1, (len(target) + 99) // 100)))
    top, bottom = zip(*(law.split(x[:, b]) for x in source), strict=True)
    high, h = law.product(target, ks, b, a, top)
    low, l = law.product(target, ks, b, a, bottom)
    base, ind = law.product(target, ks, b, a, None)
    for j in high["mean"]:
        assert 2 * Q(high["mean"][j]) + Q(low["mean"][j]) == 3 * Q(base["mean"][j])
    below = min(map(Q, base["mean"].values())) < 0
    checks = covariance(source, target, b, high, base)
    tests = {}
    for k, x, y, i in zip(ks, h, l, ind, strict=True):
        for z, stats in [(x, high), (y, low), (i, base)]:
            lo, hi = variance_bounds(stats, k)
            assert lo <= z[0] <= z[1] <= hi
        coin = [(2 * s + t) / 3 for s, t in zip(x, y, strict=True)]
        verdict = (
            "no"
            if not below or i[0] >= Q(1, 2) or coin[1] <= Q(1, 2)
            else "yes"
            if coin[0] > Q(1, 2) and i[1] < Q(1, 2)
            else "open"
        )
        tests[str(k)] = dict(
            high=law.interval(*x[:2]),
            low=law.interval(*y[:2]),
            independent=law.interval(*i[:2]),
            coin=law.interval(*coin[:2]),
            first_rival=law.interval(coin[2]),
            head_cantelli=law.interval(*variance_bounds(high, k)),
            tail_cantelli=law.interval(*variance_bounds(low, k)),
            majority=verdict,
        )
    return dict(
        leader=a,
        runner=b,
        below=below,
        base=base,
        high=high,
        low=low,
        asymptotic_heads=replications(high),
        asymptotic_tails=replications(low),
        tests=tests,
        identity=checks,
    )


def setup(source, target, subset, support):
    for key in ("fixed", "sizes", "flag", "start"):
        assert np.array_equal(source[key], target[key]), key
    assert source["hit"].shape == target["hit"].shape
    joint = source["tie"] | target["tie"]
    both = []
    picks = []
    for z in (source, target):
        # Label the original pair before filtering. Restrict in exactly the
        # same way on both sides, holding each pair fixed on every subset.
        full, _, _ = binary_report.select(z, "all", support)
        report = outcomes(full)
        picks.append(report)
        selected, _, info = binary_report.select(dict(z, tie=joint), subset, support)
        both.append((selected, info, outcomes(selected)))
    return picks, both


def run(source, target, subset, support):
    picks, both = setup(source, target, subset, support)
    directions = {}
    for x, label in enumerate(("forward", "reverse")):
        s, summary, original = both[x]
        t, other, measured = both[1 - x]
        assert summary["n"] == other["n"] == len(s) == len(t)
        a, b = picks[x]["order"][:2]
        directions[label] = dict(
            source_all=picks[x],
            summary=summary,
            selected=original,
            measured=measured,
            initial=evaluate(s, s, a, b),
            frozen=evaluate(s, t, a, b),
            refit=evaluate(t, t, a, b),
        )
    return directions
