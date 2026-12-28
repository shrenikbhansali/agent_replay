"""A coordinated option order using three ungraded responses per problem."""

from itertools import product
from fractions import Fraction as F
from math import lcm
from functools import lru_cache
import numpy as np
import binary_law as law
import binary_report as report
from keyfree import subset_mask
from direct_orders import limit


def choose(responses, heads, rng):
    """Return the index of a draw. This callback only sees equality of nominal answers."""
    if len(responses) != 3:
        raise ValueError
    counts = [sum(y == x for y in responses) for x in responses]
    if sorted(counts) == [1, 2, 2]:
        return int(
            rng.choice([i for i, z in enumerate(counts) if z == (2 if heads else 1)])
        )
    return int(rng.choice(3))


@lru_cache(maxsize=150000)
def check_hist(counts):
    """Enumerate answer triples, accumulating six shares per triple. No closed form."""
    m = len(counts)
    h = [0] * m
    t = [0] * m
    for a, b, c in product(range(m), repeat=3):
        x = (a, b, c)
        prob = counts[a] * counts[b] * counts[c]
        for j in x:
            if len(set(x)) == 2:
                if x.count(j) == 2:
                    h[j] += 3 * prob
                else:
                    t[j] += 6 * prob
            else:
                h[j] += 2 * prob
                t[j] += 2 * prob
    return h, t


def weights(answers):
    """Population weights of the three-draw experiment on an enumerated panel."""
    z = np.asarray(answers)
    if z.ndim != 1 or not len(z) or z.dtype.kind not in "iu":
        raise ValueError
    n = len(z)
    if n > 120:
        raise ValueError
    _, ix, c = np.unique(z, return_inverse=True, return_counts=True)
    c = c.astype("i8")
    dev = n * c - int(c @ c)
    wh = n * n + dev
    wt = n * n - 2 * dev
    by_count, against = check_hist(tuple(map(int, c)))
    assert np.array_equal(6 * wh * c, by_count) and np.array_equal(6 * wt * c, against)
    h = wh[ix]
    t = wt[ix]
    assert h.sum() == t.sum() == n**3 and h.min() >= 0 and t.min() >= 0
    assert np.all(2 * h + t == 3 * n * n)
    return h, t


def result(high, low, cuts):
    out = []
    for x, y, k in zip(high, low, cuts, strict=True):
        u, v, w = [(2 * r + s) / 3 for r, s in zip(x, y, strict=True)]
        assert 0 <= u <= v <= w <= 1
        out.append(
            dict(
                k=k,
                all=law.interval(u, v),
                pair=law.decimal(w),
                high=law.interval(*x[:2]),
                low=law.interval(*y[:2]),
                majority="yes" if u > F(1, 2) else "no" if v <= F(1, 2) else "open",
            )
        )
    return out


def single(rows, w, b, a, cuts):
    independent, ref = law.product(rows, cuts, b, a, None)
    high, x = law.product(rows, cuts, b, a, [r[0] for r in w])
    low, y = law.product(rows, cuts, b, a, [r[1] for r in w])
    for j in independent["mean"]:
        assert 3 * F(independent["mean"][j]) == 2 * F(high["mean"][j]) + F(
            low["mean"][j]
        )
    return dict(
        high=high,
        low=low,
        tests=result(x, y, cuts),
        independent=[law.interval(*q[:2]) for q in ref],
        variance=limit(rows, b, a, cuts),
        rival=a,
    )


def calculate(ids, tab, subset, target, all_targets):
    chunks = np.split(ids, np.cumsum(tab["sizes"])[:-1])
    mask = subset_mask(tab, subset)
    answers = [x for x, keep in zip(chunks, mask, strict=True) if keep]
    rows, _, meta = report.select(tab, subset, "whole")
    assert all(x.shape == y.shape for x, y in zip(rows, answers, strict=True))
    n = len(rows)
    L = lcm(*map(len, rows))
    means = sum(x.sum(0) * (L // len(x)) for x in rows)
    order = sorted(range(len(means)), key=lambda i: -means[i])
    cuts = [1, (n + 99) // 100, (n + 49) // 50]
    out = {}
    for b in range(len(means)):
        if not all_targets and b != target:
            continue
        a = next(j for j in order if j != b)
        doc = single(rows, [weights(x[:, b]) for x in answers], b, a, cuts)
        doc["test"] = bool(
            (means == means[a]).sum() == 1
            and means[a] > means[b]
            and doc["independent"][0][1] < 10**14
            and doc["tests"][0]["majority"] == "yes"
        )
        doc["strictly_higher"] = int((means > means[b]).sum())
        out[str(b)] = doc
    return dict(
        laws=out,
        target=target,
        questions=meta,
        order=order,
        k=cuts,
        means=[str(F(int(z), L)) for z in means],
    )
