"""Conditional power of the two-recheck test on deterministic answer tables.

All local probabilities are computed as integer ratios. The bivariate
recurrence has only additions/multiplications of nonnegative numbers.
Track all pruned mass as unknown and round displayed intervals outward.
"""

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import ceil, floor, fsum
import numpy as np
import direct_orders as direct
from two_rechecks import cutoffs

D = 10**12


@lru_cache(maxsize=300000)
def components(counts):
    n = sum(counts)
    terms = []
    for i, v in enumerate(counts):
        a = sum(c * c for c in counts) - v * v
        b = 2 * v * (n - v)
        # Exhaust all pairs of independently selected identities for fixed file i.
        assert a == sum(
            x * y
            for (j, x), (k, y) in product(enumerate(counts), repeat=2)
            if j == k != i
        )
        assert b == sum(
            x * y
            for (j, x), (k, y) in product(enumerate(counts), repeat=2)
            if (j == i) != (k == i)
        )
        terms.append((a, b, n * n - a - b))
    return terms


def kernel(choice, weights):
    """P(original singleton), P(repeated original in split), P(no split)."""
    counts = Counter(map(int, choice))
    scale = sum(counts.values()) ** 2
    group = dict(zip(counts, components(tuple(counts.values())), strict=True))
    terms = tuple(
        sum(int(w) * group[int(c)][k] for c, w in zip(choice, weights, strict=True))
        for k in range(3)
    )
    assert min(terms) >= 0 and sum(terms) == int(sum(weights)) * scale < 2**52
    return terms


def laws(stat, good):
    n = len(stat)
    offsets = n * stat - int(sum(stat))
    assert abs(offsets).max() <= n * n
    return {
        "frequency": direct.distributions(stat),
        "three": (n * n + offsets, n * n - 2 * offsets),
        "grade": direct.success_weights(good.astype(np.int64)),
    }


def columns(levels, good, answers):
    sequences = {"independent": []}
    for f, t, y in zip(levels, good, answers, strict=True):
        n = len(f)
        ind = kernel(y, [1] * n)
        sequences["independent"].append(ind)
        assert ind[0] * 2 == ind[1]
        for law, pair in laws(f, t).items():
            h, lw = direct.checked_weight(pair)
            H, T = kernel(y, h), kernel(y, lw)
            for a, b, c in zip(H, T, ind, strict=True):
                assert 2 * a * sum(T) * sum(ind) + b * sum(H) * sum(ind) == 3 * c * sum(
                    T
                ) * sum(H)
            sequences.setdefault(law + "_high", []).append(H)
            sequences.setdefault(law + "_low", []).append(T)
    return sequences


def power(kernel_list, m, prune=True):
    """Return enclosures rounded to trillionths, keeping dropped mass against us."""
    active = [p for p in kernel_list if p[0] + p[1]]
    n = len(active)
    assert n <= 24000
    g = np.ones((1, 1))
    x = y = 0
    for turn, (a, b, c) in enumerate(active, 1):
        den = a + b + c
        assert min(a, b, c) >= 0 and den < 2**52
        w, h = g.shape
        v = np.zeros((w + 1, h + 1))
        v[:-1, :-1] = (c / den) * g
        v[1:, :-1] += (a / den) * g
        v[:-1, 1:] += (b / den) * g
        if prune and turn % 12 == 0:
            i = np.flatnonzero(v.max(1) > 1e-19)
            j = np.flatnonzero(v.max(0) > 1e-19)
            x += int(i[0])
            y += int(j[0])
            v = v[i[0] : i[-1] + 1, j[0] : j[-1] + 1].copy()
        g = v
    # Each path has <= 4 binary64 relative roundoffs per step: one integer
    # ratio, a product and at most two additions. The margin 32*(n+1)*2^-52
    # also covers summation and negligible underflow even with all cells active.
    margin = 32 * (n + 1) * 2.0**-52
    total = fsum(g.ravel())
    assert 1 - total <= 5e-8 and total <= 1 + margin
    i = np.arange(x, x + g.shape[0])[:, None]
    j = np.arange(y, y + g.shape[1])[None, :]
    both = np.minimum(i + j, n)
    out = {}
    for label, alpha in (("single", 1), ("roster", m)):
        low, high = cutoffs(n, alpha)
        flag = (i <= np.asarray(low)[both]) | (i >= np.asarray(high)[both])
        a = fsum(g[flag])
        b = fsum(g[~flag])
        out[label] = [
            max(0, floor(D * (a - margin))),
            min(D, ceil(D * (1 - b + margin))),
        ]
        assert out[label][1] >= out[label][0]
    return out


def combine(h, t):
    return [(2 * h[0] + t[0]) // 3, (2 * h[1] + t[1] + 2) // 3]


def evaluate(sequences, m, reverse=False):
    stats = {k: power(s[::-1] if reverse else s, m) for k, s in sequences.items()}
    for rule in ("frequency", "three", "grade"):
        stats[rule] = {
            k: combine(stats[rule + "_high"][k], stats[rule + "_low"][k])
            for k in ("single", "roster")
        }
    assert stats["independent"]["single"][1] <= D // 20 + 100000
    return stats


def selftest():
    for b in (7, 12, 27):
        for r in (2, 3, 5):
            kernels = [(i % r, ((r - i) % 3) + 1, 1) for i in range(b)]
            z = {(0, 0): F(1)}
            for p in kernels:
                y = Counter()
                for (x0, y0), m in z.items():
                    for (u, v), q in zip([(1, 0), (0, 1), (0, 0)], p, strict=True):
                        y[x0 + u, y0 + v] += m * F(q, sum(p))
                z = y
            vals = power(kernels, 6)
            for a, k in ((1, "single"), (6, "roster")):
                l0, h0 = cutoffs(b, a)
                ref = sum(
                    w for (x, y), w in z.items() if x <= l0[x + y] or x >= h0[x + y]
                )
                assert vals[k][0] <= ref * D <= vals[k][1]
    print("Bivariate recurrence encloses the exact enumerations.")


if __name__ == "__main__":
    selftest()
