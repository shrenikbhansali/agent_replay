"""Independent verifier for a binary-score order law.

No polynomial library or probability routines. Each element of a dynamic
program is rounded DOWN to a multiple of 2^-47. The current missing mass
compensates for *all* rounding, so each reported lower and upper limit is
itself enclosed. Every intermediate sum is checked to fit in uint64.
"""

from fractions import Fraction as F
from math import lcm
import numpy as np

UNIT = 1 << 47
OUT = 10**15


def decimal_band(a, b):
    return [
        a.numerator * OUT // a.denominator,
        -((-b.numerator * OUT) // b.denominator),
    ]


def distributions(order):
    """Rows of relative weights for the two branches. Monotone levels from scratch."""
    q = len(order)
    high = np.zeros(q, np.int64)
    left = 2 * q
    for h in sorted(set(order.tolist()), reverse=True):
        where = order == h
        w = int(where.sum())
        if 0 < left < 3 * w:
            high *= w
            high[where] = left
            scale = w
            break
        high[where] = 3
        left -= 3 * w
        if left == 0:
            scale = 1
            break
    low = 3 * scale - high
    assert high.sum() == 2 * q * scale and low.sum() == q * scale
    return high, low


def success_weights(hit):
    n = len(hit)
    u = int(hit.sum())
    if 3 * u >= 2 * n:
        h = hit
        tails = np.where(hit, 3 * u - 2 * n, 3 * u)
    else:
        h = np.where(hit, 3 * (n - u), 2 * n - 3 * u)
        tails = 1 - hit
    return h, tails


def checked_weight(w):
    h, t = w
    a, b = int(h.sum()), int(t.sum())
    assert a and b and h.min() >= 0 and t.min() >= 0
    assert ((2 * h * b + t * a) * len(h) == 3 * a * b).all()
    return w


def bound(kernels, cuts):
    # Weighted ternary steps, left to right over questions, small integers only.
    p = np.array([UNIT], np.uint64)
    offset = 0
    for a, b, c in kernels:
        den = a + b + c
        assert min(a, b, c) >= 0 and den > 0 and den * UNIT < 2**64
        if a == den or b == den or c == den:
            offset += int(c == den) - int(a == den)
            continue
        q = np.zeros(len(p) + 2, np.uint64)
        # Every coefficient is at most UNIT, and all weights sum to den.
        q[:-2] += p * np.uint64(a)
        q[1:-1] += p * np.uint64(b)
        q[2:] += p * np.uint64(c)
        p = q // np.uint64(den)
        offset -= 1
    lost = UNIT - int(p.sum())
    assert 0 <= lost <= (len(kernels) + 1) ** 2
    out = []
    for k in cuts:
        u = int(p[max(0, k - offset) :].sum())
        out.append((F(u, UNIT), F(u + lost, UNIT)))
    return out


def pair(rows, b, j, w, cuts):
    counts = []
    for i, mat in enumerate(rows):
        dx = mat[:, b] - mat[:, j]
        if w is None:
            a = int((dx < 0).sum())
            c = int((dx > 0).sum())
            total = len(mat)
        else:
            xi = w[i]
            a = int(xi[dx < 0].sum())
            c = int(xi[dx > 0].sum())
            total = int(xi.sum())
        counts.append((a, total - a - c, c))
    return bound(counts, cuts)


def win(rows, b, cuts, w=None):
    values = [pair(rows, b, j, w, cuts) for j in range(rows[0].shape[1]) if j != b]
    res = []
    for parts in zip(*values, strict=True):
        lower = [
            max(F(0), sum(col) - len(parts) + 1) for col in zip(*parts, strict=True)
        ]
        upper = [min(col) for col in zip(*parts, strict=True)]
        res.append((lower, upper))
    return res


def overtake(rows, b, a):
    r = pair(rows, b, a, None, [1])[0]
    h = [
        pair(rows, j, a, None, [1])[0]
        for j in range(rows[0].shape[1])
        if j not in [a, b]
    ]
    return [([max(F(0), r[i] - sum(p[1 - i] for p in h)) for i in range(2)], r)]


def biased(rows, b, cuts, design):
    h, t = zip(*(checked_weight(x) for x in design), strict=True)
    winh, wint = win(rows, b, cuts, h), win(rows, b, cuts, t)
    return [
        [
            [(2 * u + v) / 3 for u, v in zip(d, e, strict=True)]
            for d, e in zip(x, y, strict=True)
        ]
        for x, y in zip(winh, wint, strict=True)
    ]


def match(expected, computed):
    out = []
    for z, box in zip(expected, computed, strict=True):
        left, right = (decimal_band(*x) for x in box)
        assert left[0] <= z[0] <= left[1] and right[0] <= z[1] <= right[1]
        out.append([left, right])
    return out


def limit(rows, b, a, cuts):
    """One-sided variance bound. Pairwise independence of question choices suffices."""
    d = lcm(*map(len, rows))
    mean = 0
    variance = 0
    for x in rows:
        gap = x[:, b] - x[:, a]
        u = int(gap.sum()) * (d // len(gap))
        mean += u
        variance += int((gap != 0).sum()) * (d // len(gap)) * d - u * u
    assert variance >= 0
    return dict(
        mean=str(F(mean, d)),
        var=str(F(variance, d * d)),
        upper=[
            str(F(variance, variance + (k * d - mean) ** 2)) if k * d > mean else "1"
            for k in cuts
        ],
    )


def verify(tab, ids, grade=None, frequency=None):
    n, k = tab["hit"].shape
    sizes = tab["sizes"].tolist()
    assert sum(sizes) == n and tab["hit"].dtype.kind == "b"
    assert ids.shape == (n, k)
    rows = np.split(tab["hit"].astype("i8"), np.cumsum(sizes)[:-1])
    L = lcm(*sizes)
    mu = sum(r.sum(0) * (L // len(r)) for r in rows)
    a, b = sorted(range(k), key=lambda j: -mu[j])[:2]
    out = {"scale": UNIT}
    if grade is not None:
        old = grade["results"]
        assert [a, b] == [old["leader"], old["runner"]]
        assert all(
            F(int(z), L) == F(v["mean"])
            for z, v in zip(mu, old["independent"]["bands"], strict=True)
        )
        captured = match([old["independent"]["second_first"]], overtake(rows, b, a))
        tests = old["coin"]["grade"]["tests"]
        cuts = [u["k"] for u in tests]
        c = biased(rows, b, cuts, [success_weights(r[:, b]) for r in rows])
        out.update(score_only=match([v["all"] for v in tests], c), captured=captured)
    if frequency is not None:
        val = frequency["answer"]
        assert val["means"] == [str(F(int(z), L)) for z in mu]
        b = val["target"]
        sub = val["laws"][str(b)]
        a = sub["rival"]
        assert a != b and mu[a] == max(np.delete(mu, b))
        cuts = val["k"]
        groups = np.split(ids[:, b], np.cumsum(sizes)[:-1])
        weights = []
        for g in groups:
            # Deliberately independent count.
            levels = np.array([sum(g == x) for x in np.unique(g)])
            _, ix = np.unique(g, return_inverse=True)
            weights.append(distributions(levels[ix]))
        native = win(rows, b, cuts)
        alt = biased(rows, b, cuts, weights)
        out.update(
            independent=match(sub["independent"], native),
            agreement=match(
                [v["all"] for v in sub["results"]["frequency"]["tests"]], alt
            ),
            pairwise=limit(rows, b, a, cuts),
        )
    return out
