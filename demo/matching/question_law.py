"""Keep all assignments within each question independently uniform, jointly.

One branch variable then allows coordination *across* different questions.
Counts always refer to full vectors of assignments. Equal score summaries
are not equiprobable unless their counts agree.
"""

from score_columns import signed
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import gcd, lcm, prod
from binary_law import decimal, interval
from forms import law, prefix
from rounding import guarantee


def bins(v, group):
    out = {}
    for row, g in zip(v, group, strict=True):
        out.setdefault(int(g), []).append(row)
    return list(out.values())


def joint(group, b, a, j, order):
    """Distribution of (feature, surplus vs j) on a product of uniform options."""
    d = {(0, 0): 1}
    for row in group:
        y = row[:, b]
        if order == "gap":
            y = y - row[:, a]
        else:
            assert order == "own"
        x = row[:, b] - row[:, j]
        single = Counter(zip(map(int, y), map(int, x), strict=True))
        r = Counter()
        for (s, t), n in d.items():
            for (f, g), u in single.items():
                r[s + f, t + g] += n * u
        d = r
    assert sum(d.values()) == prod(len(z) for z in group)
    return d


@lru_cache(maxsize=100000)
def weights(levels, p, budget):
    """Per-vector conditional masses, ordered from largest feature to smallest."""
    assert 0 < p < 1
    assert min(levels) > 0
    n = sum(levels)
    z = 0
    answer = []
    old = Q(0)
    for width in levels:
        z += width
        if budget:
            assert p == Q(2, 3)
            now = prefix(n, z, budget, True)[0]
        else:
            now = min(Q(1), Q(z, n) / p)
        yes = (now - old) / width
        no = (Q(1, n) - p * yes) / (1 - p)
        assert yes >= 0 and no >= 0 and p * yes + (1 - p) * no == Q(1, n)
        answer.append((yes, no))
        old = now
    assert old == 1
    d = lcm(*(c.denominator for v in answer for c in v))
    ans = [tuple(int(q * d) for q in el) for el in answer]
    assert all(
        sum(n * a[i] for n, a in zip(levels, ans, strict=True)) == d for i in range(2)
    )
    return tuple(ans)


def split(d, p, budget):
    levels = Counter()
    for (s, _), n in d.items():
        levels[s] += n
    order = sorted(levels, reverse=True)
    ranks = weights(tuple(levels[s] for s in order), p, budget)
    per_vector = dict(zip(order, ranks, strict=True))
    res = Counter(), Counter()
    for (s, t), count in d.items():
        for i, w in enumerate(per_vector[s]):
            if w:
                res[i][t] += count * w
    assert sum(res[0].values()) == sum(res[1].values())
    return res


def unconditional(d):
    out = Counter()
    for (_, y), n in d.items():
        out[y] += n
    return out


def aggregate(ds, ks):
    widths = []
    gaps, wt = [], []
    m = Q(0)
    var = Q(0)
    for d in ds:
        widths.append(max(d) - min(d))
        gaps.append(list(d))
        h = gcd(*d.values())
        wt.append([n // h for n in d.values()])
        den = sum(d.values())
        loc = Q(sum(x * n for x, n in d.items()), den)
        m += loc
        var += Q(sum(x * x * n for x, n in d.items()), den) - loc**2
    mu, tail = law(gaps, wt, ks)
    assert mu == m and var >= 0
    return mu, var, widths, tail


def upper(ds, k):
    """Best single-rival bound via integration of the descending quantiles."""
    slope = -k
    jumps = Counter()
    for d in ds:
        width = sum(d.values())
        prev = max(d)
        slope += prev
        count = 0
        for x, n in sorted(d.items(), reverse=True):
            if x != prev:
                jumps[Q(count, width)] += x - prev
            prev = x
            count += n
    jumps[Q(1)] = 0
    mass = left = Q(0)
    for t, delta in sorted(jumps.items()):
        value = mass + (t - left) * slope
        if value < 0:
            assert slope < 0 and mass >= 0
            return left + mass / -slope
        mass = value
        left = t
        slope += delta
    assert (
        mass
        == sum(Q(sum(x * n for x, n in d.items()), sum(d.values())) for d in ds) - k
    )
    return Q(1)


def event(pair, rivals, a, ks, p, cutoff):
    tests = {}
    for idx, k in enumerate(ks):
        lower, higher = Q(0), Q(0)
        flags = []
        for branch, prob in enumerate([p, 1 - p]):
            vals = [pair[j][branch][3][idx] for j in rivals]
            lw = max(Q(0), sum(vals) + 1 - len(vals))
            u = min(vals)
            flags.append(interval(lw, u))
            lower += prob * lw
            higher += prob * u
        head, tail = pair[a]
        against = p * head[3][idx] + (1 - p) * tail[3][idx]
        assert 0 <= lower <= higher <= against <= cutoff[k]
        rounding = guarantee(
            [pair[j][0][0] for j in rivals], [pair[j][0][2] for j in rivals], k
        )
        if rounding["ordered"]:
            assert p <= cutoff[k]
        tests[k] = dict(
            all=interval(lower, higher),
            high=flags[0],
            low=flags[1],
            pair=decimal(against),
            majority="yes" if 2 * lower > 1 else "no" if 2 * higher <= 1 else "open",
            rounding=rounding["ordered"],
            tolerances=rounding["tolerances"],
        )
    hi, lo = pair[a]
    return dict(
        high=str(hi[0]),
        low=str(lo[0]),
        variance=str(p * hi[1] + (1 - p) * lo[1] + p * (1 - p) * (hi[0] - lo[0]) ** 2),
        tests={str(k): rec for k, rec in tests.items()},
    )


def study(rows, group, a, b, ks, faces, budgets):
    rows = signed(rows)
    assert len(rows) and a != b
    grouped = bins(rows, group)
    m = rows[0].shape[1]
    rivals = [j for j in range(m) if j != b]
    options = [prod(map(len, g)) for g in grouped]
    h = [unconditional(joint(g, b, a, a, "own")) for g in grouped]
    base = aggregate(h, ks)
    single = [Counter(map(int, row[:, b] - row[:, a])) for row in rows]
    assert aggregate(single, ks)[:2] == base[:2]
    assert aggregate(single, ks)[3] == base[3]
    cutoff = {k: upper(h, k) for k in ks}
    assert all(cutoff[k] <= upper(single, k) for k in ks)
    tries = []
    for order in ["own", "gap"]:
        combined = {j: [joint(g, b, a, j, order) for g in grouped] for j in rivals}
        for p, budget in [(p, 0) for p in faces] + [(Q(2, 3), r) for r in budgets]:
            ans = {}
            for j in rivals:
                d = combined[j]
                h, lw = zip(*(split(x, p, budget) for x in d), strict=True)
                hi = aggregate(h, ks)
                lo = aggregate(lw, ks)
                assert p * hi[0] + (1 - p) * lo[0] == sum(
                    Q(sum(t * n for (_, t), n in x.items()), sum(x.values())) for x in d
                )
                ans[j] = hi, lo
            tries.append(
                dict(
                    rule=order,
                    p=str(p),
                    draws=budget,
                    **event(ans, rivals, a, ks, p, cutoff),
                )
            )
    return dict(
        runner=b,
        leader=a,
        questions=len(grouped),
        rows=len(rows),
        vectors=sum(options),
        largest=max(options),
        expectation=str(base[0]),
        variance=str(base[1]),
        upper={str(k): str(cutoff[k]) for k in ks},
        independent=list(map(decimal, base[3])),
        rules=tries,
    )
