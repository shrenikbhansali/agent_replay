"""Sort small uniform samples into forms, then select a common uniform form.

Only the designated column decides the sorting. Within a score tie, the random
order is uniform. Each computation integrates out the entire random slate.
"""

from score_columns import signed
from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, gcd, lcm

from binary_law import interval, decimal, multiply


@lru_cache(maxsize=None)
def prefix(n, good, r, replace):
    # Expected number of tickets from an upper set of 'good' options in the
    # easier group of forms. Split each sample into three tickets.
    size = r if replace else min(n, r)
    M = n**size if replace else comb(n, size)
    total = count = hard = 0
    for i in range(size + 1):
        if replace:
            ways = comb(size, i) * good**i * (n - good) ** (size - i)
        else:
            ways = comb(good, i) * comb(n - good, size - i)
        easy = min(3 * i, 2 * size)
        total += ways
        count += ways * easy
        hard += ways * (3 * i - easy)
    assert total == M
    h = Q(count, M * 2 * size)
    hard_rate = Q(hard, M * size)
    assert 0 <= hard_rate <= h <= 1 and (2 * h + hard_rate) / 3 == Q(good, n)
    return h, hard_rate


@lru_cache(maxsize=None)
def by_rank(counts, r, replace):
    n = sum(counts)
    high, low = [], []
    start = 0
    for count in counts:
        before = prefix(n, start, r, replace)
        after = prefix(n, start + count, r, replace)
        high.append((after[0] - before[0]) / count)
        low.append((after[1] - before[1]) / count)
        start += count
    answer = []
    for branch in (high, low):
        assert sum(x * v for x, v in zip(branch, counts, strict=True)) == 1
        D = lcm(*(a.denominator for a in branch))
        nums = [int(x * D) for x in branch]
        assert min(nums) >= 0
        answer.append(nums)
    return answer


def weights(v, r, replace):
    counts = Counter(map(int, v))
    levels = sorted(counts, reverse=True)
    cls = {k: i for i, k in enumerate(levels)}
    w = by_rank(tuple(counts[k] for k in levels), r, replace)
    return tuple(tuple(row[cls[int(k)]] for k in v) for row in w)


def law(differences, wt, ks):
    grouped = Counter()
    fix = 0
    for g, h in zip(differences, wt, strict=True):
        field = Counter()
        for v, w in zip(g, h, strict=True):
            if w:
                field[int(v)] += w
        if len(field) == 1:
            fix += next(iter(field))
            continue
        k = min(field)
        common = gcd(*field.values())
        r = tuple(field[i] // common for i in range(k, max(field) + 1))
        grouped[k, r] += 1
    mu = Q(fix)
    offset = fix
    factors = []
    for (k, h), n in grouped.items():
        mu += n * (k + Q(sum(j * v for j, v in enumerate(h)), sum(h)))
        offset += k * n
        factors.append((list(h), n))
    den = 1
    for f, n in factors:
        den *= sum(f) ** n
    vals = multiply(factors)
    assert sum(vals) == den
    probs = [Q(sum(vals[max(0, k - offset) :]), den) for k in ks]
    return mu, probs


def conditional(rows, b, a, wt, ks):
    rows = signed(rows)
    targets = []
    moments = []
    for j in range(rows[0].shape[1]):
        if j == b:
            continue
        mu, v = law([x[:, b] - x[:, j] for x in rows], wt, ks)
        targets.append(v)
        moments.append(mu)
        if j == a:
            pairwise = v
            gap = mu
    answers = []
    for pos in range(len(ks)):
        values = [v[pos] for v in targets]
        answers.append(
            (max(Q(0), sum(values) - len(values) + 1), min(values), pairwise[pos])
        )
    return answers, gap, moments


def describe(rows, a, b, ks, r=3, replace=True):
    rows = signed(rows)
    assert r >= 1 and a != b
    h, low = zip(*(weights(x[:, b], r, replace) for x in rows), strict=True)
    hi, good, m1 = conditional(rows, b, a, h, ks)
    lo, bad, m2 = conditional(rows, b, a, low, ks)
    means = [
        sum(Q(int(v[:, j].sum()), len(v)) for v in rows)
        for j in range(rows[0].shape[1])
    ]
    assert [(2 * x + y) / 3 for x, y in zip(m1, m2, strict=True)] == [
        means[b] - v for i, v in enumerate(means) if i != b
    ]
    out = []
    for k, x, y in zip(ks, hi, lo, strict=True):
        left, right, pair = [(2 * z + w) / 3 for z, w in zip(x, y, strict=True)]
        assert left <= right <= pair
        item = dict(
            k=k,
            all=interval(left, right),
            upper=decimal(right),
            lower=decimal(left),
            majority="yes" if left > Q(1, 2) else "no" if right <= Q(1, 2) else "open",
            direct=decimal(pair),
            easy=interval(*x[:2]),
            hard=interval(*y[:2]),
        )
        if r % 3 == 0 and (replace or min(map(len, rows)) >= r):
            e = r * 2 // 3
            quorum = r // 2 + 1
            # Regardless of dependence within the group, failure to get a
            # majority entails at least e-quorum+1 failures on the easier forms.
            p = max(Q(0), 1 - Q(e, e - quorum + 1) * (1 - x[0]))
            q = min(Q(1), Q(r, quorum) * right)
            lower_all = max(Q(0), 1 - e * (1 - x[0]))
            item["all_easy"] = interval(lower_all, x[1])
            if r == 3:
                assert p == lower_all
                q = min(q, x[1] + y[1])
            item["forms_majority"] = interval(p, q)
        out.append(item)
    return dict(
        r=r,
        replace=replace,
        mean=str(means[b] - means[a]),
        easy_mean=str(good),
        hard_mean=str(bad),
        tests=out,
    )


def describe_bank(rows, a, b, ks, **kwargs):
    sizes = [len(v) for v in rows]
    return dict(
        leader=a,
        runner=b,
        n=len(rows),
        min_options=min(sizes),
        max_options=max(sizes),
        experiments=[
            describe(rows, a, b, ks, r, replace)
            for r in kwargs.get("sizes", [3, 2, 6, 12, 24])
            for replace in (True, False)
        ],
    )
