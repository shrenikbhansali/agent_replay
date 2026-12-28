"""Uniform rows with limited independence. Run with assertions enabled.

The transcript can confirm reproducibility, never that coefficients were
sampled honestly. The analysis assumes fixed scores and no seed selection.
"""

from score_columns import signed
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from math import comb, lcm
import secrets


T = (2, 4, 6, 8, 10, 12, 16, 20)
PRIME = 2147483647
SCALE = 10**15


def evaluate(c, x, p):
    a = 0
    for t in reversed(c):
        a = (a * x + t) % p
    return a


def _draw(sizes, t, p, supply):
    # p is a prime. Each *row* uses its first nonrejected value.
    assert t >= 1 and 0 < len(sizes) < p
    assert all(type(n) is int and 1 <= n <= p for n in sizes)
    trail = []
    w = [None] * len(sizes)
    for c in supply:
        if len(c) != t or not all(type(x) is int and 0 <= x < p for x in c):
            raise ValueError("Invalid coefficients.")
        trail.append(c)
        for i, n in enumerate(sizes):
            if w[i] is None:
                a = evaluate(c, i + 1, p)
                if a < p - p % n:
                    w[i] = a % n
        if None not in w:
            return w, trail
    raise ValueError("Incomplete transcript.")


def sample(sizes, t, replay=None):
    def source():
        while True:
            yield [secrets.randbelow(PRIME) for _ in range(t)]

    values, proof = _draw(sizes, t, PRIME, source() if replay is None else replay)
    if replay is not None and proof != replay:
        raise ValueError("Unused transcript data.")
    return values, proof


def combine(m, h):
    return [
        sum(comb(j, i) * m[i] * h[j - i] for i in range(j + 1)) for j in range(len(m))
    ]


def moments(values, d):
    """M_j=E[(L*S)^j] are integers if L is a multiple of all row lengths."""
    L = lcm(*map(len, values))
    assert all(len(r) for r in values)
    m = [1] + [0] * d
    groups = Counter(tuple(sorted(Counter(map(int, x)).items())) for x in values)
    for hist, count in groups.items():
        n = sum(u for x, u in hist)
        vec = [sum((L * x) ** j * u for x, u in hist) for j in range(d + 1)]
        assert all(v % n == 0 for v in vec)
        h = [v // n for v in vec]
        while count:
            if count % 2:
                m = combine(m, h)
            count //= 2
            if count:
                h = combine(h, h)
    assert m[0] == 1 and m[1] ** 2 <= m[2]
    return L, m


def solve(vec, d):
    # Exact fraction-free elimination on a moment matrix.
    a = [[vec[i + j] for j in range(1, d + 1)] + [-vec[i]] for i in range(1, d + 1)]
    pivot = 1
    for i in range(d):
        v = a[i][i]
        if v == 0:
            return None
        assert v > 0
        for k in range(i + 1, d):
            for j in range(i + 1, d + 1):
                x = v * a[k][j] - a[k][i] * a[i][j]
                assert x % pivot == 0
                a[k][j] = x // pivot
        pivot = v
    y = [None] * d
    for i in reversed(range(d)):
        y[i] = (Q(a[i][-1]) - sum(a[i][j] * y[j] for j in range(i + 1, d))) / a[i][i]
    return [Q(1), *y]


def check(y, vec, L, size):
    # Cover all integer totals k,...,max S. No floating evaluation.
    h = lcm(*(v.denominator for v in y))
    a = [int(h * v) for v in y]
    assert a[0] == h
    if min(a) < 0:
        for z in range(1, size + 1):
            value = sum(v * (z * L) ** j for j, v in enumerate(a))
            if abs(value) < h:
                return None
    # Check every normal equation, then compute the expectation independently.
    for i in range(1, len(a)):
        assert sum(v * vec[i + j] for j, v in enumerate(a)) == 0
    expect = sum(v * w * vec[i + j] for j, v in enumerate(a) for i, w in enumerate(a))
    assert 0 <= expect <= h * h and expect == h * sum(
        v * vec[j] for j, v in enumerate(a)
    )
    return Q(expect, h * h)


def bounds(L, m, k, largest):
    vec = combine(m, [(-k * L) ** i for i in range(len(m))])
    best = Q(0) if largest < k else Q(1)
    degree = 0
    out = {}
    for t in T:
        y = solve(vec, t // 2)
        if y is not None:
            prob = check(y, vec, L, largest - k)
            if prob is not None and prob < best:
                best, degree = prob, t
        out[t] = (best, degree)
    if largest >= k and vec[1] < 0:
        assert out[2][0] == 1 - Q(vec[1] ** 2, vec[2])
    return out


def direct(values, L, m):
    """Separate integer convolution and check every unshifted moment."""
    dist = {0: 1}
    for r in values:
        a = Counter(map(int, r))
        h = Counter()
        for j, w in a.items():
            for x, y in dist.items():
                h[x + j] += w * y
        dist = h
    total = sum(dist.values())
    for j, s in enumerate(m):
        assert total * s == sum(v * (x * L) ** j for x, v in dist.items())
    return [Q(sum(y for x, y in dist.items() if x >= k), total) for k in [0, 1]]


def gap(values, independently=False):
    L, m = moments(values, max(T))
    hi = sum(int(max(r)) for r in values)
    low = sum(int(min(r)) for r in values)
    exact = direct(values, L, m) if independently else None
    sides = []
    for k in [0, 1]:
        b = bounds(L, m, k, hi)
        if exact is not None:
            assert all(v >= exact[k] for v, _ in b.values())
        sides.append(b)
    body = dict(
        support=[low, hi],
        mean=str(Q(m[1], L)),
        variance=str(Q(m[2] - m[1] ** 2, L * L)),
        moments=sha256(str([L, m]).encode()).hexdigest(),
        weak=[ceil(y) for y, c in sides[0].values()],
        strict=[ceil(y) for y, c in sides[1].values()],
        weak_degree=[c for y, c in sides[0].values()],
        strict_degree=[c for y, c in sides[1].values()],
    )
    if exact is not None:
        body["independent"] = [ceil(y) for y in exact]
    return sides, body


def ceil(x):
    assert 0 <= x <= 1
    return -((-x * SCALE) // 1)


def panel(rows, a, b, independently=False):
    rows = signed(rows)
    m = rows[0].shape[1]
    assert all(
        v.ndim == 2 and v.shape[1] == m and v.dtype.kind == "i" and len(v) > 0
        for v in rows
    )
    assert 0 <= a < m and 0 <= b < m and a != b
    joint = {}
    body = {}
    for j in range(m):
        if j == a:
            continue
        joint[j], body[str(j)] = gap([r[:, j] - r[:, a] for r in rows], independently)

    def combine_all(k):
        return [ceil(min(1, sum(z[k][t][0] for z in joint.values()))) for t in T]

    strict, weak = combine_all(1), combine_all(0)
    return dict(
        leader=a,
        runner=b,
        orders=list(T),
        scale=SCALE,
        n=len(rows),
        runner_upper=body[str(b)]["strict"],
        strict_any=strict,
        weak_any=weak,
        rivals=body,
    )
