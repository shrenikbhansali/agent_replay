"""Synthetic exact checks and small ranking-only coefficient solver for admission.md.

Run python3 -B -m rank2.admission. No files, datasets or nonstandard packages.
"""

from fractions import Fraction as F
from itertools import combinations, permutations
from math import comb, isqrt, prod


def _subsets(xs):
    for size in range(len(xs) + 1):
        for subset in combinations(xs, size):
            yield frozenset(subset)


def _prefixes(rows):
    return set(frozenset(row[:r]) for row in rows for r in range(1, len(row) + 1))


def _subtract(row, other, alpha):
    for key, value in other.items():
        row[key] = row.get(key, 0) - alpha * value
        if not row[key]:
            del row[key]


def admission_coefficients(rows, k):
    """Recover G from small menu gains for every assignment of real grades.

    rows is an iterable of sequences of active IDs (strictly above the incumbent),
    in descending rank order. Empty rows are allowed. Each row must have positive
    weight. No grade information enters this function. Returns a dictionary from
    frozensets of IDs to exact rational coefficients, or None iff unidentifiable.

    A transparent small-instance algorithm. It seeks exact span, without optimizing
    the noise amplification. Use the LP of (2) for noisy gains.
    """
    rows = [tuple(row) for row in rows]
    if k < 1 or any(len(set(row)) != len(row) for row in rows):
        raise ValueError("k must be positive, and each ranking must have unique IDs")
    prefixes = sorted(_prefixes(rows), key=lambda s: (len(s), sorted(s)))
    if not prefixes:
        return {}
    singletons = [frozenset([j]) for j in sorted(set().union(*prefixes))]
    # A pivot stores a reduced column and the linear combination producing it.
    pivots = {}
    basis, seen = [], set()

    def reduce_column(column, coefficients):
        for i, (vec, recipe) in pivots.items():
            if i in column:
                alpha = column[i]
                _subtract(column, vec, alpha)
                _subtract(coefficients, recipe, alpha)

    for _ in range(min(k, len(singletons))):
        for sub in list(basis) or [frozenset()]:
            for singleton in singletons:
                menu = sub | singleton
                if menu in seen:
                    continue
                seen.add(menu)
                col = {i: F(1) for i, prefix in enumerate(prefixes) if prefix & menu}
                coeff = {menu: F(1)}
                reduce_column(col, coeff)
                if not col:
                    continue
                i = min(col)
                denom = col[i]
                pivots[i] = ({j: v / denom for j, v in col.items()},
                             {j: v / denom for j, v in coeff.items()})
                basis.append(menu)
        target, recipe = dict.fromkeys(range(len(prefixes)), F(1)), {}
        reduce_column(target, recipe)
        if not target:
            return {menu: -v for menu, v in recipe.items()}
    return None


def _chains(h):
    chains = [[frozenset()]]
    for j in range(h):
        extended = []
        for chain in chains:
            extended.append(chain + [chain[-1] | {j}])
            if len(chain) > 1:
                extended.append([s | {j} for s in chain[:-1]])
        chains = extended
    return chains


def _sharp_panel(h):
    chains = _chains(h)
    assert len(chains) == comb(h, h // 2)
    assert set().union(*(set(chain) for chain in chains)) == set(_subsets(range(h)))
    assert sum(map(len, chains)) == 2**h
    panel = []
    for chain in chains:
        assert len(chain[0]) + len(chain[-1]) == h
        order = list(sorted(chain[0]))
        for s, t in zip(chain, chain[1:]):
            assert s < t and len(t) == len(s) + 1
            order.extend(t - s)
        order.extend(sorted(set(range(h)) - chain[-1]))
        z = [0] * (h + 1)
        for r in range(h, 0, -1):
            z[r - 1] = z[r] + ((-1)**(r + 1) if set(order[:r]) in chain else 0)
        assert max(z) - min(z) == 1
        panel.append((order, dict(zip(order, z))))
    return panel


def _win(row, menu):
    order, gain = row
    return next((gain[j] for j in order if j in menu), 0)


def _verify_recipe(rows, k):
    result = admission_coefficients(rows, k)
    assert result is not None
    prefixes = _prefixes(rows)
    assert len(result) <= len(prefixes)
    assert all(1 <= len(menu) <= k for menu in result)
    for p in prefixes:
        assert sum(v for menu, v in result.items() if menu & p) == 1
    return result


def _finite_checks():
    for h in range(2, 7):
        panel = _sharp_panel(h)
        orders = [order for order, _ in panel]
        for menu in _subsets(range(h)):
            change = sum(_win(row, menu) for row in panel)
            assert change == int(len(menu) == h)
            # Split panels prove the unknown-rank threshold.
            j = (len(panel) + 1) // 2
            assert (sum(_win(row, menu) for row in panel[:j]) -
                    sum(-_win(row, menu) for row in panel[j:])) == change
        assert admission_coefficients(orders, h - 1) is None
        _verify_recipe(orders[:-1], h - 1)
        _verify_recipe(orders, h)
        # All proper nonempty prefixes occur. The unique stencil is unstable.
        result = _verify_recipe([order[:-1] for order in orders], h - 1)
        assert sum(map(abs, result.values())) == 2**h - 2
    for pair in combinations(permutations(range(4)), 2):
        _verify_recipe(pair, 2)
    # Many prefixes are shattered but a shared top identity still identifies G.
    _verify_recipe([(0,) + p for p in permutations(range(1, 6))], 1)
    assert admission_coefficients([[], []], 1) == {}
    _verify_recipe([[1], [3, 1], [], [2, 3, 1]], 2)


def _winner_checks():
    for k in range(1, 6):
        ordinary = set(range(k))
        special = k
        panel = []
        for predecessors in _subsets(range(k)):
            row = sorted(predecessors) + [special] + sorted(ordinary - predecessors)
            panel.append((row, (-1)**len(predecessors)))
        for menu in _subsets(range(k + 1)):
            hist = {}
            signal = 0
            for row, sign in panel:
                order = tuple(j for j in row if j in menu)
                if special in menu:
                    hist[order] = hist.get(order, 0) + sign
                    if order[0] == special:
                        signal += sign
            if len(menu) <= k:
                assert not any(hist.values()) and signal == 0
            else:
                assert signal == 1
    for k in range(1, 8):
        n = 2**k
        signs = [(-1)**bin(j).count("1") for j in range(n)]
        for m in [n, n + 3]:
            assert not any(_dot(signs, _weights(m, t)) for t in range(1, k + 1))
            assert _dot(signs, _weights(m, m)) == 1


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _weights(m, t):
    return ([F(comb(m - r, t - 1), comb(m, t)) for r in range(1, m + 1)]
            if t else [F(0)] * m)


def _osc(z):
    return max([0] + z) - min([0] + z)


def _basic_checks():
    for m in range(2, 9):
        for k in range(1, m):
            s = F(k, m)
            for menu in _subsets(range(m)):
                gain = sum((-(1 - s) if j in menu else s * bool(menu))
                           for j in range(m)) / m
                assert gain == (s - F(len(menu), m) if menu else 0)
                if len(menu) <= k:
                    assert gain >= 0
            eps = F(k - 1, 2 * m)
            hard = [1 - s + eps] + [eps - s] * (m - 1)
            assert _osc(hard) == 1
            for t in range(1, k + 1):
                assert abs(_dot(hard, _weights(m, t))) <= eps
    m, k = 8, 4
    w = [_weights(m, t) for t in range(k + 1)]
    y = [0, 1, F(1, 2), 0, 0, 0, 1, F(3, 14)]
    lam = [1, 0, 5]
    b = _dot(y, w[1])
    f = [0] + [_dot(y, wt) - b for wt in w[1:]]
    assert f == sorted(f)
    v = [w[1][i] - int(i == 0) +
         sum(lam[t - 2] * (w[t][i] - w[t - 1][i]) for t in range(2, k + 1))
         for i in range(m)]
    assert sum(map(abs, v)) / 2 == b - y[0] == F(19, 56)
    z = [a - F(2, 3) for a in [1, 0, F(2, 3), 1, 1, F(2, 3), 0, 1]]
    assert _osc(z) == 1 and all(_dot(z, row) == 0 for row in w)
    c = [F(-4, 3), F(14, 3), F(-28, 3), 7]
    v = [int(i == 0) - _dot(c, [row[i] for row in w[1:]]) for i in range(m)]
    assert (sum(map(abs, v)) + abs(1 - sum(c))) / 2 == z[0] == F(1, 3)


def _general_binom(x, j):
    return comb(x, j) if x >= 0 else (-1)**j * comb(j - x - 1, j)


def _projection(m, d):
    """Only the endpoint column, computed independently with exact integers."""
    endpoint = [F(0)] * m
    for j in range(d):
        def bracket(x):
            return comb(x, j) * _general_binom(x - m, j)

        g = [sum((-1)**(j - i) * comb(j, i) * bracket(x + i)
                 for i in range(j + 1)) for x in range(m)]
        assert g[0] == (-1)**j * comb(m - 1, j)
        norm = _dot(g, g)
        assert norm == comb(2 * j, j) * comb(m + j, 2 * j + 1)
        for i in range(m):
            endpoint[i] += F(g[i] * g[0], norm)
    p = prod(F(m - i, m + i - 1) for i in range(1, d + 1))
    assert 1 - endpoint[0] == p
    assert sum(x * x for x in endpoint) == endpoint[0]
    return endpoint


def _projected_lower(m, d):
    h = _projection(m, d)
    u = [int(i == 0) - hi for i, hi in enumerate(h)]
    assert u[0] == _dot(u, u)
    assert sum(u) == 0
    if 2 * d * d <= m:
        assert max(map(abs, u)) == u[0]
    return [x / _osc(u) for x in u]


def _projection_checks():
    for m in range(2, 13):
        for k in range(1, m):
            z = _projected_lower(m, k)
            assert _osc(z) == 1
            for t in range(1, k + 1):
                w = _weights(m, t)
                assert _dot(w, z) == 0
                assert sum((-1)**j * comb(k, j) * w[j] for j in range(k + 1)) == 0
            if k == m - 1:
                assert z[0] == F(1, comb(m, m // 2))
            h = _projection(m, (k + 1) // 2)
            p = [x * x / h[0] for x in h]
            assert sum(p) == 1 and p[0] == h[0]
            tmp = p
            for _ in range(k):
                tmp = [b - a for a, b in zip(tmp, tmp[1:])]
            assert not any(tmp)


def _delta_w_checks():
    for m in range(2, 11):
        for t in range(1, m + 1):
            w, last = _weights(m, t), _weights(m, t - 1)
            for r in range(m):
                n = m - r - 1
                p0 = F(comb(n, t - 1), comb(m - 1, t - 1))
                p1 = F(r * comb(n, t - 2), comb(m - 1, t - 1)) if t > 1 else 0
                assert m * w[r] == t * p0
                assert m * (w[r] - last[r]) == p0 - p1
                for j in range(m):
                    diff = sum((-1)**i * comb(j, i) * w[i] for i in range(j + 1))
                    assert diff == F(comb(t, j + 1), comb(m, j + 1))


def _small_fraction_checks():
    for m, k in [(24, 3), (63, 4), (64, 8), (75, 8)]:
        R = m // k
        A = F(comb(m - 1, k - 1), R * comb(m - R, k - 1))
        y = [0] + [1] * (R - 1) + [1 - A] * (m - R)
        b = _dot(y, _weights(m, 1))
        f = [0] + [_dot(y, _weights(m, t)) - b for t in range(1, k + 1)]
        assert _osc(y) == 1 and f == sorted(f) and b >= 1 - F(4 * k, m)
    for m, k, degree in [(384, 6, 4), (512, 8, 2), (768, 8, 6)]:
        M = degree * m // (32 * k)
        z = _projected_lower(M, degree)
        prev = 0
        for t in range(1, k + 1):
            gain = _dot(z, _weights(m, t))
            assert abs(gain) <= F(k, m * 2**degree)
            assert abs(m * (gain - prev)) <= 1
            prev = gain
        R = m // k
        # Use a rational lower bound on the increment instead of R/e-1.
        scale = R * F(comb(m - R, k - 1), comb(m - 1, k - 1)) - 1
        v = [0] + [1 / scale] * (R - 1)
        for sign in (-1, 1):
            zz = z + [0] * (m - len(z))
            vv = v + [0] * (m - len(v))
            profile = [(u + sign * x) / (1 + 1 / scale) for u, x in zip(vv, zz)]
            assert _osc(profile) <= 1 and sign * profile[0] > 0
            f = [_dot(profile, _weights(m, t)) for t in range(k + 1)]
            assert f == sorted(f)


def _chebyshev(n, x):
    a, b = 1, x
    for _ in range(n):
        a, b = b, 2 * x * b - a
    return a


def _increment_checks():
    for m, k in [(4, 1), (8, 4), (8, 7), (16, 14), (32, 31), (40, 8)]:
        a = F(m - k, m)
        n = isqrt((16 * m - 1) // (m - k)) + 1
        assert (n - 1)**2 * a < 16 <= n**2 * a
        gains = [F(0)]
        for t in range(1, m + 1):
            v = F(m - t, m)
            f = (1 - _chebyshev(n, 1 - 2 * v)) / (2 * n**2 * v) if v else 1
            gains.append(gains[-1] + (v - a) * f**4 / m)
        assert gains[-1] <= -a * a / 10000
        assert gains[:k + 1] == sorted(gains[:k + 1])
        # Independent triangular inversion, valid also if polynomial degree >= m.
        profile = []
        for t in range(m, 0, -1):
            weights = _weights(m, t)
            profile.append((gains[t] - _dot(profile, weights)) / weights[m - t])
        D = 4 * n - 3
        assert max(map(abs, profile)) <= 2**(2 * D + 1) * 7**(4 * n)
        assert [_dot(profile, _weights(m, t)) for t in range(m + 1)] == gains


if __name__ == "__main__":
    _basic_checks()
    _finite_checks()
    _winner_checks()
    _projection_checks()
    _delta_w_checks()
    _small_fraction_checks()
    _increment_checks()
    print("admission: exact synthetic checks passed")
