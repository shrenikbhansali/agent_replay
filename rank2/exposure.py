"""Independent exact synthetic witnesses for exposure.md.

Use python3 -B -m rank2.exposure. No archives or empirical orders. Statistical
helpers require NumPy. The finite witness calculations use exact fractions.
A ranking is highest first, after any tie priority. A layout consists of
distinct same-size groups, visited with equal weights.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from functools import lru_cache


# These literals are enough to audit the 16-name example without finite fields.
D16 = tuple(tuple(int(v, 16) for v in name) for name in (
    "0123 4567 89ab cdef "
    "05af 41eb 8d27 c963 "
    "09e7 4da3 816f c52b "
    "0d6b 492f 85e3 c1a7 "
    "048c 159d 26ae 37bf"
).split())
SIGMA = (0, 1, 4, 5, 2, 3, 6, 7, 9, 8, 13, 12, 11, 10, 15, 14)
RHO = (0, 1, 2, 9, 7, 11, 3, 14, 13, 4, 12, 15, 8, 5, 10, 6)
P = frozenset({1, 2, 3, 4, 5, 7, 14, 15})
E16 = tuple(tuple(SIGMA[x] for x in group) for group in D16)


def _relabel(ranking, assignment):
    return tuple(assignment[p] for p in ranking)


def _panel(order, sigma, passes, reverse=True):
    for flip in (False, True):
        for base in ([order, order[::-1]] if reverse else [order]):
            a, b = base, _relabel(base, sigma)
            y = tuple(int((x in passes) != flip) for x in range(len(order)))
            yield (y, b, a) if flip else (y, a, b)


def panel16(translated=False):
    """Four rows or the 64-row extension. Output (grades, order A, order B)."""
    for shift in range(16 if translated else 1):
        assignment = tuple(x ^ shift for x in range(16))
        for y, a, b in _panel(RHO, SIGMA, P):
            yield (tuple(y[i] for i in assignment), _relabel(a, assignment),
                   _relabel(b, assignment))


def winner_counts(order, layout):
    """Counts by name, not rank."""
    rank = {j: i for i, j in enumerate(order)}
    wins = Counter(min(group, key=rank.__getitem__) for group in layout)
    return tuple(wins[j] for j in range(len(order)))


def traded_mass(order, layout, other):
    """Exact total variation between two menu winner distributions on one item."""
    a, b = winner_counts(order, layout), winner_counts(order, other)
    return sum(max(F(0), F(x, len(layout)) - F(y, len(other))) for x, y in zip(a, b))


def pair_bound(t, k):
    """Equation (2) with the integral rounding correction."""
    if not 2 <= k <= t:
        raise ValueError("require 2 <= k <= t")
    m = (t + k - 3) // (k - 1)
    return 1 - F(m * k, t) + F(comb(m, 2) * k * (k - 1), t * (t - 1))


def _binom(n, j):
    return comb(n, j) if 0 <= j <= n else 0


def band_probabilities(order, band, k, law):
    """Conditional-count intervention. Exact when law uses Fraction values."""
    t, s = len(order), len(band)
    weights = [0] * t
    if set(order) != set(range(t)) or not set(band) <= set(order):
        raise ValueError("bad order or band")
    if sum(law.values()) != 1 or any(prob < 0 for prob in law.values()):
        raise ValueError("use an exact distribution")
    for n, prob in law.items():
        if not prob:
            continue
        total = _binom(s, n) * _binom(t - s, k - n)
        if not total:
            raise ValueError("infeasible band count")
        h = l = 0
        for j in reversed(order):
            c = int(j in band)
            num = _binom(h, n - c) * _binom(l, k - n - 1 + c)
            weights[j] += prob * F(num, total)
            h += c
            l += 1 - c
    return weights


def _is_design(layout, q):
    t = q * q
    assert len(layout) == q * (q + 1)
    assert len({frozenset(block) for block in layout}) == len(layout)
    assert all(len(set(g)) == len(g) == q for g in layout)
    for start in range(0, len(layout), q):
        assert sorted(x for g in layout[start:start + q] for x in g) == list(range(t))
    pair_totals = Counter(pair for g in layout for pair in combinations(sorted(g), 2))
    assert pair_totals == Counter(combinations(range(t), 2))


def _check_affine_panel(panel, d, e, q, pair_contingencies=False, uniform_shares=False):
    _is_design(d, q)
    _is_design(e, q)
    m, t, n = q * (q + 1), q * q, len(panel)
    diam = F(q - 2, 2 * q)
    assert pair_bound(t, q) == diam
    scores = []
    full = [0, 0]
    named_pairs = [Counter(), Counter()]
    shares = [[Counter() for _ in range(3)] for _ in range(2)]
    ranked_grades = [0] * t
    assert all(sum(y[j] for y, _, _ in panel) * 2 == n for j in range(t))
    for y, a, b in panel:
        assert sorted(a) == sorted(b) == list(range(t))
        assert [y[j] for j in a] == [y[j] for j in b]
        if q == 4:
            assert a[0] == b[0]
            assert sum(y) == 8
        ranked_grades = [u + y[j] for u, j in zip(ranked_grades, a)]
        cells = []
        for judge, order in enumerate((a, b)):
            full[judge] += y[order[0]]
            shares[judge][2][order[0]] += 1
            for s, r in combinations(range(t), 2):
                pick = s if order.index(s) < order.index(r) else r
                named_pairs[judge][s, r, y[s], y[r], pick] += 1
            assert traded_mass(order, d, e) == diam
            for design, layout in enumerate((d, e)):
                counts = winner_counts(order, layout)
                for j, name in enumerate(order):
                    assert counts[name] >= max(q + 1 - j, 0)
                    shares[judge][design][name] += counts[name]
                cells.append(sum(p * v for p, v in zip(counts, y)))
        assert cells[0] - cells[1] == cells[3] - cells[2] == m * diam
        scores.append(tuple(cells))
    for judge in range(2):
        assert full[judge] * 2 == n
        if uniform_shares:
            for choices in shares[judge]:
                assert len(choices) == t and len(set(choices.values())) == 1
    if pair_contingencies:
        assert named_pairs[0] == named_pairs[1]
    assert all(2 * x == n for x in ranked_grades)
    # Uniform subsets of every width select rank r with these weights.
    for k in range(1, t + 1):
        hit = sum(x * comb(t - 1 - r, k - 1) for r, x in enumerate(ranked_grades))
        assert F(hit, n * comb(t, k)) == F(1, 2)
    vals = tuple(F(sum(col), n * m) for col in zip(*scores))
    assert vals == ((1 + diam) / 2, (1 - diam) / 2, (1 - diam) / 2, (1 + diam) / 2)
    return scores


def _check16():
    # Check both the affine group structure and translation preservation explicitly.
    assert all(SIGMA[SIGMA[i]] == i for i in range(16))
    assert all(SIGMA[x ^ y] == SIGMA[x] ^ SIGMA[y] for x in range(16) for y in range(16))
    for layout in (D16, E16):
        plane = set(map(frozenset, layout))
        assert all({frozenset(j ^ a for j in g) for g in layout} == plane for a in range(16))
    expected = [(13, 8, 8, 13), (9, 4, 4, 9), (12, 7, 7, 12), (16, 11, 11, 16)]
    tiny = list(_panel(RHO, SIGMA, P, reverse=False))
    assert _check_affine_panel(tiny, D16, E16, 4) == expected[::2]
    assert _check_affine_panel(list(panel16()), D16, E16, 4, True) == expected
    assert _check_affine_panel(list(panel16(True)), D16, E16, 4, True, True) == expected * 16
    easy = {0, 1, 2, 3, 4, 5, 8, 14}
    assert all(easy.intersection(group) for group in D16 + E16)


def _plane(q):
    """Line groups for q prime or q=4. For GF(4), w^2=w+1."""
    if q == 4:
        def add(x, y):
            return x ^ y

        def mul(x, y):
            z = (x << 1) ^ (7 if x >= 2 else 0)
            return (0, x, z, x ^ z)[y]
    else:
        def add(x, y):
            return (x + y) % q

        def mul(x, y):
            return x * y % q
    block = [tuple(x + q * add(mul(x, slope), offset) for x in range(q))
             for slope in range(q) for offset in range(q)]
    block.extend(tuple(x + q * y for y in range(q)) for x in range(q))
    return tuple(block), mul


def _check_planes():
    assert _plane(4)[0] == D16
    assert pair_bound(4, 2) == 0
    for q in (3, 4, 5, 7):
        d, mul = _plane(q)
        _is_design(d, q)
        names = tuple(range(q * q))
        arc = [x + q * mul(x, x) for x in range(q)]
        lead = arc + [q * y for y in range(1, q)]
        order = lead + sorted(set(names) - set(lead))
        remap = {v: i for i, v in enumerate(order)}
        e = tuple(_relabel(group, remap) for group in d)
        _is_design(e, q)
        assert traded_mass(names, d, e) == F(q - 2, 2 * q)
    d, _ = _plane(3)
    sigma = (0, 4, 5, 7, 1, 2, 6, 3, 8)
    e = tuple(_relabel(group, sigma) for group in d)
    rows = list(_panel((0, 1, 2, 6, 7, 8, 4, 3, 5), sigma, {1, 2, 4, 5}, reverse=False))
    _check_affine_panel(rows, d, e, 3)


def _check_bands():
    cases = [
        (16, 3, 8, ((2, 1, 7, 0), (0, 7, 1, 2)), 10),
        (31, 4, 11, ((9, 0, 22, 0, 0), (0, 24, 4, 0, 3)), 31),
    ]
    for t, k, s, laws, den in cases:
        weights = []
        for counts in laws:
            law = {n: F(c, den) for n, c in enumerate(counts)}
            assert sum(v * n for n, v in law.items()) == F(s * k, t)
            assert sum(v * n * (n - 1) for n, v in law.items()) == F(
                s * (s - 1) * k * (k - 1), t * (t - 1))
            v = band_probabilities(range(t), set(range(s)), k, law)
            assert sum(v) == 1
            weights.append(v)
            if t == 16:
                # Compare a nonmonotone order and all pair probabilities directly.
                order = tuple(sorted(range(t), key=lambda j: 5 * j % t))
                winner = [0] * t
                pairs = Counter()
                for block in combinations(range(t), k):
                    n = sum(j < s for j in block)
                    mass = law[n] / (comb(s, n) * comb(t - s, k - n))
                    winner[min(block, key=order.index)] += mass
                    for pair in combinations(block, 2):
                        pairs[pair] += mass
                assert set(pairs.values()) == {F(k * (k - 1), t * (t - 1))}
                assert winner == band_probabilities(order, set(range(s)), k, law)
        diff = [u - v for u, v in zip(*weights)]
        assert sum(abs(x) for x in diff) / 2 == pair_bound(t, k)
        assert -sum(diff[:s]) == pair_bound(t, k)


def _check_invariance():
    # One representative placement suffices up to a permutation of labels.
    for k in (3, 4, 5):
        d, _ = _plane(k)
        # Pair 0 with (0,1), 1 with (1,1), c=2 with (0,c).
        pairs = [(0, k), (1, 1 + k), (2, 2 * k)]
        switched, expected = Counter(), Counter()
        for e in product((0, 1), repeat=3):
            sign = (-1)**sum(e)
            perm = list(range(k * k))
            for bit, (i, j) in zip(e, pairs):
                if bit:
                    perm[i], perm[j] = perm[j], perm[i]
            for block in d:
                switched[frozenset(_relabel(block, perm))] += sign
            expected[frozenset(perm[:k])] += sign
        assert +switched == +expected and -switched == -expected
        assert len(expected) == 8
    # Exact local sensitivity to each adjacent reachable grade difference.
    for k in (3, 4):
        t = k * k
        for r in range(3, t - k + 1):
            pairs = [(0, r + 1), (1, r + 2), (r - 1, r)]
            fixed = tuple(range(r + 3, r + k))
            linkage = [0] * t
            for e in product((0, 1), repeat=3):
                menu = [p[bit] for p, bit in zip(pairs, e)] + list(fixed)
                assert len(menu) == k and max(menu) < t
                linkage[min(menu)] += (-1)**sum(e)
            assert linkage == [int(i == r - 1) - int(i == r) for i in range(t)]



# Exact combinatorial formulas evaluated in floating point for arbitrary menu
# payoffs. NumPy is imported lazily. The rational witnesses above are separate.
MENUS16 = tuple(combinations(range(16), 4))


@lru_cache(maxsize=1)
def _geometry():
    import numpy as np
    result = {}
    for degree in (1, 2, 3):
        faces = tuple(combinations(range(16), degree))
        lookup = {face: j for j, face in enumerate(faces)}
        parts = np.asarray([[lookup[face] for face in combinations(menu, degree)]
                            for menu in MENUS16], dtype=np.intp)
        cofaces = [[] for _ in faces]
        for i, row in enumerate(parts):
            for j in row:
                cofaces[j].append(i)
        result[degree] = (parts, np.asarray(cofaces, dtype=np.intp))
    return result


def _residual(f):
    """Uniform least-squares residual against all pair-inclusion columns."""
    import numpy as np
    a = np.asarray(f, dtype=np.float64)
    if a.shape != (1820,) or not np.isfinite(a).all():
        raise ValueError("expected 1,820 finite menu payoffs in lexicographic order")
    z = a - a.mean()
    geo = _geometry()
    pairs = geo[2][0]
    # pair j -> coefficient after inversion of the pair Gram matrix
    node = z[geo[1][1]].sum(axis=1) / 78.0
    lhs = z[geo[2][1]].sum(axis=1)
    pos = np.triu_indices(16, k=1)
    coefficients = (lhs - 12.0 * (node[pos[0]] + node[pos[1]])) / 66.0
    return z - coefficients[pairs].sum(axis=1)


def layout_covariance(f, g=None):
    """Covariance over ONE common uniform relabeling of the affine plane.

    f and g must each index all 1,820 four-name menus in lexicographic order
    (itertools.combinations(range(16), 4)), using the same physical names.
    Individual items, judge differences or weighted population means are valid.
    Omitting g returns the variance. Squared units of the inputs. No sampling.
    """
    import numpy as np
    f0 = _residual(f)
    g0 = f0 if g is None else _residual(g)
    sets = _geometry()[3][1]
    ft = f0[sets].sum(axis=1)
    gt = ft if g is None else g0[sets].sum(axis=1)
    return float((154.0 * np.dot(f0, g0) + 8.0 * np.dot(ft, gt)) / (3300 * 1820))


def layout_variance(f):
    """Same as layout_covariance(f)."""
    return layout_covariance(f)


def layout_influence(f):
    """Return vector a, so dot(g, a) gives layout_covariance(f, g)."""
    h = _residual(f)
    faces, cofaces = _geometry()[3]
    loads = h[cofaces].sum(axis=1)
    return _residual(154.0 * h + 8.0 * loads[faces].sum(axis=1)) / (3300 * 1820)


@lru_cache(maxsize=1)
def _grade_kernel():
    import numpy as np
    minimum = np.asarray([m[0] for m in MENUS16])
    # Ranks 1 and 2 have fixed masses. Center reachable ranks 3-13 on rank 13.
    residuals = np.stack([_residual(minimum == j) for j in range(2, 12)])
    triples = residuals[:, _geometry()[3][1]].sum(axis=2)
    return (154 * np.einsum("ij,kj->ik", residuals, residuals)
            + 8 * np.einsum("ij,kj->ik", triples, triples)) / (3300 * 1820)


def item_variances(ranked_grades):
    """Return one layout variance for each (n, 16) best-first grade vector.

    No names or cache of repeated grade words are needed. These marginal
    variances cannot be averaged to obtain the variance of a panel average.
    """
    import numpy as np
    a = np.asarray(ranked_grades, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 16 or not np.isfinite(a).all():
        raise ValueError("expected n by 16 finite grades in best-first order")
    z = a[:, 2:12] - a[:, 12:13]
    return np.maximum(np.einsum("ni,ij,nj->n", z, _grade_kernel(), z), 0.0)


def item_covariances(f, orders, ranked_grades, batch_size=256):
    """Per-item covariance against one fixed menu payoff vector f.

    orders and ranked_grades are both n by 16, best first. Each orders row lists
    the physical IDs 0..15 in that order. Supply grades in the same order. This
    computes covariance of f with every item under common random layouts.
    """
    import numpy as np
    order = np.asarray(orders)
    a = np.asarray(ranked_grades, dtype=np.float64)
    if (order.shape != a.shape or a.ndim != 2 or a.shape[1] != 16 or
            not np.issubdtype(order.dtype, np.integer) or
            not np.all(np.sort(order, axis=1) == np.arange(16)) or
            not np.isfinite(a).all() or batch_size < 1):
        raise ValueError("expected aligned n by 16 orders and grades, positive batch size")
    coeff = layout_influence(f)
    cols = np.asarray(MENUS16).T
    answer = np.empty(len(a), dtype=np.float64)
    for i in range(0, len(a), batch_size):
        sl = slice(i, i + batch_size)
        # Positions 0..15 fit in a byte, reducing gather overhead.
        rank = np.argsort(order[sl], axis=1).astype(np.uint8)
        best = rank[:, cols[0]]
        for j in cols[1:]:
            np.minimum(best, rank[:, j], out=best)
        payoff = np.take_along_axis(a[sl], best, axis=1)
        answer[sl] = np.einsum("ij,j->i", payoff, coeff)
    return answer


def _check_random_layout():
    import numpy as np
    from math import isclose

    def equal(a, b):
        assert isclose(a, b, abs_tol=1e-15, rel_tol=1e-11), (a, b)

    n = len(MENUS16)
    idx = {menu: j for j, menu in enumerate(MENUS16)}
    f = np.zeros(n)
    f[0] = 1
    # Direct covariance of two individual menu indicators from the five
    # possible intersection sizes, with no projection formula.
    for overlap in range(5):
        g = np.zeros(n)
        g[idx[tuple(range(4 - overlap, 8 - overlap))]] = 1.0
        conditional = {0: F(3, 495), 1: F(16, 880), 4: F(1)}.get(overlap, F(0))
        expected = conditional / (n * 20) - F(1, n * n)
        equal(layout_covariance(f, g), float(expected))
        equal(layout_influence(f) @ g, float(expected))
    pure = []
    for d in (2, 3, 4):
        y = np.asarray([prod(int(2 * j in s) - int(2 * j + 1 in s) for j in range(d))
                        for s in MENUS16], dtype=float)
        pure.append(y)
        equal(layout_variance(y), [0, 39 / 550, 7 / 150][d - 2] * np.mean(y * y))
    equal(layout_covariance(pure[1], pure[2]), 0.0)
    panel = list(panel16(True))
    order = np.asarray([a for _, a, _ in panel])
    grades = np.asarray([[y[j] for j in a] for y, a, _ in panel])
    # Continuous synthetic grade words, varying orders and panel weights.
    rng = np.random.default_rng(0)
    grades = np.vstack((grades, rng.uniform(size=(4, 16)), np.ones((1, 16))))
    order = np.vstack((order, order[:5]))
    cols = np.asarray(MENUS16)
    items = np.asarray([y[np.argsort(a)[cols].min(axis=1)] for y, a in zip(grades, order)])
    f = items.mean(axis=0)
    g = items[0]
    equal(layout_variance(f), layout_covariance(f, f))
    equal(layout_influence(f) @ g, layout_covariance(f, g))
    cov = item_covariances(f, order, grades, batch_size=11)
    equal(cov.mean(), layout_variance(f))
    var = item_variances(grades)
    for i, y in enumerate(items):
        equal(var[i], layout_variance(y))
        equal(cov[i], layout_covariance(f, y))
    assert var[-1] == 0


if __name__ == "__main__":
    _check16()
    _check_planes()
    _check_bands()
    _check_invariance()
    _check_random_layout()
    print("exposure: synthetic checks passed")
