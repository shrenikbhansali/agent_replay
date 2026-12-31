"""Tiny exhaustive checks. Run from the repository via python3 -m rank2.theory_test."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb
from random import Random
import unittest

from rank2.rotation import _combine, _options, bounds, curve_bounds, witness


def rotate(row, start):
    return row[start:] + row[:start]


def rows_of_size(m):
    for ones in combinations(range(2*m), m):
        yield tuple(int(i in ones) for i in range(2*m))


def matrix(order, p):
    return tuple(tuple(int(order.index(i) < order.index(j))
                       for j in range(p, len(order))) for i in range(p))


def matches(W):
    return tuple(sum(line[j] for line, j in zip(W, perm))
                 for perm in permutations(range(len(W))))


def wins(row, k):
    return sum(row[subset[0]] for subset in combinations(range(len(row)), k))


def relative(totals):
    return tuple(x - totals[0] for x in totals)


def possibilities(p, n):
    # Enumerate labeled strict ranks. Use integer marginals n for each pass
    # and p for each failure. The uniform grid gives one base total. Every
    # rectangle change from that grid remains an admissible file.
    for order in permutations(range(p + n)):
        W = matrix(order, p)
        row = tuple(int(i < p) for i in order)
        if p == n:
            scores = tuple(n*v for v in matches(W))
        else:
            b = sum(map(sum, W))
            scores = (b,) + tuple(b+W[i][j]+W[0][0]-W[i][0]-W[0][j]
                                 for i in range(1, p) for j in range(1, n))
        yield row, W, scores


class RotationTest(unittest.TestCase):
    def test_exact_classes_and_anchors(self):
        for p, n in ((1, 1), (1, 4), (2, 2), (3, 3), (2, 3), (2, 4), (4, 2)):
            classes = defaultdict(set)
            local_anchor, both_anchors = {}, {}
            for row, W, scores in possibilities(p, n):
                sig = relative(scores)
                classes[sig].add((row, scores[0]))
                pos, neg = sum(W[0]), sum(line[0] for line in W)
                self.assertEqual(row, local_anchor.setdefault((scores, pos), row))
                self.assertEqual(row, both_anchors.setdefault((sig, pos, neg), row))
            for group in classes.values():
                # The converse quantifies over alternative assignments of
                # labeled scores, even when the grade string stays unchanged.
                row, value = next(iter(group))
                reached = set()
                for j in range(p+n):
                    i = sum(row[:j])
                    shifted = value + (j-i)*p - i*n
                    reached.add((rotate(row, j), shifted))
                self.assertEqual(group, reached)

    def test_row_and_column_only_signed_differences(self):
        # Both signs in a single additive component. The matrices differ
        # although all indexed matchings and the entire grade string agree.
        for u, v in (((0, 2, 3, 1), (1, 2, 3, 0)),
                     ((2, 0, 1, 3), (3, 0, 1, 2))):
            a, b = matrix(u, 2), matrix(v, 2)
            self.assertNotEqual(a, b)
            self.assertEqual(matches(a), matches(b))
            self.assertEqual({x-y for s, t in zip(a, b) for x, y in zip(s, t)},
                             {-1, 1})
            self.assertEqual(tuple(i < 2 for i in u), tuple(i < 2 for i in v))

    def test_local_extrema(self):
        for m in range(1, 5):
            identified = 0
            for row in rows_of_size(m):
                order = [0]*len(row)
                pos, neg = 0, m
                for i, y in enumerate(row):
                    order[i] = pos if y else neg
                    pos += y
                    neg += 1 - y
                a = matches(matrix(order, m))
                b = bounds([row])
                self.assertEqual((min(a), max(a)), (b["match_min"], b["match_max"]))
                identified += b["local_min"] == b["local_max"]
                for k in range(1, 2*m + 1):
                    values = []
                    for cut in range(2*m):
                        new = rotate(row, cut)
                        if matches(matrix(rotate(order, cut), m)) == a:
                            values.append(wins(new, k))
                    for pooled in (True, False):
                        out = curve_bounds([row], k, pooled)
                        self.assertEqual((out["min"], out["max"]),
                                         (min(values), max(values)))
            self.assertEqual(identified*(m+1), 2*comb(2*m, m))

    def test_pooled_labeled_orders(self):
        # No rotation assumption in the competing worlds. Enumerate all
        # labeled strict orders independently in both rows.
        m = 2
        groups = defaultdict(set)
        orders = list(permutations(range(2*m)))
        for pair in product(orders, repeat=2):
            row_scores = [matches(matrix(order, m)) for order in pair]
            sums = tuple(sum(x) for x in product(*row_scores))
            rows = tuple(tuple(int(i < m) for i in order) for order in pair)
            groups[sums].add(rows)
        for group in groups.values():
            grades = {tuple(row[0] for row in panel) for panel in group}
            for panel in group:
                b = bounds(panel)
                targets = {g for g in product((0, 1), repeat=2)
                           if b["pooled_min"] <= sum(g) <= b["pooled_max"]}
                self.assertEqual(grades, targets)
                for k in range(1, 2*m + 1):
                    vals = [sum(wins(row, k) for row in seq) for seq in group]
                    out = curve_bounds(panel, k)
                    self.assertEqual((out["min"], out["max"]), (min(vals), max(vals)))
                for g in product((0, 1), repeat=2):
                    if g not in targets:
                        with self.assertRaises(ValueError):
                            witness(panel, g)
                        continue
                    cuts = witness(panel, g)
                    rotated = tuple(rotate(row, i) for row, i in zip(panel, cuts))
                    self.assertIn(rotated, group)
                    self.assertEqual(tuple(row[0] for row in rotated), g)

    def test_independent_random_panels(self):
        rng = Random(962)
        for m in (2, 3, 4):
            for _ in range(4):
                panel = rng.choices(list(rows_of_size(m)), k=3)
                b = bounds(panel)
                for pooled in (True, False):
                    rule = "pooled" if pooled else "local"
                    for count in range(-1, 5):
                        if not b[rule+"_min"] <= count <= b[rule+"_max"]:
                            with self.assertRaises(ValueError):
                                witness(panel, count, pooled)
                            continue
                        cuts = witness(panel, count, pooled)
                        self.assertEqual(sum(row[i] for row, i in zip(panel, cuts)), count)
                        shifts = [i - 2*sum(row[:i]) for row, i in zip(panel, cuts)]
                        self.assertEqual(sum(shifts), 0)
                        if not pooled:
                            self.assertFalse(any(shifts))
                    for k in range(1, 2*m+1):
                        vals = []
                        for cuts in product(range(2*m), repeat=3):
                            shifts = [i - 2*sum(row[:i]) for row, i in zip(panel, cuts)]
                            if sum(shifts) or (not pooled and any(shifts)):
                                continue
                            vals.append(sum(wins(rotate(row, i), k)
                                            for row, i in zip(panel, cuts)))
                        result = curve_bounds(panel, k, pooled)
                        self.assertEqual((result["min"], result["max"]),
                                         (min(vals), max(vals)))

    def test_fast_dp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("NumPy unavailable")
        panel = Random(1962).choices(list(rows_of_size(4)), k=33)
        for k in (3, 5, 7):
            out = curve_bounds(panel, k)
            weights = [comb(7-i, k-1) for i in range(8)]
            tables = [_options(row, weights) for row in panel]
            self.assertEqual(_combine(tables, out["denominator"], False),
                             (out["min"], out["max"]))

    def test_histogram_insufficient_for_smaller_slates(self):
        for raw, expected in (("11011000", 60), ("11100100", 65)):
            row = tuple(map(int, raw))
            a, b = iter(range(4)), iter(range(4, 8))
            order = [next(a) if y else next(b) for y in row]
            self.assertEqual(sorted(matches(matrix(order, 4))), [3]*12 + [4]*12)
            info = curve_bounds([row], 4)
            self.assertEqual(info["min"], expected)
            self.assertEqual(info["max"], expected)
            self.assertEqual(info["denominator"], 70)

    def test_finite_average_counterexample(self):
        a = matches(matrix((0, 3, 4, 1, 5, 2), 3))
        b = matches(matrix((3, 0, 1, 4, 2, 5), 3))
        self.assertEqual([x-y for x, y in zip(a, b)], [-1, 1, -1, 0, 0, -1])

    def test_fixed_cost_direct(self):
        # Complete U-statistic over arbitrary three-subsets. Verify
        # delete-one identity and convexity with exact rational arithmetic.
        rng = Random(461)
        def mean(xs):
            return sum(xs, Fraction()) / len(xs)
        for _ in range(5):
            count, k = 7, 3
            kernels = [{s: rng.randint(-2, 2)
                        for s in combinations(range(count), k)} for _ in range(3)]
            prev, deltas = None, []
            for m in range(k, count+1):
                values, drops = [], []
                for kernel in kernels:
                    for S in combinations(range(count), m):
                        U = mean([kernel[s] for s in combinations(S, k)])
                        values.append(U)
                        if m > k:
                            drops.append(mean([
                                (mean([kernel[s] for s in combinations(smaller, k)]) - U)**2
                                for smaller in combinations(S, m-1)]))
                mu = mean(values)
                var = mean([(x - mu)**2 for x in values])
                if prev is not None:
                    deltas.append(m*var - prev)
                    self.assertEqual(deltas[-1], var - (m-1)*mean(drops))
                prev = m*var
            self.assertEqual(sorted(deltas), deltas)

    def test_crossed_distinct(self):
        A = [[1, -1, 0, 0], [0, 1, 1, 0], [1, 0, 1, -1]]
        p, n = len(A), len(A[0])
        def avg(xs):
            return sum(xs, Fraction()) / len(xs)
        def variance(xs):
            mu = avg(xs)
            return avg([(x - mu)**2 for x in xs])
        P, Q = variance(list(map(avg, A))), variance(list(map(avg, zip(*A))))
        R = variance(sum(A, [])) - P - Q
        f, g = Fraction(1, p-1), Fraction(1, n-1)
        G, D = R*f*g - P*f - Q*g, R*(1+f)*(1+g)
        for m in range(1, 4):
            pair, grid = [], []
            for x in combinations(range(p), m):
                for y in combinations(range(n), m):
                    grid.append(avg([A[i][j] for i in x for j in y]))
                    pair.extend(avg([A[i][j] for i, j in zip(x, yy)])
                                for yy in permutations(y))
            v1, v2 = m*variance(pair), m*variance(grid)
            if m > 1:
                self.assertEqual(v1 - last1, G)
                self.assertEqual(v2 - last2, G - D / (m*(m-1)))
            last1, last2 = v1, v2

    def test_integer_exposures_for_two_per_grade(self):
        # All 2 x 2 transport tables with the requested integer margins are
        # parameterized by their top left cell. Include repeated occurrences.
        orders = [(order[0] < 2, matrix(order, 2))
                  for order in permutations(range(4))]
        feasible = []
        for length in range(2, 7):
            for i, j in product(range(1, length), repeat=2):
                outcomes = defaultdict(set)
                for top, W in orders:
                    scores = tuple(x*W[0][0] + (i-x)*W[0][1] + (j-x)*W[1][0]
                                   + (length-i-j+x)*W[1][1]
                                   for x in range(max(0, i+j-length), min(i, j)+1))
                    outcomes[scores].add(top)
                identified = all(len(g) == 1 for g in outcomes.values())
                self.assertEqual(identified, i not in (j, length-j))
                if identified:
                    feasible.append(length)
        self.assertEqual(min(feasible), 4)

    def test_minimal_fixed_probes(self):
        orders = [(int(order[0] < 2), matrix(order, 2)) for order in permutations(range(4))]
        for size in range(1, 4):
            for pairs in combinations(product(range(2), repeat=2), size):
                local, pooled = defaultdict(set), defaultdict(set)
                for y, W in orders:
                    tag = tuple(W[i][j] for i, j in pairs)
                    local[(matches(W), tag)].add(y)
                    for z, V in orders:
                        other = tuple(V[i][j] for i, j in pairs)
                        scores = tuple(a+b for a, b in product(matches(W), matches(V)))
                        pooled[(scores, tag, other)].add(y + z)
                if size == 1:
                    self.assertTrue(any(len(g) > 1 for g in local.values()))
                self.assertEqual(all(len(g) == 1 for g in pooled.values()), size == 3)

    def test_invalid(self):
        for panel in ([], [[]], [[1, 0], [1, 1, 0, 0]], [[1, 2]], [[1, 1]]):
            with self.assertRaises(ValueError):
                bounds(panel)
        for k in (0, 5):
            with self.assertRaises(ValueError):
                curve_bounds([[1, 0, 1, 0]], k)


if __name__ == "__main__":
    unittest.main()
