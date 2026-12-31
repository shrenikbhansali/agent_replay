"""Small exact checks independent of the search code, with synthetic inputs."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
import unittest


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


@lru_cache(None)
def weights(t, k):
    return tuple(Q(comb(j, k - 1), comb(t, k)) for j in range(t))


def solve(a, b):
    """Gauss-Jordan, returning None for a singular square system."""
    matrix = [list(row) + [v] for row, v in zip(a, b)]
    for j in range(len(matrix)):
        i = next((i for i in range(j, len(matrix)) if matrix[i][j]), None)
        if i is None:
            return None
        matrix[j], matrix[i] = matrix[i], matrix[j]
        matrix[j] = [v / matrix[j][j] for v in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j and row[j]:
                matrix[i] = [x - row[j] * y for x, y in zip(row, matrix[j])]
    return tuple(row[-1] for row in matrix)


@lru_cache(None)
def radii(t, d):
    """Primal vertex enumeration. Work with 2z, saturating t-len(d) coordinates."""
    best = [Q(0)] * (t + 1)
    rows = [weights(t, u) for u in d]
    for free in combinations(range(t), len(d)):
        fixed = [j for j in range(t) if j not in free]
        a = [[row[j] for j in free] for row in rows]
        for sign in product((-1, 1), repeat=len(fixed)):
            rhs = [-dot(sign, [row[j] for j in fixed]) for row in rows]
            x = solve(a, rhs)
            if x is None or max(map(abs, x)) > 1:
                continue
            v = [Q(0)] * t
            for j, y in zip(free, x):
                v[j] = y
            for j, y in zip(fixed, sign):
                v[j] = y
            for k in range(1, t + 1):
                best[k] = max(best[k], dot(v, weights(t, k)) / 2)
    return tuple(best)


@lru_cache(None)
def interpolants(t, d, k):
    """All optimal interpolants, evaluated by explicit residuals."""
    ans = set()
    w = weights(t, k)
    for basis in combinations(range(t), len(d)):
        a = [[weights(t, s)[j] for s in d] for j in basis]
        c = solve(a, [w[j] for j in basis])
        if c is None:
            continue
        dist = sum(abs(w[j] - dot(c, [weights(t, s)[j] for s in d]))
                   for j in range(t))
        if dist == 2 * radii(t, d)[k]:
            ans.add(c)
    return ans


def measured_orders():
    # Slots 0,1 are passes and 2,3 failures. There are two perfect matchings.
    for order in permutations(range(4)):
        wins = tuple(sum(order.index(i) < order.index(j)
                         for i, j in enumerate(fails))
                     for fails in [(2, 3), (3, 2)])
        yield wins, tuple(int(i < 2) for i in order)


def identified(report_weights, target_weights, f):
    totals = {}
    for (a, x), (b, y) in product(measured_orders(), repeat=2):
        key = tuple(dot(report_weights, v) for v in product(a, b))
        value = dot(target_weights, [f(x), f(y)])
        if totals.setdefault(key, value) != value:
            return False
    return True


class Audit(unittest.TestCase):
    def test_noiseless_bounds_and_equality(self):
        strict, equal, crossing = 0, 0, 0
        for t in range(4, 7):
            for m in range(1, t - 2):
                for nodes in combinations(range(2, t + 1), m):
                    d = (1,) + nodes
                    for k in set(range(2, t + 1)) - set(nodes):
                        for s in nodes:
                            a, b = sorted((s, k))
                            for u in range(a + 1, b):
                                if u in d:
                                    continue
                                crossing += int(any(min(s, u) < j < max(s, u) for j in d))
                                d0 = tuple(j for j in d if j != s)
                                new = tuple(sorted(d0 + (u,)))
                                old_r = radii(t, d)[k]
                                new_r = radii(t, new)[k]
                                self.assertEqual(old_r == new_r, new_r == radii(t, d0)[k])
                                self.assertGreater(radii(t, new)[s], 0)
                                cs = interpolants(t, d, k)
                                self.assertTrue(cs)
                                for c in cs:
                                    self.assertGreaterEqual(
                                        old_r, new_r + abs(c[d.index(s)]) * radii(t, new)[s])
                                if s > k:
                                    self.assertGreater(old_r, new_r)
                                equal += int(old_r == new_r)
                                strict += int(old_r > new_r)
        self.assertTrue(strict and equal and crossing)

    def test_arbitrary_optimum_need_not_have_common_sign(self):
        z = [Q(i, 2) for i in (-1, 0, 1, 1, 0, -1, -1, 1)]
        self.assertEqual(dot(weights(8, 1), z), 0)
        self.assertEqual(dot(weights(8, 3), z), 0)
        self.assertEqual(dot(weights(8, 8), z), Q(1, 2))
        self.assertEqual(dot(weights(8, 2), z), Q(1, 56))

    def test_four_slot_example(self):
        orders = dict((word, wins) for wins, word in measured_orders())
        for word, expected in [
            ((1, 0, 0, 1), (Q(1, 2), Q(1, 2), Q(3, 4), 1)),
            ((0, 1, 1, 0), (Q(1, 2), Q(1, 2), Q(1, 4), 0)),
        ]:
            self.assertEqual(orders[word], (1, 1))
            self.assertEqual(tuple(dot(weights(4, k), word[::-1]) for k in range(1, 5)),
                             expected)

    def test_four_slot_unequal_weights(self):
        def grid(y):
            return dot((3, 2, 1, 0), y) - 1

        def top_two(y):
            return y[0] + y[1]

        for w in ((1, 1), (2, 1), (3, 1)):
            self.assertTrue(identified(w, w, grid))
            self.assertFalse(identified(w, w, lambda y: y[0]))
            self.assertEqual(identified(w, w, top_two), w == (3, 1))
        self.assertFalse(identified((1, 1), (2, 1), grid))

    def test_unequal_exposures(self):
        # Pass exposures p,q are 1,2. Failure exposures a,b are 2,1.
        def wins(order, opponents):
            return sum(order.index(i) < order.index(j)
                       for i, j in zip('pqq', opponents))

        old = ('pqab', 'pabq')
        new = ('qabp', 'bqpa')
        for f, g in product(set(permutations('aab')), repeat=2):
            self.assertEqual(wins(old[0], f) + wins(old[1], g),
                             wins(new[0], f) + wins(new[1], g))
        self.assertEqual(sum(wins(x, 'ab') + wins(x, 'ba') for x in old), 6)
        self.assertEqual(sum(wins(x, 'ab') + wins(x, 'ba') for x in new), 4)


if __name__ == "__main__":
    unittest.main()
