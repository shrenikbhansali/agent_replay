"""Independent synthetic checks. Run python3 -B -m unittest rank2.test_unequal."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, gcd
from random import Random
import unittest

from rank2.unequal import Row, extremes, grid_counts, options, pooled, stratum, witness


def words(p, n):
    for subset in combinations(range(p+n), p):
        yield tuple(int(i in subset) for i in range(p+n))


def brute(rows):
    """Enumerate all cuts and preserve their multiplicities."""
    counts = Counter({(0, ()): 1})
    for r in rows:
        p, n = r.steps
        cur = Counter()
        for (d, vec), mul in counts.items():
            for y in r.grades:
                cur[d, vec+(y,)] += mul
                d += p if not y else -n
        counts = cur
    return counts


def signature(row, order):
    """Raw all-pair total and all rectangle contrasts on labeled texts."""
    rank = {i: k for k, i in enumerate(order)}
    P = [i for i, y in enumerate(row.grades) if y]
    N = [i for i, y in enumerate(row.grades) if not y]
    W = {(i, j): int(rank[i] < rank[j]) for i in P for j in N}
    total = sum(row.copies[i]*row.copies[j]*v for (i, j), v in W.items())
    contrast = tuple(v-W[i, N[0]]-W[P[0], j]+W[P[0], N[0]]
                     for (i, j), v in W.items())
    return total, contrast


class UnequalTest(unittest.TestCase):
    def check_support(self, rows):
        b = brute(rows)
        byshift = defaultdict(set)
        bycount = defaultdict(set)
        for (d, vec), val in b.items():
            byshift[d].add(sum(vec))
            bycount[d, sum(vec)].add(val)
        self.assertEqual(len(b), sum(comb(len(rows), t) for d, t in bycount))
        self.assertTrue(all(len(v) == 1 for v in bycount.values()))
        for d, s in byshift.items():
            self.assertEqual(s, set(range(min(s), max(s)+1)))
            self.assertEqual(stratum(rows, d), tuple(sorted(s)))

    def test_intervals_and_exchangeability(self):
        # One representative per necklace suffices when testing every shift.
        for p, n, num in [(1, 2, 4), (2, 2, 4), (2, 3, 4), (3, 2, 3),
                          (3, 4, 3), (4, 2, 3), (2, 4, 3), (4, 4, 2)]:
            words0 = [Row(w) for w in words(p, n)
                      if w == min(w[i:]+w[:i] for i in range(p+n))]
            for panel in combinations_with_replacement(words0, num):
                self.check_support(panel)

    def test_proportional_margins_and_witnesses(self):
        rng = Random(754904)
        for _ in range(120):
            p, n = rng.randint(1, 6), rng.randint(1, 6)
            rows = []
            for _ in range(rng.randint(1, 6)):
                k = rng.randint(1, 3)
                w = [1]*(p*k)+[0]*(n*k)
                rng.shuffle(w)
                rows.append(Row(w, length=k*p*n))
            got = stratum(rows)
            self.assertEqual(got, pooled(rows))
            self.assertEqual(got, tuple(range(got[0], got[-1]+1)))
            self.assertEqual(extremes(rows), (0 in got, len(rows) in got))
            y = [1]*rng.choice(got)
            y.extend([0]*(len(rows)-len(y)))
            rng.shuffle(y)
            orders = witness(rows, y)
            net = 0
            for row, g, order in zip(rows, y, orders):
                prior, sig = signature(row, range(len(order)))
                after, new = signature(row, order)
                self.assertEqual(new, sig)
                self.assertEqual(row.grades[order[0]], g)
                net += Fraction((after-prior)*row.length,
                                sum(row.grades)*row.grades.count(0))
            self.assertEqual(net, 0)

    def test_labeled_duplicates(self):
        # A full grid and every +/- one rectangle are feasible assignments.
        # Compare against all strict orders of the named atoms, not just cuts.
        for size in range(2, 6):
            for p in range(1, size):
                for m in product((1, 2), repeat=size):
                    if sum(m) > 7:
                        continue
                    base = Row((1,)*p+(0,)*(size-p), m)
                    groups = defaultdict(set)
                    for order in permutations(range(size)):
                        w, s = signature(base, order)
                        row = Row(tuple(base.grades[i] for i in order),
                                  tuple(m[i] for i in order))
                        groups[s].add((w, row))
                    for rows in groups.values():
                        target = {(w, r.grades[0]) for w, r in rows}
                        for old, row in rows:
                            self.assertEqual({(old+d, y) for d, y in options(row)},
                                             target)

    def test_heterogeneous(self):
        rows = ['10001', '11001']
        self.assertEqual(pooled(rows), (0, 2))
        self.assertEqual(extremes(rows), (True, True))
        self.assertRaises(ValueError, witness, rows, [1, 0])
        self.assertRaises(ValueError, stratum, rows)
        for r in rows:
            self.assertEqual(stratum([r]), (1,))
        self.assertEqual(stratum(['1010001']), (1,))
        self.assertEqual(stratum(['0110001']), (0,))
        self.assertEqual(pooled(['111', '0', '1100']), (2,))
        self.assertEqual(options(Row('10001', (2, 1, 1, 1, 3))),
                         {(-6, 0), (-1, 0), (4, 0), (0, 1), (3, 1), (9, 1)})
        rows = [Row('10001', (2, 1, 1, 1, 3)), Row('101'), Row('0011')]
        ratios = [Fraction(1, r.length) for r in rows]
        for w in [ratios, [1]*3]:
            possible = set()
            for pairs in product(*(options(r) for r in rows)):
                if sum(a*cost for a, (cost, _) in zip(w, pairs)) == 0:
                    target = tuple(y for _, y in pairs)
                    possible.add(sum(target))
                    orders = witness(rows, target, w)
                    for r, t, order in zip(rows, target, orders):
                        self.assertEqual(r.grades[order[0]], t)
            self.assertEqual(pooled(rows, w), tuple(sorted(possible)))

    def test_sparse_rational_scales(self):
        rows = ["101", "1100", "0011"]
        weights = [Fraction(1, 2**40), 1, 1]
        self.assertEqual(pooled(rows, weights), (1, 2, 3))
        for t in pooled(rows, weights):
            self.assertTrue(witness(rows, [1, int(t > 1), int(t > 2)], weights))

    def test_grid(self):
        for p in range(1, 5):
            for n in range(1, 5):
                raw = defaultdict(set)
                for w in words(p, n):
                    total = sum(sum(w[:i]) for i, y in enumerate(w) if not y)
                    raw[total].add(w[0])
                for w in words(p, n):
                    total = sum(sum(w[:i]) for i, y in enumerate(w) if not y)
                    self.assertEqual(grid_counts([w]), tuple(sorted(raw[total])))
                if gcd(p, n) == 1:
                    for w in words(p, n):
                        self.assertEqual(stratum([w]), (w[0],))


if __name__ == "__main__":
    unittest.main()
