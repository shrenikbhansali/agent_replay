"""Synthetic checks. Run python3 -B -m unittest rank2.test_sparse_theory."""

from bisect import bisect_left
from collections import defaultdict
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, gcd
import unittest

from rank2.sparse_theory import bounds, distances, gain_limit, unit_moves


def changes(y, order):
    """Compute the entire labeled matrix difference independently."""
    rank = [order.index(i) for i in range(len(y))]
    return [[int(rank[i] < rank[j])-int(i < j)
             for j, f in enumerate(y) if not f] for i, p in enumerate(y) if p]


def compatible(matrix):
    return all(row[j]-row[0] == d-matrix[0][0]
               for row in matrix for j, d in enumerate(matrix[0]))


def costs(order, diff):
    inc = []
    for x in order:
        k = bisect_left(inc, x)
        inc[k:k+1] = [x]
    return (len(order)-len(inc),
            sum(v > w for i, v in enumerate(order) for w in order[i+1:]),
            sum(abs(v) for row in diff for v in row),
            sum(i != j for i, j in enumerate(order)))


def actual_moves(y):
    n = len(y)
    result = set()
    for i in range(n):
        for j in range(n):
            order = list(range(n))
            order.insert(j, order.pop(i))
            m = changes(y, order)
            if compatible(m) and any(any(row) for row in m):
                result.add((max(max(row) for row in m) or -1, y[order[0]]-y[0]))
    return result


def cases(m):
    # All balanced binary grade orders.
    for y in product((0, 1), repeat=2*m):
        if sum(y) != m:
            continue
        yield y


class SparseTest(unittest.TestCase):
    def test_distances(self):
        for size in range(2, 7):
            for y in product((0, 1), repeat=size):
                if not 0 < sum(y) < size:
                    continue
                actual = defaultdict(set)
                for order in permutations(range(size)):
                    diff = changes(y, order)
                    if compatible(diff):
                        key = tuple(y[i] for i in order), sum(map(sum, diff))
                        actual[key].add(costs(order, diff))
                predicted = {}
                for d in distances(y):
                    key = y[d.cut:]+y[:d.cut], d.shift
                    value = d.scores, d.kendall, d.cross, d.rank_hamming
                    bucket = predicted.setdefault(key, set())
                    bucket.add(value)
                self.assertEqual(set(predicted), set(actual))
                for key, vals in actual.items():
                    minima = tuple(map(min, zip(*vals)))
                    self.assertIn(minima[:3], {v[:3] for v in vals})
                    self.assertIn(minima[:3], {v[:3] for v in predicted[key]})
                    self.assertEqual(minima[-1], min(v[-1] for v in predicted[key]))
                    for v in predicted[key]:
                        self.assertIn(v[:3], {z[:3] for z in vals})
                        self.assertIn(v[-1], {z[-1] for z in vals})
                if min(y.count(0), y.count(1)) > 1:
                    self.assertEqual(actual_moves(y), unit_moves(y))

    def test_local_minima(self):
        for n in range(2, 10):
            observed = defaultdict(list)
            for y in product((0, 1), repeat=n):
                p = sum(y)
                if p in (0, n):
                    continue
                for d in distances(y):
                    if d.shift == 0 and d.top != y[0]:
                        observed[p].append((d.scores, d.kendall, d.cross))
            for p in range(1, n):
                g = gcd(n, p)
                if g == 1:
                    self.assertFalse(observed[p])
                else:
                    edits = min(n//g, p, n-p)
                    inversions = 2*(p//g)*((n-p)//g)*(g-1)
                    self.assertEqual(tuple(map(min, zip(*observed[p]))),
                                     (edits, inversions, inversions))
                    self.assertIn((edits, inversions, inversions), observed[p])

    def test_pooled(self):
        choices = sorted({tuple(sorted(unit_moves(y))) for y in cases(3)})
        for size in range(1, 6):
            for panel in combinations_with_replacement(choices, size):
                targets = set()
                for selected in product(*(r+((0, 0),) for r in panel)):
                    if sum(d for d, _ in selected) == 0:
                        targets.add(sum(g for _, g in selected))
                self.assertEqual(targets, set(range(-gain_limit(panel, -1),
                                                    gain_limit(panel)+1)))
        self.assertEqual(bounds(["011001"]*8), (0, 0))
        self.assertEqual(bounds(["000111", "111000"]*4), (0, 8))
        self.assertEqual(bounds(["000111", "111000"]*4, cap=5), (2, 6))

    def test_distance_bounds(self):
        for m in range(2, 6):
            for y in cases(m):
                for act in distances(y):
                    d = act.shift//m
                    g = act.top-y[0]
                    self.assertGreaterEqual(act.scores, abs(d))
                    self.assertGreaterEqual(act.scores, abs(2*g-d))
                    self.assertGreaterEqual(act.cross,
                                            m*abs(g)+(m-2)*abs(g-d))
                    self.assertGreaterEqual(act.kendall, act.cross)
            # One local flip, then a pair of opposite flips.
            y = (1,) + (0,)*m + (1,)*(m-1)
            a = list(distances(y))[2]
            self.assertEqual((a.scores, a.kendall, a.cross, a.shift, a.top),
                             (2, 2*(m-1), 2*(m-1), 0, 0))
            for top in (0, 1):
                y = (top,)*m + (1-top,)*m
                a = list(distances(y))[-1]
                self.assertEqual((a.scores, a.kendall, a.cross, a.top),
                                 (1, m, m, 1-top))

    def test_subset_bound(self):
        for m in (2, 3, 4):
            for k in range(2, 2*m+1):
                seen = defaultdict(set)
                for y in cases(m):
                    for i, forward in ((0, False), (2*m-1, True)):
                        sign = (2*y[i]-1)*(1 if forward else -1)
                        other = y[:i]+y[i+1:]
                        moves = sum(other[c[0]] != y[i]
                                    for c in combinations(range(2*m-1), k-1))
                        seen[sign].add(moves)
                for sign in (-1, 1):
                    self.assertEqual(min(seen[sign]), comb(m, k-1))
                    self.assertEqual(max(seen[sign]),
                                     comb(2*m-1, k-1)-comb(m-1, k-1))

    def test_half_credit(self):
        # Double credits. For a single nontrivial shift, every opposite
        # score must be crossed by the same amount, including tied endpoints.
        for others in product(range(3), repeat=3):
            for a, b in permutations(range(-1, 4), 2):
                def credit(x, y):
                    return int(x > y)-int(x < y)
                changes = {credit(b, z)-credit(a, z) for z in others}
                delta = 1 if b > a else -1
                self.assertEqual(changes == {delta}, set(others) <= {a, b})
                self.assertEqual(changes == {2*delta},
                                 all(min(a, b) < z < max(a, b) for z in others))

    def test_extremal_examples(self):
        for m in range(2, 7):
            win = "1"*m+"0"*m
            lose = "0"*m+"1"*m
            flat_a = [win, "00"+"1"*m+"0"*(m-2)]
            flat_b = ["11"+"0"*m+"1"*(m-2), lose]
            self.assertEqual(bounds(flat_a)[0], 0)
            self.assertEqual(bounds(flat_b)[1], 2)
            if m >= 4:
                high = [win, "00"+"1"*(m-1)+"0"*(m-2)+"1"]
                low = ["11"+"0"*(m-1)+"1"*(m-2)+"0", lose]
                self.assertEqual(bounds(high), (0, 2))
                self.assertEqual(bounds(low), (0, 2))
                def scores(w):
                    p = [i for i, g in enumerate(w) if g == "1"]
                    n = [i for i, g in enumerate(w) if g == "0"]
                    return [sum(i < j for i, j in zip(p, q)) for q in permutations(n)]
                for a, b in zip(high, low):
                    self.assertEqual(min(scores(a))-max(scores(b)), m-3)


if __name__ == "__main__":
    unittest.main()
