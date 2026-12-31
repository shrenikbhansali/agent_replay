"""Synthetic finite checks for the inverse repair. No archived outcomes."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, product
from math import comb, gcd
from unittest import TestCase, main

from rank2.repair import (balanced_probes, canonical, contrasts, curve, from_extremes,
                          from_margins, from_one_side, from_star, grade_profile,
                          pooled_probe_witness, probe_witness, profile_from_margins,
                          send_extremes, transpose)


def weak_orders(t):
    """All labeled weak orders by inserting the last slot once."""
    if t == 0:
        yield ()
        return
    for seq in weak_orders(t-1):
        size = max(seq, default=-1)+1
        for v in range(size):
            yield seq + (v,)
        for v in range(size+1):
            yield tuple(x+(x >= v) for x in seq) + (v,)


def matrix(x, p):
    return tuple(tuple(1+(a>b)-(a<b) for b in x[p:]) for a in x[:p])


@lru_cache(None)
def matrices(p, n):
    return {matrix(x, p): x for x in weak_orders(p+n)}


def brute(x, p):
    t = len(x)
    def credit(subset):
        top = max(x[i] for i in subset)
        winners = [i for i in subset if x[i] == top]
        return Fraction(sum(i < p for i in winners), len(winners))
    return tuple(sum(credit(s) for s in combinations(range(t), k)) / comb(t, k)
                 for k in range(1, t+1))


def total(w):
    return sum(map(sum, w))


def observation(w, edges):
    return contrasts(w), total(w), tuple(w[i][j] for i, j in edges)


def edgesets(p, n):
    all_edges = list(product(range(p), range(n)))
    for size in range(len(all_edges)+1):
        yield from combinations(all_edges, size)


class Repair(TestCase):
    def test_every_weak_order_through_six(self):
        for t in range(2, 7):
            for p in range(1, t):
                n = t-p
                checked = {}
                for w, x in matrices(p, n).items():
                    c = contrasts(w)
                    r, d = tuple(map(sum, w)), tuple(map(sum, zip(*w)))
                    target = canonical(w)
                    self.assertEqual(from_margins(c, r[:-1], d[:-1], total(w)), w)
                    if min(p, n) >= 2:
                        self.assertEqual(from_margins(c, r[:-1], d[:-1]), w)
                    self.assertEqual(canonical(from_one_side(c, r, w[0].count(1))), target)
                    star = tuple(row[0] for row in w)
                    self.assertEqual(canonical(from_star(c, star, total(w), w[0].count(1))), target)
                    self.assertEqual(canonical(from_extremes(c, send_extremes(w))), target)
                    self.assertEqual(profile_from_margins(r[::-1], d[::-1]), grade_profile(w))
                    if target not in checked:
                        checked[target] = brute(x, p)
                    self.assertEqual(curve(w), checked[target])

    def test_graph_iff_by_enumeration(self):
        for p, n in ((1, 1), (1, 3), (2, 2), (2, 3), (3, 2)):
            data = [(w, grade_profile(w)) for w in matrices(p, n)]
            for edges in edgesets(p, n):
                groups = {}
                for w, profile in data:
                    groups.setdefault(observation(w, edges), set()).add(profile)
                ambiguous = any(len(s) > 1 for s in groups.values())
                witness = probe_witness(p, n, edges)
                self.assertEqual(witness is not None, ambiguous)
                if witness:
                    a, b = witness
                    self.assertEqual(observation(a, edges), observation(b, edges))
                    self.assertTrue(all(x > y for x, y in zip(curve(a)[2:], curve(b)[2:])))

    def test_pooled_graph_criterion(self):
        # For two slots per grade, check every pair of probe graphs directly.
        @lru_cache(None)
        def differences(edges):
            table, out = {}, set()
            for w in matrices(2, 2):
                c, s, x = observation(w, edges)
                value = grade_profile(w)[0]
                for t, other in table.setdefault((c, x), []):
                    out.update(((s-t, value-other), (t-s, other-value)))
                table[c, x].append((s, value))
            return out | {(0, 0)}
        for pair in product(edgesets(2, 2), repeat=2):
            ambiguous = any(a+b == 0 and x+y != 0 for a, x in differences(pair[0])
                            for b, y in differences(pair[1]))
            witness = pooled_probe_witness(2, pair)
            self.assertEqual(ambiguous, witness is not None)
            if witness:
                first, second = witness
                self.assertEqual(sum(map(total, first)), sum(map(total, second)))
                for edges, a, b in zip(pair, first, second):
                    self.assertEqual(contrasts(a), contrasts(b))
                    self.assertTrue(all(a[i][j] == b[i][j] for i, j in edges))
                for k in range(2, 4):
                    self.assertGreater(sum(curve(w)[k] for w in first),
                                       sum(curve(w)[k] for w in second))

    def test_sixteen_pooled_optimum(self):
        # A saving of four edges below one tree per prompt would need one
        # of these component partitions. Larger savings fail the range bound.
        @lru_cache(None)
        def choices(c):
            sides = {}
            for k in range(1, c):
                for x in combinations(range(1, 16), k):
                    if sum(x)+c-1 <= 16:
                        sides.setdefault((k, sum(x)), []).append(x)
            valid = set()
            for (k, d), lists in sides.items():
                for a, b in product(lists, sides.get((c-k, d), [])):
                    if d+c-int(1 in a or 1 in b) > 16:
                        continue
                    weights = a + tuple(-v for v in b)
                    values = frozenset(sum(subset) for h in range(c)
                                       for subset in combinations(weights, h))
                    if len(values) == 2**c-1:
                        valid.add(values)
            return valid
        def possible(counts, sums=frozenset([0])):
            if not counts:
                return True
            for x in choices(counts[0]):
                new = {a+b for a, b in product(x, sums)}
                if len(new) == len(x)*len(sums) and possible(counts[1:], new):
                    return True
            return False
        self.assertTrue(possible((4,)))
        for counts in ((5,), (4, 2), (3, 3), (3, 2, 2), (2, 2, 2, 2)):
            self.assertFalse(possible(counts))

    def test_sharp_balanced_graph_bound(self):
        for m in range(1, 81):
            edges = balanced_probes(m)
            self.assertIsNone(probe_witness(m, m, edges))
            c = 2*m - len(edges)
            if m > 1:
                self.assertLessEqual(2**(c-1)+c-2, m)
                self.assertGreater(2**c+c-1, m)
                self.assertIsNotNone(probe_witness(m, m, edges[:-1]))
        for m in (2, 3):
            best = min(len(edges) for edges in edgesets(m, m)
                       if probe_witness(m, m, edges) is None)
            self.assertEqual(len(balanced_probes(m)), best)
        self.assertEqual(len(balanced_probes(16)), 28)

    def test_split_record_lower_bound_all_budgets(self):
        for p, n in product(range(2, 9), repeat=2):
            rows = range(p-2)
            cols = range(n-2)
            a = ((0,)*(n-1)+(1,),)*(p-2) + ((1,)*(n-2)+(2, 2), (0,)*(n-1)+(1,))
            b = ((0,)*(n-2)+(1, 0),)*(p-2) + ((0,)*(n-2)+(2, 0), (1,)*(n-2)+(2, 1))
            def observe(w):
                return (observation(w, ()), [sorted(w[i]) for i in rows],
                        [sorted(transpose(w)[j]) for j in cols])
            self.assertEqual(observe(a), observe(b))
            self.assertTrue(all(v > u for v, u in zip(curve(a)[2:], curve(b)[2:])))

    def test_margins_alone_one_side_insufficient(self):
        a = ((1, 1, 1), (1, 1, 1))
        b = ((0, 2, 1), (0, 2, 1))
        self.assertEqual(observation(a, ()), observation(b, ()))
        self.assertEqual(tuple(map(sum, a)), tuple(map(sum, b)))
        self.assertTrue(all(x < y for x, y in zip(curve(b)[2:], curve(a)[2:])))

    def test_pooled_split_lower_constructions(self):
        for p, n in product(range(2, 8), repeat=2):
            a = ((0,)*n,)*p
            b = ((2,)*n,)*p
            gain = ((2,)*n,) + a[1:]
            loss = ((0,)*n,) + b[1:]
            pairs = [(a, b, gain, loss)]
            if p == n:
                prior = ((0,)*(n-1) + (2,),)*p
                pairs.append((a, prior, gain, a))
            for x, y, u, v in pairs:
                self.assertEqual(total(x)+total(y), total(u)+total(v))
                self.assertEqual(contrasts(x), contrasts(u))
                self.assertEqual(contrasts(y), contrasts(v))
                self.assertEqual(x[1:], u[1:])
                self.assertTrue(y[1:] == v[1:] or transpose(y)[:-1] == transpose(v)[:-1])
                gaps = [r+s-t-z for r, s, t, z in zip(curve(u), curve(v), curve(x), curve(y))]
                self.assertEqual(gaps[:2], [0, 0])
                self.assertTrue(all(g > 0 for g in gaps[2:]))

    def test_strict_bucket_and_sharpness(self):
        for p, n in product(range(1, 8), repeat=2):
            g = gcd(p, n)
            good, bad = p//g, n//g
            block = [1]*good + [0]*bad
            defect = block.copy()
            defect[good-1:good+1] = [0, 1]
            base = defect + block*(g-1)
            s = []
            for shift in range(g):
                h = shift*(good+bad)
                # Keep each identity as the word is rotated.
                order = list(range(h, n+p)) + list(range(h))
                x = [-(order.index(i)) for y in (1, 0) for i in range(n+p) if base[i] == y]
                w = matrix(x, p)
                s.append((observation(w, ()), (sum(w[0])//2 % n)//bad, curve(w)))
            self.assertEqual(len({a for a, b, v in s}), 1)
            self.assertEqual(len({b for a, b, v in s}), g)
            if g > 1:
                self.assertEqual(len({v[2] for a, b, v in s}), g)


if __name__ == '__main__':
    main()
