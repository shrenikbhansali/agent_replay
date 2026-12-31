"""Only synthetic examples. The verifier and these tests use the standard library."""
from copy import copy
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb
import unittest

from rank2.verify_prefix import rank_masses, rounded, scale, totals, verify


class Row(list):
    def tolist(self):
        return list(self)


class Table(list):
    def __init__(self, rows, shape):
        super().__init__(map(Row, rows))
        self.shape = shape


class Synthetic:
    def __init__(self, grades, j=2):
        n, t = len(grades), len(grades[0])
        self.strata = ["domain"]*n
        self.models = tuple(range(j))
        self.same = Table([range(t) for _ in grades], (n,t))
        self.y = Table(grades, (n,t))
        self.s = Table([[[t-i]*j for i in range(t)] for _ in grades], (n,t,j))

    def cached(self):
        x = copy(self)
        x.s = Table([[row[z] for z in roots] for row, roots in zip(self.s, self.same)],
                    self.s.shape)
        return x

    def fingerprint(self):
        return "0"*64


def two_bands(moves):
    return [[list(moves), list(moves)], [[], []]]


def rounded_fixture(n):
    # The two halves differ only by the adjacent swap at their beginning.
    row = [1,0] + [1]*15 + [0]*15 + [0] + [1]*16 + [0]*15
    return Synthetic([row] + [[0]*64]*(n-1)), two_bands([(0,32)])


class Arithmetic(unittest.TestCase):
    def test_boundary_ties_to_even(self):
        self.assertEqual(rounded(1, 32, 2), 312)
        self.assertEqual(rounded(3, 32, 2), 938)
        self.assertEqual(rounded(1, 20000, 2), 0)
        self.assertEqual(rounded(3, 20000, 2), 2)
        q = 10**100
        self.assertEqual(rounded(q+1, 20000*q, 2), 1)
        self.assertEqual(rounded(3*q-1, 20000*q, 2), 1)
        self.assertEqual(rounded(1, 8, 0), 12)
        self.assertEqual(rounded(3, 8, 0), 38)

    def test_all_four_slot_weak_orders(self):
        t = 4
        c = [tuple(comb(t-i-1, k-1) for i in range(t-k+1)) for k in range(1,t+1)]
        for grades in product((0,1), repeat=t):
            for scores in product((0,1,2,3), repeat=t):
                word = []
                for level in sorted(set(scores), reverse=True):
                    g = [a for a, s in zip(grades, scores) if s == level]
                    word.append((sum(g), len(g)-sum(g)))
                num = totals(rank_masses(word, scale(t)), c)
                for k in range(1,t+1):
                    expected = Fraction()
                    for subset in combinations(range(t), k):
                        best = max(scores[i] for i in subset)
                        top = [grades[i] for i in subset if scores[i] == best]
                        expected += Fraction(sum(top), len(top))
                    self.assertEqual(num[k], expected*scale(t))

    def test_exact_three_row_certificate(self):
        x = Synthetic([[1,0,1,0], [1,0,1,0], [0,0,1,1]])
        changes = [(2,2), (1,3), (0,1)]
        order = [[iter(changes), reversed(changes)], [[], []]]
        report = verify(x, order, range(1,4), None, 2)
        self.assertEqual(report["bands"], [["12","12",4,3], ["24","24",0,0]])
        self.assertEqual(report["min_gap_num"], "12")
        self.assertEqual(report["d"], "36")
        self.assertEqual(report["per_model"][1], dict(max_cells=4, max_rows=3, max_row_edits=2))
        self.assertEqual(report["total_cells"], 4)
        self.assertEqual(report["max_abs_departure"], {"1":0., "2":0., "3":0., "4":1/3})
        self.assertEqual(report, verify(x, two_bands(changes), [1,2,3], None, 2))
        json.dumps(report, allow_nan=False)

    def test_rounded_prefix(self):
        x, orders = rounded_fixture(173)
        rec = verify(x, orders, range(1,9), 2, 32)
        self.assertEqual(rec["min_gap"], 1/173)
        self.assertGreater(rec["max_abs_departure"]["8"], .00005)
        self.assertLess(rec["max_abs_departure"]["8"], .0001)
        self.assertEqual(int(rec["denominators"]["8"]), 173*scale(64)*comb(64,8))
        with self.assertRaisesRegex(ValueError, "anchor mismatch at K=8"):
            verify(x, orders, [8], None, 32)
        with self.assertRaisesRegex(ValueError, "anchor mismatch at K=8"):
            verify(*rounded_fixture(174), [8], 2, 32)  # Smaller drift, yet boundary crossed.

    def test_mixed_tie_and_duplicate(self):
        x = Synthetic([[1,0,0,1]])
        x.s[0][3] = [2,2]
        data = verify(x, two_bands([(0,2)]), [1,2], None, 2)
        self.assertEqual(data["min_gap"], .5)
        # An identical failure moved into the other failure's block by caching.
        x.same[0][2] = 1
        with self.assertRaisesRegex(ValueError, "splits tie"):
            verify(x, two_bands([(0,2)]), [1,2], None, 2)
        x.same[0][2] = 0
        with self.assertRaisesRegex(ValueError, "cache"):
            verify(x, two_bands([(0,2)]), [1,2], None, 2)

    def test_bands_and_actual_minimum(self):
        x = Synthetic([[1,0,0,1]]*4)
        changes = [[(r,2) for r in range(m)] for m in (2,4,1,0)]
        rec = verify(x, [changes[:2], changes[2:]], [1,2], None, 2)
        self.assertEqual(rec["min_gap"], .25)  # Same model gives the two band extrema.
        self.assertEqual(rec["worst_gap"], .5)
        self.assertEqual(rec["total_cells"], 10)
        self.assertEqual(rec["total_model_rows"], 5)
        # Both bijections still work after tampering, but the intervals touch.
        changes[2].append((1,2))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            verify(x, [changes[:2], changes[2:]], [1,2], None, 2)

    def test_three_models(self):
        x = Synthetic([[1,0,0,1]]*2, 3)
        orders = [[[(i,2) for i in range(n)] for _ in x.models] for n in (2,1,0)]
        result = verify(x, orders, [1,2], None, 2)
        self.assertEqual(result["rankings"], 6)
        self.assertEqual(result["min_gap"], .5)
        self.assertEqual(result["total_cells"], 6)

    def test_strata_and_pass_counts(self):
        x = Synthetic([[1,0,0,1]]*2)
        orders = two_bands([(0,1), (1,3)])
        self.assertEqual(verify(x, orders, [2], None, 1)["min_gap"], .5)
        x.strata[1] = "other"
        with self.assertRaisesRegex(ValueError, "stratum shift"):
            verify(x, orders, [2], None, 1)
        x = Synthetic([[1,0,0,1], [0,0,0,1]])
        with self.assertRaisesRegex(ValueError, "stratum shift"):
            verify(x, two_bands([(0,1), (1,2)]), [2], None, 2)

    def test_invalid_inputs(self):
        x = Synthetic([[1,0,0,1]])
        for edits in [[(True,2)], [(0,1.)], [(0,False)], [(0,0)], [(0,-1)], [(0,4)],
                      [(1,2)], [(0,2),(0,2)], [(0,1,2)], [(0,1)], []]:
            with self.assertRaises(ValueError):
                verify(x, two_bands(edits), [1], None, 2)
        valid = two_bands([(0,2)])
        for args in [([2],None,1), ([0],2,2), ([5],2,2), ([2],-1,2), ([2],True,2),
                     ([1,1],2,2), ([4],None,2), ([1],2,False)]:
            with self.assertRaises(ValueError):
                verify(x, valid, *args)
        for wrong in [[], valid[:1], [[], valid[1]], valid[::-1]]:
            with self.assertRaises(ValueError):
                verify(x, wrong, [2], 2, 2)
        x.y[0] = Row([1]*4)
        with self.assertRaisesRegex(ValueError, "homogeneous"):
            verify(x, valid, [2], 2, 2)


if __name__ == "__main__":
    unittest.main()
