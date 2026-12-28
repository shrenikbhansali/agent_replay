"""End-to-end arbitrary-order certificates on tiny finite universes."""

from copy import deepcopy
from itertools import permutations
from math import factorial
import unittest

import numpy as np
import champion as ch
import check_orders
import rank_space
import ppe_witness as witness


def examples(m):
    base = np.zeros((m * (m - 1), 2, m), int)
    for i in range(m):
        base[i * (m - 1) : (i + 1) * (m - 1), 1, i] += 1
    block = dict(
        n=np.full(len(base), 2, int),
        count=base.reshape(-1, m),
        slots=np.tile([0, 2], len(base)),
    )
    return ch.merge([block], "official"), [(x, 0, np.array([0, 2])) for x in base]


class TestRank(unittest.TestCase):
    def test_every_order(self):
        m = 4
        b, rows = examples(m)
        report, cache = rank_space.solve(b, "official", 8)
        names = list(map(str, range(m)))
        report.update(names=names)
        proof = check_orders.inspect(rows, names, b["den"], report, cache)
        self.assertEqual(proof["orders"], factorial(m))
        used = set()
        for order in permutations(range(m)):
            lo = cache["low"] + b["start"]
            hi = cache["high"] + b["start"]
            ids = rank_space.realize(b, lo, hi, cache["model"], order)
            self.assertEqual(tuple(np.argsort(-b["p"][ids].sum(0))), order)
            used.add(tuple(ids))
        self.assertEqual(len(used), factorial(m))
        damaged = deepcopy(cache)
        damaged["model"][0] = 3
        with self.assertRaises(AssertionError):
            check_orders.inspect(rows, names, b["den"], report, damaged)

    def test_strictly_constrained(self):
        b, _ = examples(3)
        b["p"][:, 1] += 1
        b["p"][:, 2] += 2
        report, _ = rank_space.solve(b, "official", 8)
        self.assertNotIn("strictly_ordered", report["switches"])
        self.assertLess(report["reversal"]["upper"], 0)
        self.assertFalse(report["reversal"]["strictly"])

    def test_held_out(self):
        names = list(map(str, range(16)))
        scores = {
            "original": dict(points=[0] * 13 + [3, 2, 1]),
            "best_0": dict(points=[5] + [0] * 12 + [1, 2, 3], winners=[0]),
            "covariance": dict(points=[0] * 13 + [3, 2, 2], winners=[13]),
        }
        x = witness.summarize(names, 5, scores, {"best_0": 0}, ["best_0", "covariance"])
        self.assertEqual((x["strict"], x["targeted"]), (1, 1))
        self.assertEqual(x["pairs"]["14-15"]["ties"], 1)
        self.assertTrue(x["pairs"]["13-15"]["crosses"])
        self.assertEqual(x["pairs"]["13-15"]["interval_pp"], [-40.0, 20.0])


if __name__ == "__main__":
    unittest.main()
