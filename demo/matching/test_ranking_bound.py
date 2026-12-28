"""The six scores can all range independently from zero to five."""

import unittest
from itertools import permutations
import numpy as np
import ranking_bound as rb
import ranking_witness as rw
import fixed_scores as fs
import anchored


def instance():
    rows, refs = [], []
    for j in range(6):
        scores = np.zeros((6, 6), int)
        scores[:, j] = np.arange(6)
        edits = np.array([0, 2, 2, 2, 2, 2])
        rows.append((scores, 0, edits))
        refs.append((np.ones((6, 2), int), 0, edits))
    cert = {}
    for key, den in (("all", 5), ("lead", 1)):
        cert[key] = [
            dict(
                order=list(v),
                gaps=[1] * 5,
                controls=[0, 0],
                numerator=den,
                denominator=den,
                upper=1,
            )
            for v in permutations(range(6))
        ]
    return rows, refs, cert


class RankTest(unittest.TestCase):
    def test_dual(self):
        rows, refs, cert = instance()
        check = rb.verify(rows, refs, cert)
        for rule in cert:
            self.assertEqual(check[rule]["min"], 1)
            self.assertEqual(check[rule]["max"], 1)
        cert["lead"][0]["numerator"] = 2
        with self.assertRaises(AssertionError):
            rb.verify(rows, refs, cert)

    def test_primal(self):
        rows, refs, cert = instance()
        b = anchored.aligned(rows, refs)
        for rule in cert:
            for p in [cert[rule][0], cert[rule][359], cert[rule][719]]:
                y, _ = rw.select(b, rule, p, 1, 5)
                record = rw.inspect(rows, refs, b, y, rule, p["order"], 1)
                self.assertEqual(record["gaps"], [1] * 5)
                self.assertEqual(record["slot_edits"], 10)
                with self.assertRaises(AssertionError):
                    rw.inspect(rows, refs, b, y, rule, p["order"], 2)
                with self.assertRaises(AssertionError):
                    rw.inspect(rows, refs, b, y, rule, p["order"][::-1], 1)
        refs[5][0][5, 0] = 3
        with self.assertRaises(AssertionError):
            rw.inspect(rows, refs, b, y, rule, p["order"], 1)

    def test_exact_calibration(self):
        rows, refs, cert = instance()
        refs[0][0][1:, 0] += 1
        refs[1][0][1:, 0] -= 1
        b = anchored.aligned(rows, refs)
        pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
        for scope, sign in (("aggregate", 1), ("local", -1)):
            ix, row, starts, r = fs.residual(b, scope)
            d = fs.matrix(b["p"][ix], pairs)
            test = fs.bound(row, starts, r, d, [1] * 5)
            if sign > 0:
                self.assertEqual(test["upper"], 0)
            else:
                self.assertLess(test["upper"], 0)
            sel, _ = fs.feasible(row, starts, r, d, [1] * 5, 4)
            y = None if sel is None else ix[sel] - b["start"]
            witness = None if y is None else rw.champion.record(b, b["start"] + y)
            self.assertEqual(
                fs.inspect(rows, refs, b, scope, pairs, [1] * 5, test, witness, y),
                "attained" if sign > 0 else "excluded",
            )


if __name__ == "__main__":
    unittest.main()
