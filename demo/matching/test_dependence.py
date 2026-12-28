"""Small exhaustive cases and an independent linear-programming check."""

from collections import Counter
from fractions import Fraction as Q
from itertools import product
from random import Random
import unittest
import numpy as np

import dependence as d


def lp(rows, t, sgn):
    from scipy.optimize import linprog

    cells = np.array(list(product(*rows)))
    obj = (cells.sum(axis=1) >= t).astype(float)
    A = []
    y = []
    for i, r in enumerate(rows):
        for x, k in Counter(r).items():
            A.append(cells[:, i] == x)
            y.append(k / len(r))
    fit = linprog(
        sgn * obj,
        A_eq=np.array(A, dtype=float),
        b_eq=y,
        bounds=(0, None),
        method="highs",
    )
    assert fit.success
    return sgn * fit.fun


class Dependence(unittest.TestCase):
    def test_blocks(self):
        rows = [[3, -1], [0, 3, 2], [3, 4, 2, 1]]
        out = Counter()
        for x, y in product(range(6), range(4)):
            out[rows[0][x // 3] + rows[1][x // 2] + rows[2][y]] += 1
        self.assertEqual(d.block_draw(rows, [0, 0, 1]), d.compact(out))
        independent = Counter(sum(z) for z in product(*rows))
        self.assertEqual(d.block_draw(rows, range(3)), d.compact(independent))
        for seed in range(32):
            rng = Random(seed)
            mat = [
                [rng.randint(-5, 5) for j in range(rng.randint(1, 6))] for i in range(4)
            ]
            values = [sum(r[z * len(r) // 60] for r in mat) for z in range(60)]
            self.assertEqual(d.shared(mat), d.compact(Counter(values)))
            self.assertEqual(d.block_draw(mat, [1] * len(mat)), d.shared(mat))

    def test_exact_extremes(self):
        for n in range(2, 12):
            x = [[0, 1] for _ in range(n)]
            for t in range(1, n + 1):
                lo, hi, com, l, h = d.envelope(x, t)
                self.assertEqual(com, Q(1, 2))
                self.assertEqual(hi, min(Q(1), Q(n, 2 * t)))
                self.assertEqual(lo, max(Q(0), 1 - Q(n, 2 * (n + 1 - t))))
                self.assertTrue(h["attained"] and l["attained"])
        # One row cannot take the mean of its two outcomes.
        a, b, _, l, h = d.envelope([[0, 2]], 1)
        self.assertEqual(b, 1)
        self.assertFalse(h["attained"])
        self.assertLess(a, b)
        self.assertTrue(d.envelope([[3], [0, 1]], 8)[-1]["attained"])
        self.assertTrue(d.envelope([[3], [0, 1]], 1)[-1]["attained"])

    def test_round(self):
        for v in [(0, 0, 0), (1, 2, 6), (1, 9, 8, 0), (8, 5, 4, 1, 9, 9), (9, 9, 9)]:
            z = Counter()
            for i in range(9):
                ids = d.sample(v, 9, i)
                self.assertEqual(len(ids), sum(v) // 9)
                self.assertEqual(len(ids), len(set(ids)))
                z.update(ids)
            self.assertEqual(tuple(z[k] for k in range(len(v))), v)
        for v in [(-1, 2, 8), (10, -1), (1, 2, 3)]:
            with self.assertRaises(AssertionError):
                d.rounding(v, 9)
        with self.assertRaises(AssertionError):
            d.construction([[1, 2]], 2, Q(3, 4))

    def test_dual_certificate(self):
        rng = Random(100)
        for i in range(100):
            rows = [
                [rng.randrange(-2, 4) for _ in range(rng.choice([2, 3, 4]))]
                for _ in range(rng.choice([2, 3, 4]))
            ]
            target = rng.randint(-1, 4)
            lower, upper, com, a, b = d.envelope(rows, target)
            self.assertLessEqual(lower, com)
            self.assertLessEqual(com, upper)
            for q in {lower, upper}:
                for w, t in [
                    (rows, target),
                    ([[-v for v in row] for row in rows], 1 - target),
                ]:
                    p = d.upper(w, t)
                    if q <= p:
                        area = sum(
                            d.total(
                                d.split(
                                    row,
                                    q.denominator * len(row),
                                    q.numerator * len(row),
                                )[0]
                            )
                            / len(row)
                            for row in w
                        )
                        self.assertGreaterEqual(area + 1e-7, t * q.numerator)
            lo, hi = lp(rows, target, 1), lp(rows, target, -1)
            self.assertLessEqual(float(lower), lo + 1e-9)
            self.assertGreaterEqual(float(upper), hi - 1e-9)
            if a["attained"]:
                self.assertAlmostEqual(float(lower), lo)
            if b["attained"]:
                self.assertAlmostEqual(float(upper), hi)


if __name__ == "__main__":
    unittest.main()
