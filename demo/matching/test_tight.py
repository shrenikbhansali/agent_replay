"""Exact small counterexamples and direct comparisons with finite file LPs."""

from fractions import Fraction as Q
from itertools import product
import unittest
import numpy as np
from scipy.optimize import linprog

from tight import compute, core_check, summarize, merge


def optimum(rows, b, k, fix=None):
    choices = list(product(*(range(len(x)) for x in rows)))
    m = rows[0].shape[1]
    totals = np.stack(
        [sum(x[i] for i, x in zip(f, rows, strict=True)) for f in choices]
    )
    gaps = totals[:, b, None] - totals[:, [j for j in range(m) if j != b]]
    ok = gaps.min(1) >= k
    if fix is not None:
        ok &= gaps[:, fix] == k
    A = [
        [int(q[i] == t) for q in choices]
        for i, x in enumerate(rows)
        for t in range(len(x))
    ]
    y = [Q(1, len(x)) for x in rows for _ in x]
    s = linprog(
        -ok.astype(float),
        A_eq=np.array(A),
        b_eq=np.array(y, dtype=float),
        bounds=(0, None),
        method="highs",
    )
    assert s.success
    return -s.fun


class Check(unittest.TestCase):
    def test_random(self):
        rng = np.random.default_rng(160028)
        n = 0
        for _ in range(210):
            m = int(rng.integers(2, 6))
            b = int(rng.integers(m))
            rows = [
                rng.integers(0, 3, size=(int(rng.integers(1, 4)), m), dtype=np.int64)
                for _ in range(rng.integers(1, 6))
            ]
            k = int(rng.integers(1, 4))
            z = compute(rows, b, k)
            p = float(Q(z["bound"]))
            best = optimum(rows, b, k)
            self.assertLessEqual(best, p + 1e-7)
            if z["status"] != "open":
                self.assertAlmostEqual(best, p, places=7)
                n += 1
        self.assertGreater(n, 40)

    def test_consecutive(self):
        rows = [np.array([[2, 0], [0, 1]], np.int64)]
        self.assertEqual(optimum(rows, 0, 1), 0.5)
        self.assertEqual(compute(rows, 0)["status"], "open")
        # Desired unit deficit, binary rows plus a difficult final row.
        blocks = [np.array([[0, 0], [1, 0]], np.int64)] * 4 + [
            np.array([[-2, 0], [0, 0]], np.int64)
        ]
        terms = [summarize(v[:, :1], 0, Q(1)) for v in blocks]
        self.assertTrue(core_check(terms, 0, 1, [0, 1, 2, 3])["holds"])
        self.assertFalse(core_check(terms, 0, 1, [0, 1, 2])["holds"])
        scores = [
            np.column_stack([np.zeros(len(v), dtype=np.int64), -v]) for v in blocks
        ]
        scores[-1][:, 2] = -4
        fixed = [summarize(z[:, 0, None] - z[:, 1:], 0, Q(1)) for z in scores]
        self.assertTrue(core_check(fixed, 0, 1, [0, 1, 2, 3])["holds"])
        self.assertAlmostEqual(optimum(scores, 0, 1, 0), 1)
        scores[-1][:, 2] = 3
        self.assertEqual(optimum(scores, 0, 1), 0)
        self.assertFalse(
            core_check(
                [summarize(z[:, 0, None] - z[:, 1:], 0, Q(1)) for z in scores],
                0,
                1,
                [0, 1, 2, 3],
            )["holds"]
        )

    def test_unequal(self):
        z = np.array([[4, 2], [4, 1], [2, 3], [2, 3], [2, 0], [1, 3]], np.int64)
        x = summarize(z, 0, Q(5, 9))
        self.assertEqual(x.mean, [Q(16, 5), Q(17, 10)])
        self.assertEqual(x.widths, [2, 3])
        r = summarize(z, 0, Q(5, 9), [1])
        self.assertEqual(r.mean, [Q(16, 5), Q(21, 10)])
        self.assertEqual(r.widths, [2, 2])
        repeated = merge([z, z], [0, 0])
        self.assertEqual(repeated[0].shape, (36, 2))
        self.assertTrue(
            np.array_equal(repeated[0], np.stack([a + b for a, b in product(z, z)]))
        )


if __name__ == "__main__":
    unittest.main()
