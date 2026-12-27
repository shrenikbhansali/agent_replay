"""Verify sharp identification sets by enumerating compatible policy choices."""

import unittest
from itertools import product
import numpy as np
from v4.agreements import counts, grade_bounds, decompose, contrast, predict


class OldAgreements(unittest.TestCase):
    def test_sharp_total(self):
        for d in product((-1, 0, 1), repeat=4):
            x = np.array(d)
            for k in range(5):
                vals = [x @ v for v in product((0, 1), repeat=4) if sum(v) == k]
                np.testing.assert_array_equal(counts(x, k), [min(vals), max(vals)])

    def test_all_bounds(self):
        # One example per transition and direction, including 00/11
        # agreements that can conceal either decision.
        x, y, z = np.array(list(product((0, 1), repeat=3))).T
        mask0 = (x == 0) & (y == 0)
        mask1 = (x == 1) & (y == 1)
        possible = {}
        for bits in product((0, 1), repeat=8):
            b = np.array(bits)
            r = tuple(np.where(b, x, y))
            keys = [(r, None, None), (r, sum(bits), None), (r, None, (b[mask0].sum(), b[mask1].sum()))]
            for key in keys:
                possible.setdefault(key, []).append(int(b @ (z - x)))
        for (r, h, split), gains in possible.items():
            lower, upper = grade_bounds(x, y, z, r, primary_count=h, agreement_counts=split)
            self.assertEqual((min(gains), max(gains)), (lower, upper))

    def test_old_grades_cannot_reveal_identity(self):
        x = np.array([0, 1, 0, 1])
        y = x.copy()
        z = np.array([1, 0, 1, 1])
        a = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
        b = 1 - a
        r = predict(x, y, z, a)[0]
        s = predict(x, y, z, b)[0]
        self.assertEqual(r[1]["retained"], 2)
        self.assertEqual(s[1]["retained"], -1)
        self.assertEqual(r[1]["midpoint"], s[1]["midpoint"])
        np.testing.assert_array_equal(r[0]["grades"], [-1, 2])
        np.testing.assert_array_equal(r[0]["frequency"], s[0]["frequency"])

    def test_changing_reader_can_escape(self):
        x = np.ones(4, int)
        y = 1 - x
        before = np.stack([x, y])
        after = 1 - before
        a = (x, y, x, before, after)
        b = (x, y, x, before, before)
        res, _, _ = contrast(a, b, -1)
        self.assertAlmostEqual(res[0]["contributions"]["actual"], 50.0)
        self.assertAlmostEqual(res[0]["contributions"]["persistent"], 50.0)
        self.assertTrue(res[0]["bounds"]["grades"]["outside"])
        self.assertAlmostEqual(res[1]["contributions"]["actual"], -50.0)

    def test_full_identity(self):
        v = np.array(list(product((0, 1), repeat=5))).T
        x, y, z, c, q = v
        data, rows = decompose(*v)
        self.assertEqual(sum(rows.values()), len(x))
        np.testing.assert_equal(data["actual"], np.where(q, z, y) - np.where(c, x, y))
        np.testing.assert_equal(data["actual"], data["retained"] + data["switched"])
        np.testing.assert_equal(data["switched"], data["persistent"] + data["switch_new"])

    def test_no_bad_grades(self):
        with self.assertRaises(ValueError):
            grade_bounds([0], [0], [1], [1])
        with self.assertRaises(ValueError):
            grade_bounds([0], [0], [1], [0], primary_count=2)
        with self.assertRaises(ValueError):
            grade_bounds([0], [0], [1], [0], primary_count=0, agreement_counts=(1, 0))


if __name__ == "__main__":
    unittest.main()
