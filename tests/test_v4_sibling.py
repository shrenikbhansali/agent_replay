"""Tests of the conflict diagnostic without downloading weights."""

import unittest
import numpy as np
from v4 import sibling_stats as s


class Rank(unittest.TestCase):
    def test_pairs(self):
        x = np.array([1, 5, 1, 2, 8, 1, 1, 4], float)
        y = np.arange(len(x)) < 5
        g = np.array([1, 2, 3, 2, 4, 5, 6, 2])
        r, gradient = s.rank(x, y, g)
        pairs = x[y, None] - x[None, ~y]
        self.assertAlmostEqual(float(r["auc"]), float(np.mean(0.5 + 0.5 * np.sign(pairs))))
        self.assertAlmostEqual(gradient.sum(), 0)
        self.assertEqual(len(gradient), len(set(g)))
        for k in [np.array([2, 7, 4, 6, 5, 1, 3, 0]), np.arange(8)[::-1]]:
            u, a = s.rank(x[k], y[k], g[k])
            self.assertAlmostEqual(r["auc"], u["auc"])
            np.testing.assert_allclose(a, gradient, atol=1e-12)

    def test_constant(self):
        x = np.zeros(36, float)
        y = np.arange(36) % 3 == 0
        r = s.detect(x, y, np.arange(len(y)), np.ones((len(y), 2), int))
        for value in r["results"].values():
            self.assertEqual(value["auc"], 0.5)
            self.assertEqual(value["se"], 0)
            self.assertAlmostEqual(value["precision_at_tenth"], 1 / 3)
        self.assertEqual(r["pairs_in_common_bins"], 12 * 24)

    def test_no_support(self):
        x = np.arange(5)
        y = x > 2
        lens = np.column_stack([1 + x * 0, 1 + 60 * y])
        d = s.detect(x, y, x, lens)
        self.assertEqual(d["results"]["absolute"]["auc"], 1)
        self.assertFalse(d["stratified"])
        self.assertEqual(d["pairs_in_common_bins"], 0)

    def test_tenth(self):
        x = np.array([6.0, 5.0, 5.0, 5.0] + [3.0] * 16)
        y = np.arange(20) < 2
        self.assertAlmostEqual(s.top(x, y), 2 / 3)
        self.assertAlmostEqual(s.macro_signs(y, x - 4.0), 0.25)
        self.assertIsNone(s.macro_signs(y, x))

    def test_bands(self):
        lens = np.array([[9, 10], [8, 10], [100, 100], [1, 9]])
        delta, b = s.overlap(lens)
        np.testing.assert_equal(b, np.array([1, 2, 0, 6]))
        np.testing.assert_equal(delta["raw"], [1, 2, 0, 8])
