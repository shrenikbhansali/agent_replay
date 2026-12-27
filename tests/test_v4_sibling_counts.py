import unittest
import numpy as np
from v4.sibling_counts import statistics, detect, joint


class SiblingCounts(unittest.TestCase):
    def test_fractional(self):
        x = np.array([7, 7, 1.0, 2])
        f = np.array([True, False, True, False])
        v = detect(x, f)
        self.assertEqual(v["auc"], 1.5 / 4)
        self.assertEqual(v["budget"], 1)
        self.assertEqual(v["found"], 0.5)
        self.assertEqual(detect(np.ones(4), f)["auc"], 0.5)

    def test_reference(self):
        m = np.array([1.0, 2, 3, 4])
        o = np.array([-1.0, 1.0, -1.0, 1.0])
        f = np.array([True, False, True, False])
        g = np.arange(4)
        v = joint(m, o, f, g)
        self.assertEqual(v["panels"]["all"]["count"], 4)
        self.assertEqual(v["threshold_free"]["auc"], 1)
        self.assertEqual(joint(-m, -o, f, g)["threshold_free"], v["threshold_free"])
        self.assertEqual(joint(-m, -o, f, g)["panels"]["all"]["neither"], 4)
        self.assertEqual(joint(0 * m, 0 * o, f, g)["panels"]["all"]["count"], 1)
        self.assertEqual(joint(m, m, f, g)["panels"]["all"]["count"], 2)

    def test_groups(self):
        v = statistics(np.array([0.0, 1, 1, 0]), np.array([0, 0, 1, 1]))
        self.assertEqual(v["mean"], 0.5)
        self.assertEqual(v["prompts"], 2)
        self.assertEqual(v["se"], 0.0)

    def test_rank(self):
        rng = np.random.default_rng(11)
        for n in (8, 19, 50, 285):
            x = rng.integers(5, size=n)
            f = np.arange(n) % 2 == 0
            v = detect(x, f)
            s = x[f, None] - x[~f]
            self.assertAlmostEqual(v["auc"], ((np.sign(s) + 1) / 2).mean())
            self.assertEqual(v["budget"], (n + 9) // 10)
