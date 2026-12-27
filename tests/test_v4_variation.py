"""Independent mean subtraction and cross-seed projection checks."""

from itertools import combinations
from collections import defaultdict
import unittest

import numpy as np
from v4 import response_variation as v


class Variation(unittest.TestCase):
    def test_manual(self):
        rng = np.random.default_rng(1)
        x = np.asarray([(a, b) for a in "xyzw" for b in "xyzw" if a != b] * 4)
        y = rng.normal(size=(len(x), 3))
        f = rng.normal(size=y.shape)
        groups = defaultdict(list)
        for n, p in enumerate(x):
            sign = 1 if p[0] < p[1] else -1
            groups[tuple(sorted(p))].append((n, sign))
        results = v.study(x, y, f)["components"]
        hand = []
        for i, j in combinations(range(3), 2):
            value = 0.0
            for rows in groups.values():
                # Sum((u_i-u_j)(v_i-v_j))/N over all unordered pairs equals centered inner product.
                value += sum(
                    (si * y[a, i] - sj * y[b, i]) * (si * y[a, j] - sj * y[b, j])
                    for (a, si), (b, sj) in combinations(rows, 2)
                ) / len(rows)
            hand.append(value / len(x))
        np.testing.assert_allclose(results["within"]["cross"], hand, atol=1e-12)

    def test_degenerate(self):
        x = np.array([["a", "b"], ["b", "a"], ["c", "d"]])
        f = np.zeros((len(x), 3))
        u = np.array([[2.0, 1.0, 5.0], [-2.0, -1.0, -5.0], [0.0, 0.0, 2.0]])
        z = v.study(x, u, f)
        self.assertEqual(z["dimensions"]["source"], 2)
        self.assertAlmostEqual(z["components"]["source"]["fraction"], 1.0)
        self.assertAlmostEqual(z["components"]["within"]["average_power"], 0.0)
        self.assertIsNone(v.study(x, np.zeros_like(u), f)["components"]["total"]["fraction"])

    def test_row_order(self):
        rng = np.random.default_rng(101)
        x = np.array(list(combinations("abcde", 2)) * 8)
        z = rng.normal(size=(len(x), 3))
        f = rng.normal(size=z.shape)
        x1 = x.copy()
        x1[::2] = x1[::2, ::-1]
        a = np.tile([-1, 1], len(x) // 2)[:, None]
        b = v.study(x, z, f)
        c = v.study(x1, z * a, f * a)
        self.assertEqual(b["dimensions"], c["dimensions"])
        for k, z0 in b["components"].items():
            np.testing.assert_allclose(c["components"][k]["cross"], z0["cross"], atol=1e-12)

    def test_simple_feature(self):
        x = np.array([["A", "B"]] * 6)
        f = np.array([[i, i, 0] for i in (-3, -2, -1, 1, 2, 3)], float)
        z = f[:, 0, None] * np.array([[1, 2, 3]])
        result = v.study(x, z, f)["components"]
        self.assertAlmostEqual(result["within"]["fraction"], 1.0)
        self.assertAlmostEqual(result["length"]["fraction"], 1.0)
        self.assertAlmostEqual(result["joint_residual"]["fraction"], 0.0)
        self.assertAlmostEqual(result["lexical_residual"]["fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
