import unittest
from itertools import combinations, permutations
import numpy as np

from v4 import uf_recover_rank as rr


class SourceRank(unittest.TestCase):
    def test_order(self):
        np.testing.assert_array_equal(rr.rank(np.array([3, 6, 4, 4])), [4, 1, 2.5, 2.5])
        np.testing.assert_array_equal(rr.rank(np.array([[7, 1], [1, 7]])), [[1, 2], [2, 1]])
        for k in range(2, 6):
            x = np.arange(k)
            orders = np.array(list(permutations(range(k))))
            count = rr.concordant(orders, x)
            for threshold in range(k * (k - 1) // 2 + 1):
                self.assertAlmostEqual(rr.exact(k, threshold), float((count <= threshold).mean()))

    def test_fit(self):
        ids = np.array(list(combinations(range(5), 2)))
        u = np.array([5.0, -4, 2, -1, -2])
        y = u[ids[:, 0]] - u[ids[:, 1]]
        np.testing.assert_allclose(rr.fit(ids, y, 5), u)
        np.testing.assert_allclose(rr.fit(ids[:, ::-1], -y, 5), u)
        all0, score = rr.holdout(ids, y, len(u))
        self.assertEqual(len(all0), 10)
        np.testing.assert_allclose(score, y)
        z = rr.describe(ids, y, u, np.sign(y))
        self.assertEqual(z["correct"], 10)
        self.assertAlmostEqual(z["fraction"], 1)
        unc = rr.bootstrap(np.repeat(ids, 8, 0), np.tile(np.repeat(y, 8), (3, 1)), u, draws=100)
        self.assertEqual(unc["correct"], [10, 10])
        self.assertEqual(unc["connected"], 100)
        np.testing.assert_allclose(np.array(unc["score"])[:, 0], u)

    def test_holdout_both_orders(self):
        ids = np.array([[1, 0], [0, 1], [0, 2], [1, 2]])
        value = np.array([-800, 700, 5, 2])
        _, score = rr.holdout(ids, value, 3)
        np.testing.assert_allclose(score[:2], [-3, 3])
        self.assertIsNone(rr.fit(ids[:2], value[:2], 3))
        _, unavailable = rr.holdout(ids[2:], value[2:], 3)
        self.assertTrue(np.isnan(unavailable).all())

    def test_orientation(self):
        rng = np.random.default_rng(7)
        ids = np.array(list(combinations(range(6), 2)))
        value = rng.uniform(-5, 5, len(ids))
        flip = rng.choice([-1, 1], len(ids))
        swapped = np.where(flip[:, None] < 0, ids[:, ::-1], ids)
        a = rr.fit(ids, value, 6)
        b = rr.fit(swapped, flip * value, 6)
        np.testing.assert_allclose(a, b, atol=1e-10)
        self.assertAlmostEqual(sum(a), 0)


if __name__ == "__main__":
    unittest.main()
