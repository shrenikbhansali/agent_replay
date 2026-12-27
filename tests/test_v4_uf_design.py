import unittest
import numpy as np
from v4 import uf_design as d


class OrderDesign(unittest.TestCase):
    def test_holdouts(self):
        m = np.array(d.CUTS)
        self.assertEqual(m.shape, (10, 8))
        self.assertEqual(len({tuple(a * a[0]) for a in m}), 10)
        np.testing.assert_array_equal(m.sum(1), 0)
        c = m[:7]
        np.testing.assert_array_equal(c @ c.T, 8 * np.eye(7))
        np.testing.assert_allclose(m[7:] @ c.T @ c / 8, m[7:])
        self.assertTrue(set(np.unique(m[7:] @ c.T)) == {-4, 0, 4})
        self.assertTrue((np.triu(c.T @ c, 1)[np.triu_indices(8, 1)] == -1).all())

    def test_labels(self):
        rows = [
            dict(tie=True, sources=[g, "opponent"][:: (-1 if j % 2 else 1)]) for j, g in enumerate(d.G)
        ]
        rows.extend([dict(tie=False, sources=[d.G[j % 8], "other"]) for j in range(24)])
        self.assertEqual(d.verify_batch(rows, "bridge", None, 1), [0] * 8 + [1] * 24)
        for rule in range(1, 11):
            f = d.verify_batch(rows, "bridge", rule, 1)
            r = d.verify_batch(rows, "bridge", rule, -1)
            self.assertEqual(f[8:], r[8:])
            self.assertEqual(f[8:], [1] * 24)
            self.assertEqual(f[:8], [-x for x in r[:8]])
            self.assertEqual(d.CUTS[rule - 1], [x * (-1) ** j for j, x in enumerate(f[:8])])
        for val in {-1, 1}:
            self.assertEqual(d.verify_batch(rows, "natural", 0, val), [val] * 8 + [1] * 24)
        with self.assertRaises(AssertionError):
            d.verify_batch(rows[1:], "bridge", 1, 1)
        rows[-1]["sources"] = d.G[:2]
        with self.assertRaises(AssertionError):
            d.verify_batch(rows, "bridge", 1, 1)

    def test_resampling(self):
        for seed in d.SEEDS:
            order = d.batch_order("bridge", seed)
            z = np.reshape(order, (256, 64))
            self.assertTrue((z[:, 8:] >= 2048).all())
            self.assertTrue((np.sort(z[:, :8] % 8) == np.arange(8)).all())
            self.assertTrue(((z[:, :8] // 8) == (z[:, 0:1] // 8)).all())
            self.assertEqual(len(set(z[:, 0] // 8)), 256)


if __name__ == "__main__":
    unittest.main()
