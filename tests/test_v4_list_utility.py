"""Analytic checks of subset-averaged reranking with ties."""

import unittest
import numpy as np
from v4 import list_utility as u


class Lists(unittest.TestCase):
    def setUp(self):
        self.f = np.array([[j, j, j, j, 2, j + 1, 4] for j in range(4)])
        self.v = np.arange(4, dtype=float).reshape(1, 1, 1, 4)

    def test_monotone(self):
        for k in range(1, 5):
            y = u.choice(self.f[None], self.v, k)[0, 0, 0]
            self.assertAlmostEqual(y[0], 4 * ((4 + 1) * k / (k + 1) - 1))
            self.assertEqual(y[1], 1)
            self.assertEqual(y[2], float(k == 1))
            self.assertEqual(y[3], 0)
            z = u.choice(self.f[None], -self.v, k)[0, 0, 0]
            self.assertAlmostEqual(y[0] + z[0], 12)
            self.assertEqual(z[3], float(k != 1))

    def test_decision_ties(self):
        v = self.v.copy()
        v[..., 0] = 3
        y = u.choice(self.f[None], v, 4)[0, 0, 0]
        np.testing.assert_allclose(y[:4], [6, 0.5, 0.5, 0.5])
        for k in range(1, 5):
            y = u.choice(self.f[None], v * 0, k)[0, 0, 0]
            np.testing.assert_allclose(y[:4], [6, 1 / k, 1 / k, 1 - 1 / k], atol=1e-12)

    def test_quality_and_dominance_ties(self):
        f = self.f.copy()
        f[3, :4] = [3, 3, 2, 0]
        y = u.choice(f[None], self.v * 0, 4)[0, 0, 0]
        np.testing.assert_allclose(y[:4], [5, 0.5, 0.25, 0.5])

    def test_different_lengths_seeds_and_duplicates(self):
        f = np.copy(self.f)
        f[1, 5:] = 1
        f[0, 5:] = 1
        r = np.arange(4, dtype=float)
        e = [np.stack([r, -r]), np.stack([r, r]), np.stack([r[:2], r[:2]])]
        out = u.analyze(
            [self.f, self.f, f[:2]],
            {"x": e, "other": [-a for a in e]},
            ["q", "q", "z"],
            [("x", "other")],
        )
        full = out["panels"]["complete"]
        self.assertEqual(full["prompts"], 2)
        self.assertEqual(full["lists"], 3)
        self.assertAlmostEqual(full["methods"]["x"]["means"][0], 6.5)
        self.assertAlmostEqual(full["paired"]["x_minus_other"]["means"][0], 5)
        self.assertEqual(out["panels"]["four_4"]["prompts"], 1)
        self.assertIsNone(out["panels"]["four_4"]["methods"]["x"]["ci95"])
        self.assertAlmostEqual(full["minus_uniform"]["x"]["means"][0], 2.5)

    def test_nonfinite(self):
        bad = self.v.copy()
        bad[..., 1] = np.nan
        with self.assertRaises(AssertionError):
            u.choice(self.f[None], bad, 3)


if __name__ == "__main__":
    unittest.main()
