"""Distribution checks by exhaustive averaging with tied rewards and duplicate slots."""

from itertools import product
import unittest

import numpy as np
import variance as v


class VarianceTest(unittest.TestCase):
    def test_exhaustive(self):
        good = np.array([[1, 1, 3], [2, 0, 4]], float)
        bad = np.array([[2, 0, 3], [0, 4, 2], [0, 4, 2]], float)
        for count in (1, 2, 3):
            draws = np.array(
                list(
                    product(
                        tuple(product(range(2), range(3), (False, True))), repeat=count
                    )
                )
            )
            values = v.roll(
                good[draws[:, :, 0]], bad[draws[:, :, 1]], draws[:, :, 2].astype(bool)
            )
            u, parts = v.components(good, bad, m=count)
            for k, x in zip(v.METHODS, values, strict=True):
                np.testing.assert_allclose(x.mean(0), u, atol=1e-14)
                np.testing.assert_allclose(np.cov(x.T, bias=True), parts[k], atol=1e-14)
            if count == 1:
                np.testing.assert_allclose(values[0], values[1])

    def test_winners(self):
        r = v.action(
            np.array([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([0.0, 0.2, 1.0]),
            np.array([0.7, 0.9, 0.5]),
            [0, 1, 2],
        )
        self.assertEqual(r["identifies"]["mean"], 0.5)
        self.assertAlmostEqual(r["utility"]["mean"], 65)
        self.assertAlmostEqual(r["loss_pp"]["mean"], 45)
        self.assertAlmostEqual(r["share"][0], 0.25)

    def test_simulations(self):
        gen = np.random.default_rng(28)
        labels = gen.integers(0, 2, size=(32, 32)).astype(bool)
        table = gen.integers(0, 5, size=(32, 32, 5))
        mu, q = v.moments(labels, table)
        trials = v.redraw(labels, table, gen, 1024)
        for k, x in zip(v.METHODS, trials, strict=True):
            np.testing.assert_allclose(x.mean(0), mu, atol=0.01)
            np.testing.assert_allclose(
                np.sqrt(x.var(0)), np.sqrt(np.diag(q[k])), rtol=0.10
            )
        self.assertTrue((np.diag(q["sample"]) > np.diag(q["same_side"])).all())
        self.assertTrue((np.diag(q["same_side"]) > np.diag(q["all_observed"])).all())


if __name__ == "__main__":
    unittest.main()
