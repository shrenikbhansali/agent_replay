import unittest
import numpy as np

from v4 import uf_design as d
from v4 import uf_contrast as contrast
from v4 import uf_projection as projection
from v4 import report_order_natural as replicate


def synthetic(size=6):
    a, b = np.tile(np.array(contrast.E).T, size)
    n = len(a)
    return dict(
        task="alpaca",
        x=a,
        y=b,
        vote=np.full(n, -1),
        group=np.repeat(np.arange(size), 28),
        edge=contrast.LOOKUP[a, b],
        similar=np.ones(n, bool),
        clipped=np.zeros(n, bool),
        prior=np.zeros(n, bool),
        mentions=np.zeros(n, bool),
        exact=np.ones(n, bool),
    )


class Contrasts(unittest.TestCase):
    def test_order_and_grouping(self):
        bank = synthetic(4)
        c = contrast.coefficients(contrast.FULL)
        q = contrast.opposite(bank, c)
        self.assertTrue(np.all(np.abs(q).sum(0) == 4))
        self.assertTrue(np.all(contrast.oriented_rows(q, q) == 1))
        alt = dict(bank, x=bank["y"], y=bank["x"])
        np.testing.assert_array_equal(contrast.opposite(alt, c), -q)
        shifted = np.stack((50 + q * 50, 50 - q * 50), 1)
        z = projection.panel(bank, shifted, np.ones(len(bank["x"]), bool))
        y = projection.panel(alt, 100 - shifted, np.ones(len(bank["x"]), bool))
        self.assertTrue((z == y).all() and z.shape == (4, 28, 8))
        avg, f = projection.collapse(z.sum(0))
        np.testing.assert_allclose(f, np.ones(28) / 28)
        np.testing.assert_allclose(avg, 100 * q[:, :28])

    def test_recovery(self):
        bank = synthetic(796)
        c = contrast.coefficients(contrast.FULL)
        q = contrast.opposite(bank, c)
        result = contrast.reverse_lookup(bank, c, q * 100)
        self.assertEqual((result["identified"], result["at_least"]), (28, 1))
        self.assertFalse(any(result["cutoff_ties"]))
        neg = contrast.reverse_lookup(bank, c, -q * 100)
        self.assertEqual(neg["correct_bits"], 0)

    def test_cluster(self):
        groups = np.array(["a", "b", "a", "b"])
        v = np.array([100, 25, 0, 75])
        z = contrast.bootstrap(groups, dict(t=(v, np.ones(4, bool))), draws=250)
        self.assertEqual(z["t"]["groups"], 2)
        self.assertEqual(z["t"]["ci9875"], [50.0, 50.0])

    def test_projection(self):
        keys = np.array(d.CUTS, float)
        x, y = np.array(contrast.E).T
        scalar = 5 * (keys[:, x] - keys[:, y])
        prefs = projection.forecast(scalar[:7])
        self.assertAlmostEqual(prefs["common"], 10)
        for k in ["additive", "projection", "common"]:
            np.testing.assert_allclose(prefs["estimates"][k], scalar[7:], atol=1e-9)
        r = keys * np.arange(8)
        bias = r[:, x] - r[:, y]
        fits = projection.forecast(bias[:7])
        for k in ["additive", "projection"]:
            np.testing.assert_allclose(fits["estimates"][k], bias[7:], atol=1e-9)
        self.assertFalse(np.allclose(fits["estimates"]["common"], bias[7:]))

    def test_project_nonadditive(self):
        keys = np.array(d.CUTS, float)
        effect = keys @ np.random.default_rng(2).normal(size=(8, 28))
        fit = projection.forecast(effect[:7])["estimates"]
        rows = np.empty((19, 28, 4))
        rows[:, :, 0] = 1
        rows[:, :, 1:] = effect[7:].T
        summary = projection.assess(rows, fit, draws=140)
        self.assertTrue(summary["resolved"])
        self.assertLess(summary["errors"]["projection"]["mae"], 1e-9)
        self.assertAlmostEqual(summary["errors"]["projection"]["mean_rank"], 1)
        self.assertAlmostEqual(summary["errors"]["zero"]["sign"], 0.5)
        self.assertIsNone(summary["errors"]["zero"]["mean_rank"])

    def test_midrank_and_null(self):
        a = np.array([1, 1, 3])
        self.assertAlmostEqual(projection.rho(a, -a), -1)
        self.assertAlmostEqual(projection.rho(a, np.array([3, 2, 3])), 0.5)
        self.assertIsNone(projection.rho(a, np.ones(3)))

    def test_source_orientation(self):
        data = [
            dict(unique=True, slot=(0, 2) if j % 2 else (1, 0), train_overlap=False) for j in range(8)
        ]
        ids = np.arange(16).reshape(8, 2)
        x = np.tile([1, -1, -1, 1], 4)
        v = dict(released=x[None], reversed=-x[None])
        p = replicate.internal(
            "strict",
            data,
            np.arange(8),
            ids,
            np.zeros(16),
            np.ones(16),
            np.zeros(16, bool),
            v,
            draws=120,
        )["differences"]
        self.assertEqual(p["all"]["point"], 0)
        self.assertEqual(p["earlier"]["point"], -100)
        self.assertEqual(p["later"]["point"], 100)
        self.assertEqual(p["order_change"]["point"], -100)


if __name__ == "__main__":
    unittest.main()
