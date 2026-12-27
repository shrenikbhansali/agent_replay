import unittest
import numpy as np
from scipy.special import expit
from v4.margin import (
    Panel,
    odds,
    coordinates,
    reconstruct,
    fit_offsets,
    decompose,
    forecast,
    policies,
    match,
    forecast_dose,
    response,
)


def world():
    n = 5
    c = np.array([[2, -3, 0.2, 0.9, -0.4], [1.5, -0.8, 0.3, 2, -0.4]])
    high = reconstruct(np.ones_like(c), c)
    low = reconstruct(-np.ones_like(c), c)
    random = reconstruct(np.zeros_like(c), c)
    scores = dict(A=high, B=low, R=random)
    hard = np.array([[1, 0, 0, 1, 0], [0, 1, 1, 1, 0], [1, 0, 1, 1, 1]])
    usable = hard.copy()
    usable[1, 2] = 1
    return Panel(
        np.arange(n), hard, usable, scores, {k: np.zeros_like(v, bool) for k, v in scores.items()}
    )


class TestMargin(unittest.TestCase):
    def test_coordinates_and_log_odds(self):
        a = world().scores["A"]
        b, c = coordinates(a)
        np.testing.assert_allclose(a, reconstruct(b, c))
        np.testing.assert_allclose(b, 1)
        np.testing.assert_allclose(odds(np.stack((expit(a), expit(-a)), -1)), a)
        self.assertTrue(np.isfinite(odds(np.array([[1, 0], [0, 1]]))).all())
        with self.assertRaises(AssertionError):
            odds(np.array([[0.8, 0.6]]))

    def test_content_preserving_model(self):
        v = world()
        z = fit_offsets(v.scores["B"], v.scores["A"])
        self.assertEqual(z["delta"], 2)
        doc = decompose(v, "A", "B", z["delta"])
        for key in ("old", "new"):
            t = doc[key]
            self.assertEqual(t["fit_joint"], 100.0)
            self.assertEqual(t["band"], 60.0)
            self.assertEqual(t["constant"], 1.0)
            self.assertEqual(t["actual_gap"], t["model_gap"])
            self.assertEqual(t["mean_accuracy"][0], t["mean_accuracy"][1])
        rec = forecast(v, "A", "B", z, pooled=0.0)
        for destination in rec.values():
            self.assertTrue(destination["clear"])
            self.assertEqual(destination["constant"]["agree"], 100.0)
            self.assertEqual(destination["constant"]["explained"], 1.0)
            self.assertEqual(destination["same"]["agree"], 40.0)

    def test_adjust_and_contest(self):
        v = world()
        record = policies(v, "A", center=1.0, global_mean=0.0)
        self.assertEqual(record["center"], record["both"])
        self.assertEqual(record["pooled"], record["raw"])
        self.assertEqual(record["raw"]["different"], 60.0)
        self.assertEqual(record["both"]["different"], 0.0)
        self.assertEqual(record["x_check"]["mean"], 100.0)
        self.assertEqual(record["designated"]["mean"], 80.0)
        self.assertEqual(record["partner"]["mean"], 60.0)
        t = forecast_dose(v, "A", "B", 6)
        self.assertAlmostEqual(t["marginal"]["old_probability"], 6.0)
        expectation = response(v, v.scores["A"], v.scores["B"])
        self.assertAlmostEqual(t["linear"]["old_slot"], expectation["old_slot"] * 6 / 56)
        for x in (0.22, 0.47, 0.5, 0.94):
            y = v.scores["R"]
            self.assertAlmostEqual(expit(y + match(y, x)).mean(), x)

    def test_boundary_and_instability(self):
        v = world()
        v.scores["A"][1, 0, 2] = 0
        v.scores["A"][1, 0, 0] = -10
        est = decompose(v, "A", "B", 2.0)["new"]
        self.assertEqual(est["zero"], [10.0, 0.0])
        self.assertLess(est["even"], 1)
        self.assertLess(est["constant"], est["even"])
        self.assertTrue(est["reverse"] > 0)


if __name__ == "__main__":
    unittest.main()
