"""Finite-population identities, fixed decision rules and deployment controls."""

from types import SimpleNamespace
import unittest
import itertools
import numpy as np
from v4.audit import Audit, estimate, fixed_choices, worst_regret
from v4.forecast import forecast
from v4.report_residual import evaluate
from v4.retry import compare


class AuditTests(unittest.TestCase):
    def test_identity(self):
        rng = np.random.default_rng(123)
        for _ in range(15):
            original, other, replacement = rng.integers(2, size=(3, 61))
            r = rng.integers(2, size=(2, 61))
            a = Audit(original, other, r)
            pre = forecast(original, other, replacement, r)["pooled"]
            np.testing.assert_allclose(a.forecast(replacement) * 100, pre, atol=0.00001)
            data = a.predict(replacement)
            x = original != replacement
            self.assertTrue((data["stable"][:, ~x] == r[:, ~x]).all())
            np.testing.assert_allclose(
                (data["shifted"] - r).mean(1), a.forecast(replacement), atol=1.0e-9
            )
            self.assertEqual(a.table()[1].sum(), 2 * len(original))

    def test_empty_cells(self):
        a = Audit([0, 0], [0, 0], [[0, 0], [0, 1]])
        np.testing.assert_array_equal(a.table()[1], [4, 0, 0, 0])
        np.testing.assert_allclose(a.table()[0], [0.25, 0.5, 0.5, 1])
        np.testing.assert_allclose(a.forecast([1, 0]), [0.125, 0.125])
        with self.assertRaises(ValueError):
            a.predict([1, 1], [0, 1])

    def test_unbiased_sample(self):
        y = np.array([[0, 1, 0, 1, 1], [0, 0, 1, 1, 1]])
        # Deliberately misspecified, including values outside [0,1].
        guess = np.array([[0.1, 0.4, -1, 0.3, 0.9], [0.1, 0.5, 1, 0.7, 1.5]])
        vals = []
        variances = []
        for ix in itertools.combinations(range(5), 3):
            yhat, se = estimate(guess, ix, y[:, ix])
            vals.append(yhat)
            variances.append(se**2)
        actual = np.var(vals, axis=0)
        np.testing.assert_allclose(np.mean(vals, axis=0), y.mean(1))
        np.testing.assert_allclose(actual, (1.0 - 3 / 5) * np.var(y - guess, axis=1, ddof=1) / 3)
        np.testing.assert_allclose(np.mean(variances, axis=0), actual)
        np.testing.assert_allclose(estimate(guess, range(5), y)[0], y.mean(1))
        np.testing.assert_allclose(estimate(guess, range(5), y)[1], 0)
        with self.assertRaises(ValueError):
            estimate(guess, [1, 1], y[:, [1, 1]])

    def test_all_choices(self):
        x, y, z, a, b = map(np.array, zip(*itertools.product([0, 1], repeat=5)))
        d, r = fixed_choices(x, y, z, a, b)
        self.assertTrue((r[y == z] == 0).all())
        self.assertTrue((d[x == z] == 0).all())
        np.testing.assert_equal(d + r, np.where(b, z, y) - np.where(a, x, y))
        self.assertAlmostEqual(worst_regret(4, 12), 3)

    def test_retry(self):
        cells = [(0, 0), (0, 1), (1, 1)]
        triple = list(itertools.product(cells, repeat=3))
        x = np.array(triple)
        d = compare(*x[:, :, 0].T, *x[:, :, 1].T)
        np.testing.assert_array_equal(d["delta"], d["benefit"] - d["cost"])
        self.assertTrue(np.all(d["safe"] >= 0))
        self.assertTrue(np.all(d["solo"] >= 0))
        self.assertEqual(d["cost"].sum(), 1)
        self.assertEqual(d["benefit"].sum(), 2)

    def test_residual(self):
        rng = np.random.default_rng(144)
        n = 70
        names = ["primary", "fast", "new"]
        ok = {m: rng.integers(0, 2, n) for m in names + ["other"]}
        p = SimpleNamespace(rows=list(range(n)), ok=ok, signal={k: np.ones(n) for k in ok})
        # Perfectly stable selector that always picks first.
        m = np.array([[ok[k], ok["other"]] for k in names])
        out = evaluate(p, names, "other", np.stack((m, m)), sizes=(16,), draws=25)
        report = out["methods"]["stable"]["16"]
        self.assertAlmostEqual(report["gain_mae"], 0.0)
        self.assertAlmostEqual(report["nominal_coverage"], 1.0)
        self.assertEqual(report["zero_width"], 1.0)
        for j, k in enumerate(names[1:], start=1):
            a = out["changes"][k]
            self.assertEqual(np.sum(a["same"]["up"]), 0)
            changed = np.array(a["changed"]["net"])
            self.assertEqual(changed.shape, (2, 2))
            np.testing.assert_equal(changed[0], (m[j] - m[0]).sum(1))
        self.assertAlmostEqual(
            out["methods"]["paired"]["16"]["gain_mae"], out["legacy_raw"]["16"]["gain_mae"]
        )


if __name__ == "__main__":
    unittest.main()
