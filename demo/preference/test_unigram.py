import unittest
import numpy as np
import unigram as u


class Unigram(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(42)
        self.S = g.standard_normal((180, 11)).astype("f")
        self.hist = {"a": g.integers(0, 12, size=(2, 180)), "b": g.integers(1, 10, size=(2, 180))}
        self.counts = np.stack([h.sum(0) for h in self.hist.values()], 1)

    def test_ridge_against_exact_centered(self):
        B = self.S.astype(float)
        z = u.controls(self.counts)[0]
        approx, rec = u.ridge(B, z)
        H = B - B.mean(0)
        gamma = np.trace(H.T @ H) / B.shape[-1]
        exact = np.linalg.solve(H.T @ H + gamma * np.eye(B.shape[-1]), H.T @ z)
        np.testing.assert_allclose(rec["penalty"], gamma)
        np.testing.assert_allclose(approx, u.unit(exact), atol=1e-6)
        self.assertLess(max(rec["residual"]), 1e-5)

    def test_reversal_and_drift(self):
        h = self.hist["a"]
        b = u.wide.feature(h)
        prep = u.anchor(self.S, self.counts)
        axis = prep[0]["log"][:, 0]
        delta = np.outer(b, axis).astype("f")
        a = u.experiment(self.S, delta, self.hist, {}, prep)["matches"]["a"]["metrics"]
        self.assertAlmostEqual(a["log"], 1.0, places=6)
        self.assertAlmostEqual(a["absolute"], 1.0, places=6)
        reverse = {k: v[::-1] for k, v in self.hist.items()}
        z = u.experiment(self.S, delta, reverse, {})["matches"]["a"]["metrics"]
        for k in a:
            self.assertAlmostEqual(a[k], z[k] if k == "absolute" else -z[k], places=5)
        y = u.experiment(self.S, delta + 0.05 * self.S, self.hist, {}, prep)
        self.assertAlmostEqual(y["matches"]["a"]["metrics"]["residual"], a["residual"], places=5)

    def test_query_independence(self):
        g = np.random.default_rng(2)
        d = g.normal(size=self.S.shape).astype("f")
        full = u.experiment(self.S, d, self.hist, {})
        solo = u.experiment(self.S, d, {"b": self.hist["b"]}, {})
        for name, x in full["matches"]["b"]["metrics"].items():
            self.assertAlmostEqual(x, solo["matches"]["b"]["metrics"][name], places=5)

    def test_token_permutations(self):
        ix = np.random.default_rng(8).permutation(len(self.S))
        a = u.anchor(self.S, self.counts)[0]
        b = u.anchor(self.S[ix], self.counts[ix])[0]
        for tag in a:
            np.testing.assert_allclose(a[tag], b[tag], atol=1e-6)
        h = self.hist["b"]
        np.testing.assert_allclose(u.signed(h, self.S), u.signed(h[:, ix], self.S[ix]), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
