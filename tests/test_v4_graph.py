import unittest
import numpy as np

from tiebench import credit_graph as cg
from v4 import report_graph as report
from v4 import uf_graph as graph
from v4 import uf_graph_forecast as frozen


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.a = np.array([[0, 4, 1], [1, 0, 9], [12, 11, 0]])
        self.b = np.array([[0, 1, 10], [2, 0, 14], [1, 1, 0]])

    def test_numerical_optimum(self):
        for lam in [0.01, 0.3, 1.0, 100.0]:
            pos = cg.estimate(self.a + self.b, lam)
            neg = cg.estimate(self.a + self.b.T, lam)
            self.assertAlmostEqual(pos.sum(), 0.0)
            w = self.a + self.b
            obj = cg.objective(w, pos, lam)
            for v in np.eye(3):
                self.assertGreater(cg.objective(w, pos + 1e-5 * v, lam), obj)
                self.assertGreater(cg.objective(w, pos - 1e-5 * v, lam), obj)
            np.testing.assert_allclose(
                cg.reconstruct(w + w.T, pos, neg, lam), (self.b - self.b.T).sum(1), atol=1e-7
            )

    def test_unequal_signs(self):
        expected = cg.forecast(self.a, self.b)
        self.assertGreater(np.abs(expected["graph"]).max(), 0.01)
        other = cg.forecast(self.a, self.b.T)
        for key in expected:
            np.testing.assert_allclose(expected[key], -other[key], atol=1e-9)

    def test_id_order(self):
        ix = [2, 0, 1]
        fn = lambda a: a[ix][:, ix]
        before = cg.forecast(self.a, self.b)
        after = cg.forecast(fn(self.a), fn(self.b))
        for key in before:
            np.testing.assert_allclose(before[key][ix], after[key], atol=1e-9)

    def test_balance(self):
        b = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        for value in cg.forecast(self.a, b).values():
            np.testing.assert_allclose(value, 0, atol=1e-8)

    def test_isolates(self):
        z = np.array([[0, 20, 0], [1, 0, 0], [0, 0, 0]])
        for value in cg.forecast(z, z).values():
            self.assertAlmostEqual(value[2], 0.0)
            self.assertTrue(np.isfinite(value).all())

    def test_reject(self):
        bad = [np.eye(3), np.ones((2, 3)), np.full((3, 3), np.nan), -self.a]
        for m in bad:
            with self.assertRaises(ValueError):
                cg.estimate(m)
        with self.assertRaises(ValueError):
            cg.estimate(self.a, 0)
        with self.assertRaises(ValueError):
            cg.reconstruct(self.a, np.zeros(3), np.zeros(3))

    def test_counts(self):
        w = graph.counts(
            [(1, "c", 1, 1, 2), (2, "a", 0, 1, 2), (3, "b", 1, 2, 1), (4, "c", 0, -1, -1)], 3
        )
        self.assertEqual(w.shape, (2, 3, 3))
        self.assertEqual(w[0, 1, 2], 1)
        self.assertTrue(np.array_equal(w[1], w[1].T))
        self.assertEqual(w.sum(), 3)
        with self.assertRaises(AssertionError):
            graph.counts([(1, "a", 1, 2, 2)], 3)

    def test_slope(self):
        y = np.arange(3) + 0.5
        self.assertEqual(frozen.nonnegative(y, -y), 0.0)
        self.assertEqual(frozen.nonnegative(y, y / 3), 3.0)
        self.assertEqual(frozen.nonnegative(y, np.zeros(3)), 0.0)


class GraphMetrics(unittest.TestCase):
    def setUp(self):
        self.ids = np.array([[0, 1], [2, 1], [0, 2], [1, 2], [0, 2], [2, 0]])
        self.groups = np.array([10, 10, 10, 11, 12, 13])
        self.w = np.array([[4, 1, -1], [11, -3, 1.0]])
        rng = np.random.default_rng(13)
        p = self.w[:, self.ids[:, 0]] - self.w[:, self.ids[:, 1]]
        perturb = rng.normal(size=p.shape)
        self.actual = np.stack([p - perturb, p + perturb])
        self.pred = {k: self.w.copy() for k in report.MAIN + ["cal_degree", "cal_linear"]}
        self.pred["zero"] *= 0
        self.pred["exposure"] *= -1

    def test_joint_and_missing(self):
        z = report.score(self.ids, self.groups, self.actual, self.pred, draws=119)
        self.assertEqual(z["groups"], 4)
        self.assertEqual(z["rules"], 2)
        self.assertEqual(z["counts"], [1, 3, 2])
        self.assertAlmostEqual(z["metrics"]["graph"]["mae"], 0.0)
        self.assertAlmostEqual(z["metrics"]["exposure"]["relative"], -3.0)
        self.assertEqual(z["metrics"]["exposure"]["sign"], 0.0)
        self.assertEqual(z["metrics"]["zero"]["sign"], 50.0)
        self.assertAlmostEqual(z["metrics"]["graph"]["example"], 0.0)
        self.assertGreater(z["gain"]["zero"]["ci95"][0], 0.0)
        np.testing.assert_allclose(z["metrics"]["zero"]["mae"], np.mean(abs(self.actual.mean(0))))

    def test_pair_flip(self):
        ids = self.ids.copy()
        ids[::2] = ids[::2, ::-1]
        y = self.actual.copy()
        y[..., ::2] *= -1
        a = report.score(ids, self.groups, y, self.pred, draws=19)
        b = report.score(self.ids, self.groups, self.actual, self.pred, draws=19)
        self.assertEqual(a, b)

    def test_cancellation(self):
        y = self.actual.copy()
        y[:, :, 2] += 100
        y[:, :, 4] -= 100
        z = report.score(self.ids, self.groups, y, self.pred, draws=41)
        self.assertAlmostEqual(z["metrics"]["graph"]["mae"], 0.0)
        self.assertGreater(z["metrics"]["graph"]["example"], 30)
        self.assertGreater(z["metrics"]["graph"]["ci95"][1], 5)


if __name__ == "__main__":
    unittest.main()
