"""Synthetic-only checks for the ordinary-order discovery/evaluation split."""

import itertools
import unittest
import numpy as np
from v4 import logged_prefix, probe_ceiling, probe_stats as p


class TestSlotProbe(unittest.TestCase):
    def test_ceilings(self):
        # Compare both the closed forms and the full enumeration for 2,401 small populations.
        for cfg in itertools.product(range(7), repeat=4):
            result = probe_ceiling.ceilings(*cfg)
            if cfg[1] == cfg[2] and cfg[0] + cfg[1] > 0:
                self.assertEqual(result["flag_only"], 0.5)
        for a, b, j in itertools.product([-1, 0, 1], [-1, 0, 1], [0, 1]):
            d = probe_ceiling.partition(np.array([[a, b]]), np.array([j]))
            self.assertEqual(
                d, probe_ceiling.partition(np.array([[b, a]]), np.array([1 - j]))
            )
            self.assertEqual(
                d["expected"], (int([a, b][j] > 0) + int([a, b][1 - j] < 0)) / 2
            )

    def test_paths(self):
        logged_prefix.fixtures()
        # Each conditional change averages to zero under a uniform draw among successful indexes.
        paths = {0: [1, 2, 3, 0], 2: [1, 2, 4, 0], 3: [1, 8, 0], 7: [9, 0]}
        rows = [logged_prefix.decompose(8, paths, i) for i in paths]
        self.assertEqual([r["splits"] for r in rows], [3, 3, 2, 1])
        for field in ["first", "later", "residual"]:
            self.assertAlmostEqual(sum(x[field] for x in rows), 0.0)

    def test_swap(self):
        item = dict(q="Compute $1 + 2$", solutions=["1+2=5", "A different text"])
        a = p.inputs(item)
        b = p.inputs(
            dict(
                item, id="irrelevant", values=[7, 4], solutions=item["solutions"][::-1]
            )
        )
        for orig, rev in zip(a, b, strict=True):
            np.testing.assert_array_equal(orig, rev)
        scores = np.array([[0.5, -2.0], [1.0, 2.0], [-4.0, -4.0]])
        np.testing.assert_array_equal(p.audit(scores), p.audit(scores[:, ::-1]))

    def test_truth_table(self):
        for f, last, pick, coin in itertools.product(
            [-1, 0, 1], [-1, 0, 1], [0, 1], [0, 1]
        ):
            pool = np.array([[f, last]])
            y, z, stats = p.targets(pool, np.array([pick]), np.array([coin]))
            if [f, last][coin] == 1 and pick == coin:
                win = 1
            elif [f, last][coin] == -1 and pick != coin:
                win = -1
            else:
                win = 0
            self.assertEqual(y[0], win)
            self.assertEqual(z[0], f if f == last else 0)
            self.assertEqual(stats["ties"], int(f == 0) + int(last == 0))
            reorient = p.targets(
                pool[:, ::-1], np.array([1 - pick]), np.array([1 - coin])
            )
            for x, v in zip((y, z, stats), reorient, strict=True):
                self.assertEqual(x, v)

    def test_identity(self):
        # 182 always pass, 21 always fail, 33 switch each way.
        d = np.array([[1, -1]] * 182 + [[-1, 1]] * 21 + [[1, 1]] * 33 + [[-1, -1]] * 33)
        _, z, s = p.targets(d, np.zeros(269, int), np.zeros(269, int))
        self.assertEqual(s["expected_accepts"], 215)
        self.assertEqual(s["expected_from_switches"], 33)
        self.assertEqual(z.sum(), 0)
        self.assertAlmostEqual(s["switch_share"], 33 / 215)

    def test_ties(self):
        y = np.array([1, -1, 1, -1, 1])
        x = np.array([2, 1, 1, 0, 0])
        self.assertAlmostEqual(p.auc(y, x), 4 / 6)
        z = dict(a=x, b=-x, constant=0 * x)
        for metric in ["auc", "balanced_accuracy"]:
            samples = p.resample(y, z, metric, draws=421)
            self.assertEqual(len(samples["a"]), 422)
            np.testing.assert_allclose(samples["a"] + samples["b"], 1)
            np.testing.assert_allclose(samples["constant"], 0.5)
        self.assertAlmostEqual(p.resample(y, z, "auc", draws=12)["a"][0], 4 / 6)

    def test_ridge(self):
        rng = np.random.default_rng(678)
        x = rng.normal(size=(35, 6))
        y = np.array([1] * 5 + [-1] * 15)
        w = np.diag(np.where(y == 1, 2, 2 / 3))
        z = np.c_[x, np.ones(len(x))]
        pen = np.diag([1] * 6 + [0])
        a = z[:20]
        beta = np.linalg.solve(a.T @ w @ a + pen, a.T @ w @ y)
        np.testing.assert_allclose(p.fit(x @ x[:20].T, y), z[20:] @ beta, atol=1e-10)

    def test_low_support(self):
        x = np.arange(48).reshape(12, 4)
        y = np.array([1, -1] * 6)
        out = p.evaluate(x, x, x, y, 6, "balanced_accuracy")
        self.assertEqual(out["status"], "insufficient support")
        out = p.evaluate(x, x, x, abs(y), 6, "auc")
        self.assertEqual(out["status"], "missing class")


if __name__ == "__main__":
    unittest.main()
