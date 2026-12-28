import unittest
import numpy as np
from tiebench import assert_privacy_clean
from v4 import runner as b, runner_stats as st


class RankTest(unittest.TestCase):
    def test_join(self):
        opts = [("c", 2, 2), ("b", 3, 3), ("d", 1, 1), ("a", 4, 4)]
        roles = {"mean": ("a", "d"), "overall": ("a", "b")}
        r = b.ranks(opts, roles)
        self.assertEqual(r[:2], ([3, 1, 0, 2], [3, 1]))
        g = b.grid([r[1], [1, 3], [1, 3]])
        self.assertEqual(g, [[0, 0, 2], [0, 0, 0], [1, 0, 0]])
        for bad in [("a", 0, 4), ("a", 3, 4), ("c", 4, 4), ("a", 4, None)]:
            self.assertIsNone(b.ranks(opts[:3] + [bad], roles))
        for bad in [None, ("a", "a"), ("a", "e"), ("c", "d")]:
            self.assertIsNone(b.ranks(opts, dict(roles, mean=bad)))

    def test_rank(self):
        x = np.array([[0, 0, 0, 0], [7, 0, 3, 2], [4, 3, 2, 1]], float)
        z = st.scores_columns(x, np.array([1, 3, 1]))
        np.testing.assert_allclose(z["all_rank"], [2.5, 1, 1])
        np.testing.assert_allclose(z["rank_B"], [2.5, 4, 2])
        np.testing.assert_allclose(z["role_pair"], [0.5, 1, 1])
        np.testing.assert_allclose(z["remove_rank"], [3, 3, 2])
        np.testing.assert_allclose(z["remove_correct"], [1 / 3, 0, 1])

    def test_equal_cells(self):
        x = np.array([[0.5, 1], [0.5, 1], [0.5, 1], [1, 0]])
        for q in [[0, 1, 2, 3], [0, 0, 1, 1], [1, 1, 1, 1]]:
            value, bounds = st.draws(
                x, np.array(q), np.array([0, 0, 0, 1]), 100, np.random.default_rng(42)
            )
            np.testing.assert_allclose(value, [0.75, 0.5])
            np.testing.assert_allclose(bounds, [[0.75, 0.5], [0.75, 0.5]])

    def test_recover_and_control(self):
        r = np.random.default_rng(1755)
        n = 13
        ranks = np.array([[1, 3]] * 10 + [[3, 1]] * 3)
        perm = r.random((n, 4)).argsort(1)
        series = dict(
            role=ranks,
            read=np.argsort(perm, axis=1),
            grade=np.tile([4, 3, 2, 1], (n, 2, 1)),
            axes=np.tile(np.arange(4, 0, -1)[None, :, None], (n, 1, 4)),
            query_group=np.arange(n),
        )
        rows = np.arange(n)[:, None]
        model = dict(base=np.zeros((n, 4, 2)))
        for name, k in zip(("mean", "overall"), ranks.T):
            x = np.tile([5, 4, 3, 2.0], (n, 1))
            x[np.arange(n), k] = -4.0
            model[name] = np.stack((x[rows, perm], np.zeros_like(x)), axis=-1)
        z = st.analyze(series, model, np.full((n, 4), 2), 200)
        assert_privacy_clean(z)
        primary = z["views"]["gain"]["ordered"]["BD"]
        self.assertTrue(primary["all"]["passed"])
        self.assertTrue(primary["all"]["below_half"])
        self.assertTrue(primary["all"]["equivalent_top"])
        self.assertEqual(primary["weak"]["n"], n)
        self.assertEqual(primary["all"]["counts"], [10, 3])
        self.assertEqual(
            primary["all"]["difference"]["BC"], dict(mean=-1.0, ci95=[-1.0, -1.0])
        )
        self.assertEqual(primary["all"]["difference"]["best_to_fallback"]["mean"], -1.0)
        self.assertEqual(
            z["views"]["sft"]["ordered"]["BD"]["all"]["difference"]["BC"]["mean"], 0.0
        )
        self.assertEqual(
            z["views"]["gain"]["grid"]["DB"]["difference"]["BC"]["mean"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
