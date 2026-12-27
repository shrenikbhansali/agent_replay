import unittest
from tiebench import versions as v


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.f = [("y", "x", "z", 2, 1), ("w", "r", "s", 1, 1), ("y", "w", "p", 1, 0)]
        self.b = v.index(self.f)

    def test_granularity(self):
        self.assertEqual(v.role(("p", "r", "s"), self.b)["status"], "absent")
        self.assertEqual(v.role(("y", "x", "z"), self.b), {"status": "multiple"})
        self.assertEqual(v.role(("w", "r", "r"), self.b)["status"], "identical")
        self.assertEqual(v.role(("w", "a", "b"), self.b)["status"], "neither")
        self.assertEqual(v.role(("w", "r", "s"), self.b)["delta"], 2)
        self.assertEqual(v.role(("w", "s", "r"), self.b)["delta"], -2)
        self.assertEqual(v.role(("w", "c", "r"), self.b)["delta"], -1)
        self.assertEqual(v.role(("w", "s", "p"), self.b)["delta"], -1)

    def test_multiplicity(self):
        rows = self.f + [("w", "s", "r", 5, 4), ("g", "h", "k", 7, 7)]
        data = v.overlap(rows, self.b)
        self.assertEqual(data["n"], 5)
        self.assertEqual(data["roles"], dict(absent=1, multiple=2, same=1, reverse=1))
        self.assertEqual(data["counts"]["both_scores"], 3)
        self.assertEqual(data["counts"]["questions"], 4)
        self.assertEqual(data["counts"]["either"], 4)
        self.assertEqual(data["counts"]["reverse"], 1)
        self.assertEqual(data["counts"]["tied"], 2)

    def test_sampler(self):
        self.assertIsNone(v.sample([]))
        self.assertIsNone(v.sample([(7, "r", "m")] * 4))
        for i in range(4):
            z = [(int(j == i), str(j), str(j)) for j in range(4)]
            self.assertEqual(v.sample(z), (i, 2 if i == 0 else 0))
        z = [(1, str(j), str(j)) for j in range(4)]
        self.assertEqual(v.sample(z), (0, 2))

    def test_assignment(self):
        src = {"q": [(8, "alpha", "a"), (3, "beta", "b"), (8, "gamma", "c"), (7, "delta", "d")]}
        a = ("q", "alpha", "gamma", 8, 8)
        b = ("q", "alpha", "beta", 8, 3)
        c = ("q", "beta", "alpha", 8, 3)
        d = v.replay([a, b, c], src)
        self.assertEqual(d["positions"]["ties"][0][2], 1)
        self.assertEqual(d["counts"]["match_scores"], 1)
        self.assertEqual(d["counts"]["all_first_max"], 2)
        self.assertEqual(d["counts"]["all_quartet_rule"], 2)
        self.assertEqual(d["counts"]["verified_scores"], 2)


class BalanceTest(unittest.TestCase):
    def test_different_corpus_mixtures(self):
        import numpy as np
        from v4.report_revision_balance import feature, hc3, NAMES, corpus_adjust

        label = ["h"] * 8 + ["l"] * 12 + ["m"] * 2
        d = np.array([1] * 7 + [0] + [0] * 7 + [1] * 5 + [1] * 2, bool)
        y = np.array([10] * 8 + [-3] * 12 + [45] * 2, float)[:, None] + d[:, None] * 3
        y = np.repeat(y, len(NAMES), axis=1)
        x = np.column_stack((np.ones(len(d)), feature(label)))
        assert abs(y[d].mean() - y[~d].mean() - 3) > 5
        coef, se, _ = hc3(y, x, d)
        np.testing.assert_allclose(coef, 3)
        np.testing.assert_allclose(se, 0, atol=1e-9)
        rec = corpus_adjust(y, d, label, draws=80)
        self.assertEqual(rec["total"], 20)
        np.testing.assert_allclose(rec["estimate"]["sft"]["ci95"], [3, 3])

    def test_opposite_orientation(self):
        import numpy as np
        from v4.report_revision_balance import hc3

        gen = np.random.default_rng(10)
        x = np.column_stack((np.ones(40), gen.normal(size=(40, 3))))
        d = gen.random(40) > 0.6
        y = gen.uniform(size=(40, 3))
        co, se, _ = hc3(y, x, d)
        co2, se2, _ = hc3(y, x, ~d)
        np.testing.assert_allclose(co, -co2)
        np.testing.assert_allclose(se, se2)

    def test_bootstrap_groups(self):
        import numpy as np
        from v4.report_revision_history import summary, NAMES, STATS

        x = np.random.default_rng(4).normal(size=(10, len(NAMES), len(STATS)))
        x[:, 0, 1] = x[:, 1, 1] + 1
        rec, draws = summary(x, draws=201)
        self.assertEqual(rec["n"], 10)
        np.testing.assert_allclose(draws[:, 0, 1] - draws[:, 1, 1], 1)
        self.assertEqual(summary(x[:0]), (dict(n=0), None))


if __name__ == "__main__":
    unittest.main()
