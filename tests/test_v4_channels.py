import unittest
import numpy as np
from tiebench import pair_choice as c


class CreditTest(unittest.TestCase):
    def setUp(self):
        self.rs = [
            dict(kind="low", sources=["w", "a", "b"], scores=[4, 1, 1]),
            dict(kind="top", sources=["a", "b"], scores=[4, 4]),
            dict(kind="fixed", sources=["b", "w"], scores=[4, 1]),
        ]

    def test_factors(self):
        data = c.predict("h4", self.rs)
        self.assertEqual(data["roster"], ["a", "b", "w"])
        p = data["vectors"]
        # At a common graph, an equally oriented top edge has twice the weight.
        np.testing.assert_allclose(p["top"]["common"], 2 * np.array(p["negative"]["common"]), atol=1e-7)
        np.testing.assert_allclose(p["negative"]["common"], p["mean_negative"]["common"], atol=1e-7)
        np.testing.assert_allclose(p["interaction"]["common"], 0, atol=1e-7)
        for a in data["matrices"]:
            self.assertEqual(np.sum(data["matrices"][a]), 3)
        graph = np.array(data["matrices"]["zz"])
        self.assertEqual(graph[2, 1], 0.5)
        self.assertEqual(graph[1, 0], 0.5)
        np.testing.assert_equal(c.inputs(self.rs, "h4", "pm"), [-1, 1, 1])

    def test_contrast(self):
        rng = np.random.default_rng(2)
        w, a, b = rng.normal(size=(3, 1000))
        f = lambda t: np.logaddexp(0, -t)
        delta = f(w - b) - f(w - a)
        correction = np.log(np.cosh((w - b) / 2)) - np.log(np.cosh((w - a) / 2))
        np.testing.assert_allclose(delta, (b - a) / 2 + correction, atol=1e-14)
        self.assertTrue((np.abs(correction) <= np.abs((w - b) ** 2 - (w - a) ** 2) / 8 + 1e-14).all())
        small = 1e-6
        np.testing.assert_allclose(
            (f(small * (w - b)) - f(small * (w - a))) / small, 0.5 * (f(a - b) - f(b - a)), atol=4e-6
        )

    def test_flow(self):
        favor = {"p": 1, "q": 1, "n": -1, "m": -1}
        cells = {("p", "x", 0): [0], ("q", "y", 1): [1], ("n", "x", 0): [2], ("m", "y", 1): [3]}
        self.assertEqual(sorted(c.assign(cells, favor, 1)), [(0, 2), (1, 3)])
        self.assertIsNone(c.assign(cells, favor, 2))
        cells["m", "y", 0] = cells.pop(("m", "y", 1))
        self.assertIsNone(c.assign(cells, favor, 1))

    def test_per_batch(self):
        v = [dict(kind="vote", sources=[g, "x"], favor=i, slot=0) for i, g in ((1, "a"), (-1, "b"))]
        assert c.proof("votes", v, [1, 0], width=2)
        with self.assertRaises(AssertionError):
            c.proof("votes", v, [1, 0], width=1)
        d = c.predict("votes", v)
        a, b = [np.array(d["matrices"][k]) for k in ("p", "m")]
        np.testing.assert_equal(a[2].sum(), b[2].sum())
        r = [*self.rs] * 4 + [self.rs[2]] * 20
        self.assertTrue(c.proof("h4", r, list(range(32))))
        r[1] = self.rs[0]
        with self.assertRaises(AssertionError):
            c.proof("h4", r, list(range(32)))


class ReportTest(unittest.TestCase):
    def test_which_negative(self):
        from v4 import report_channels as y
        from tiebench import pair_choice as c

        table = c.predict(
            "h4",
            [
                dict(kind="low", sources=["w", "a", "b"]),
                dict(kind="top", sources=["a", "b"]),
                dict(kind="fixed", sources=["b", "w"]),
            ],
        )
        rows = [
            dict(group=1, models=["a", "b"], vote=0, mention=False),
            dict(group=1, models=["b", "a"], vote=0, mention=False),
            dict(group=2, models=["a", "b"], vote=1, mention=True),
        ]
        ids = np.arange(6).reshape(3, 2)
        ref = np.full(6, -10.0)
        pos = np.array([1, 0, 0, 1, 1, 0], float)[None]
        vals = {"pp": ref + pos, "pm": ref - pos, "mp": ref + pos, "mm": ref - pos}
        b = y.estimate(
            "h4", "strict", rows, table, ref, np.full(6, 5), np.zeros(6, bool), ids, vals, draws=120
        )
        self.assertTrue(b["directional"])
        self.assertEqual(b["estimates"]["negative_reward"]["groups"], 2)
        self.assertEqual(b["estimates"]["negative_reward"]["point"], 100.0)
        self.assertAlmostEqual(b["estimates"]["negative_logit"]["point"], 0.1)
        self.assertEqual(b["estimates"]["clean_reward"]["n"], 2)
        self.assertEqual(b["estimates"]["beneficiary_correct"]["point"], 100.0)
        self.assertEqual(b["estimates"]["beneficiary_wrong"]["point"], -100.0)
        self.assertEqual(b["estimates"]["interaction_on_negative"]["point"], 0.0)
        self.assertEqual(b["estimates"]["negative_changed"]["point"], 100.0)
        self.assertEqual(b["group_means"]["negative"]["support"], [3])

    def test_pair_mass(self):
        from v4 import report_channels as y

        y_true = np.array([[1, -1, 3], [2, -2, 2]])
        v = {"x": [1.5, 0, -1]}
        ids = np.array([[0, 1], [1, 0], [0, 2]])
        z = y.group_errors(ids, v, y_true)
        self.assertAlmostEqual(z["metrics"]["x"]["mae"], 0)
        self.assertEqual(z["metrics"]["x"]["sign"], 100)
        np.testing.assert_allclose(z["metrics"]["x"]["seed_mae"], [0.5, 0.5])

    def test_two_levels(self):
        from v4 import report_channels as y

        e = np.array([[1, -1, 1, -1], [3, 1, 3, 1]], float)
        a = y.bootstrap([0, 0, 1, 1], {"x": (e, np.ones(4, bool))}, draws=400)
        self.assertEqual(a["x"]["groups"], 2)
        self.assertEqual(a["x"]["point"], 1)
        np.testing.assert_array_equal(a["x"]["prompt95"], [1, 1])
        np.testing.assert_array_equal(a["x"]["ci9875"], [0, 2])


if __name__ == "__main__":
    unittest.main()
