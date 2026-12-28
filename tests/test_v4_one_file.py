import unittest
import numpy as np

from v4 import one_design as design, one_stats as st


class TestEnrollment(unittest.TestCase):
    def test_inclusion(self):
        rows = [
            ("query", "yes", "no"),
            ("query2", "a", "b"),
            ("query2", "b", "a"),
            ("query3", "a", "a"),
            ("query4", "", "b"),
        ]
        raw = [tuple(map(design.exact, z)) for z in rows]
        unique, counts = design.enroll(iter(rows), raw, draw=lambda x: True)
        self.assertEqual(list(unique.values()), [rows[0]])
        self.assertEqual(counts, dict(sampled=1, nonunique=2, identical=1, empty=1))
        with self.assertRaises(AssertionError):
            design.enroll(rows[::-1], raw)
        self.assertEqual(design.sample(" q  a "), design.sample("q\ta"))
        self.assertEqual(design.exact("a"), design.exact("a"))
        self.assertNotEqual(design.exact(" a"), design.exact("a"))

    def test_all_hidden_roles(self):
        matches = [
            [],
            [("a", "a")],
            [("a", "b"), ("b", "a")],
            [("a", "b")],
            [("b", "a")],
            [("a", "c")],
            [("c", "b")],
            [("c", "a")],
            [("b", "c")],
            [("d", "c")],
        ]
        role = np.asarray([design.classify("a", "b", m) for m in matches], int)
        np.testing.assert_equal(role[:, 0], np.arange(len(design.KINDS)))
        np.testing.assert_equal(np.flatnonzero(role[:, 1]), [2, 4])
        np.testing.assert_equal(np.flatnonzero(role[:, 2]), [2, 4, 7])
        self.assertEqual(design.count(role)["exact"], 2)


class TestAudit(unittest.TestCase):
    def test_reference_labels(self):
        data = dict(
            visible=np.array([[-3, -21], [-5, -5]]),
            hidden=np.array([[-10, -9], [-4, -1]]),
            reference=np.array([[-19, -48], [-2, -2]]),
        )
        z = st.scores(data, np.array([[2, 4], [3, 5]]))
        np.testing.assert_equal(z["opposes"], [30, 3])
        np.testing.assert_equal(z["own"], [-11, 0])
        np.testing.assert_equal(z["minimum"], [-11, 0])
        np.testing.assert_equal(z["demotes"], [-9, 2])
        np.testing.assert_equal(z["disagreement"], [-11, 0])
        np.testing.assert_equal(z["difference"], [19, 3])
        np.testing.assert_equal(z["per_token"], [5.25, 2 / 3 + 1 / 5])
        ranks = st.rankings(z, ["a", "b"])
        np.testing.assert_equal(ranks["opposes"], [0, 1])
        np.testing.assert_equal(ranks["minimum"], [1, 0])

    def test_metrics(self):
        x = np.array([3, 2, 2, 1])
        y = np.array([1, 0, 1, 0])
        calc = st.metrics(x, y)
        self.assertEqual(calc["auc"], 0.875)
        self.assertAlmostEqual(calc["average_precision"], (1 + 2 / 3) / 2)
        self.assertIsNone(st.metrics(x, y * 0)["auc"])
        self.assertEqual(st.budget(21, 5), 2)
        self.assertEqual(st.budget(20, 5), 1)

    def test_replicates(self):
        n = 25
        pop = np.arange(n)
        g = pop // 3
        weights = (pop % 3) + 1
        order = np.roll(pop, 4)
        y = (pop % 4 == 1).astype(int)
        k = np.array([13, 7, n])
        w = np.stack([weights, weights, weights])
        z = st.selected(w, y[order], k, order)
        manual = np.repeat(y[order], weights[order])
        np.testing.assert_equal(z, [sum(manual[:i]) for i in k])
        rank = dict(opposes=order, difference=order)
        ci = st.bootstrap(rank, y, g, draws=53)
        self.assertEqual(ci["difference_in_precision"]["ci95"], [0, 0])
        self.assertEqual(ci, st.bootstrap(rank, y, g, draws=53))

    def test_endpoints(self):
        rng = np.random.default_rng(4141)
        z = {
            k: -rng.random((100, 2)) for k in ("visible", "hidden", "reference", "prm")
        }
        x = st.scores(z, np.ones((100, 2)))
        rank = st.rankings(x, list(map(str, range(100))))
        truth = np.tile(
            np.array([[4, 1, 1], [5, 0, 0], [7, 0, 1], [2, 0, 0]], np.int8), (25, 1)
        )
        out = st.analyze(x, rank, truth, np.arange(100), 2.0, draws=49)
        self.assertEqual(out["populations"]["no_ambiguity"]["n"], 75)
        main = out["populations"]["all"]["ranking"]["opposes"]["budgets"]["5"]
        self.assertEqual(main["inspected"], 5)
        self.assertEqual(
            out["inference"]["precision"]["point"], main["reversal"]["precision"]
        )
        self.assertEqual(out["fixed"]["difference"]["inspected"], 0)
        self.assertIsNone(out["fixed"]["difference"]["rejection"]["precision"])


if __name__ == "__main__":
    unittest.main()
