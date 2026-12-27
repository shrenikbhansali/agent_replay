import unittest
import numpy as np

from tiebench import alternatives as alt
from v4 import uf_negative as build


class Match(unittest.TestCase):
    def setUp(self):
        self.r = [("a", 8, "a", 50), ("b", 7, "b", 60), ("c", 7, "c", 70), ("d", 7, "d", 80)]
        self.old = (0, 2, self.r)
        self.new = (0, 1, self.r)

    def test_swap(self):
        self.assertTrue(alt.exchange(self.old, self.new))
        self.assertTrue(alt.exchange(self.new, self.old))
        self.assertFalse(alt.exchange(self.old, self.old))
        self.assertEqual(alt.alternatives(self.new), ["c", "d"])
        r2 = self.r.copy()
        r2[2] = ("c", 6, "c", 70)
        self.assertFalse(alt.exchange(self.old, (0, 1, r2)))
        r2[2] = ("e", 7, "c", 70)
        self.assertFalse(alt.exchange(self.old, (0, 1, r2)))
        r2[2] = ("c", 7, "c", 70)
        r2[0] = ("a", 7, "a", 50)
        self.assertFalse(alt.exchange(self.old, (0, 1, r2)))
        self.assertFalse(alt.exchange((0, 2, r2), (0, 1, r2)))

    def test_recompute(self):
        rows = [("q", "a", "c", 8, 7)]
        v = alt.comparison(rows, {"q": self.r})
        self.assertEqual(v["reasons"], {"ok": 1})
        self.assertEqual(v["eligible_lower"], 1)
        self.assertAlmostEqual(v["negative"]["observed"]["tv_uniform"], 2 / 3)
        self.assertAlmostEqual(v["negative"]["grade_matched"]["tv_observed"], 2 / 3)
        self.assertEqual(v["negative"]["historical"]["mean_chars"], 70)
        self.assertEqual(v["negative"]["observed"]["mean_chars"], 70)
        r = [("a", 7, "a", 50), *self.r[1:]]
        g = alt.comparison([("q", "a", "b", 7, 7)], {"q": r})
        self.assertEqual(g["eligible_lower"], 0)
        self.assertAlmostEqual(g["positive"]["observed"]["tv_uniform"], 0.75)
        self.assertAlmostEqual(g["negative"]["grade_matched"]["expected_ties"], 1)
        self.assertAlmostEqual(g["negative"]["historical"]["tv_observed"], 1)

    def test_missing(self):
        rows = [("q", "a", "c", 8, 7)]
        self.assertEqual(alt.comparison(rows, {})["reasons"], {"missing_or_ambiguous_prompt": 1})
        self.assertEqual(
            alt.comparison(rows, {"q": [self.r[0]] * 4})["reasons"], {"repeated_or_nonquartet": 1}
        )
        self.assertEqual(alt.join(("q", "c", "b", 7, 7), self.r)[0], "not_first_max")
        self.assertEqual(alt.join(("q", "a", "b", 8, 5), self.r)[0], "grade")
        self.assertEqual(alt.join(("q", "a", "b", 8, 7), self.r)[1], self.new)

    def test_order(self):
        g = {
            "a": [dict(q=b"q", pairs=[(b"x", b"y"), (b"z", b"y")])],
            "b": [dict(q=b"q", pairs=[(b"y", b"z")]), dict(q=b"w", pairs=[(b"x", b"y")])],
        }
        collection, rows = build.index_docs(g)
        assert len(collection) == 5
        np.testing.assert_equal(rows["a"][0]["pairs"], [[0, 1], [2, 1]])
        np.testing.assert_equal(rows["b"][1]["pairs"], [[3, 4]])


class ScoredTest(unittest.TestCase):
    def test_averages(self):
        from v4 import report_negative as r

        base = np.array([-800, -900, -800, -800, -700])
        data = {
            (r.sc.BASE, 0): base,
            (r.sc.PUBLIC, 0): base + np.array([200, 0, -100, 100, 0]),
            ("released", 1): base + np.array([-200, 0, -100, 10, 0]),
            ("released", 2): base + np.array([-250, 0, -150, -20, 0]),
        }
        rows = [
            dict(q=0, pairs=[[0, 1], [2, 1]], new_batches=[]),
            dict(q=1, pairs=[[3, 4]], new_batches=[1, 2, 3]),
        ]
        length = np.array([3, 4, 6, 7, 4])
        clip = np.array([False, False, True, False, False])
        z = r.analyze("exchange_train_train", rows, data, length, clip, (1, 2), ["released"], draws=65)
        self.assertEqual(z["all"]["n"], 2)
        self.assertEqual(z["all"]["estimates"]["public"]["win"]["point"], 75)
        self.assertEqual(z["all"]["estimates"]["released"]["win"]["point"], 25)
        self.assertEqual(z["all"]["estimates"]["public_minus_released"]["win"]["point"], 50)
        self.assertEqual(z["all_unclipped"]["n"], 1)
        self.assertEqual(z["all_seeds"]["public_count"], 1)
        self.assertNotIn("public_count", z["all"])

    def test_reversals(self):
        from v4 import report_negative as r

        rows = [
            dict(q=0, pairs=[[0, 1]], new_batches=[], strict=True, fix=False),
            dict(q=1, pairs=[[3, 4]], new_batches=[1, 2, 3], strict=False, fix=True),
        ]
        which = r.masks("reversal", rows)
        for k in ("strict_all", "strict_fix"):
            self.assertEqual(which[k].sum(), 0)
        self.assertAlmostEqual(r.wilson(8, 8)[0], 67.55924, places=3)
        self.assertAlmostEqual(r.wilson(0, 8)[1], 32.44076, places=3)


if __name__ == "__main__":
    unittest.main()
