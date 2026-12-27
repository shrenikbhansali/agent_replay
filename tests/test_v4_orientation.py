"""Small exact checks for paired-label training and the two independent scorers."""

import unittest
import numpy as np

from v4 import context_fit as full, orientation_fit as trial
from v4 import report_orientation as summary, fine_score as fresh


class OrientationTests(unittest.TestCase):
    def test_signs(self):
        gap = np.array([0, 20, -3, 6, -9, 1, 2, 0, -55, -8, 8, 16])
        seed = trial.bank.SEEDS[0]
        z = {k: trial.signs(k, seed, len(gap), 10, gap) for k in trial.bank.ARMS}
        self.assertTrue((z["min"] == 1).all())
        np.testing.assert_array_equal(z["higher"], [-1] * 10 + [1] * 2)
        np.testing.assert_array_equal(z["fliptie"], [1] * 10 + [-1] * 2)
        np.testing.assert_array_equal(z["short"], [0, -1, 1, -1, 1, -1, -1, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(z["split"], [-1] * 10 + [0] * 2)
        self.assertEqual(int(sum(z["coin"] == -1)), 5)
        self.assertTrue(np.all(z["weak55"] <= z["coin"]))
        self.assertTrue(np.all(z["weak60"] <= z["weak55"]))

    def test_complete_switch_visits(self):
        gap = np.array([2, -5, 9, -2, -9, 0, 4, 1, -2, -2, 3, -4, 2, 0, 8, 2, 2])
        ids = np.arange(len(gap))
        match = full.balance(gap, ids)
        self.assertEqual(int(match.sum()), 12)
        mask = np.random.default_rng(37).permutation(len(gap))
        np.testing.assert_array_equal(full.balance(gap[mask], ids[mask]), match[mask])
        for n in range(41, 59):
            visits = full.balanced_visits(match, 146201, n)
            self.assertEqual(int(gap[visits][match[visits]].sum()), 0)
            self.assertTrue(np.all(np.bincount(visits)[match] == n // len(gap)))

    def test_batches(self):
        n = 24
        n_pos = 16
        a = dict(
            visit=np.arange(2 * n).reshape(n, 2),
            inverted=np.arange(2 * n_pos).reshape(n_pos, 2),
            offset=np.r_[0, np.arange(9, 9 + 9 * 2 * n, 9)],
            q=np.ones(2 * n, int),
            row_inverted=np.arange(n_pos),
        )
        seed = 146201
        p, z, r = trial.prepare(a, "min", seed)
        for k in trial.bank.ARMS:
            j, y, c = trial.prepare(a, k, seed)
            self.assertEqual(p, j)
            self.assertEqual(c["sequence"], r["sequence"])
        self.assertEqual(len(p), 512)
        for k in ("balance", "full"):
            batch, s, w = full.prepare(a, k, "min", seed)
            self.assertEqual(batch, p if k == "full" else full.prepare(a, k, "higher", seed)[0])
            self.assertEqual(w["excess"], 0)
            self.assertEqual(int(s.sum()), n)
        self.assertTrue(np.all(z == 1))

    def test_cluster_aggregation(self):
        a = np.array([[0, 0, 1, 0], [1, 1, 1, 0]], float)
        g = np.array([4, 4, 4, 7])
        y = summary.summarize(a, g, 200)
        # Two prompts with means [1/3,0] and [1,0], averaged across two seeds.
        self.assertAlmostEqual(y["point"], 100 / 3)
        self.assertAlmostEqual(y["micro"], 50.0)
        d = summary.summarize(a - a, g, 200)
        self.assertEqual(d["ci9875"], [0, 0])
        self.assertEqual(y, summary.summarize(a, g, 200))

    def test_held_orientation(self):
        x = dict(
            valid=np.array([[0, 1], [2, 3], [4, 5]]),
            group=np.repeat([1, 2, 3], 2),
            offset=np.array([0, 9, 14, 20, 28, 34, 40]),
            q=np.full(6, 2),
            clip=np.zeros(6, bool),
        )
        a = np.array([2.0, 1, 2, 1, 2, 1])[None, :]
        p = summary.panel("valid", x, [], {"min": -a, "higher": a}, draws=150)
        y = p["total"]["all"]["estimates"]
        self.assertEqual(y["higher_minus_min"]["point"], 100.0)
        self.assertEqual(y["longer"]["point"], 50.0)
        self.assertEqual(p["total"]["near"]["estimates"]["min"]["n"], 1)
        self.assertEqual(p["total"]["balanced"]["higher"], 100.0)
        self.assertEqual(p["mean"]["all"]["estimates"]["higher"]["point"], 200 / 3)

    def test_precise_scorer(self):
        d = dict(
            tokens=np.array([1, 7, 8, 2, 1, 4, 6, 5, 3, 2]),
            offset=np.array([0, 4, 10]),
            q=np.array([2, 2]),
        )
        table, q, l = fresh.examples(d, [1, 0])
        np.testing.assert_array_equal(table, [[1, 4, 6, 5, 3, 2], [1, 7, 8, 2, 0, 0]])
        a = np.zeros((2, 2))
        self.assertTrue(fresh.assess(a, [[0.09, 0.001], [0, 0.01]], d, [1, 0])["valid"])
        self.assertFalse(fresh.assess(a, [[0.16, 0.001], [0, 0]], d, [1, 0])["valid"])
        self.assertFalse(fresh.assess(a, [[0, 0.3125], [0, 0]], d, [1, 0])["valid"])


if __name__ == "__main__":
    unittest.main()
