"""Conditional comparisons and direction checks for the prior-only score rerun."""

import unittest
import numpy as np
from v4 import report_refresh as r


class Reading(unittest.TestCase):
    def records(self):
        return {
            t: dict(
                n=i,
                counts={
                    "released": [[2, 2], [1, 1]],
                    "miss": [[3, 1], [4, 5]],
                    "win": [[1, 4], [5, 3]],
                },
                controls={
                    k: [[[1, 2], [2, 1]] for _ in range(199)] for k in ("miss", "win")
                },
            )
            for i, t in enumerate(r.TASKS, 1)
        }

    def test_direction(self):
        rows = self.records()
        f = r.assess(rows)
        left = r.assess(rows, "left")
        right = r.assess(rows, "right")
        factor = sum(1 / i for i in range(1, 6)) / 5
        main = f["mean"]
        self.assertTrue(main["claim"])
        self.assertAlmostEqual(main["effects"]["primary"]["contrast"], 10 * factor)
        self.assertAlmostEqual(
            left["mean"]["effects"]["primary"]["contrast"], 50 * factor
        )
        self.assertAlmostEqual(
            right["mean"]["effects"]["primary"]["contrast"], -30 * factor
        )
        self.assertEqual(main["comparison"]["upper_tail"], 0.005)
        self.assertFalse(right["mean"]["success"])
        self.assertTrue(right["mean"]["effects"]["primary"]["reversal"])
        self.assertFalse(right["mean"]["claim"])

    def test_bound(self):
        y = list(range(199))
        self.assertFalse(r.reference(189, y, 1000)["clears"])
        self.assertTrue(r.reference(190, y, 1000)["clears"])
        self.assertEqual(r.reference(190, y, 1000)["upper_tail"], 0.05)
        self.assertEqual(r.reference(2, [2] * 199, 1000)["at_least"], 199)
        t = self.records()
        t[r.TASKS[0]]["controls"]["win"] = [[[1, 9], [1, 8]]] * 199
        self.assertTrue(all(not x["claim"] for x in r.assess(t)["tasks"].values()))
        del t[r.TASKS[0]]["controls"]
        with self.assertRaises(AssertionError):
            r.assess(t)

    def test_score(self):
        y = np.zeros((1, 32), bool)
        y[:, :5] = True
        scores = np.zeros((1, 32, 13))
        scores[:, :5, :] = 1
        old = np.array([[[0, 5], [1, 6], [7, 2], [8, 3], [9, 4]]])
        data = dict(y=y, original=old, scores=scores)
        x = r.refresh.Trial("gpqa", data)
        g = np.random.default_rng(4422).integers(0, 3, size=(1, 5, 5, 2, 2))
        oth = np.array([(x.original[0] + 1) % x.sizes[0]])
        block = r.packed(data, x, g, dict(test=oth))
        a = r.diagonal(g)
        np.testing.assert_array_equal(block["released"], a.sum((0, 1)))
        prior = (a[..., 0] - 1) * r.ORIENTATION
        self.assertEqual(r.diagnostics(prior, g)["signs"], 0)
        self.assertEqual(r.diagnostics(-prior, g)["strict"], int((prior != 0).sum()))
