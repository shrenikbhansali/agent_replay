"""Exhaustive tiny tests for the prior-only refresh policies."""

import unittest
import numpy as np

from refresh import Trial, measure, signals


def example():
    old = np.array([[[0, 5], [1, 6], [7, 2], [8, 3], [9, 4]]])
    y = np.zeros((1, 32), bool)
    y[:, :5] = True
    value = np.zeros((1, 32, 13))
    value[:, :5, :] = 1
    return dict(y=y, original=old, scores=value)


class RefreshTest(unittest.TestCase):
    def test_earlier_only(self):
        x = Trial("gpqa", example())
        raw = np.array([[[-1, 1], [-1, 1], [1, -1], [1, -1], [0, 0]]])
        s = signals(raw, x.left)
        self.assertEqual(s["miss"].tolist(), [[2, 2, -2, -2, 0]])
        self.assertEqual(s["miss_bit"].tolist(), [[1, 1, -1, -1, -1]])
        with self.assertRaises(AssertionError):
            signals(np.zeros((1, 5, 5, 2)), x.left)
        for rule, v in x.values(raw).items():
            pick, stat = x.solve(v)
            self.assertEqual(stat["value"], max(v))
            self.assertGreaterEqual(stat["bound"], max(v))
            self.assertEqual(stat["value"], x.assess(pick, v, rebuild=True)["value"])
            if not rule.endswith("_bit"):
                cost = x.placebo(rule, 17)
                choice, ctrl = x.solve(cost, stat["budget"])
                eligible = (x.edits == stat["budget"]).all(1)
                self.assertEqual(ctrl["value"], cost[eligible].max())
                x.assess(choice, cost, budget=stat["budget"], rebuild=True)
        with self.assertRaises(AssertionError):
            x.assess([-1], v)
        with self.assertRaises(AssertionError):
            x.assess(x.original, v, [1, 2])

    def test_extra_constraint(self):
        d = example()
        d["scores"][0, [1, 5], 0] = [0.25, 0.5]
        x = Trial("ifeval", d)
        t = np.array([[[-1, 1], [-1, 1], [1, -1], [1, -1], [1, -1]]])
        v = x.values(t)["miss"]
        with self.assertRaises(AssertionError):
            x.assess([int(v.argmax())], v)
        pick, stat = x.solve(v)
        self.assertEqual(stat["value"], 0)
        self.assertEqual(int(x.edits[pick, 0][0]), 0)
        self.assertEqual(x.target.tolist(), [5] * 13)

    def test_measured(self):
        d = example()
        x = Trial("gpqa", d)
        grid = np.zeros((1, 5, 5, 2, 2), int)
        for i in range(5):
            grid[0, i, i, 0, 0] = 2
            grid[0, i, i, 1, 1] = 1
        test = np.arange(len(x.options))[:, None]
        result = measure(d, grid, test)
        unchanged = 5 - x.changed.sum(1)
        np.testing.assert_equal(2 * unchanged, result[:, 0, 0])
        np.testing.assert_equal(unchanged, result[:, 1, 1])
        self.assertFalse(result[:, 0, 1].any())
        with self.assertRaises(AssertionError):
            measure(d, grid, np.array([[len(x.options)]]))


if __name__ == "__main__":
    unittest.main()
