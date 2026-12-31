"""Check odds, per-display credit, score orientation and paired inference offline."""

from fractions import Fraction
import json
from itertools import product
import unittest
import numpy as np
from v4 import moving_boundary as design, boundary_report as report


class Boundary(unittest.TestCase):
    def test_two_odds(self):
        for arm in design.ARMS:
            for front in (0, 1):
                w = design.matrix(arm)
                s = front ^ int(arm[0] == "L")
                t = 1 - s
                odds = Fraction(w[s, s, front], w[s, t, front])
                other = Fraction(w[t, s, front], w[t, t, front])
                k = 5 if arm[1:] == "low" else 7
                self.assertEqual(odds, Fraction(k, 3 * (8 - k)))
                self.assertEqual(other, odds / 9)
                self.assertLess(sum(w[h, s, front] for h in (s, t)), 64)
                self.assertEqual(sum(w[b, b, front] for b in (s, t)), 96)

    def test_batches(self):
        schedules = set()
        paths = []
        for arm in design.ARMS:
            heads = ([11, 13], [12, 13])
            bodies = ([51, 71, 55, 2], [51, 72, 2])
            rows, card = design.design(
                [
                    ("x", [1], [2], heads, bodies, "tie"),
                    ("y", [3], [4], heads, (bodies[0], bodies[0]), "only0"),
                ],
                arm,
            )
            self.assertEqual(card["steps"], 2)
            self.assertEqual(card["ties"], 1)
            self.assertTrue(all(all(m == 1 for m in w) for p, t, w in rows[8:]))
            for f in (0, 1):
                view = rows[f:8:2]
                self.assertEqual(sum(w[3] for p, t, w in view), 4)
                self.assertEqual(
                    sum(w[3] for p, t, w in view if (t[0] == 11) == (t[3] == 71)), 3
                )
            schedules.add(card["schedule"])
            paths.append([(p, t) for p, t, w in rows])
        self.assertEqual(len(schedules), 1)
        self.assertTrue(all(x == paths[0] for x in paths))

    def test_order(self):
        right = np.array([0, 1, 0])
        pairs = []
        for side in (0, 1):
            tag = np.array([[front ^ side] * 3 for front in (0, 1)])
            scores = np.array(
                [
                    [front ^ which == r for r in right]
                    for which, front in product((side, 0, 1), (0, 1))
                ]
            )
            pairs.append(
                report.vectors(scores, tag, scores[:2], np.zeros((2, 3)), right, side)
            )
        result = report.pair(*pairs)
        for k in ("gap", "tag_gap", "favored"):
            self.assertTrue((result[k] == 1).all())
        self.assertTrue((result["other"] == -1).all())
        summarize = report.summaries(np.array(["x", "x", "y"]), 5)
        stat = summarize(np.stack([result["other"]] * 5))
        self.assertTrue(report.direction(stat, -1))
        json.dumps([stat, report.direction(stat, -1)])


if __name__ == "__main__":
    unittest.main()
