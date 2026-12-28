"""Exact conditional laws and the two choices in a constrained writer."""

from itertools import product
import unittest

import numpy as np
from v4 import tree_metrics as m
from v4 import tree_score as score


def inputs(h, answer, other):
    # Original program 0 is front in display 0 and last in display 1.
    x = np.zeros((3, 2, 2, 2, 9))
    for f, r, b in product(range(2), repeat=3):
        heads = np.log([h, 1 - h])
        first = [answer, other][r]
        odds = np.log(np.maximum([first, 1 - first], 1e-80))
        if f:
            odds = odds[::-1]
        x[:, f, r, b] = [heads[r] + odds[b], 0, 0, *heads, max(heads), *odds, max(odds)]
    return x


def run(h, a, b):
    p, q = [m.compute(z)[0] for z in [inputs(h, a, b), inputs(h, 1 - a, 1 - b)]]
    return m.contrasts((p, q))


class ConditionalTests(unittest.TestCase):
    def test_target(self):
        d = run(5 / 8, 0.8, 0)
        for k, v in dict(
            SS=0, W=0, HH=1, HS=0.6, SH=0.25, heading=0.675, body=0.325
        ).items():
            np.testing.assert_allclose(d[k], v, atol=1e-12)
        for a, g in [(9, 1), (12, 0), (15, -1)]:
            v = run(a / 16, 6 / a, 0)
            np.testing.assert_allclose(v["HH"], g, atol=1.0e-9)
            for k in ("W", "SS"):
                np.testing.assert_allclose(v[k], -0.25, atol=1.0e-9)

    def test_incomplete(self):
        z = inputs(0.75, 0.2, 0.4)
        z[:, :, :, 0, 2] -= 20
        z[:, :, :, 0, 0] -= 20
        p, s, check = m.compute(z)
        self.assertTrue(np.all(p["W"][:, 0] < 0.001) and np.all(p["W"][:, 1] > 0.999))
        np.testing.assert_allclose(p["SS"], 0.25)
        self.assertLess(check["discrepancy_max"], 1.0e-7)
        self.assertTrue(np.all(s["full"] < 0.8))
        for k in ("SS", "HH", "W", "HS", "SH"):
            c = m.by_grade(p[k], np.array([True, False, True]))
            np.testing.assert_allclose(
                c["first"] - c["last"], m.difference(p[k]), atol=1.0e-12
            )

    def test_tie(self):
        a = np.arange(0, -250, -1, dtype=float)
        np.testing.assert_array_equal(m.choice(a, a), 0.5)
        y = inputs(0.5, 0.5, 0.5)
        p, s, _ = m.compute(y)
        for k, v in p.items():
            np.testing.assert_array_equal(v, 0.5)
        for k in ("heading", "answer", "solution"):
            np.testing.assert_array_equal(s["tied_" + k], True)

    def test_alignment(self):
        x = dict(
            x=[[99, 1, 2, 3], [9, 8]],
            h=[[11, 4], [15, 4]],
            b=[[13, 17, 5], [13, 19, 23, 5]],
            j=1,
        )
        row = [x] * 3
        self.assertEqual(len(score.prepare(row)), 1)
        for i, f, h, b in product(range(3), range(2), range(2), range(2)):
            seq, target, j, tags, opts = score.spec(row, (i, f, h, b))
            self.assertEqual(seq + target[-1:], x["x"][f] + x["h"][h] + x["b"][b])
            self.assertEqual(tags, [11, 15])
            self.assertEqual(opts, [17, 19])
            self.assertEqual(seq[len(x["x"][f]) + j - 1], 13)
            self.assertEqual(target[j], opts[b])
        scores = inputs(0.625, 0.8, 0.2)
        self.assertEqual(score.validate(row, scores)["max_head"], 0.0)
        scores[0, 1, 1, 1, 1] = -1.0
        with self.assertRaises(AssertionError):
            score.validate(row, scores)


if __name__ == "__main__":
    unittest.main()
