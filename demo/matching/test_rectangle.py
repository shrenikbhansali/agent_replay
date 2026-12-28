"""Small examples for both the independent enumerator and the sign proof."""

from itertools import product, permutations
from fractions import Fraction
import unittest

import numpy as np

import check_feedback as independent
import feedback as law
import rectangle as rec


class Redraw(unittest.TestCase):
    def test_rival_win(self):
        rng = np.random.default_rng(23)
        for n in [1, 3, 8, 120]:
            win = rng.random((n, 5, 3)) < 0.7
            self.assertTrue(
                np.array_equal(
                    independent.literal(win).transpose(0, 2, 1),
                    law.weights(win.sum(1), 5),
                )
            )

    def test_direction(self):
        x = rec.example()
        self.assertAlmostEqual(x["unrestricted"], float(Fraction(1, 384)))
        self.assertAlmostEqual(x["restricted"], -0.005)
        self.assertEqual(x["unnested"], -0.125)

    def test_lattice_endpoints(self):
        for support in [[0], [10], [5], [3, 7], [1, 4, 9]]:
            poly = np.bincount(support, minlength=11)
            out = [sum(x) - 15 for x in product(support, repeat=3)]
            self.assertEqual(
                independent.convolve([poly] * 3),
                (
                    Fraction(sum(k > 0 for k in out), len(out)),
                    Fraction(out.count(0), len(out)),
                ),
            )

    def test_law(self):
        rng = np.random.default_rng(25)
        for m in range(2, 6):
            cols = np.array(list(permutations(range(m))))
            for _ in range(10):
                x = rng.integers(0, 2, (m, m))
                # Historical model need only be binary. B must be nested.
                y = rng.integers(0, 6, (m, 1)) >= rng.integers(0, 6, (1, m))
                p = np.stack([x, y], axis=-1)
                g = law.row(p[np.arange(m), cols].sum(1), m)[1]
                rect = rec.rectangles(p)
                d = 2 * sum(a * (a - b) for a, b in rect) / (m**4 * (m - 1))
                self.assertGreaterEqual(d, 0)
                self.assertAlmostEqual(g[2, 0, 1] - g[1, 0, 1], d)

    def test_fixed_order(self):
        truth = np.array([1, 1, 1, 0, 0, 0])
        pairs = np.array([[0, 4], [3, 1], [0, 4], [2, 5], [5, 1]])
        rng = np.random.default_rng(749)
        scores = rng.integers(0, 3, (6, 13))
        x, i = independent.options(truth, pairs, scores)
        d = dict(
            y=truth[None, :], original=pairs[None, :, :], scores=scores[None, :, :]
        )
        p, j = law.scalar(d)[0]
        self.assertTrue(np.array_equal(x[i].sum(0), p[j]))
        self.assertEqual(sorted(map(tuple, x.sum(1))), sorted(map(tuple, p)))


if __name__ == "__main__":
    unittest.main()
