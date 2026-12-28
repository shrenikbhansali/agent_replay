"""Tiny exhaustive end-to-end checks of the previous-bit update."""

import unittest
from fractions import Fraction
from itertools import product
import numpy as np
import feedback as f


def enumerate_assignments(x):
    l, m, h = x.shape
    scores = x.mean(axis=1)
    out = np.zeros((3, h, h))
    for old, new, i, coin in product(range(l), range(l), range(m), [0, 1]):
        for a in range(h):
            bit = x[old, i, a] > coin / 2
            out[0, a] += scores[old]
            out[1, a] += scores[old if bit else new]
            out[2, a] += scores[new if bit else old]
    return out / (l * l * m * 2)


class LawTest(unittest.TestCase):
    def test_symmetric(self):
        rng = np.random.default_rng(981)
        for l in range(1, 8):
            z = rng.integers(0, 3, size=(l, 5, 4))
            scores, gaps, v = f.row(z.sum(1), 10)
            direct = enumerate_assignments(z / 2)
            np.testing.assert_allclose(scores, direct, atol=1e-12)
            np.testing.assert_allclose(
                (gaps[2] - gaps[1] + (gaps[2] - gaps[1]).T) / 2, v, atol=1e-12
            )

    def test_signed(self):
        x = np.array([[2, 0], [3, 5]])
        _, gaps, _ = f.row(x, 5)
        self.assertAlmostEqual(gaps[2, 0, 1] - gaps[1, 0, 1], -0.08)
        self.assertAlmostEqual(gaps[2, 1, 0] - gaps[1, 1, 0], 0.4)
        # A fixed initial test does not obey the symmetric identity.
        x = np.array([[3, 0], [4, 5]])
        _, gaps, _ = f.row(x, 5)
        fixed = (
            (2 * x[0, 0] / 5 - 1) * (np.diff(x, axis=1).mean() - np.diff(x[0])[0]) / 5
        )
        self.assertNotAlmostEqual(fixed, gaps[2, 0, 1] - gaps[1, 0, 1])

    def test_exact(self):
        z = [
            np.array(x) for x in ([[2, 0], [0, 1], [1, 1]], [[2, 2], [1, 0]], [[1, 2]])
        ]
        for k, law in enumerate(f.DESIGNS):

            def options(a):
                for old, new, i in product(range(len(a)), range(len(a)), range(2)):
                    bit = a[old, 0] > i
                    use = (old, old if bit else new, new if bit else old)[k]
                    yield int(a[use, 0] - a[use, 1])

            dist = [sum(c) for c in product(*(options(a) for a in z))]
            p, tie, mean = f.tail(z, 2, 0, 1, law)
            self.assertEqual(p, Fraction(sum(v < 0 for v in dist), len(dist)))
            self.assertEqual(tie, Fraction(dist.count(0), len(dist)))
            self.assertEqual(mean, Fraction(sum(dist), len(dist) * 6))

    def test_off_center(self):
        for score in ([[1, 2]], [[2, 1]], [[0, 0]]):
            p, t, _ = f.tail([np.array(score)] * 5, 2, 0, 1, "win")
            self.assertEqual(p, int(score[0][0] < score[0][1]))
            self.assertEqual(t, int(score[0][0] == score[0][1]))


if __name__ == "__main__":
    unittest.main()
