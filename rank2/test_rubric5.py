"""Small exhaustive checks for the public rubric certificate."""
from fractions import Fraction as Q
from itertools import product
import unittest

from rank2.rubric5 import display, margins, top_support


class Rubric5Tests(unittest.TestCase):
    def test_prefix_run_bound(self):
        # A fractional grid independently checks the threshold argument.
        for t in range(1, 7):
            r = [Q((-1)**j * (j+2), 2*j+1) for j in range(t)]
            words = []
            for x in product((Q(), Q(1, 3), Q(1)), repeat=t):
                cuts = [i for i in range(1, t) if x[i-1] != x[i]]
                words.append((len(cuts)+1, min(cuts, default=t),
                              sum(v*y for v, y in zip(x, r))))
            for levels in range(1, t+1):
                exact = tuple(max(z for n, w, z in words if n <= levels and w >= u)
                              for u in range(1, t+1))
                self.assertEqual(top_support(r, levels), exact)

    def test_display_bounds(self):
        result = margins(display())
        expected = {
            "Lenient": 1765490,
            "Moderate, median": 25864,
            "Moderate, pooled": 15721,
            "Moderate, counts and median": 33496,
            "Moderate, no frequency, nearest": 5373,
            "Moderate, no frequency, full unit": -10847,
        }
        self.assertEqual({k: v * 10**6 // 1 for k, v in result.items()}, expected)


if __name__ == "__main__":
    unittest.main()
