import itertools
from fractions import Fraction as Q
import unittest

import numpy as np
import verify_majority as audit
import single_switch as sw


class Proof(unittest.TestCase):
    def test_median(self):
        for vals in ([1, 0, 0, 0], [2, 0, 0, 0], [2, 1, 1, 0], [2, 1, 0]):
            r = np.array([[s, 0] for s in vals], np.int64)
            best, bound = audit.screen([r], 0)[1]
            p = Q(sum(v > 0 for v in vals), len(vals))
            self.assertGreaterEqual(bound, p)
            h = sorted([*vals, *vals], reverse=True)[: len(vals)]
            self.assertEqual(best, Q(sum(h), len(h)))
        self.assertEqual(
            audit.screen([np.array([[2, 0], [0, 0], [0, 0], [0, 0]])], 0)[1][1], Q(1, 2)
        )

    def test_pairwise_is_insufficient(self):
        # Each rival wins on a different third. The target is never first.
        r = np.column_stack((np.full(3, 2), np.eye(3, dtype=np.int64) * 8))
        self.assertTrue(
            all(x > 1 and p > Q(1, 2) for x, p in audit.screen([r], 0).values())
        )
        cert = {"weights": [0, 1, 1, 1], "bound": "0"}
        self.assertEqual(audit.exclude([r], 0, cert)["bound"], "0")
        with self.assertRaises(AssertionError):
            audit.exclude([r], 0, {"weights": [0, 1, 0, 0], "bound": "0"})

    def test_switch(self):
        for x in [[1, 1, 2, 5, 1], [1, 1, 1], [-2], [-1, -1, 4, 2]]:
            for p in sw.OTHER + [sw.PRIMARY]:
                a, b = sw.split(x, p)
                for i, j in itertools.product(range(len(x)), repeat=2):
                    self.assertEqual(
                        p * a[i] / sum(a) + (1 - p) * b[i] / sum(b), Q(1, len(x))
                    )
                    if x[i] == x[j]:
                        self.assertEqual(a[i], a[j])
                    if x[i] > x[j]:
                        self.assertFalse(a[j] and b[i])

    def test_exact_law(self):
        x = [[1, -1, 0], [-2, 2], [0, 1]]
        w = [[2, 1, 0], [1, 2], [2, 3]]
        k = [0, 1, 2]
        mu, var, p = sw.tails(x, w, k)
        groups = [
            [z for z, s in zip(row, prob) for _ in range(s)] for row, prob in zip(x, w)
        ]
        h = list(map(sum, itertools.product(*groups)))
        self.assertEqual(mu, Q(sum(h), len(h)))
        self.assertEqual(var, sum((s - mu) ** 2 for s in h) / len(h))
        for bound, prob in zip(k, p):
            self.assertEqual(prob, Q(sum(s >= bound for s in h), len(h)))
        self.assertEqual(audit.prob_nonpositive(x, w), 1 - p[1])

    def test_witness_replay(self):
        # Opposite binary choices with each option used twice in four files.
        r = [np.array([[1, 0], [0, 1]], np.int64)] * 3
        idx = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], np.uint8)
        result = audit.check_transfer(r, 0, idx, 4)
        self.assertEqual(result["wins"], 3)
        self.assertEqual(result["low"], result["high"])
        self.assertEqual(4 * result["low"], 3 * result["scale"])
        idx[0, 2] = 0
        with self.assertRaises(AssertionError):
            audit.check_transfer(r, 0, idx, 4)


if __name__ == "__main__":
    unittest.main()
