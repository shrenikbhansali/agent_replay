"""Exhaustive small GPQA-like replacement checks, without source data."""
from itertools import combinations, product
from random import Random
import unittest

from rank2 import reverse_tight as r


def brute(rows, k):
    n = len(rows)
    for omit in combinations(range(n), k):
        for add in combinations([i for i in range(n) if i not in omit], k):
            weights = [1-int(i in omit)+int(i in add) for i in range(n)]
            if min(r.dot(col, weights) for col in zip(*rows)) >= 1:
                return True
    return False


def bound(rows, w):
    score = sorted(r.dot(row, w) for row in rows)
    left = sum(score)
    if left >= sum(w):
        return None
    for k in range(1, len(rows)//2+1):
        left += score[-k]-score[k-1]
        if left >= sum(w):
            return k
    return None


class ExactReversal(unittest.TestCase):
    def test_boundary_and_multiplicity(self):
        for rows in [[[-1], [1]], [[-1], [0], [0], [0], [1]],
                     [[0], [0], [1], [-1]], [[0], [0], [0], [1], [-2], [1]]]:
            k = bound(rows, [1])
            info, h = r.solve(rows, [1], k)
            self.assertFalse(info["exhausted"])
            self.assertEqual(h.count(0), k)
            self.assertEqual(h.count(2), k)
            self.assertGreater(r.dot(h, [x[0] for x in rows]), 0)
        # At k=1 the weighted objective works but no positive second gap exists.
        info, h = r.solve([[-2, 0], [2, 0]], [1, 1], 1)
        self.assertTrue(info["exhausted"])
        self.assertIsNone(h)

    def test_brute_force(self):
        gen = Random(3835)
        counts = [0, 0]
        for _ in range(400):
            n = gen.randint(4, 9)
            m = gen.randint(2, 4)
            y = [[gen.randrange(5) for _ in range(m)] for _ in range(n)]
            d = [[a-b for a, b in zip(row, row[1:])] for row in y]
            w = [gen.randint(2, 6) for _ in range(m-1)]
            k = bound(d, w)
            if not k:
                continue
            info, h = r.solve(d, w, k)
            possible = brute(d, k)
            self.assertEqual(possible, h is not None, (d, w, k))
            self.assertEqual(info["exhausted"], not possible)
            if h is not None:
                self.assertEqual(h.count(0), k)
                self.assertEqual(h.count(2), k)
                self.assertGreaterEqual(min(r.dot(h, col) for col in zip(*d)), 1)
            counts[int(possible)] += 1
        self.assertGreater(min(counts), 25)

    def test_partition_exhaustive(self):
        # One candidate per half suffices to exercise every possible
        # ordering of costs, including odd totals and all four heavy halves.
        for loss in product(range(8), repeat=4):
            parts = [[[(z, i*2-3, 1 << i)]] for i, z in enumerate(loss)]
            b = sum(loss)
            self.assertEqual(r.match(parts, 0, b, {}), 15, loss)
            self.assertIsNone(r.match(parts, 1, b, {}))

    def test_reject(self):
        for w in ([0], [-3]):
            with self.assertRaises(ValueError):
                r.solve([[-1], [1]], w, 1)
        with self.assertRaises(ValueError):
            r.solve([[2], [2]], [1], 1)


if __name__ == "__main__":
    unittest.main()
