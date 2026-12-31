"""Deterministic enumeration of two-phase randomization with a score oracle."""
from itertools import combinations, permutations
from random import Random
from statistics import mean
import unittest

from rank2.selector_idea import select


class Schedule:
    def __init__(self, sample, order):
        self.first = list(sample)
        self.rank = order.index

    def sample(self, seq, m):
        return list(seq) if isinstance(seq, range) else self.first

    def shuffle(self, rows):
        rows.sort(key=lambda row: self.rank(row if type(row) is int else row[0]))


class Selector(unittest.TestCase):
    def test_all_two_stage_orders(self):
        y = [[1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0], [0, 1, 0, 1, 0, 1],
             [0, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0], [1]*6, [0]*6]
        scores = [[[10, 8, 8, 8, 8, 8], [9, 11, 7, 6, 8, 3]],
                  [[4, 3, 2, 1, 4, 1], [6, 2, 3, 4, 5, 4]],
                  [[2, 2, 2, 2, 2, 2], [2, 0, 2, 0, 2, 4]],
                  [[2, 0, 0, 0, 0, 0], [2, 5, 0, 0, 0, 0]],
                  [[9, 3, 3, 3, 3, 3], [7, 2, 0, 0, 3, 8]]]
        def truth(i, a):
            s = scores[i][a]
            return mean(v for v, w in zip(y[i], s) if w == max(s))
        target = [(1 + sum(truth(i, a) for i in range(5))) / 7 for a in range(2)]
        reports = []
        for sample in combinations(range(5), 4):
            for order in permutations(sample):
                seen = set()
                def read(i, a, z):
                    self.assertNotIn((i, a, z), seen)
                    seen.add((i, a, z))
                    return scores[i][a][z]
                # Intentionally inaccurate pilot predictions.
                d = select(y, 2, 32, 4, read, Schedule(sample, order),
                           predict=lambda i, a, p, k, u, v: float(a))
                self.assertLessEqual(d.spent, 32)
                self.assertEqual(d.spent, len(seen))
                reports.append(d)
        self.assertGreater(len({r.completed for r in reports}), 1)
        self.assertTrue(any(r.completed < r.unresolved for r in reports))
        for a in range(2):
            self.assertAlmostEqual(mean(r.values[a] for r in reports), target[a])
        actual = mean((r.values[0] - r.values[1] - target[0] + target[1])**2 for r in reports)
        self.assertGreater(actual, 0)
        self.assertAlmostEqual(mean(r.contrast_variances[0, 1] for r in reports), actual)

    def test_adaptive_extension_and_partial_branch(self):
        y = [[1, 0, 0, 0, 0, 0]] * 6
        # Two expensive wins, one mixed outcome and three immediate certificates.
        def read(i, a, z):
            return int(z == 0) * (1 if i < 2 + a else -1)
        reports = []
        for sample in combinations(range(6), 4):
            rest = sorted(set(range(6)) - set(sample))
            for order in permutations(sample):
                for tail in permutations(rest):
                    d = select(y, 2, 32, 4, read, Schedule(sample, order + tail))
                    reports.append(d)
        self.assertTrue(any(d.extra for d in reports))
        self.assertTrue(any(d.unresolved > d.completed for d in reports))
        self.assertEqual(max(d.spent for d in reports), 32)
        self.assertAlmostEqual(mean(d.values[0] for d in reports), 2/6)
        self.assertAlmostEqual(mean(d.values[1] for d in reports), 3/6)
        self.assertAlmostEqual(mean((d.values[0] - d.values[1] + 1/6)**2 for d in reports),
                               mean(d.contrast_variances[0, 1] for d in reports))

    def test_certified_and_repeated_text_top_tie(self):
        labels = [[1, 0, 1, 1, 1], [0, 0, 0, 0, 0]]
        keys = [['a', 'b', 'a', 'a', 'a'], ['b']*5]
        d = select(labels, 2, 10, 1, lambda i, a, t: 1 if not a else t, Random(31), keys=keys)
        self.assertEqual(d.values, (.4, 0.))
        self.assertEqual((d.spent, d.unresolved), (4, 0))

    def test_budget_guard(self):
        with self.assertRaises(ValueError):
            select([[1, 0, 0]], 2, 5, 1, None, Random(10))


if __name__ == '__main__':
    unittest.main()
