import unittest
from itertools import product
from fractions import Fraction as Q
from collections import Counter
import numpy as np

from question_law import joint, split, aggregate, upper, study, weights


class Test(unittest.TestCase):
    def setUp(self):
        self.rows = [
            np.array(v, dtype=np.int64)
            for v in [
                [[1, 2, 1], [0, 0, 1], [1, 0, 0]],
                [[0, 1, 1], [1, 0, 1]],
                [[2, 0, 0], [1, 1, 0], [0, 1, 0], [1, 2, 1]],
            ]
        ]

    def test_brute(self):
        for group in [self.rows[:1], self.rows[:2], self.rows]:
            vectors = list(map(sum, product(*group)))
            for j in [0, 2]:
                for rule in ["own", "gap"]:
                    z = joint(group, 1, 0, j, rule)
                    pairs = [
                        (int(t[1] - (t[0] if rule == "gap" else 0)), int(t[1] - t[j]))
                        for t in vectors
                    ]
                    self.assertEqual(z, Counter(pairs))
                    h, lw = split(z, Q(2, 3), 3)
                    brute = [Counter(), Counter()]
                    for ids in product(pairs, repeat=3):
                        scores = [t[0] for t in ids]
                        easy = 0
                        for t, g in ids:
                            p = Q(int(t == min(scores)), scores.count(min(scores)))
                            brute[0][g] += (1 - p) / 2
                            brute[1][g] += p
                            easy += 1 - p
                        self.assertEqual(easy, 2)
                    for a, b in zip([h, lw], brute, strict=True):
                        self.assertEqual(
                            {k: Q(v, sum(a.values())) for k, v in a.items()},
                            {k: v / sum(b.values()) for k, v in b.items() if v},
                        )

    def test_bounds(self):
        ds = [{-1: 2, 2: 1}, {0: 2, 1: 1}]
        self.assertEqual(upper(ds, 1), Q(2, 3))
        self.assertEqual(upper(ds, 2), Q(4, 9))
        self.assertEqual(
            aggregate(ds, [1, 2, 3, 4])[-1], [Q(1, 3), Q(1, 3), Q(1, 9), Q(0)]
        )
        self.assertEqual(weights((1, 2), Q(2, 3), 0), ((2, 0), (1, 2)))

    def test_labels(self):
        for labels in [[1, 1, 1], [1, 1, 2], [0, 1, 2]]:
            z = study(self.rows, labels, 0, 1, [1, 2], [Q(2, 3), Q(1, 2)], [3, 6])
            if len(set(labels)) == 1:
                for x in z["rules"]:
                    self.assertEqual(x["tests"]["1"]["pair"], z["independent"][0])


if __name__ == "__main__":
    unittest.main()
