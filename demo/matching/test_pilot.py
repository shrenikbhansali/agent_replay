"""Exact finite examples for the held-out probability diagnostic."""

import itertools
from fractions import Fraction as Q
import numpy as np
import unittest
import pilot
import binary_law


def small(rows, b):
    total = Q(0)
    for heads in [False, True]:
        prior = Q(2 if heads else 1, 3)
        cat = []
        for r in rows:
            # Integrate ties by exact enumeration over all local priority permutations.
            n = len(r)
            weights = [0] * n
            for o in itertools.permutations(range(n)):
                ordered = sorted(o, key=lambda i: -r[i, b])
                for index, i in enumerate(ordered):
                    z = max(0, min(3, 2 * n - 3 * index))
                    weights[i] += z if heads else 3 - z
            cat.append([Q(w, sum(weights)) for w in weights])
        for ix in itertools.product(*(range(len(r)) for r in rows)):
            scores = sum(r[i] for i, r in zip(ix, rows, strict=True))
            if scores[b] > max(np.delete(scores, b)):
                p = prior
                for i, j in enumerate(ix):
                    p *= cat[i][j]
                total += p
    return total


class Trials(unittest.TestCase):
    def test_prob(self):
        r = np.random.default_rng(4521)
        for trial in range(32):
            rows = [r.integers(2, size=(k, 3)) for k in [2, 3, 4]]
            for b in range(3):
                val = small(rows, b)
                d = binary_law.one_coin(rows, b, (b + 1) % 3, [1], "grade")
                lo, h = d["tests"][0]["all"]
                self.assertTrue(lo <= val * 10**15 <= h)
                for j, v in d["high"]["mean"].items():
                    self.assertEqual(
                        Q(v) / len(rows), pilot.paired(rows, b, int(j))["conditional"]
                    )

    def test_data(self):
        r = np.random.default_rng(91)
        rows = [r.integers(2, size=(6, 7)) for _ in range(20)]
        ids = list(range(20))
        z = pilot.run("arc", ids, rows, 6, True)
        used = pilot.assignment("arc", ids)
        self.assertEqual(sum(used), 4)
        new = [v if b else 1 - v for v, b in zip(rows, used)]
        self.assertEqual(pilot.run("arc", ids, new, 6, True)["pilot"], z["pilot"])
        self.assertNotEqual(pilot.run("arc", ids, new, 6, True)["test"], z["test"])
        self.assertEqual(len(z["test"]["reference"]["roster"]["members"]), 6)
        self.assertEqual(pilot.counts({"arc": z})["n"], 5)

    def test_shared(self):
        e = np.array([[1, 1, 0], [0, 0, 0]])
        self.assertEqual(pilot.paired([e], 0, 1)["conditional"], 0)
        self.assertGreater(pilot.paired([e], 0, 1)["own"], 0)
        self.assertEqual(pilot.comparison("-4", None), 1)
        self.assertEqual(pilot.comparison(None, None), 0)


if __name__ == "__main__":
    unittest.main()
