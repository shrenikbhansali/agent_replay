"""Test form probabilities by directly enumerating small random banks."""

from collections import Counter
from fractions import Fraction as Q
from itertools import permutations, product
from math import prod
import unittest

import numpy as np
from forms import weights, describe


def exact_choices(row, r, replace):
    n = len(row)
    samples = (
        product(range(n), repeat=r) if replace else permutations(range(n), r=min(n, r))
    )
    x, y = Counter(), Counter()
    for sample in samples:
        # The order of an ordered uniform sample randomizes grade ties.
        rank = sorted(sample, key=lambda j: -row[j])
        z = [i for i in rank for _ in range(3)]
        x.update(z[: len(sample) * 2])
        y.update(z[len(sample) * 2 :])
    return [[Q(c[j], sum(c.values())) for j in range(n)] for c in [x, y]]


class RateTest(unittest.TestCase):
    def test_rows(self):
        for rep in (True, False):
            for k in (1, 2, 3, 4, 6):
                for v in ([4], [4, 4], [1, 2], [0, 2, 3, 3], [4, 0, 4], [0, 0, 3, 4]):
                    base = exact_choices(v, k, rep)
                    got = [[Q(y, sum(q)) for y in q] for q in weights(v, k, rep)]
                    assert got == base
                    assert all(
                        2 * x + y == Q(3, len(v)) for x, y in zip(*got, strict=True)
                    )

    def test_three_files(self):
        rows = [
            np.array([[1, 1, 0], [0, 1, 0], [2, 0, 1]]),
            np.array([[2, 0, 1], [0, 2, 0]]),
            np.array([[1, 0, 2], [0, 2, 0]]),
        ]
        # Three samples with replacement, retaining their random order for
        # equal scores. Sort the worst to last. Order the two easy draws
        # using an independent fair swap on each row.
        bags = []
        for row in rows:
            pool = Counter()
            for slate in product(range(len(row)), repeat=3):
                s = sorted(slate, key=lambda j: -int(row[j, 1]))
                for t in [s, [s[1], s[0], s[2]]]:
                    pool[tuple(t)] += 1
            bags.append(pool)
        total = one = two = major = 0
        for slate in product(*bags):
            scores = sum(row[list(idx)] for row, idx in zip(rows, slate))
            win = scores[:, 1] > scores[:, [0, 2]].max(1)
            mass = prod(x[k] for x, k in zip(bags, slate))
            total += mass
            one += mass * int(win.sum())
            two += mass * int(win[:2].all())
            major += mass * int(win.sum() >= 2)
        s = describe(rows, 0, 1, [1], 3, True)["tests"][0]
        for field, prob in [
            ("all", Q(one, 3 * total)),
            ("all_easy", Q(two, total)),
            ("forms_majority", Q(major, total)),
        ]:
            assert s[field][0] <= prob * 10**15 <= s[field][1]


if __name__ == "__main__":
    unittest.main()
