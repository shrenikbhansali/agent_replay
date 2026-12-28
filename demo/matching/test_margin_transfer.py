"""Verify finite transfer bounds on small exact couplings."""

import unittest
from collections import Counter
from fractions import Fraction as Q
from itertools import product, permutations

import numpy as np
from question_law import upper
import margin_transfer as t


def check(ds, files, k):
    prior = [t.margin(d, lambda x, y: x) for d in ds]
    p = upper(prior, k)
    if not 0 < p < 1:
        return 0
    n = len(files)
    mu = [sum(z[0] for z in f) for f in files]
    if Q(sum(x >= k for x in mu), n) != p:
        return 0
    assert all(x <= k for x in mu)
    info = t.guard(ds, k, [1, 2, 3], p)
    for j, b in info["tests"].items():
        prob = Q(sum(sum(x - y for x, y in f) >= int(j) for f in files), n)
        assert Q(b["lower"]) <= prob <= Q(b["upper"])
    return 1


class Cases(unittest.TestCase):
    def test_enumerate(self):
        z = [(-2, 1), (-1, -1), (0, 0), (1, 1), (2, -1), (3, 2)]
        hit = 0
        for a, b, c, d in product(z, repeat=4):
            first, second = [a, b], [c, d]
            ds = [Counter(first), Counter(second)]
            for x in permutations(second):
                for k in (1, 2, 3):
                    hit += check(ds, list(zip(first, x)), k)
        assert hit > 250

    def test_heterogeneous(self):
        rng = np.random.default_rng(203309)
        hit = 0
        for _ in range(125):
            d1 = [tuple(map(int, v)) for v in rng.integers(-1, 3, (2, 2))]
            d2 = [tuple(map(int, v)) for v in rng.integers(-1, 3, (3, 2))]
            ds = [Counter(d1), Counter(d2)]
            x = d1 * 3
            for y in set(permutations(d2 * 2)):
                for k in (1, 2, 3):
                    hit += check(ds, list(zip(x, y)), k)
        assert hit > 30

    def test_cancellation(self):
        from audit_loss import no_offset

        # Adding a constant -1 and +1 change to two deterministic units
        # leaves every total unchanged. A forced local loss alone is useless.
        draws = [np.array([0, 1, 0]), np.array([1]), np.array([-1])]
        assert sum(int(v.min()) for v in draws) == 0
        assert not no_offset(draws)
        assert no_offset(draws[:2])
        baseline = [Counter({(1, 0): 1, (-2, 0): 1})]
        extra = [Counter({(0, 1): 1}), Counter({(0, -1): 1})]
        info = t.guard(baseline + extra, 1, [1], Q(1, 2))
        assert Q(info["tests"]["1"]["upper"]) == Q(1, 2)
        assert Q(info["tests"]["1"]["lower"]) == Q(1, 2)

    def test_group(self):
        x = [
            np.array([[0, 1], [2, 1]], np.uint8),
            np.array([[0, 1], [1, 1], [2, 1]], np.uint8),
        ]
        y = [z.copy() for z in x]
        y[0][0, 0] = 1
        g = t.joint(x, y, [1, 1], 0, 1)
        assert g == [
            Counter(
                {(-2, -1): 1, (-1, -1): 1, (0, -1): 1, (0, 0): 1, (1, 0): 1, (2, 0): 1}
            )
        ]
        with self.assertRaises(ValueError):
            t.guard(g, 1, [1], Q(1, 4))
        y[0][0, 1] = 0
        with self.assertRaises(ValueError):
            t.joint(x, y, [1, 1], 0, 1)


if __name__ == "__main__":
    unittest.main()
