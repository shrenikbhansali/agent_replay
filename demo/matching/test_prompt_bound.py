"""Test the prompt guarantee against every within-prompt matching on tiny tasks."""

from collections import Counter
from fractions import Fraction as Q
from itertools import permutations, product
from random import Random
from unittest import TestCase

from dependence import chance, merge
from prompt_bound import stop_loss, distributions, variance, coordination, cantelli


class PromptBounds(TestCase):
    def test_every_matching(self):
        rng = Random(221)
        perms = list(permutations(range(3)))
        for _ in range(7):
            rows = [[rng.randint(-3, 3) for j in range(3)] for i in range(5)]
            local, _, pool, cap = distributions(rows, [1, 1, 2, 2, 2])
            self.assertGreaterEqual(cap, pool)
            assert cap == variance(local)

            def tail(m, t):
                return Q(sum(v * max(0, x - t) for x, v in m.items()), sum(m.values()))

            valid = {t: tail(local, t) for t in range(-10, 11)}
            limit = stop_loss(local, 1)[0]

            def counts(r0, r1, r2=None):
                return Counter(
                    rows[r0][i]
                    + rows[r0 + 1][r1[i]]
                    + (rows[r0 + 2][r2[i]] if r2 else 0)
                    for i in range(3)
                )

            for u, v, w in product(perms, repeat=3):
                s = merge(counts(0, u), counts(2, v, w))
                self.assertGreaterEqual(limit, chance(s, 1))
                self.assertGreaterEqual(cap, variance(s))
                for t in valid:
                    self.assertGreaterEqual(valid[t], tail(s, t))

    def test_pairs_can_be_dependent(self):
        group = [[0, 1], [0, 1], [0, 1], [0, 1]]
        z, all4, pool, cap = distributions(group, [5, 5, 6, 6])
        self.assertEqual(pool, 1)
        self.assertEqual(cap, 2)
        self.assertEqual(chance(z, 4), Q(1, 4))
        self.assertEqual(chance(all4, 4), Q(1, 2))
        self.assertEqual(stop_loss(z, 4)[0], Q(1, 4))
        self.assertEqual(stop_loss(all4, 4)[0], Q(1, 2))
        self.assertEqual(cantelli(2, Q(2), 4), Q(1, 3))
        self.assertEqual(
            coordination(2, Q(1), 4, Q(1, 2)), dict(majority=5, at_bound=4)
        )

    def test_edges(self):
        self.assertEqual(stop_loss({0: 1}, 1)[0], 0)
        self.assertEqual(stop_loss({1: 1}, 1)[0], 1)
        self.assertEqual(stop_loss({-2: 1, 2: 1}, 1)[0], Q(2, 3))
        self.assertEqual(stop_loss({-2: 1, 2: 1}, 2)[0], Q(1, 2))
