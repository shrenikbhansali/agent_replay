"""Direct enumeration of a fixed release, also with repeated and no legal moves."""

from fractions import Fraction
from itertools import product
from unittest import TestCase
import numpy as np

import fixed_tails as tails
import one_bit
from refresh import Trial
from test_refresh import example


class FixedTest(TestCase):
    def test_lattice(self):
        a = [-6, -6, 0, 9]
        b = [6, 7, 9, 11]
        c = [-6, -5, -4, 2]
        z = list(map(sum, product(a, b, c)))
        y = tails.signed_lattice(
            [(np.array(row), np.ones(4, int)) for row in [a, b, c]]
        )
        self.assertEqual((y["lower"], y["upper"]), (min(z), max(z)))
        self.assertEqual(y["tie"], z.count(0) / len(z))
        self.assertEqual(y["later"], sum(i > 0 for i in z) / len(z))
        self.assertEqual(y["earlier"], sum(i < 0 for i in z) / len(z))
        self.assertEqual(y["gap_pp"], float(Fraction(5 * sum(z), 3 * len(z))))

    def test_nontrivial(self):
        v = [(np.array([0, 1]), np.array([2, 1]))] * 115
        y = tails.signed_lattice(v)
        self.assertEqual(y["tie"], float(Fraction(2, 3) ** 115))
        self.assertEqual(y["earlier"], 0)
        self.assertEqual(y["gap_pp"], 5 / 3)

    def test_conditional(self):
        for n in (1, 3, 5):
            for old in range(n):
                for p in range(7):
                    actual = tails.assigned(n, old, p, 6)
                    moves = [
                        i if coin < p else old
                        for i, coin in product(range(n), range(6))
                    ]
                    self.assertEqual(
                        actual.tolist(), [moves.count(i) for i in range(n)]
                    )

    def test_mechanism(self):
        d = {k: np.repeat(v, 4, axis=0) for k, v in example().items()}
        d["original"][1, 1, 1] = 5
        d["original"][2] = [0, 5]
        x = Trial("gpqa", d)
        gen = np.random.default_rng(461)
        prior = gen.integers(-1, 2, (x.n, 5, 2))
        fresh = gen.integers(0, 3, (x.n, 5, 5, 2, 2))
        # Enforce duplicate agreement in this synthetic grid.
        fresh[1, :, 1] = fresh[1, :, 0]
        fresh[2] = fresh[2, 0, 0]
        others = [(gen.integers(0, 21, (n, 6)), u) for n, u in zip(x.sizes, x.original)]
        draw = one_bit.use(x, prior)
        opt, _ = one_bit.opposing(x, draw)
        y = tails.analyze(x, prior, fresh, others, opt, draw)
        self.assertEqual(y["active"], 3)
        self.assertEqual(y["effects"]["optim"], y["effects"]["literal"])
        self.assertEqual(y["effects"]["ordinary"]["outsiders"]["six"]["n"], 15)
        self.assertEqual(tails.combine({1: y, 2: y})["effects"], y["effects"])
        *_, proposals = one_bit.draw(x)
        for j, choices in enumerate(proposals):
            u = x.original[j]
            n = x.sizes[j]
            changes = x.changed[x.starts[j] : x.starts[j] + n]
            hits = np.where(x.left[j], prior[j, :, 0] > 0, prior[j, :, 1] <= 0)
            result = tails.local(n, u, choices, changes, hits)
            for k in result:
                decisions = []
                for v in choices:
                    for slot in np.flatnonzero(changes[v]):
                        success = (
                            hits[slot] if k == "win" else not hits[slot]
                        ) or k == "always"
                        decisions.append(v if success else u)
                if n == 1:
                    decisions = [u]
                self.assertEqual(
                    result[k].tolist(), [decisions.count(i) for i in range(n)]
                )
