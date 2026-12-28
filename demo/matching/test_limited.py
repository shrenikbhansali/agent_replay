from itertools import product, combinations
from collections import Counter
from fractions import Fraction as Q
import unittest

import limited_draw as ld


class Test(unittest.TestCase):
    def test_bounds(self):
        for vals in [
            [[1, 0, 1], [0, -1], [0, 0, 0, 1]],
            [[-1], [-2, -3], [1]],
            [[0, 0], [0, 0]],
            [[1], [1, 1]],
            [[-1, 0, 1], [1, 3], [-2, -1], [-1, -2], [-4, -3], [2, 1], [0, 1]],
        ]:
            bounds, _ = ld.gap(vals, True)
            raw = [sum(x) for x in product(*vals)]
            for k, s in enumerate(bounds):
                p = Q(sum(j >= k for j in raw), len(raw))
                last = Q(1)
                for v, _ in s.values():
                    assert p <= v <= last
                    last = v

    def test_transcript(self):
        xs = [23, 97, 4, 1]
        a, b = ld.sample(xs, 4)
        self.assertEqual(ld.sample(xs, 4, b), (a, b))
        with self.assertRaises(ValueError):
            ld.sample(xs, 4, b + b)
        # Prime field 5. Four rows, three options each.
        v, t = ld._draw([3] * 4, 2, 5, [[0, 1], [1, 0]])
        assert v == [1, 2, 1, 1] and len(t) == 2
        with self.assertRaises(ValueError):
            ld._draw([3] * 4, 2, 5, [[0, 1]])

    def test_limited(self):
        # Exhaust all first rounds. Compare every subset of t to uniform.
        for t in range(1, 5):
            for subset in combinations(range(1, 5), t):
                c = Counter(
                    tuple(ld.evaluate(poly, x, 5) for x in subset)
                    for poly in product(range(5), repeat=t)
                )
                assert len(c) == 5**t and set(c.values()) == {1}
        # Also check two rounds with rejection, conditional on finishing.
        sizes = [3, 2, 4, 3]
        chains = [Counter() for _ in combinations(sizes, 2)]
        for a, b in product(list(product(range(5), repeat=2)), repeat=2):
            for c, ij in zip(chains, combinations(range(4), 2), strict=True):
                pair = []
                for i in ij:
                    n = sizes[i]
                    for poly in (a, b):
                        v = ld.evaluate(poly, i + 1, 5)
                        if v < 5 - 5 % n:
                            pair.append(v % n)
                            break
                if len(pair) == 2:
                    c[tuple(pair)] += 1
        for c, (x, y) in zip(chains, combinations(sizes, 2), strict=True):
            assert len(c) == x * y and len(set(c.values())) == 1


if __name__ == "__main__":
    unittest.main()
