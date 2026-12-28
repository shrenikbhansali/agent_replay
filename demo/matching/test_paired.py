"""Brute common-file tests for the paired lead check."""

from itertools import product
from fractions import Fraction as Q
import random
import unittest
from paired_check import audit, gap_laws, distribution, floor


class Check(unittest.TestCase):
    def test_all(self):
        gen = random.Random(504)
        for _ in range(42):
            n, m = gen.randint(1, 4), gen.randint(2, 7)
            data = dict(
                names=list("ABCDEFG")[:m],
                rows=[
                    dict(
                        scores=[
                            [gen.randint(-2, 3) for _ in range(m)]
                            for _ in range(gen.randint(1, 4))
                        ],
                        chosen=0,
                    )
                    for _ in range(n)
                ],
            )
            top, c = gap_laws(data)
            a = data["names"].index(top)
            files = list(product(*(row["scores"] for row in data["rows"])))
            for j, name in enumerate(data["names"]):
                if a == j:
                    continue
                actual, h = c[name]
                z = [sum(q[a] - q[j] for q in f) for f in files]
                self.assertEqual(z[0], actual)
                self.assertEqual(
                    {k: Q(v, sum(h.values())) for k, v in h.items()},
                    {k: Q(z.count(k), len(z)) for k in set(z)},
                )
            alpha = Q(1, 8)
            out = audit(data, alpha)
            for key in ["combined", "equal"]:
                record = out[key]
                cuts = {
                    j: (
                        record["lead"]
                        if key == "combined"
                        else record["tests"][name]["lead"]
                    )
                    for j, name in enumerate(data["names"])
                    if j != a
                }
                flags = [
                    any(sum(q[a] - q[j] for q in f) < k for j, k in cuts.items())
                    for f in files
                ]
                self.assertLessEqual(Q(sum(flags), len(flags)), alpha)
                self.assertEqual(
                    flags[0],
                    record["flag"] if key == "combined" else bool(record["flagged"]),
                )

    def test_exact_boundary(self):
        h = distribution([[0] + [2] * 19])
        self.assertEqual(floor([(0, h)], Q(1, 20))["lead"], 2)
        self.assertEqual(floor([(0, h)], Q(1, 21))["lead"], 0)


if __name__ == "__main__":
    unittest.main()
