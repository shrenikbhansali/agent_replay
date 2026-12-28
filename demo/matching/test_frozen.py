"""Check all rival, transfer and question-level probability bounds by enumeration."""

from fractions import Fraction as Q
from itertools import product
import numpy as np
import unittest
from frozen_coin import evaluate


def direct(rows, features, b, sets, our):
    groups = []
    for g in sorted(set(sets)):
        items = [i for i, k in enumerate(sets) if k == g]
        candidates = list(product(*(range(len(rows[i])) for i in items)))
        n = len(candidates)
        a = [
            sum(int(features[i][c]) for i, c in zip(items, combo, strict=True))
            for combo in candidates
        ]
        cutoff = sorted(a)[n // 3]
        ties = a.count(cutoff)
        left = 2 * n - 3 * sum(v > cutoff for v in a)
        tab = []
        for y, x in zip(a, candidates, strict=True):
            t = 3 * ties if y > cutoff else 0 if y < cutoff else left
            tab.append(
                (
                    Q(1, n),
                    Q(t, 2 * n * ties),
                    Q(3 * ties - t, n * ties),
                    sum(
                        rows[i][j].astype(np.int64)
                        for i, j in zip(items, x, strict=True)
                    ),
                )
            )
        groups.append(tab)
    for k, rec in our["tests"].items():
        total = [Q(0)] * 3
        for fs in product(*groups):
            score = sum(t[3] for t in fs)
            if score[b] - max(np.delete(score, b)) >= int(k):
                for i in range(3):
                    p = Q(1)
                    for t in fs:
                        p *= t[i]
                    total[i] += p
        total.append((2 * total[1] + total[2]) / 3)
        for name, val in zip(
            ["independent", "high", "low", "coin"], total, strict=True
        ):
            lo, hi = rec[name]["bounds"]
            assert lo <= val * 10**15 <= hi


class Test(unittest.TestCase):
    def test_transfer(self):
        rng = np.random.default_rng(2040)
        for _ in range(35):
            m = int(rng.integers(2, 7))
            n = int(rng.integers(2, 5))
            rows = [
                rng.integers(0, 5, (int(rng.integers(1, 5)), m), dtype=np.uint8)
                for _ in range(n)
            ]
            feature = [rng.integers(0, 4, len(x), dtype=np.int64) for x in rows]
            labels = [int(rng.integers(2)) for _ in range(n)]
            base = evaluate(rows, feature, list(range(n)), 0, 1, [1, 2])
            alt = evaluate(rows, feature, labels, 0, 1, [1, 2])
            direct(rows, feature, 0, list(range(n)), base)
            direct(rows, feature, 0, labels, alt)
            self.assertEqual(base["means"]["independent"], alt["means"]["independent"])

    def test_constant(self):
        rows = [np.array([[1, 0], [1, 2], [2, 1]])] * 5
        z = evaluate(rows, [np.ones(3, int)] * 5, range(5), 1, 0, [1])
        for name in ["high", "low", "coin"]:
            self.assertEqual(z["tests"]["1"][name], z["tests"]["1"]["independent"])


if __name__ == "__main__":
    unittest.main()
