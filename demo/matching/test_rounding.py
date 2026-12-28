"""Direct checks on small problems including nonuniform row laws."""

from fractions import Fraction as Q
from itertools import product
import unittest

from scipy.optimize import linprog
import numpy as np

from rounding import guarantee, best


def feasibility(rows, weights):
    choices = list(product(*(range(len(t)) for t in rows)))
    credit = np.array(
        [sum(r[j] for r, j in zip(rows, idx, strict=True)) for idx in choices]
    )
    costs = (credit.min(axis=1) < 1).astype(float)
    lhs = np.array(
        [
            [j == x[i] for x in choices]
            for i, t in enumerate(rows)
            for j in range(len(t))
        ],
        dtype=float,
    )
    rhs = np.concatenate([np.array(list(map(float, t))) for t in weights])
    solution = linprog(costs, A_eq=lhs, b_eq=rhs, bounds=(0, None), method="highs")
    assert solution.success
    return solution.fun


def check(rows, want=None):
    m = rows[0].shape[1]
    masses = (
        [[Q(int(v), int(sum(h))) for v in h] for h in want]
        if want
        else [[Q(1, len(r))] * len(r) for r in rows]
    )
    h = [
        sum(
            sum(v * int(s[j]) for s, v in zip(r, pr, strict=True))
            for pr, r in zip(masses, rows, strict=True)
        )
        for j in range(m)
    ]
    ranges = np.stack([np.ptp(x, axis=0) for x in rows]).T
    cert = guarantee(h, ranges)
    loss = feasibility(rows, masses)
    if cert["ordered"]:
        assert loss < 1e-7
    if min(h) < 1:
        assert loss > 1e-7
    return cert, loss


class Test(unittest.TestCase):
    def test_unusual(self):
        a = [np.array([[-1], [1]])] * 4 + [np.array([[2]])]
        cert, loss = check(a)
        assert cert["ordered"] and loss == 0
        self.assertFalse(check([np.array([[1], [0]])])[0]["ordered"])
        self.assertTrue(check([np.array([[1, 3, 2]])])[0]["simple"])
        # Positive conditional mean of one alone need not suffice.
        b = [np.array([[-1], [2]])]
        info, loss = check(b, [[1, 2]])
        assert (
            info["means"] == ["1"] and not info["ordered"] and abs(loss - 1 / 3) < 1e-6
        )
        # The almost identical systems can beat each rival separately, never both.
        c = [np.array([[2, 0], [0, 2]])]
        info, loss = check(c)
        assert not info["ordered"] and loss == 1

    def test_random(self):
        rng = np.random.default_rng(24924)
        passed = 0
        improved = 0
        for i in range(182):
            n = int(rng.integers(2, 6))
            m = int(rng.integers(2, 6))
            raw = [rng.integers(0, 2, (int(rng.integers(2, 4)), m)) for _ in range(n)]
            mats = [v[:, 0, None] - v[:, 1:] for v in raw]
            shift = rng.integers(-1, 6, (1, m - 1))
            mats.append(shift)
            masses = [rng.integers(1, 10, len(r)) for r in mats]
            cert, loss = check(mats, masses if i % 2 else None)
            passed += int(cert["ordered"])
            improved += int(cert["ordered"] and not cert["simple"])
            if i < 24:
                summary = best(raw, 0, bits=8)
                profit = 1 - feasibility(
                    mats[:-1], [[Q(1, len(r))] * len(r) for r in raw]
                )
                assert float(Q(summary["ordered"]["lower"])) <= profit + 1e-6
                assert float(Q(summary["upper"])) >= profit - 1e-6
        print("certified", passed, "beyond symmetric", improved)
        self.assertTrue(passed > 30 and improved > 0)


if __name__ == "__main__":
    unittest.main()
