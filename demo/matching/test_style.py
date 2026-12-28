"""Small exhaustive and synthetic checks for the balanced opponent calculation."""
from itertools import permutations, product
import unittest
import numpy as np

import style
import check_style


def all_choices(n):
    return np.array([a for a in product(range(3), repeat=n)
                     if all(a.count(i) == n//3 for i in range(3))], int)


def toy(n=10, m=3):
    rows = []
    for i in range(n * 4):
        s = ["z" * (j + 1) for j in (0, 1, 5, 2, 4, 3)]
        if i % 9 == 0:
            s[0] = s[1]
        rows.append(dict(id=str(i), domain=style.DOMAINS[i % 4], chosen=s[:3], rejected=s[3:]))
    return rows, np.random.default_rng(9).integers(0, 9, (len(rows), m, 6)).astype(float)


class TestStyle(unittest.TestCase):
    def test_all_local(self):
        T = style.swaps()
        assert len(T) == 3
        assert sorted((i, int(j)) for p in T for i, j in enumerate(p)) == list(product(range(3), repeat=2))
        for p in permutations(range(3)):
            assert any((p == i).all() for i in T) == (sum(i == j for i, j in enumerate(p)) == 1)
        q = np.arange(54).reshape(2, 3, 3, 3)
        a = style.triple(q)
        for i, j, k in product(range(2), range(3), range(3)):
            assert a[i, j, k] == sum(q[i, j, u, t] for u, t in enumerate(T[k]))

    def test_integer_solution(self):
        rng = np.random.default_rng(324)
        for n in (3, 6, 9):
            options = all_choices(n)
            for magnitude in (0, 1, 4, 8000000):
                for _ in range(4):
                    a = rng.integers(-magnitude, magnitude + 1, (n, 3))
                    scores = a[np.arange(n), options].sum(1)
                    for hi, target in [(False, scores.min()), (True, scores.max())]:
                        for solver in (style.quota,):
                            chosen, value = solver(a, hi)
                            assert value == target
                            assert (np.bincount(chosen) == n // 3).all()
                        assert check_style.hungarian(a, hi)[0] == target

    def test_variance_exhaustive(self):
        rng = np.random.default_rng(457)
        for n in (3, 6, 9):
            opts = all_choices(n)
            for _ in range(10):
                d = rng.integers(-6, 7, (n, 3))
                z = 3 * 7 * d[np.arange(n), opts].sum(1)
                out = style.variance(d, [np.arange(n)], np.full(n, 7))
                self.assertAlmostEqual(z.var(), out)
                self.assertAlmostEqual(z.mean(), 7*d.sum())

    def test_aggregate(self):
        for n in (4, 5, 6, 11, 18):
            rows, y = toy(n)
            for mode in ("strict", "half", "near"):
                t = style.panel(rows, y, ["a", "b", "c"], mode=mode, draws=21)
                check_style.explicit(rows, y, t)
                assert t["full_remainder"] == 4*(n % 3)
                if mode == "strict":
                    for key in t["pairs"]:
                        check_style.verify_record(t, key)
        # Independently check the uniqueness and lexical-duplicate exclusion branch.
        t = style.panel(rows, y, ["a", "b", "c"], unique=True, draws=0)
        assert t["n"] == 64
        check_style.explicit(rows, y, t)

    def test_modes(self):
        x = np.array([[[1, 2, 0.04, 2, 3, 0]]])
        assert style.grid(x)[0].sum() == 6
        assert style.grid(x, "half")[0].sum() == 7
        assert style.grid(x, "near")[0].sum() == 4
        assert style.interval(0, 10)[0] == 0
        assert style.interval(10, 10)[1] == 1

    def test_simulation(self):
        rows, y = toy(12)
        t = style.panel(rows, y, ["a", "b", "c"], draws=3000)
        for x in t["pairs"].values():
            s = x["random"]
            assert s["upper"]+s["lower"]+s["equal"] == s["n"]
            assert abs(s["simulated_sd"] - s["sd"]) < .08*s["sd"]
        t = style.panel(rows, np.zeros_like(y), ["a", "b", "c"], draws=50)
        assert not t["pairs"]["a_b"]["bounds"]["reversible"]
        assert t["pairs"]["a_c"]["random"]["strict_flips"] == 0
        assert t["pairs"]["a_c"]["random"]["equal"] == 50
        assert t["pairs"]["a_c"]["random"]["sd"] == 0.0

    def test_failures(self):
        with self.assertRaises(AssertionError):
            style.quota(np.zeros((8, 3), int))
        with self.assertRaises(AssertionError):
            style.quota(np.zeros((6, 3)))
        with self.assertRaises(AssertionError):
            style.grid(np.full((2, 2, 6), np.nan))


if __name__ == "__main__":
    unittest.main()
