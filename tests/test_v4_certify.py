"""Independent enumeration of ordered samples and optional-stopping errors."""

import unittest
import math
import numpy as np
from v4.certify import Decision, interval, known_labels, strata, schedule, audit


def product(n, j):
    return math.prod(n - i for i in range(j))


def exact_bounds(n, t, s, risk, prediction):
    l = [product(k, s) * product(n - k, t - s) for k in range(n + 1)]
    mix = sum(l) / (n + 1)
    if prediction is not None:
        mix = (mix + l[prediction]) / 2
    survive = [k for k, p in enumerate(l) if p >= risk * mix]
    assert survive == list(range(min(survive), max(survive) + 1))
    return min(survive), max(survive)


class Certificate(unittest.TestCase):
    def test_bounds_against_brute_force(self):
        for n in (1, 4, 7, 17, 37):
            for t in range(n + 1):
                for prior in (None, 0, n, n // 3):
                    lo, hi = interval(n, t, np.arange(t + 1), 0.05, prior)
                    expected = [exact_bounds(n, t, s, 0.05, prior) for s in range(t + 1)]
                    self.assertEqual(list(zip(lo, hi)), expected)

    def test_any_look_error_with_wrong_expert(self):
        # Dynamic programming over all random sample permutations, checking at
        # every prefix (more frequent than the policy). Remove a path the
        # first time it excludes the true count. No simulation noise.
        n = 30
        for prior in (None, 0, n, 11):
            q = np.arange(n + 1)
            risk = 0.05
            alive = np.zeros((n + 1, n + 1))
            alive[:, 0] = 1
            for t in range(1, n + 1):
                ps = np.clip((q[:, None] - q[None, :]) / (n - t + 1), 0, 1)
                alive = alive * (1 - ps) + np.roll(alive * ps, 1, axis=1)
                lo, hi = interval(n, t, np.arange(t + 1), risk, prior)
                alive[:, : t + 1] *= (lo <= q[:, None]) & (q[:, None] <= hi)
            self.assertTrue(np.all(alive.sum(1) >= 1 - risk - 1e-12))

    def test_known(self):
        g = [[0, 1, 0], [0, 0, 1], [0, 0, 1], [1, 1, 1], [0, 0, 0]]
        a = [[0, 1, 0], [1, 1, 0], [0, 0, 0], [1, 0, 1], [1, 0, 0]]
        np.testing.assert_array_equal(known_labels(g), [-1, -1, -1, 1, 0])
        np.testing.assert_array_equal(known_labels(g, a), [1, 0, -1, 1, 0])

    def test_two_workloads_orient_and_scaling(self):
        rng = np.random.default_rng(4)
        for n, m in [(4, 5), (6, 6), (521, 16)]:
            x = rng.integers(0, 2, n)
            y = rng.integers(0, 2, m)
            z = rng.integers(0, 2, n + m)
            fixed = np.where(rng.random(m + n) > 0.6, z, -1)
            for d in (1, -1):
                problem = Decision.allocation(x, y, fixed, 1 - z, d)
                value = d * ((z[:n] - x).mean() - (z[n:] - y).mean()) / 2
                self.assertAlmostEqual(value, problem.evaluate(z) / problem.scale)
                for method in ("direct", "screen", "prior", "split"):
                    off, levels = strata(problem, method)
                    targeted = off + sum(g.weight * (z[g.indices] ^ g.flip).sum() for g in levels)
                    self.assertEqual(problem.evaluate(z), targeted)
                    self.assertTrue(all(k > 0 for k in schedule(levels)))
                    calls = []

                    def query(ix):
                        self.assertFalse(set(ix) & set(calls))
                        calls.extend(ix)
                        return z[ix]

                    r = audit(problem, query, method=method, seed=1, alpha=1.0e-7)
                    self.assertEqual(r["calls"], len(calls))
                    if method != "direct":
                        self.assertTrue((fixed[calls] == -1).all())
                    self.assertEqual(r["decision"], int(np.sign(problem.evaluate(z))))

    def test_exact_tie_and_budget(self):
        y = np.arange(100) % 2
        d = Decision.versus(y, np.full_like(y, -1))
        call = lambda idx: y[idx]
        self.assertEqual(audit(d, call, budget=7, seed=6)["calls"], 0)
        r = audit(d, call, budget=8, seed=1)
        self.assertIsNone(r["decision"])
        self.assertEqual(r["calls"], 8)
        r = audit(d, call, seed=4)
        self.assertEqual(r["decision"], 0)
        self.assertEqual(r["calls"], len(y))
        d = Decision.versus(y, y)
        r = audit(d, lambda i: self.fail("Reader called even though every outcome is known"))
        self.assertEqual((r["decision"], r["low"], r["high"], r["calls"]), (0, 0, 0, 0))

    def test_decision_early_or_by_logic(self):
        y = np.ones(160, int)
        d = Decision.versus(np.arange(160) % 2, -y, y)
        r = audit(d, lambda idx: y[idx], seed=8, method="prior")
        self.assertLessEqual(r["calls"], 16)
        self.assertEqual(r["decision"], 1)
        d = Decision.versus(np.zeros(160, int), np.where(np.arange(160) == 0, 1, -1))
        self.assertEqual(audit(d, lambda idx: y[idx], budget=0)["decision"], 1)

    def test_invalid(self):
        for a in [
            (1, 2, [0], 0.2),
            (2, 1, [2], 0.2),
            (2, 1, [0.5], 0.5),
            (2, 1, [0], 0),
            (2, 1, [0], 0.1, 3),
        ]:
            self.assertRaises(ValueError, interval, *a)
        d = Decision.versus([0] * 9, [1] + [-1] * 8)
        self.assertRaises(ValueError, d.evaluate, [0] * 9)
        self.assertRaises(ValueError, audit, d, lambda i: i, method="prior")
        self.assertRaises(ValueError, Decision.versus, [1, 1], [-1, 2])
        self.assertRaises(ValueError, Decision.versus, [1, 1], [0])
        self.assertRaises(ValueError, known_labels, [[1, 2]])


if __name__ == "__main__":
    unittest.main()
