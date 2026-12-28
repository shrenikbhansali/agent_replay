import unittest
from itertools import permutations, product
import numpy as np

from renewal import FeedbackPlan
import check_guard
import guard


class PlanTest(unittest.TestCase):
    def test_flow(self):
        rng = np.random.default_rng(42)
        for a in [(1, 2, 3), (1, 1, 3), (1, 1, 1), (1, 2, 3, 4)]:
            u = np.array(sorted(set(permutations(a))))
            n = len(u)
            for k in range(len(a)):
                for weights, fast in [
                    (None, False),
                    (np.arange(1, n + 1), False),
                    (None, True),
                ]:
                    plan = FeedbackPlan(u, k, weights, fast)
                    kernel = np.zeros((n, n))
                    for i, row in enumerate(u):
                        v, p = plan.possibilities(row)
                        self.assertGreaterEqual(len(v), 1)
                        self.assertTrue((u[v, k] == row[k]).all())
                        kernel[i, v] = p
                        before = plan.sample(row, False, rng)
                        after = plan.sample(row, True, rng)
                        np.testing.assert_array_equal(before, row)
                        self.assertEqual(after[k], row[k])
                    for bits in product([0, 0.5, 1], repeat=max(a)):
                        active = np.array(bits)[u[:, k] - 1, None]
                        accepted = active * kernel + (1 - active) * np.eye(n)
                        np.testing.assert_allclose(
                            plan.weights @ accepted, plan.weights, rtol=0, atol=1e-12
                        )
                    if fast:
                        cost = (u[:, None] != u[None, :]).sum(-1)
                        expected = 0
                        for value in np.unique(u[:, k]):
                            idx = np.flatnonzero(u[:, k] == value)
                            expected += guard.optimal_cost(cost[np.ix_(idx, idx)])
                        self.assertEqual((kernel * cost).sum(), expected)

    def test_limits(self):
        # No universal direction for the difference on unqueried positions.
        u = np.array([[0, 1], [1, 0]])
        x = np.array([[1, -1], [-1, 1]])
        v = (x[None] > np.array([0, 2])[u][:, :, None]).astype(np.int64)
        literal = check_guard.analyze([0, 1], u, v, 1)
        self.assertEqual(literal["delta"][2, 0, 1], 0.25)
        self.assertEqual(guard.place(v, 1, scalar=True)["rest"][0, 1], 0.25)
        self.assertEqual(literal["tested"], 0)
        # Repeating the same positive invalidates necessity for preserving
        # the mean. Both rows have exactly the same pairs with order ignored.
        self.assertTrue(all(sorted(row) == [0, 1] for row in u))
        for scores in product((0.0, 1.0), repeat=2):
            z = np.array(scores)[u]
            self.assertEqual(z[0].sum(), z[1].sum())

    def test_invalid(self):
        for args in [
            ([], 0),
            ([[1], [1]], 0),
            ([[0], [1]], 3),
            ([[0], [1]], 0, [0, 1]),
            ([[0], [1]], 0, [1, 2], True),
        ]:
            with self.assertRaises(ValueError):
                FeedbackPlan(*args)
        plan = FeedbackPlan([[1, 2], [2, 1]], 1)
        with self.assertRaises(ValueError):
            plan.possibilities([3, 4])


if __name__ == "__main__":
    unittest.main()
