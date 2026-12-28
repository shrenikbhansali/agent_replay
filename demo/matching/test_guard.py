"""Exhaustive tests of the trigger condition, omission and budget certificates."""

from itertools import permutations, product
import unittest

import numpy as np
import guard


def draw(mu, pairing, scores, conditional):
    n, m = pairing.shape
    q = np.zeros((2, m, n))
    for u, i in product(range(n), range(m)):
        keep = np.ones(n, bool) if not conditional else pairing[:, i] == pairing[u, i]
        p = mu * keep
        p = p / p.sum()
        old = np.eye(n)[u]
        for j, x in enumerate((scores[u, i], 1 - scores[u, i])):
            q[j, i] += mu[u] * (x * p + (1 - x) * old)
    assert np.allclose(q.sum(2), 1)
    return q


class Check(unittest.TestCase):
    def test_stationary(self):
        for x in ((0, 1, 2), (0, 0, 1), (1, 1, 1)):
            u = np.array(sorted(set(permutations(x))))
            n, m = u.shape
            p = np.arange(1.0, n + 1)
            p = p / p.sum()
            for scores in [
                (u == 1).astype(float),
                (u % 3) / 2,
                (u == np.arange(m)).astype(float),
            ]:
                q = draw(p, u, scores, True)
                np.testing.assert_allclose(q - p, 0, atol=1e-13)
                np.testing.assert_allclose(
                    draw(p, u, scores, False).mean(0) - p, 0, atol=1e-13
                )

    def test_necessary(self):
        # A scalar comparison that succeeds only when positive slot 0 faces opponent 2.
        u = np.array(list(permutations(range(3))))
        z = np.array([2, 0, 0])[None, :] > np.array([3, 4, 1])[u]
        x = np.ones(6) / 6
        w = draw(x, u, z.astype(float), False)
        self.assertLess((w[0].mean(0) @ z).sum(), (x @ z).sum())
        # A model-aware kernel can instead redraw across different opponents with
        # the same old credit. It can keep this law even though it changes that edge.
        p = draw(x, z, z.astype(float), True)
        np.testing.assert_allclose(p - x, 0, atol=1e-13)
        self.assertTrue(
            np.any((u[:, 0] == 0) & (z[:, 0] == 0))
            and np.any((u[:, 0] == 1) & (z[:, 0] == 0))
        )

    def test_deletion(self):
        rng = np.random.default_rng(213)
        for x in ((1, 1, 2), (2, 1, 3), (1, 1, 1)):
            u = np.array(sorted(set(permutations(x))))
            n, m = u.shape
            z = rng.integers(0, 5, (m, 4, 3))[np.arange(m), u]
            d = guard.place(z, 4)
            p = np.full(n, 1 / n)
            for a in range(3):
                w = draw(p, u, z[:, :, a] / 4, False)
                y = (z - z[:, :, a, None]) / 4
                for k, t in [
                    ("full", np.broadcast_to(y.mean(1)[:, None, :], y.shape)),
                    ("rest", (y.sum(1)[:, None, :] - y) / (m - 1)),
                    ("focal", y),
                ]:
                    estimate = np.einsum("kn,nkh->h", w[0] - w[1], t) / m
                    np.testing.assert_allclose(estimate, d[k][a], atol=1e-13)

    def test_negative_own(self):
        # One easy and one hard opponent. Swapping the opponents after success
        # cannot change the old total but it makes the unqueried position easier.
        z = np.array([[[1], [0]], [[0], [1]]])
        d = guard.place(z, 1, scalar=True)
        self.assertEqual(d["historical_rest"][0], -0.5)
        self.assertEqual(d["historical_full"][0], 0)

    def test_cost(self):
        rng = np.random.default_rng(555)
        for n in range(1, 8):
            c = rng.integers(0, 20, (n, n))
            opt = guard.optimal_cost(c)
            self.assertEqual(
                opt,
                max(
                    int(c[np.arange(n), list(k)].sum()) for k in permutations(range(n))
                ),
            )
        a = np.array(list(permutations(range(3))))
        size, t = guard.turnover(a, (a[:, :, None] == 0).astype(int), 1)
        self.assertEqual(t, 3)
        np.testing.assert_allclose(size[0, 0], [2, 5 / 6, 1, 0.5, 2])
        np.testing.assert_allclose(size[0, 1], size[0, 0] / 3)
        np.testing.assert_allclose(size[0, 2], size[0, 0] * 2 / 3)


if __name__ == "__main__":
    unittest.main()
