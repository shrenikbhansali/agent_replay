"""All paired permutation laws on small pools and checks for both directions."""

import itertools
import unittest
import numpy as np
import swap


def cov(x):
    x = x.reshape(-1, x.shape[-1])
    return np.cov(x.T, ddof=0)


class Design(unittest.TestCase):
    def test_enumeration(self):
        rng = np.random.default_rng(91)
        for m in (2, 3, 4, 5):
            z = rng.integers(3, size=(1, m, m, 2, 4)) / 2
            p = swap.moments(z)
            groups = swap.enumerate_perms(z)
            swap.validate(z, p, groups)
            first = groups[0, :, 0]
            last = groups[0, :, 1]
            orders, deranged = swap.choices(m)
            for i, order in enumerate(orders):
                hit = z[0, np.arange(m), order]
                np.testing.assert_allclose(first[i], hit[:, 0].mean(0), atol=1e-13)
                np.testing.assert_allclose(last[i], hit[:, 1].mean(0), atol=1e-13)
            trials = (first[:, None] + last[None, :]) / 2
            np.testing.assert_allclose(p["mirror"], cov((first + last) / 2), atol=2e-14)
            np.testing.assert_allclose(
                p["change"],
                cov(trials[np.arange(len(first))[:, None], deranged]),
                atol=2e-14,
            )
            np.testing.assert_allclose(p["independent"], cov(trials), atol=2e-14)
            coins = np.array(list(itertools.product(range(2), repeat=m)))
            one = z[0, np.arange(m), orders[:, None, :], coins[None, :, :]].mean(-2)
            np.testing.assert_allclose(p["single"], cov(one), atol=2e-14)
            fixed = (orders[None, :, :] == orders[:, None, :]).sum(-1)
            for k in set(fixed.ravel()):
                keep = trials[fixed == k]
                expect = (p["a"] + p["b"] + 2 * ((k - 1) / (m - 1)) * p["c"]) / 4
                np.testing.assert_allclose(cov(keep), expect, atol=2e-14)

    def test_reduction(self):
        for m in (2, 3, 5):
            a = np.eye(m)
            for z, opposite in (
                (np.stack([a, a], -1), False),
                (np.stack([a, 1 - a], -1), True),
            ):
                data = np.repeat(z[None, :, :, :, None], 2, axis=-1)
                data[..., 1] = 0.0
                parts = swap.moments(data)
                primary = parts["mirror"][0, 0]
                alt = parts["change"][0, 0]
                if opposite:
                    self.assertAlmostEqual(primary, 0, places=14)
                    self.assertGreater(alt, 0)
                else:
                    self.assertAlmostEqual(1 - alt / primary, m / (2 * (m - 1)))

    def test_asymmetric_law(self):
        # Always swap rows 0/1 and rows 2/3. Both permutations are uniform.
        # Each retains zero opponents. The common relabeling assumption fails.
        a = np.diag([1.0, 1.0, 0.0, 0.0])
        d = np.repeat(a[None, :, :, None, None], 2, axis=3)
        d = np.repeat(d, 2, axis=-1)
        p = swap.moments(d)
        perms, _ = swap.choices(4)
        sample = [
            (a[np.arange(4), u] + a[np.arange(4), u[[1, 0, 3, 2]]]).mean() / 2
            for u in perms
        ]
        self.assertGreater(abs(np.var(sample) - p["change"][0, 0]), 1e-4)

    def test_repeats(self):
        rng = np.random.default_rng(78)
        cols = rng.random((18, 3, 3, 2, 5))
        cols[:, 0] = cols[:, 1]
        full = swap.panel(cols, rng, draws=5120)
        v = swap.summary(full, [1, 3, 4])
        self.assertEqual(v["assessed"], 3)
        self.assertLess(
            max(x["relative_error_max"] for x in v["trials"].values()), 0.06
        )
        whole = swap.panel(cols)
        a, b = swap.panel(cols[:9]), swap.panel(cols[9:])
        both = swap.merge([a, b])
        np.testing.assert_allclose(whole["target"], both["target"])
        for k, u in both["parts"].items():
            np.testing.assert_allclose(u, whole["parts"][k], atol=5e-14)
        uniform = np.ones_like(cols)
        flat = swap.summary(swap.panel(uniform), [0, 2, 3])
        self.assertIsNone(flat["median"])
        self.assertEqual(flat["assessed"], 0)


if __name__ == "__main__":
    unittest.main()
