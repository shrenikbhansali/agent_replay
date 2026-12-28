"""Exhaustive comparison of the literal draw to the analytic one-bit update."""

import unittest
import numpy as np
import one_bit as bit
import refresh
from test_refresh import example


class LiteralTest(unittest.TestCase):
    def bank(self):
        d = example()
        d = {k: np.repeat(v, 6, axis=0) for k, v in d.items()}
        d["original"][5, :, :] = [0, 5]
        return d

    def test_independence(self):
        x = refresh.Trial("gpqa", self.bank())
        a, query, size, choices = bit.draw(x)
        assert np.array_equal(size, [2, 2, 2, 2, 2, 0])
        p = np.ones((6, 5, 2), int)
        left = bit.use(x, p)
        self.assertTrue(np.array_equal(query, left["query"]))
        mask = np.zeros_like(p, dtype=bool)
        for i, j in enumerate(query):
            if j >= 0:
                mask[i, j, int(not x.left[i, j])] = True
        right = bit.use(x, np.where(mask, p, -p))
        self.assertEqual(int(mask.sum()), 5)
        for k, v in right.items():
            np.testing.assert_array_equal(v, left[k])
        flipped = bit.use(x, -p)
        np.testing.assert_array_equal(flipped["alternate"], a)
        np.testing.assert_array_equal(flipped["bit"], -left["bit"])
        np.testing.assert_array_equal(flipped["perm"], -left["perm"])

    def test_expected(self):
        d = self.bank()
        x = refresh.Trial("gpqa", d)
        rng = np.random.default_rng(73206)
        prior = rng.integers(-1, 2, size=(6, 5, 2))
        grid = rng.integers(0, 3, size=(6, 5, 5, 2, 2))
        trial = bit.use(x, prior)
        active, controls = bit.opposing(x, trial)
        edits = bit.edits(x, active, controls)
        self.assertEqual(sum(y["edits"][0] for y in edits.values()), 5)
        result = bit.expectation(x, prior, grid)
        unit = refresh.measure(
            d,
            grid,
            np.stack([x.original, trial["alternate"], active["win"], active["miss"]]),
        )
        np.testing.assert_array_equal(unit[0] + unit[1], unit[2] + unit[3])
        change = np.diff((unit[2] - unit[3]).sum(0))[0]
        self.assertEqual(result["observed"], change)
        self.assertAlmostEqual(
            result["permutation_mean"] + result["covariance"], change
        )
        for k, win in (("win", True), ("miss", False)):
            total = np.zeros((2, 2))
            for i, options in enumerate(bit.draw(x)[3]):
                choices = []
                for v in options:
                    ids = np.flatnonzero(x.changed[x.starts[i] + v])
                    for j in ids if len(ids) else [None]:
                        vector = x.original.copy()
                        if j is not None:
                            hit = (
                                prior[i, j, 0] > 0
                                if x.left[i, j]
                                else prior[i, j, 1] <= 0
                            )
                            if hit == win:
                                vector[i] = v
                        scores = refresh.measure(d, grid, vector[None])[0]
                        choices.append(scores - unit[0])
                total += np.mean(choices, axis=0)
            np.testing.assert_allclose(total + unit[0], result[k], atol=1e-10)

    def test_ties(self):
        x = refresh.Trial("math", self.bank())
        raw = bit.use(x, np.zeros((x.n, 5, 2)))
        for i, j in enumerate(raw["query"]):
            if j != -1:
                self.assertEqual(raw["bit"][i], -1 if x.left[i, j] else 1)
            else:
                self.assertEqual(raw["bit"][i], 0)
        for c in raw["perm"]:
            np.testing.assert_array_equal(sorted(c), sorted(raw["bit"]))


if __name__ == "__main__":
    unittest.main()
