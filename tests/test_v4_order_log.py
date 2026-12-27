import unittest
from itertools import product
import numpy as np
from v4.cross_metrics import Writer
from v4.order_log import vote, counts, curve, deployment


class Observed(unittest.TestCase):
    def test_one_vote(self):
        np.testing.assert_array_equal(
            vote(
                ["", "x", "m", " Y", "other", None],
                ["", "x", "m", "x", "x", None],
                ["y", "x", "y", "Y", "Y", "x"],
            ),
            [0, 0, 1, -1, 0, 0],
        )

    def test_clusters_are_disjoint(self):
        z = np.array([[[[1, -1, 0, 0], [0, 0, 1, 1]]]] * 2)
        a, index = counts(z, "randomized", [4, 4, 15, 13])
        np.testing.assert_array_equal(a[0, 0, index[1]], [0, 2, 2])
        np.testing.assert_array_equal(a[0, 0, index[2]], [1, 3, 2])
        self.assertEqual(counts(z, "only_left", None)[0].shape, (2, 1, 1, 3))
        np.testing.assert_array_equal(counts(z, "only_right", None)[0][0, 0, 0], [0, 2, 2])

    def test_vote_distribution(self):
        for v in ([0, 1, 0], [1, 2, 3], [4, 0, 2], [1, 1, 1]):
            a = curve(v, range(6))
            values = np.repeat([-1, 0, 1], v).tolist()
            for n in range(6):
                actual = (
                    sum((sum(y) > 0) + 0.5 * (sum(y) == 0) for y in product(values, repeat=n))
                    / len(values) ** n
                )
                self.assertAlmostEqual(float(a[n]), actual)

    def test_nonuniform_ceilings(self):
        x = np.array([[[1, 0, 1, 0], [0, 1, 0, 1]]])
        z = np.ones((1, 4), int)
        writers = {k: Writer(z, a, 1 - a, 1 - z) for k, a in [("first", x), ("last", 1 - x)]}
        for p in (0.0, 0.11, 0.25, 0.5, 0.75, 0.97, 1.0):
            raw = deployment(writers, ("qwen3", "o37"), x[0], x[0], np.array([[[0.9]], [[0.3]]]), p=p)
            np.testing.assert_allclose(
                raw["gain"], 0.9 * p + 0.7 * (1 - p) - max(p, 1 - p), atol=1.0e-10
            )
            np.testing.assert_allclose(raw["error"], p * 0.1 + 0.3 * (1 - p), atol=1.0e-10)
            np.testing.assert_allclose(raw["informed"], 1.0)


if __name__ == "__main__":
    unittest.main()
