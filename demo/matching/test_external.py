"""Can old scores select matchings without seeing held-out comparisons?"""
import unittest
import numpy as np

import external


def toy(seed):
    rng = np.random.default_rng(seed)
    y = np.zeros((27, 32), bool)
    y[:, :11] = True
    a = np.empty((27, 5, 2), np.int64)
    for row in a:
        row[:, 0] = rng.integers(0, 11, 5)
        row[:, 1] = rng.integers(11, 32, 5)
        swap = rng.random(5) < .5
        row[swap] = row[swap, ::-1]
    x = rng.integers(-3, 4, (27, 32, 14))
    score = x[:, :, :3].copy()
    return dict(scores=x, original=a, y=y, length=rng.integers(0, 200, (27, 32))), score


class External(unittest.TestCase):
    def test_exposure(self):
        rng = np.random.default_rng(349)
        data = []
        for k in range(5):
            x, y = toy(k)
            data.append(external.pack(x, y, str(k), rng))
        labels = ["a", "b", "c"]
        t = external.test_panel(data[-1], data[:-1], labels)
        test = external.describe(t)
        table = external.describe(external.collapse({str(k): t for k in range(5)}))
        for key in test["results"]:
            d = test["results"][key]
            self.assertGreater(d["shift"]["predicted"], 0)
            self.assertAlmostEqual(d["gaps"]["released"], table["results"][key]["gaps"]["released"])
        with self.assertRaises(AssertionError):
            external.test_panel(data[-1], data[1:], labels)
        # Keeping the predictors and changing all target scores cannot change the two tests.
        other = external.pack(x, -y, "4", rng)
        coef = external.coefficients(data[:-1])[0]
        def choose(item):
            layout = {k: item["candidate"][k] for k in ("starts", "rows")}
            return external.predict(item["X"], layout, coef, [(0, 1), (0, 2), (1, 2)])
        np.testing.assert_array_equal(choose(other), choose(data[-1]))

    def test_literal_ties(self):
        x, y = toy(18)
        wins, ties, metric = external.literal(x["y"], x["original"], np.zeros_like(y))
        assert (ties == x["y"].shape[0]*5).all()
        assert (metric == .5).all()
        assert (wins == np.sum(x["original"][:, :, 0] >= 11)).all()


if __name__ == "__main__":
    unittest.main()
