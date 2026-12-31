"""End to end replay, paired uncertainty, ties and the traffic parameter."""
from dataclasses import replace
import json
import unittest

import numpy as np

from rank2 import screen_fit as f, screen_panel as r, screen_assess as a


def generate(direction, side, rng):
    n = 64
    idx = np.arange(n)
    item = idx//3
    generator = np.sort(np.stack([rng.choice(6, 3, replace=False) for _ in idx]))
    tmp = rng.integers(-2, 3, size=(n, 6, 5)).astype(float)
    tmp[:, :, -1] = 3.
    x = tmp[item[:, None], generator]
    y = np.round(rng.random((n, 3)), 2)
    return r.Panel(direction, side, tuple("ABCDEFG"), ("1", "2", "aa", "bb", "xx"),
                   generator, item.astype(str), idx % 3, (item//2).astype(str),
                   (idx % 11).astype(str), np.array(["domain"]*n),
                   np.ones(n, bool), (idx % 4 != 0), x, y)


class Pipeline(unittest.TestCase):
    def test_full(self):
        rng = np.random.default_rng(233)
        keys = ["eng_Latn~X", "eng_Latn~Y", "ces_Latn~Z"]
        raw = {k: tuple(generate(k, t, rng) for t in ("select", "assess")) for k in keys}
        masked = {k: (h, replace(b, x=None, y=None)) for k, (h, b) in raw.items()}
        with self.assertRaises(AssertionError):
            f.selection(raw)
        seal = f.selection(masked)
        self.assertEqual(json.loads(json.dumps(seal, allow_nan=False)), f.selection(masked))
        z = a.run(raw, seal, draws=81)
        json.dumps(z, allow_nan=False)
        for k in f.PRIMARY:
            self.assertAlmostEqual(z["primary"][k]["point"],
                                   z["subsets"]["both"][k]["point"])
        for k, (h, b) in raw.items():
            pi = seal["policies"][k]
            pair, full = f.utilities(b)
            self.assertTrue(np.allclose(pair[:, -1], b.y.mean(1)))
            self.assertTrue(np.allclose(full[:, -1], b.y.mean(1)))
            self.assertEqual(seal["history"][k]["controls"]["priority"][-1], -1.)
            self.assertEqual(seal["history"][k]["objectives"]["pdp"][-1], 0.)
            self.assertAlmostEqual(z["details"][k]["expected"]["U3_U-PDP"],
                                   100*f.weights(b)@(full[:, pi["utility"]]-full[:, pi["pdp"]]))

    def test_shared_groups(self):
        b = generate("eng_Latn~X", "assess", np.random.default_rng(987))
        ds = {"x": b, "y": b}
        u = b.y[:, 0]-b.y[:, 1]
        rows = {"x": {"u": u}, "y": {"u": -u}}
        for mode in ["group", "rater", "both"]:
            result = a.linked(ds, rows, 81, mode=mode)
            self.assertLess(max(map(abs, result["u"].values())), 1.e-12)
        w = f.weights(b)
        self.assertAlmostEqual(w[-1], 1/22)

    def test_interval(self):
        self.assertIsNone(a.crossover(np.array([0., 1.]), np.array([0., 1.])))
        v = a.crossover(np.array([-1., 3.]), np.array([3., -1.]))
        self.assertEqual(v, dict(lower=.25, upper=.75, zero=False, one=False))


if __name__ == "__main__":
    unittest.main()
